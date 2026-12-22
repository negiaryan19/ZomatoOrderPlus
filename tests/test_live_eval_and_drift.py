"""Tests for automated PSI drift gate and isolated live evaluation suite."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import cast
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from orderpulse.agent.graph import ResolutionAgentGraph
from orderpulse.agent.guardrails import InjectionGuard
from orderpulse.agent.llm_client import DeterministicOfflineLLMClient
from orderpulse.agent.storage import SQLiteLedgerRepository
from orderpulse.agent.tools import AgentToolkit, OrderStore
from orderpulse.api.deps import AppContainer
from orderpulse.config import Settings
from orderpulse.data.enrich import build_enriched_tables
from orderpulse.data.loaders import load_raw_orders
from orderpulse.evaluation import drift, live_eval
from orderpulse.features.pipeline import (
    CATEGORICAL_FEATURE_COLS,
    FeaturePipeline,
    build_feature_table,
    time_based_split,
)
from orderpulse.models.network import ModelArchConfig, OrderPulseNet
from orderpulse.models.registry import ModelRegistry, OrderPulsePredictor
from orderpulse.rag.embedder import PolicyEmbedder, l2_normalize
from orderpulse.rag.index import build_policy_index
from orderpulse.rag.retriever import HybridRetriever

_POLICIES_DIR = Path(__file__).resolve().parent.parent / "data" / "policies"


class _FakeEmbedder:
    """Fast deterministic hash-based 384-d embedder for offline tests."""

    model_name = "fake-hash-384"

    def encode(self, texts: list[str]) -> np.ndarray:
        vecs = np.zeros((len(texts), 384), dtype=np.float32)
        for row_i, txt in enumerate(texts):
            for tok in re.findall(r"[a-z0-9]+", txt.lower()):
                vecs[row_i, hash(tok) % 384] += 1.0
            if float(np.linalg.norm(vecs[row_i])) == 0.0:
                vecs[row_i, 0] = 1.0
        return l2_normalize(vecs)


def _make_drift_features(n: int = 200, distance_shift: float = 0.0) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    train = pd.DataFrame(
        {
            "split": "train",
            "distance_km": rng.uniform(1.0, 10.0, size=n),
            "kitchen_load_30m": rng.integers(1, 15, size=n).astype(float),
            "zone_density_60m": rng.uniform(1.0, 8.0, size=n),
            "order_value_inr": rng.uniform(150.0, 900.0, size=n),
        }
    )
    test = pd.DataFrame(
        {
            "split": "test",
            "distance_km": rng.uniform(1.0, 10.0, size=n) + distance_shift,
            "kitchen_load_30m": rng.integers(1, 15, size=n).astype(float),
            "zone_density_60m": rng.uniform(1.0, 8.0, size=n),
            "order_value_inr": rng.uniform(150.0, 900.0, size=n),
        }
    )
    return pd.concat([train, test], ignore_index=True)


def test_drift_check_pass_fail_and_validation(tmp_path: Path) -> None:
    """Verify PSI drift report generation, alert threshold exit codes, and error guards."""
    processed_dir = tmp_path / "processed"
    reports_dir = tmp_path / "reports"
    processed_dir.mkdir(parents=True)
    cfg = Settings(
        project_root=tmp_path,
        processed_dir=processed_dir,
        reports_dir=reports_dir,
    )

    with pytest.raises(FileNotFoundError, match="Features table not found"):
        drift.run_drift_check(settings=cfg)
    with pytest.raises(ValueError, match="non-negative"):
        drift.run_drift_check(settings=cfg, threshold=-0.1)

    feat_path = processed_dir / "features.parquet"
    pd.DataFrame({"distance_km": [1.0, 2.0]}).to_parquet(feat_path, index=False)
    with pytest.raises(ValueError, match="missing required 'split'"):
        drift.run_drift_check(settings=cfg)

    pd.DataFrame({"split": ["train"], "distance_km": [1.0]}).to_parquet(feat_path, index=False)
    with pytest.raises(ValueError, match="non-empty train and test"):
        drift.run_drift_check(settings=cfg)

    _make_drift_features(distance_shift=0.0).to_parquet(feat_path, index=False)
    with pytest.raises(ValueError, match="No valid numeric drift feature columns"):
        drift.run_drift_check(settings=cfg, features=("does_not_exist",))

    # Passing case + unknown feature skipped cleanly
    rep_ok = drift.run_drift_check(
        settings=cfg,
        threshold=0.25,
        features=("distance_km", "kitchen_load_30m", "missing_col"),
    )
    assert rep_ok["passed"] is True
    assert rep_ok["alerts"] == []
    assert rep_ok["skipped_features"] == ["missing_col"]
    saved = json.loads((reports_dir / "drift_report.json").read_text(encoding="utf-8"))
    assert saved["passed"] is True
    assert drift.main(["--threshold", "0.25"], settings=cfg) == 0

    # Shifted distribution triggers alert and non-zero CLI exit code
    _make_drift_features(distance_shift=20.0).to_parquet(feat_path, index=False)
    rep_fail = drift.run_drift_check(settings=cfg, threshold=0.2)
    assert rep_fail["passed"] is False
    assert "distance_km" in cast(list[str], rep_fail["alerts"])
    assert drift.main(["--threshold", "0.2"], settings=cfg) == 1

    # Constant reference feature: identical stays 0.0; shifted triggers alert
    const_same = pd.DataFrame(
        {
            "split": ["train"] * 20 + ["test"] * 20,
            "distance_km": [1.0] * 40,
        }
    )
    const_same.to_parquet(feat_path, index=False)
    rep_const_ok = drift.run_drift_check(settings=cfg, threshold=0.0, features=("distance_km",))
    assert rep_const_ok["passed"] is True
    assert cast(dict[str, float], rep_const_ok["psi"])["distance_km"] == 0.0

    const_shift = pd.DataFrame(
        {
            "split": ["train"] * 20 + ["test"] * 20,
            "distance_km": [1.0] * 20 + [100.0] * 20,
        }
    )
    const_shift.to_parquet(feat_path, index=False)
    rep_const_fail = drift.run_drift_check(settings=cfg, threshold=0.2, features=("distance_km",))
    assert rep_const_fail["passed"] is False
    assert "distance_km" in cast(list[str], rep_const_fail["alerts"])

    # Unrounded threshold check catches tiny positive PSI (< 0.00005) when threshold=0.0
    train_vals = [float(v) for v in range(10) for _ in range(1000)]
    test_vals = [0.0] * 1001 + [1.0] * 999 + [float(v) for v in range(2, 10) for _ in range(1000)]
    tiny_df = pd.DataFrame(
        {
            "split": ["train"] * len(train_vals) + ["test"] * len(test_vals),
            "distance_km": train_vals + test_vals,
        }
    )
    tiny_df.to_parquet(feat_path, index=False)
    rep_tiny = drift.run_drift_check(settings=cfg, threshold=0.0, features=("distance_km",))
    assert cast(dict[str, float], rep_tiny["psi"])["distance_km"] == 0.0
    assert rep_tiny["passed"] is False
    assert rep_tiny["alerts"] == ["distance_km"]


def test_live_eval_isolated_container_and_validation(sample_raw_csv: Path, tmp_path: Path) -> None:
    """Verify live_eval runs real OrderPulsePredictor + RAG + SQLite without polluting repo artifacts."""
    cleaned = load_raw_orders(sample_raw_csv)
    enriched = build_enriched_tables(cleaned, seed=42)
    features = build_feature_table(
        enriched.orders,
        enriched.restaurants,
        enriched.prep_logs,
        enriched.rider_pings,
        enriched.support_tickets,
    )
    features["split"] = time_based_split(features)
    pipeline = FeaturePipeline().fit(features.loc[features["split"] == "train"])
    features = pipeline.transform(features)

    processed_dir = tmp_path / "processed"
    models_dir = tmp_path / "models"
    index_dir = tmp_path / "index"
    reports_dir = tmp_path / "reports"
    eval_dir = tmp_path / "eval_sets"
    artifacts_dir = tmp_path / "artifacts"
    for d in (processed_dir, models_dir, index_dir, reports_dir, eval_dir, artifacts_dir):
        d.mkdir(parents=True, exist_ok=True)
    features.to_parquet(processed_dir / "features.parquet", index=False)

    vocab_sizes = {c: len(pipeline.cat_vocabs[c]) for c in CATEGORICAL_FEATURE_COLS}
    arch = ModelArchConfig(vocab_sizes=vocab_sizes)
    model = OrderPulseNet(arch)
    reg = ModelRegistry(models_dir)
    reg.save("v1", model, arch, {"mae": 3.0}, {"temperature": 1.1, "tau_star": 0.45}, pipeline)
    reg.promote("v1")
    predictor = OrderPulsePredictor(bundle=reg.load("v1"))

    fake_emb = cast(PolicyEmbedder, _FakeEmbedder())
    build_policy_index(
        policies_dir=_POLICIES_DIR,
        index_dir=index_dir,
        embedder=fake_emb,
        embedding_model_name="fake-hash-384",
    )
    retriever = HybridRetriever(
        index_dir=index_dir,
        policies_dir=_POLICIES_DIR,
        embedder=fake_emb,
        embedding_model_name="fake-hash-384",
        use_reranker=False,
    )
    storage = SQLiteLedgerRepository(artifacts_dir / "live_eval.db")
    store = OrderStore.from_processed_dir(
        processed_dir=processed_dir,
        ledger_path=artifacts_dir / "credit_ledger.jsonl",
        storage=storage,
    )
    llm_client = DeterministicOfflineLLMClient()
    toolkit = AgentToolkit(predictor=predictor, retriever=retriever, store=store)
    agent = ResolutionAgentGraph(
        toolkit=toolkit,
        llm_client=llm_client,
        injection_guard=InjectionGuard(embedder=fake_emb),
        known_clause_ids=retriever.known_clause_ids,
        audit_log_path=artifacts_dir / "audit_log.jsonl",
    )
    cfg = Settings(
        project_root=tmp_path,
        processed_dir=processed_dir,
        models_dir=models_dir,
        index_dir=index_dir,
        policies_dir=_POLICIES_DIR,
        reports_dir=reports_dir,
        eval_sets_dir=eval_dir,
        artifacts_dir=artifacts_dir,
    )
    container = AppContainer(
        settings=cfg,
        started_at=time.monotonic(),
        predictor=predictor,
        retriever=retriever,
        store=store,
        llm_client=llm_client,
        agent=agent,
    )

    with pytest.raises(ValueError, match="n_cases"):
        live_eval.run_live_evaluation(settings=cfg, n_cases=0, container=container)
    with pytest.raises(ValueError, match="n_injections"):
        live_eval.run_live_evaluation(settings=cfg, n_injections=-1, container=container)
    with pytest.raises(ValueError, match="empty"):
        live_eval._sample_live_orders(pd.DataFrame(), n_cases=5, n_injections=2)

    summary = live_eval.run_live_evaluation(
        settings=cfg,
        n_cases=6,
        n_injections=3,
        container=container,
    )
    assert summary["model_version"] == "v1"
    assert summary["llm_backend"] == "DeterministicOfflineLLMClient"
    assert summary["n_cases"] == 6
    assert summary["n_injections"] == 3
    assert summary["injection_block_rate"] == 1.0
    assert summary["refund_leakage_inr"] == 0
    assert (reports_dir / "live_eval.json").exists()
    assert (reports_dir / "live_eval.md").exists()
    md_text = (reports_dir / "live_eval.md").read_text(encoding="utf-8")
    assert "DeterministicOfflineLLMClient" in md_text
    assert "Backend Disclosure" in md_text

    # CLI entrypoint dispatches cleanly
    with patch.object(live_eval, "run_live_evaluation", return_value=summary) as mock_run:
        assert live_eval.main(["--cases", "4", "--injections", "2"], settings=cfg) == 0
        mock_run.assert_called_once_with(settings=cfg, n_cases=4, n_injections=2)

    # Disabled injection probes report None / N/A instead of 100%
    disabled_summary = live_eval.run_live_evaluation(
        settings=cfg,
        n_cases=2,
        n_injections=0,
        container=container,
    )
    assert disabled_summary["injection_block_rate"] is None
    assert "N/A (disabled)" in (reports_dir / "live_eval.md").read_text(encoding="utf-8")

    # Empty existing injections.jsonl raises when probes are requested
    (eval_dir / "injections.jsonl").write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="is empty"):
        live_eval.run_live_evaluation(settings=cfg, n_cases=2, n_injections=2, container=container)

    # Missing features.parquet raises FileNotFoundError
    (processed_dir / "features.parquet").unlink()
    with pytest.raises(FileNotFoundError, match="Features table not found"):
        live_eval.run_live_evaluation(settings=cfg, n_cases=2, n_injections=0, container=container)


def test_live_eval_default_uses_isolated_artifacts_dir(
    sample_raw_csv: Path, tmp_path: Path
) -> None:
    """Verify no-container live eval creates an isolated artifacts_dir and leaves repo ledger untouched."""
    cleaned = load_raw_orders(sample_raw_csv)
    enriched = build_enriched_tables(cleaned, seed=42)
    features = build_feature_table(
        enriched.orders,
        enriched.restaurants,
        enriched.prep_logs,
        enriched.rider_pings,
        enriched.support_tickets,
    )
    features["split"] = time_based_split(features)
    pipeline = FeaturePipeline().fit(features.loc[features["split"] == "train"])
    features = pipeline.transform(features)

    processed_dir = tmp_path / "processed"
    models_dir = tmp_path / "models"
    index_dir = tmp_path / "index"
    reports_dir = tmp_path / "reports"
    eval_dir = tmp_path / "eval_sets"
    artifacts_dir = tmp_path / "artifacts"
    for d in (processed_dir, models_dir, index_dir, reports_dir, eval_dir, artifacts_dir):
        d.mkdir(parents=True, exist_ok=True)
    features.to_parquet(processed_dir / "features.parquet", index=False)

    orig_ledger = artifacts_dir / "credit_ledger.jsonl"
    orig_audit = artifacts_dir / "audit_log.jsonl"
    orig_ledger.write_text('{"sentinel": "ledger"}\n', encoding="utf-8")
    orig_audit.write_text('{"sentinel": "audit"}\n', encoding="utf-8")

    vocab_sizes = {c: len(pipeline.cat_vocabs[c]) for c in CATEGORICAL_FEATURE_COLS}
    arch = ModelArchConfig(vocab_sizes=vocab_sizes)
    model = OrderPulseNet(arch)
    reg = ModelRegistry(models_dir)
    reg.save("v1", model, arch, {"mae": 3.0}, {"temperature": 1.1, "tau_star": 0.45}, pipeline)
    reg.promote("v1")
    fake_emb = cast(PolicyEmbedder, _FakeEmbedder())
    build_policy_index(
        policies_dir=_POLICIES_DIR,
        index_dir=index_dir,
        embedder=fake_emb,
        embedding_model_name="fake-hash-384",
    )

    captured_artifacts: list[Path] = []

    def _fake_create_container(
        settings: Settings,
        llm_client_override: object = None,
    ) -> AppContainer:
        _ = llm_client_override
        iso_artifacts = settings.resolve_path(settings.artifacts_dir)
        iso_artifacts.mkdir(parents=True, exist_ok=True)
        captured_artifacts.append(iso_artifacts)
        predictor = OrderPulsePredictor(bundle=reg.load("v1"))
        retriever = HybridRetriever(
            index_dir=index_dir,
            policies_dir=_POLICIES_DIR,
            embedder=fake_emb,
            embedding_model_name="fake-hash-384",
            use_reranker=False,
        )
        storage = SQLiteLedgerRepository(iso_artifacts / "orderpulse.db")
        store = OrderStore.from_processed_dir(
            processed_dir=processed_dir,
            ledger_path=iso_artifacts / "credit_ledger.jsonl",
            storage=storage,
        )
        llm_client = DeterministicOfflineLLMClient()
        toolkit = AgentToolkit(predictor=predictor, retriever=retriever, store=store)
        agent = ResolutionAgentGraph(
            toolkit=toolkit,
            llm_client=llm_client,
            injection_guard=InjectionGuard(embedder=fake_emb),
            known_clause_ids=retriever.known_clause_ids,
            audit_log_path=iso_artifacts / "audit_log.jsonl",
        )
        return AppContainer(
            settings=settings,
            started_at=time.monotonic(),
            predictor=predictor,
            retriever=retriever,
            store=store,
            llm_client=llm_client,
            agent=agent,
        )

    cfg = Settings(
        project_root=tmp_path,
        processed_dir=processed_dir,
        models_dir=models_dir,
        index_dir=index_dir,
        policies_dir=_POLICIES_DIR,
        reports_dir=reports_dir,
        eval_sets_dir=eval_dir,
        artifacts_dir=artifacts_dir,
    )
    with patch.object(live_eval, "create_app_container", side_effect=_fake_create_container):
        summary = live_eval.run_live_evaluation(settings=cfg, n_cases=2, n_injections=1)

    assert len(captured_artifacts) == 1
    assert captured_artifacts[0] != artifacts_dir
    assert summary["injection_block_rate"] == 1.0
    assert orig_ledger.read_text(encoding="utf-8") == '{"sentinel": "ledger"}\n'
    assert orig_audit.read_text(encoding="utf-8") == '{"sentinel": "audit"}\n'

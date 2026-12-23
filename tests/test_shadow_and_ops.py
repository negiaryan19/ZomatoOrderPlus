"""Tests for shadow challenger eval, non-blocking runtime shadow scoring, drift webhooks, and dashboard health panel."""

from __future__ import annotations

import asyncio
import json
import socket
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import cast
from unittest.mock import MagicMock, patch

import httpx
import numpy as np
import pandas as pd
import pytest

from orderpulse.agent.graph import ResolutionAgentGraph
from orderpulse.agent.guardrails import InjectionGuard
from orderpulse.agent.llm_client import DeterministicOfflineLLMClient
from orderpulse.agent.tools import AgentToolkit, IssueCredit, OrderStore
from orderpulse.api.deps import AppContainer
from orderpulse.api.main import create_app
from orderpulse.config import Settings
from orderpulse.core.schemas import OrderFeatures, ResolutionDecision, RiskPrediction
from orderpulse.data.enrich import build_enriched_tables
from orderpulse.data.loaders import load_raw_orders
from orderpulse.evaluation import drift
from orderpulse.evaluation.ops_snapshot import load_eval_reports
from orderpulse.features.pipeline import (
    CATEGORICAL_FEATURE_COLS,
    FeaturePipeline,
    build_feature_table,
    time_based_split,
)
from orderpulse.models import shadow
from orderpulse.models.dataset import TEXT_EMBEDDING_DIM
from orderpulse.models.network import ModelArchConfig, OrderPulseNet
from orderpulse.models.registry import ModelRegistry, OrderPulsePredictor
from orderpulse.rag.retriever import HybridRetriever


def _prepare_mini_models(
    sample_raw_csv: Path, tmp_path: Path
) -> tuple[Settings, ModelRegistry, OrderPulsePredictor, OrderPulsePredictor]:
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
    reports_dir = tmp_path / "reports"
    for d in (processed_dir, models_dir, reports_dir):
        d.mkdir(parents=True, exist_ok=True)
    features.to_parquet(processed_dir / "features.parquet", index=False)

    vocab_sizes = {c: len(pipeline.cat_vocabs[c]) for c in CATEGORICAL_FEATURE_COLS}
    arch = ModelArchConfig(vocab_sizes=vocab_sizes)
    model_v1 = OrderPulseNet(arch)
    model_v2 = OrderPulseNet(arch)
    model_v2.load_state_dict(model_v1.state_dict())

    reg = ModelRegistry(models_dir)
    reg.save(
        "v1",
        model_v1,
        arch,
        {"mae": 3.0},
        {"temperature": 1.0, "tau_star": 0.45, "conformal_q90": 4.0},
        pipeline,
    )
    reg.save(
        "v2",
        model_v2,
        arch,
        {"mae": 3.0},
        {"temperature": 1.0, "tau_star": 0.45, "conformal_q90": 4.0},
        pipeline,
    )
    reg.promote("v1")
    cfg = Settings(
        project_root=tmp_path,
        processed_dir=processed_dir,
        models_dir=models_dir,
        reports_dir=reports_dir,
    )
    return (
        cfg,
        reg,
        OrderPulsePredictor(bundle=reg.load("v1")),
        OrderPulsePredictor(bundle=reg.load("v2")),
    )


def test_shadow_eval_compare_gates_and_errors(
    sample_raw_csv: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify shadow evaluation reports, promotion gates, CLI exit codes, and error guards."""
    cfg, _, _, _ = _prepare_mini_models(sample_raw_csv, tmp_path)

    def _stub_encode(notes: list[str], model_name: str = "") -> np.ndarray:
        _ = model_name
        return np.zeros((len(notes), TEXT_EMBEDDING_DIM), dtype=np.float32)

    monkeypatch.setattr("orderpulse.models.dataset.encode_texts_minilm", _stub_encode)

    with pytest.raises(ValueError, match="non-empty"):
        shadow.compare_champion_vs_challenger("  ", settings=cfg)
    with pytest.raises(ValueError, match="non-negative"):
        shadow.evaluate_promotion_gates(
            {"mae": 2.0, "ece_calibrated": 0.01, "stormy_festival_mae": 2.5, "pr_auc": 0.9},
            {"mae": 2.0, "ece_calibrated": 0.01, "stormy_festival_mae": 2.5, "pr_auc": 0.9},
            max_mae_regression=-0.1,
        )

    rep_ok = shadow.compare_champion_vs_challenger("v2", champion_version="v1", settings=cfg)
    assert rep_ok["passed"] is True
    assert rep_ok["failures"] == []
    assert (cfg.resolve_path(cfg.reports_dir) / "shadow_eval.json").exists()
    md_text = (cfg.resolve_path(cfg.reports_dir) / "shadow_eval.md").read_text(encoding="utf-8")
    assert "PASS — eligible for promotion" in md_text
    assert shadow.main(["--champion", "v1", "--challenger", "v2"], settings=cfg) == 0

    # Gate failures across all 4 checks + sub-rounding precision check
    failures = shadow.evaluate_promotion_gates(
        {"mae": 2.5, "ece_calibrated": 0.01, "stormy_festival_mae": 2.6, "pr_auc": 0.94},
        {"mae": 3.0, "ece_calibrated": 0.03, "stormy_festival_mae": 3.1, "pr_auc": 0.88},
    )
    assert len(failures) == 4
    tiny_mae_failures = shadow.evaluate_promotion_gates(
        {"mae": 2.50001, "ece_calibrated": 0.01, "stormy_festival_mae": 2.6, "pr_auc": 0.94},
        {"mae": 2.50004, "ece_calibrated": 0.01, "stormy_festival_mae": 2.6, "pr_auc": 0.94},
        max_mae_regression=0.0,
    )
    assert len(tiny_mae_failures) == 1 and "MAE regressed" in tiny_mae_failures[0]

    # End-to-end rounding boundary check via predict_dataset -> _evaluate_bundle_on_test -> compare
    call_idx = {"n": 0}

    def _stub_predict_dataset(
        model: object, loader: object
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        _ = (model, loader)
        n = len(
            pd.read_parquet(cfg.resolve_path(cfg.processed_dir) / "features.parquet").query(
                "split == 'test'"
            )
        )
        err = 2.50001 if call_idx["n"] == 0 else 2.50004
        call_idx["n"] += 1
        y_reg = np.zeros(n, dtype=np.float32)
        p_reg = np.full(n, err, dtype=np.float32)
        logits = np.zeros(n, dtype=np.float32)
        y_cls = np.array([i % 2 for i in range(n)], dtype=np.float32)
        return p_reg, logits, y_reg, y_cls

    with patch.object(shadow, "predict_dataset", side_effect=_stub_predict_dataset):
        rep_tiny = shadow.compare_champion_vs_challenger(
            "v2", champion_version="v1", settings=cfg, max_mae_regression=0.0
        )
    assert rep_tiny["passed"] is False
    assert any("MAE regressed" in msg for msg in cast(list[str], rep_tiny["failures"]))
    assert cast(dict[str, object], rep_tiny["champion"])["mae"] == 2.5
    assert cast(dict[str, object], rep_tiny["challenger"])["mae"] == 2.5

    with patch.object(
        shadow,
        "compare_champion_vs_challenger",
        return_value={"passed": False, "failures": failures},
    ):
        assert shadow.main(["--challenger", "v2"], settings=cfg) == 1

    fail_md = shadow._render_shadow_markdown(
        {
            "test_rows": 10,
            "champion": rep_ok["champion"],
            "challenger": rep_ok["challenger"],
            "deltas": rep_ok["deltas"],
            "passed": False,
            "failures": failures,
        }
    )
    assert "BLOCKED" in fail_md and "## Gate Failures" in fail_md

    # Missing split / empty test / missing features.parquet
    feat_path = cfg.resolve_path(cfg.processed_dir) / "features.parquet"
    pd.DataFrame({"distance_km": [1.0]}).to_parquet(feat_path, index=False)
    with pytest.raises(ValueError, match="missing required 'split'"):
        shadow.compare_champion_vs_challenger("v2", settings=cfg)
    pd.DataFrame({"split": ["train"], "distance_km": [1.0]}).to_parquet(feat_path, index=False)
    with pytest.raises(ValueError, match="non-empty 'test'"):
        shadow.compare_champion_vs_challenger("v2", settings=cfg)
    feat_path.unlink()
    with pytest.raises(FileNotFoundError, match="Features table not found"):
        shadow.compare_champion_vs_challenger("v2", settings=cfg)


@pytest.mark.asyncio
async def test_shadow_runtime_scoring_api(sample_raw_csv: Path, tmp_path: Path) -> None:
    """Verify non-blocking shadow scoring observes delta and swallows challenger errors."""
    cfg, _, champ, chall = _prepare_mini_models(sample_raw_csv, tmp_path)
    retriever = MagicMock(spec=HybridRetriever)
    retriever.known_clause_ids = {"GOLD-1.1"}
    store = OrderStore(features_df=pd.DataFrame())
    llm = DeterministicOfflineLLMClient()
    agent = MagicMock(spec=ResolutionAgentGraph)
    agent.toolkit = MagicMock(spec=AgentToolkit)
    agent.injection_guard = MagicMock(spec=InjectionGuard)

    container = AppContainer(
        settings=cfg,
        started_at=time.monotonic(),
        predictor=champ,
        retriever=retriever,
        store=store,
        llm_client=llm,
        agent=agent,
        shadow_predictor=chall,
    )
    app = create_app(container)
    payload = {
        "order_id": "ZMT-BLR-20260615-000001",
        "order_placed_at": datetime.now(UTC).isoformat(),
        "distance_km": 4.2,
        "weather": "Stormy",
        "traffic_density": "Jam",
    }
    transport = httpx.ASGITransport(app=app)
    from orderpulse.api.main import _SHADOW_DELAY_DIFF, _SHADOW_ERRORS

    def _hist_count() -> float:
        for sample in _SHADOW_DELAY_DIFF.collect()[0].samples:
            if sample.name == "orderpulse_shadow_delay_diff_minutes_count":
                return float(sample.value)
        return 0.0

    def _err_count() -> float:
        for sample in _SHADOW_ERRORS.collect()[0].samples:
            if sample.name == "orderpulse_shadow_errors_total":
                return float(sample.value)
        return 0.0

    ok_done = asyncio.Event()
    orig_predict = chall.predict

    async def _tracked_predict(order: OrderFeatures) -> RiskPrediction:
        try:
            return await orig_predict(order)
        finally:
            ok_done.set()

    container.shadow_predictor = cast(
        OrderPulsePredictor,
        type("_TrackedPred", (), {"predict": staticmethod(_tracked_predict)})(),
    )
    err_done = asyncio.Event()

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=transport, base_url="http://test") as client,
    ):
        before_hist = _hist_count()
        before_err = _err_count()
        resp = await client.post("/v1/risk/score", json=payload)
        assert resp.status_code == 200
        await asyncio.wait_for(ok_done.wait(), timeout=5.0)
        await asyncio.sleep(0)
        assert _hist_count() == before_hist + 1.0
        assert _err_count() == before_err

        # Failing shadow predictor must never break live /v1/risk/score response
        class _BrokenPredictor:
            async def predict(self, order: OrderFeatures) -> RiskPrediction:
                _ = order
                try:
                    raise RuntimeError("shadow boom")
                finally:
                    err_done.set()

        container.shadow_predictor = cast(OrderPulsePredictor, _BrokenPredictor())
        resp2 = await client.post("/v1/risk/score", json=payload)
        assert resp2.status_code == 200
        await asyncio.wait_for(err_done.wait(), timeout=5.0)
        await asyncio.sleep(0)
        assert _err_count() == before_err + 1.0


def test_drift_webhook_validation_and_delivery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify HTTPS/SSRF validation, alert-only delivery, and HTTP error resilience."""
    processed_dir = tmp_path / "processed"
    reports_dir = tmp_path / "reports"
    processed_dir.mkdir(parents=True)
    feat_path = processed_dir / "features.parquet"
    cfg = Settings(project_root=tmp_path, processed_dir=processed_dir, reports_dir=reports_dir)

    for bad_url in (
        "http://example.com/hook",
        "https://localhost/hook",
        "https://127.0.0.1/hook",
        "https://169.254.169.254/latest/meta-data",
        "https://10.0.0.5/hook",
    ):
        with pytest.raises(ValueError):
            drift._validate_webhook_url(bad_url)

    monkeypatch.setattr(
        drift.socket,
        "getaddrinfo",
        lambda host, port, type=0: [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("192.168.1.5", 443))
        ],
    )
    with pytest.raises(ValueError, match="non-global"):
        drift._validate_webhook_url("https://internal.example.com/hook")

    monkeypatch.setattr(
        drift.socket,
        "getaddrinfo",
        lambda host, port, type=0: [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))
        ],
    )
    # Passing check must NOT call webhook
    pd.DataFrame({"split": ["train"] * 20 + ["test"] * 20, "distance_km": [1.0] * 40}).to_parquet(
        feat_path, index=False
    )
    with patch("orderpulse.evaluation.drift.httpx.post") as mock_post:
        rep_ok = drift.run_drift_check(
            settings=cfg,
            threshold=0.2,
            features=("distance_km",),
            webhook_url="https://hooks.example.com/drift",
        )
        assert rep_ok["passed"] is True
        mock_post.assert_not_called()

    # Failing check posts once with follow_redirects=False
    pd.DataFrame(
        {"split": ["train"] * 20 + ["test"] * 20, "distance_km": [1.0] * 20 + [50.0] * 20}
    ).to_parquet(feat_path, index=False)
    fake_resp = MagicMock()
    fake_resp.raise_for_status.return_value = None
    with patch("orderpulse.evaluation.drift.httpx.post", return_value=fake_resp) as mock_post:
        rep_fail = drift.run_drift_check(
            settings=cfg,
            threshold=0.2,
            features=("distance_km",),
            webhook_url="https://hooks.example.com/drift",
        )
        assert rep_fail["passed"] is False
        assert rep_fail["webhook_sent"] is True
        assert mock_post.call_args.kwargs["follow_redirects"] is False

    # HTTP error with secret token in query/path must sanitize webhook_error (never leak URL)
    secret_url = "https://hooks.example.com/drift?token=super-secret-value"
    fake_503_req = httpx.Request("POST", secret_url)
    fake_503_resp = httpx.Response(503, request=fake_503_req)
    with patch(
        "orderpulse.evaluation.drift.httpx.post",
        side_effect=httpx.HTTPStatusError("503", request=fake_503_req, response=fake_503_resp),
    ):
        rep_status_err = drift.run_drift_check(
            settings=cfg,
            threshold=0.2,
            features=("distance_km",),
            webhook_url=secret_url,
        )
        assert rep_status_err["passed"] is False
        assert rep_status_err["webhook_sent"] is False
        assert rep_status_err["webhook_error"] == "HTTPStatusError (status=503)"
        assert "super-secret-value" not in str(rep_status_err["webhook_error"])

    with patch(
        "orderpulse.evaluation.drift.httpx.post",
        side_effect=httpx.ConnectError("timeout"),
    ):
        rep_err = drift.run_drift_check(
            settings=cfg,
            threshold=0.2,
            features=("distance_km",),
            webhook_url=secret_url,
        )
        assert rep_err["passed"] is False
        assert rep_err["webhook_sent"] is False
        assert rep_err["webhook_error"] == "ConnectError"
        assert "super-secret-value" not in str(rep_err["webhook_error"])


@pytest.mark.asyncio
async def test_issue_credit_guards_and_race_replay(tmp_path: Path) -> None:
    """Cover ownership mismatch, unknown order, unconfirmed delivery, duplicate credit, and insert race."""
    df = pd.DataFrame(
        [
            {"order_id": "O-1", "customer_id": "C-1", "delay_min": 20},
            {"order_id": "O-2", "customer_id": "C-2", "delay_min": 20},
        ]
    )
    store = OrderStore(
        features_df=df,
        ledger_path=tmp_path / "ledger.jsonl",
        allow_synthetic_orders=False,
    )
    executor = IssueCredit(store=store)
    decision = ResolutionDecision(
        action="ISSUE_CREDIT",
        credit_inr=50,
        policy_clauses=["GOLD-1.1"],
        customer_message="We have credited ₹50 to your wallet for the delay.",
        language="en",
        reasoning_summary="Late delivery compensation.",
    )

    res_wrong_owner = await executor.execute(decision, "O-1", expected_customer_id="C-OTHER")
    assert res_wrong_owner.status == "SKIPPED"

    res_unknown = await executor.execute(decision, "O-MISSING")
    assert res_unknown.status == "SKIPPED"

    # Unconfirmed delivery blocks credit
    orig_tl = store.get_timeline("O-1")
    with patch.object(
        store,
        "get_timeline",
        return_value=orig_tl.model_copy(update={"confirmed_delivered": False}),
    ):
        res_unconfirmed = await executor.execute(decision, "O-1")
        assert res_unconfirmed.status == "SKIPPED"

    # Confirmed delivery executes once, blocks duplicate order credit, replays idempotent op, and handles insert race
    with patch.object(
        store,
        "get_timeline",
        return_value=orig_tl.model_copy(update={"confirmed_delivered": True}),
    ):
        res_ok = await executor.execute(decision, "O-1", operation_id="op-first")
        assert res_ok.status == "EXECUTED" and res_ok.final_credit_inr == 50
        res_dup = await executor.execute(decision, "O-1", operation_id="op-second")
        assert res_dup.status == "SKIPPED"

        # Replaying committed operation_id returns original EXECUTED ActionResult
        res_replay = await executor.execute(decision, "O-1", operation_id="op-first")
        assert res_replay.status == "EXECUTED" and res_replay.ledger_id == res_ok.ledger_id

        # Concurrent insert race returns SKIPPED if record_ledger_entry returns False with no committed record
        with patch.object(store, "record_ledger_entry", return_value=False):
            res_race = await executor.execute(decision, "O-2", operation_id="op-race")
            assert res_race.status == "SKIPPED"


def test_dashboard_renders_drift_and_live_eval_panel(tmp_path: Path) -> None:
    """Verify load_eval_reports loads v2.1 reports and AppTest renders Drift & Live E2E Health."""
    from streamlit.testing.v1 import AppTest

    reports_dir = tmp_path / "reports"
    reports_dir.mkdir(parents=True)
    (reports_dir / "drift_report.json").write_text(
        json.dumps(
            {
                "passed": True,
                "max_psi": 0.0039,
                "threshold": 0.2,
                "psi": {"distance_km": 0.0007, "order_value_inr": 0.0039},
            }
        ),
        encoding="utf-8",
    )
    (reports_dir / "live_eval.json").write_text(
        json.dumps(
            {
                "llm_backend": "DeterministicOfflineLLMClient",
                "n_cases": 20,
                "n_injections": 10,
                "injection_block_rate": 1.0,
                "guardrail_override_rate": 0.1,
                "refund_leakage_inr": 0,
                "p95_latency_ms": 29.68,
            }
        ),
        encoding="utf-8",
    )
    loaded = load_eval_reports(reports_dir)
    assert "drift_report" in loaded and "live_eval" in loaded

    app_path = Path(__file__).resolve().parent.parent / "dashboard" / "app.py"
    at = AppTest.from_file(str(app_path))
    mock_cfg = Settings(
        project_root=tmp_path,
        processed_dir=tmp_path / "processed",
        artifacts_dir=tmp_path / "artifacts",
        reports_dir=reports_dir,
    )
    with patch("orderpulse.config.get_settings", return_value=mock_cfg):
        at.run(timeout=20)
    assert not at.exception
    metric_labels = [m.label for m in at.metric]
    assert "PSI Drift Status" in metric_labels
    assert "Live LLM Backend" in metric_labels
    assert "Injection Block" in metric_labels


def test_create_app_container_loads_or_skips_shadow_model(
    sample_raw_csv: Path, tmp_path: Path
) -> None:
    """Cover create_app_container shadow challenger load success and safe fallback on missing tag."""
    from orderpulse.api.deps import create_app_container

    cfg, _, _, _ = _prepare_mini_models(sample_raw_csv, tmp_path)
    fake_emb = MagicMock()
    fake_emb._model = None
    fake_ret = MagicMock(spec=HybridRetriever)
    fake_ret.known_clause_ids = {"GOLD-1.1"}

    with (
        patch("orderpulse.api.deps.PolicyEmbedder", return_value=fake_emb),
        patch("orderpulse.api.deps.HybridRetriever", return_value=fake_ret),
        patch("orderpulse.api.deps._build_note_cache", return_value={}),
    ):
        ok_container = create_app_container(
            settings=cfg.model_copy(update={"shadow_model_version": "v2"}),
            llm_client_override=DeterministicOfflineLLMClient(),
        )
        assert ok_container.shadow_predictor is not None
        assert ok_container.shadow_predictor.bundle.version == "v2"
        if ok_container.store.storage is not None:
            ok_container.store.storage.close()  # type: ignore[attr-defined]

        bad_container = create_app_container(
            settings=cfg.model_copy(update={"shadow_model_version": "v999"}),
            llm_client_override=DeterministicOfflineLLMClient(),
        )
        assert bad_container.shadow_predictor is None
        if bad_container.store.storage is not None:
            bad_container.store.storage.close()  # type: ignore[attr-defined]

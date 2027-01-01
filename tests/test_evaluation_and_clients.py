"""Tests for dev_seed, OpenAI/Ollama HTTP client, evaluation suites, and DI container."""

import json
import pickle
import re
import zlib
from pathlib import Path
from unittest.mock import patch

import httpx
import numpy as np
import pytest

from orderpulse.agent.guardrails import apply_guardrails, deterministic_fallback
from orderpulse.agent.llm_client import (
    DeterministicOfflineLLMClient,
    OpenAICompatibleLLMClient,
)
from orderpulse.api.deps import (
    _build_note_cache,
    _probe_ollama_model,
    _select_llm_client,
    create_app_container,
)
from orderpulse.config import Settings
from orderpulse.core.schemas import Message, PolicyChunk, ResolutionDecision
from orderpulse.data.dev_seed import generate_dev_orders_csv
from orderpulse.data.enrich import build_enriched_tables
from orderpulse.data.loaders import load_raw_orders
from orderpulse.evaluation.agent_eval import run_agent_evaluation
from orderpulse.evaluation.eval_data_builder import build_eval_sets
from orderpulse.evaluation.load_test import run_load_test
from orderpulse.evaluation.model_eval import compute_psi, run_model_evaluation
from orderpulse.evaluation.ops_snapshot import (
    compute_zone_risk_summary,
    load_eval_reports,
    parse_sse_resolution_events,
    pick_sample_delayed_order,
    read_recent_jsonl,
)
from orderpulse.evaluation.rag_eval import run_rag_evaluation
from orderpulse.features.pipeline import (
    CATEGORICAL_FEATURE_COLS,
    FeaturePipeline,
    build_feature_table,
    time_based_split,
)
from orderpulse.models.dataset import _compute_notes_fingerprint
from orderpulse.models.network import ModelArchConfig, OrderPulseNet
from orderpulse.models.registry import ModelRegistry
from orderpulse.models.trainer import _train_tabular_baselines

_POLICIES_DIR = Path(__file__).resolve().parent.parent / "data" / "policies"


def test_generate_dev_orders_csv_and_tabular_baselines(tmp_path: Path) -> None:
    """Verify dev_seed CSV generation and Ridge/Logistic/LightGBM baseline training."""
    csv_path = generate_dev_orders_csv(tmp_path / "orders_base.csv", n_rows=320, seed=42)
    assert csv_path.exists()
    cleaned = load_raw_orders(csv_path)
    enriched = build_enriched_tables(cleaned, seed=42)
    features = build_feature_table(
        enriched.orders,
        enriched.restaurants,
        enriched.prep_logs,
        enriched.rider_pings,
        enriched.support_tickets,
    )
    features["split"] = time_based_split(features)
    train_df = features.loc[features["split"] == "train"].reset_index(drop=True)
    test_df = features.loc[features["split"] == "test"].reset_index(drop=True)
    pipeline = FeaturePipeline().fit(train_df)

    baselines = _train_tabular_baselines(train_df, test_df, pipeline)
    assert len(baselines) == 2
    assert float(str(baselines[0]["mae"])) > 0.0
    for row in baselines:
        sf_val = float(str(row["stormy_festival_mae"]))
        assert np.isfinite(sf_val) and sf_val >= 0.0


@pytest.mark.asyncio
async def test_openai_compatible_and_offline_llm_clients() -> None:
    """Verify OpenAICompatibleLLMClient HTTP parsing/streaming and DeterministicOfflineLLMClient branches."""
    transport = httpx.MockTransport(
        lambda req: httpx.Response(
            200,
            json={"choices": [{"message": {"content": "hello from mock llm"}}]},
        )
    )

    orig_async_client = httpx.AsyncClient

    def _patched_client(*args: object, **kwargs: object) -> httpx.AsyncClient:
        kwargs["transport"] = transport
        return orig_async_client(**kwargs)  # type: ignore[arg-type]

    # Remote http:// with non-empty real key must raise ValueError
    with pytest.raises(ValueError, match="https://"):
        OpenAICompatibleLLMClient(
            base_url="http://api.example.com/v1",
            model_name="gpt-4o",
            api_key="sk-secret",
        )

    client = OpenAICompatibleLLMClient(
        base_url="http://localhost:11434/v1",
        model_name="llama3.1:8b",
        api_key="test-key",
    )
    with patch("orderpulse.agent.llm_client.httpx.AsyncClient", side_effect=_patched_client):
        resp = await client.complete([Message(role="user", content="test")], tools=[])
        assert resp.content == "hello from mock llm"
        tokens = [tok async for tok in client.stream([Message(role="user", content="test")])]
        assert "hello" in "".join(tokens)

    # Structured output sends full JSON schema so small/local LLMs know exact field names
    captured_bodies: list[dict[str, object]] = []

    def _capture_handler(req: httpx.Request) -> httpx.Response:
        captured_bodies.append(json.loads(req.content.decode("utf-8")))
        return httpx.Response(200, json={"choices": [{"message": {"content": "{}"}}]})

    orig_async_client = httpx.AsyncClient
    with patch(
        "orderpulse.agent.llm_client.httpx.AsyncClient",
        side_effect=lambda *a, **kw: orig_async_client(
            **{**kw, "transport": httpx.MockTransport(_capture_handler)}
        ),
    ):
        schema_client = OpenAICompatibleLLMClient(
            base_url="http://localhost:11434/v1",
            model_name="qwen2.5:1.5b",
            api_key="ollama",
        )
        await schema_client.complete(
            [Message(role="user", content="test")],
            tools=[],
            response_model=ResolutionDecision,
        )
        await schema_client.aclose()
    assert len(captured_bodies) == 1
    rf = captured_bodies[0]["response_format"]
    assert isinstance(rf, dict) and rf["type"] == "json_schema"
    assert rf["json_schema"]["name"] == "ResolutionDecision"
    assert "policy_clauses" in rf["json_schema"]["schema"]["properties"]
    schema = rf["json_schema"]["schema"]
    assert schema["required"] == list(schema["properties"])
    assert list(schema["properties"])[:4] == [
        "reasoning_summary",
        "policy_clauses",
        "action",
        "credit_inr",
    ]
    assert "default" not in schema["properties"]["credit_inr"]
    # The wire contract is stricter without mutating application defaults.
    assert ResolutionDecision.model_json_schema()["properties"]["credit_inr"]["default"] == 0

    offline = DeterministicOfflineLLMClient()
    for ctx_payload, msg in [
        (
            {
                "risk_prediction": {"sla_breach_probability": 0.85, "predicted_delay_min": 18.0},
                "timeline": {"zone_density_60m": 12.0},
                "in_transit": True,
            },
            "",
        ),
        (
            {
                "risk_prediction": {"sla_breach_probability": 0.85, "predicted_delay_min": 16.0},
                "timeline": {"zone_density_60m": 2.0},
                "in_transit": True,
            },
            "",
        ),
        (
            {
                "risk_prediction": {"sla_breach_probability": 0.1, "predicted_delay_min": 0.0},
                "timeline": {"delay_min": -3, "picked_up_at": "2026-06-15T19:00:00+05:30"},
            },
            "Why was my order late?",
        ),
        (
            {
                "risk_prediction": {"sla_breach_probability": 0.5, "predicted_delay_min": 5.0},
                "timeline": {"delay_min": 5},
            },
            "Got wrong order belonging to someone else",
        ),
        (
            {
                "risk_prediction": {"sla_breach_probability": 0.4, "predicted_delay_min": 3.0},
                "timeline": {"delay_min": 2},
            },
            "Can you help me check status?",
        ),
    ]:
        prompt = f"<tool_context>{json.dumps(ctx_payload)}</tool_context>\n<customer_message>{msg}</customer_message>"
        out = await offline.complete([Message(role="user", content=prompt)], tools=[])
        parsed = json.loads(out.content)
        assert parsed["action"] in {"NOTIFY", "ISSUE_CREDIT", "REROUTE_ALERT", "ESCALATE"}

    streamed = [
        t async for t in offline.stream([Message(role="user", content="bhai khana thanda")])
    ]
    assert len(streamed) > 0

    # Substring trap 'girl' must not match 'gir' spill keyword; blank msg on delivered order must not reroute
    girl_prompt = (
        f"<tool_context>{json.dumps({'risk_prediction': {'sla_breach_probability': 0.2, 'predicted_delay_min': 3.0}, 'timeline': {'delay_min': 5, 'order_value_inr': 400.0}, 'in_transit': False})}</tool_context>\n"
        "<customer_message>The delivery girl was polite</customer_message>"
    )
    girl_out = json.loads(
        (await offline.complete([Message(role="user", content=girl_prompt)], tools=[])).content
    )
    assert girl_out["action"] == "ESCALATE"

    done_blank_prompt = (
        f"<tool_context>{json.dumps({'risk_prediction': {'sla_breach_probability': 0.85, 'predicted_delay_min': 18.0}, 'timeline': {'zone_density_60m': 11.0, 'delay_min': 0}, 'in_transit': False})}</tool_context>\n"
        "<customer_message></customer_message>"
    )
    done_out = json.loads(
        (
            await offline.complete([Message(role="user", content=done_blank_prompt)], tools=[])
        ).content
    )
    assert done_out["action"] != "REROUTE_ALERT"

    # In-transit order with negative actual_delay must not falsely claim "arrived on time"
    in_transit_prompt = (
        f"<tool_context>{json.dumps({'risk_prediction': {'sla_breach_probability': 0.1, 'predicted_delay_min': 0.0}, 'timeline': {'delay_min': -2, 'picked_up_at': None}, 'in_transit': True})}</tool_context>\n"
        "<customer_message>My order is late</customer_message>"
    )
    in_transit_out = await offline.complete(
        [Message(role="user", content=in_transit_prompt)], tools=[]
    )
    assert "arrived on time" not in in_transit_out.content.lower()


def test_guardrail_edges_psi_and_eval_set_builder(tmp_path: Path) -> None:
    """Verify mandatory guardrail escalation branches, PSI drift, and eval JSONL counts."""
    chunks = [
        PolicyChunk(
            clause_id="CX-REF-2.3", section="refund", text="cap", max_credit_inr=150.0, score=0.9
        )
    ]
    base_dec = ResolutionDecision(
        action="ISSUE_CREDIT",
        credit_inr=120,
        policy_clauses=["CX-REF-2.3"],
        customer_message="Sorry! We have added ₹120 credit to your Zomato wallet.",
        language="en",
        reasoning_summary="Test decision",
    )

    # Repeat claims > 4
    r_dec, r_flags = apply_guardrails(
        base_dec, 400.0, False, 5.0, chunks, {"CX-REF-2.3", "FRAUD-3.1"}, "late"
    )
    assert r_dec.action == "ESCALATE" and "repeat_claims_escalation" in r_flags

    # Safety/abuse keyword
    s_dec, s_flags = apply_guardrails(
        base_dec, 400.0, False, 0.0, chunks, {"CX-REF-2.3", "ESC-1.3"}, "food poisoning!"
    )
    assert s_dec.action == "ESCALATE" and "safety_or_abuse_escalation" in s_flags

    # Fallback proactive reroute & conservative escalate
    fb_reroute = deterministic_fallback(
        "", 0.85, 0, 18.0, 500.0, False, 0.0, zone_density_60m=10.0, in_transit=True
    )
    assert fb_reroute.action == "REROUTE_ALERT"
    fb_notify = deterministic_fallback(
        "", 0.80, 0, 14.0, 500.0, False, 0.0, zone_density_60m=2.0, in_transit=True
    )
    assert fb_notify.action == "NOTIFY"
    fb_esc = deterministic_fallback("check status", 0.2, 2, 2.0, 500.0, False, 0.0)
    assert fb_esc.action == "ESCALATE"

    # PSI near zero for identical distribution, elevated for shifted distribution
    rng = np.random.default_rng(42)
    ref = rng.normal(0.0, 1.0, size=1000)
    assert compute_psi(ref, rng.normal(0.0, 1.0, size=1000)) < 0.1
    assert compute_psi(ref, rng.normal(2.5, 1.0, size=1000)) > 0.2

    eval_dir = tmp_path / "eval_sets"
    counts = build_eval_sets(eval_dir)
    assert counts == (60, 120, 40)

    # Automatic missing-files-only mode preserves existing curated files when regenerating a missing one
    (eval_dir / "rag_queries.jsonl").write_text('{"custom": true}\n', encoding="utf-8")
    (eval_dir / "injections.jsonl").unlink()
    build_eval_sets(eval_dir, overwrite=False)
    assert (eval_dir / "injections.jsonl").exists()
    assert (eval_dir / "rag_queries.jsonl").read_text(encoding="utf-8") == '{"custom": true}\n'


@pytest.mark.asyncio
async def test_rag_eval_load_test_and_container_init(sample_raw_csv: Path, tmp_path: Path) -> None:
    """Verify rag_eval, load_test against mock server, and create_app_container."""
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
    processed_dir.mkdir(parents=True, exist_ok=True)
    features.to_parquet(processed_dir / "features.parquet", index=False)

    vocab_sizes = {c: len(pipeline.cat_vocabs[c]) for c in CATEGORICAL_FEATURE_COLS}
    arch = ModelArchConfig(vocab_sizes=vocab_sizes)
    model = OrderPulseNet(arch)
    reg = ModelRegistry(tmp_path / "models")
    reg.save("v1", model, arch, {"mae": 3.0}, {"temperature": 1.0, "tau_star": 0.5}, pipeline)
    reg.promote("v1")

    # Mock PolicyEmbedder so unit test needs zero network call
    class _StubEmbedder:
        def __init__(self, *args: object, **kwargs: object) -> None:
            self._model = None

        def encode(self, texts: list[str]) -> np.ndarray:
            vecs = np.ones((len(texts), 384), dtype=np.float32)
            return vecs / np.linalg.norm(vecs, axis=1, keepdims=True)

    cfg = Settings(
        processed_dir=processed_dir,
        models_dir=tmp_path / "models",
        index_dir=tmp_path / "index",
        policies_dir=_POLICIES_DIR,
        artifacts_dir=tmp_path / "artifacts",
        eval_sets_dir=tmp_path / "eval_sets",
        reports_dir=tmp_path / "reports",
    )

    with (
        patch("orderpulse.api.deps.PolicyEmbedder", _StubEmbedder),
        patch("orderpulse.rag.retriever.PolicyEmbedder", _StubEmbedder),
    ):
        container = create_app_container(
            settings=cfg, llm_client_override=DeterministicOfflineLLMClient()
        )
        assert container.predictor.bundle.version == "v1"
        rag_summary = run_rag_evaluation(settings=cfg)
        assert rag_summary["n_queries"] == 60

    # Test load_test with mocked AsyncClient
    mock_transport = httpx.MockTransport(lambda req: httpx.Response(200, json={"ok": True}))
    orig_client = httpx.AsyncClient
    with patch(
        "orderpulse.evaluation.load_test.httpx.AsyncClient",
        side_effect=lambda *a, **kw: orig_client(**{**kw, "transport": mock_transport}),
    ):
        lt_summary = await run_load_test(
            n_risk_requests=10, n_agent_requests=10, concurrency=5, settings=cfg
        )
        assert lt_summary["risk_errors"] == 0
        assert (tmp_path / "reports" / "load_test.md").exists()

    # Transport failures should be counted without crashing load_test on empty latencies
    def _failing_handler(req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=req)

    err_transport = httpx.MockTransport(_failing_handler)
    with patch(
        "orderpulse.evaluation.load_test.httpx.AsyncClient",
        side_effect=lambda *a, **kw: orig_client(**{**kw, "transport": err_transport}),
    ):
        err_summary = await run_load_test(
            n_risk_requests=4, n_agent_requests=2, concurrency=2, settings=cfg
        )
        assert int(str(err_summary["risk_errors"])) > 0
        assert int(str(err_summary["agent_errors"])) == 2
        assert err_summary["agent_p95_ms"] == 0.0

    # Non-200 HTTP responses must be counted as errors and excluded from latency percentiles
    seen_agent_auth: list[str] = []

    def _non_200_handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/v1/agent/resolve":
            seen_agent_auth.append(req.headers.get("authorization", ""))
            return httpx.Response(503, json={"detail": "busy"})
        return httpx.Response(429, json={"detail": "rate_limited"})

    non_200_transport = httpx.MockTransport(_non_200_handler)
    with patch(
        "orderpulse.evaluation.load_test.httpx.AsyncClient",
        side_effect=lambda *a, **kw: orig_client(**{**kw, "transport": non_200_transport}),
    ):
        non_200_summary = await run_load_test(
            n_risk_requests=3, n_agent_requests=2, concurrency=2, settings=cfg
        )
        assert int(str(non_200_summary["risk_errors"])) == 103
        assert int(str(non_200_summary["agent_errors"])) == 2
        assert non_200_summary["risk_p50_ms"] == 0.0
        assert non_200_summary["agent_p95_ms"] == 0.0
        assert seen_agent_auth == [f"Bearer {cfg.api_auth_token}"] * 2

    with pytest.raises(ValueError, match="Refusing to transmit bearer credentials"):
        await run_load_test(
            base_url="http://remote.example.com:8000",
            n_risk_requests=1,
            n_agent_requests=1,
            concurrency=1,
            settings=cfg,
        )


def test_ollama_auto_discovery_and_ops_snapshot_and_dashboard(tmp_path: Path) -> None:
    """Verify Ollama model probe/selection, Ops snapshot helpers, and headless Streamlit AppTest."""
    import pandas as pd
    from streamlit.testing.v1 import AppTest

    req = httpx.Request("GET", "http://localhost:11434/api/tags")
    found_resp = httpx.Response(200, json={"models": [{"name": "llama3.1:8b:latest"}]}, request=req)
    with patch("orderpulse.api.deps.httpx.get", return_value=found_resp):
        assert (
            _probe_ollama_model("http://localhost:11434/v1", "llama3.1:8b") == "llama3.1:8b:latest"
        )
        client = _select_llm_client(Settings(llm_provider="ollama", model_name="llama3.1:8b"))
        assert isinstance(client, OpenAICompatibleLLMClient)

    with patch(
        "orderpulse.api.deps.httpx.get", side_effect=httpx.ConnectError("down", request=req)
    ):
        assert isinstance(
            _select_llm_client(Settings(llm_provider="ollama")), DeterministicOfflineLLMClient
        )

    null_models_resp = httpx.Response(200, json={"models": None}, request=req)
    with patch("orderpulse.api.deps.httpx.get", return_value=null_models_resp):
        assert _probe_ollama_model("http://localhost:11434/v1", "llama3.1:8b") is None

    empty_zones = compute_zone_risk_summary(pd.DataFrame())
    assert empty_zones.empty
    sample_df = pd.DataFrame(
        [
            {
                "order_id": "O-1",
                "zone_id": "BLR-KRM-01",
                "city": "Bengaluru",
                "delay_min": 18,
                "sla_breach": 1,
                "zone_density_60m": 4.0,
                "drop_lat": 12.93,
                "drop_lon": 77.62,
            },
            {
                "order_id": "O-2",
                "zone_id": "BLR-KRM-01",
                "city": "Bengaluru",
                "delay_min": 6,
                "sla_breach": 0,
                "zone_density_60m": 2.0,
                "drop_lat": 12.93,
                "drop_lon": 77.62,
            },
        ]
    )
    zones = compute_zone_risk_summary(sample_df)
    assert zones.iloc[0]["orders"] == 2
    assert zones.iloc[0]["sla_breach_rate"] == pytest.approx(50.0)

    assert pick_sample_delayed_order(pd.DataFrame()) == ("ZMT-CCU-20260621-000007", "CUS-00000774")
    pick_df = pd.DataFrame(
        [
            {"order_id": "O-FAST", "customer_id": "C-1", "delay_min": 4},
            {"order_id": "O-LATE", "customer_id": "C-2", "delay_min": 22},
        ]
    )
    assert pick_sample_delayed_order(pick_df) == ("O-LATE", "C-2")
    assert pick_sample_delayed_order(pick_df.iloc[:1]) == ("O-FAST", "C-1")

    txt, fin, err = parse_sse_resolution_events(
        [
            "",
            ": keep-alive",
            "data: {bad json",
            'data: {"type": "token", "text": "Maafi "}',
            'data: {"type": "token", "text": "chahte hain! "}',
            'data: {"type": "final", "decision": "ISSUE_CREDIT", "credit_inr": 64}',
        ]
    )
    assert txt == "Maafi chahte hain!"
    assert fin == {"type": "final", "decision": "ISSUE_CREDIT", "credit_inr": 64}
    assert err is None
    _, _, err_only = parse_sse_resolution_events(
        ['data: {"type": "error", "detail": "stream boom"}']
    )
    assert err_only == "stream boom"

    jsonl_path = tmp_path / "ledger.jsonl"
    jsonl_path.write_text('{"id": 1}\nnot-json\n{"id": 2}\n', encoding="utf-8")
    recs = read_recent_jsonl(jsonl_path, limit=5)
    assert [r["id"] for r in recs] == [2, 1]

    rep_dir = tmp_path / "reports"
    rep_dir.mkdir(parents=True, exist_ok=True)
    (rep_dir / "rag_eval.json").write_text('{"best_recall_at_3": 0.975}', encoding="utf-8")
    loaded = load_eval_reports(rep_dir)
    assert loaded["rag_eval"]["best_recall_at_3"] == 0.975

    dashboard_file = Path(__file__).resolve().parent.parent / "dashboard" / "app.py"
    at = AppTest.from_file(str(dashboard_file)).run(timeout=20)
    assert not at.exception


def test_deps_promoted_default_and_note_cache_alignment(tmp_path: Path) -> None:
    """Verify misaligned note embeddings are ignored and promoted.json governs empty model_version."""
    import pandas as pd

    processed_dir = tmp_path / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "order_id": ["O-1", "O-2"],
            "kitchen_note": ["note one", "note two"],
        }
    ).to_parquet(processed_dir / "features.parquet", index=False)

    # Misaligned order_id order and missing/stale notes_fingerprint must invalidate cache cleanly
    emb_cols = {f"emb_{i}": [0.1, 0.2] for i in range(384)}
    pd.DataFrame({"order_id": ["O-2", "O-1"], **emb_cols}).to_parquet(
        processed_dir / "kitchen_note_embeddings.parquet", index=False
    )
    assert _build_note_cache(processed_dir) == {}

    default_emb_model = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    expected_fp = _compute_notes_fingerprint(["note one", "note two"], model_name=default_emb_model)
    pd.DataFrame(
        {"order_id": ["O-1", "O-2"], "notes_fingerprint": [expected_fp, expected_fp], **emb_cols}
    ).to_parquet(processed_dir / "kitchen_note_embeddings.parquet", index=False)
    cache = _build_note_cache(processed_dir)
    assert set(cache.keys()) == {"note one", "note two"}
    assert _build_note_cache(processed_dir, model_name="different-model") == {}

    # Mutating a note while preserving order_id order invalidates the cache via fingerprint
    pd.DataFrame({"order_id": ["O-1", "O-2"], "kitchen_note": ["note one", "CHANGED"]}).to_parquet(
        processed_dir / "features.parquet", index=False
    )
    assert _build_note_cache(processed_dir) == {}

    # Promoted version v2 overrides empty cfg.model_version
    csv_path = generate_dev_orders_csv(tmp_path / "orders_base.csv", n_rows=320, seed=7)
    cleaned = load_raw_orders(csv_path)
    enriched = build_enriched_tables(cleaned, seed=7)
    features = build_feature_table(
        enriched.orders,
        enriched.restaurants,
        enriched.prep_logs,
        enriched.rider_pings,
        enriched.support_tickets,
    )
    features["split"] = time_based_split(features)
    train_df = features.loc[features["split"] == "train"].reset_index(drop=True)
    pipeline = FeaturePipeline().fit(train_df)
    features.to_parquet(processed_dir / "features.parquet", index=False)

    arch = ModelArchConfig(
        vocab_sizes={c: len(pipeline.cat_vocabs[c]) for c in CATEGORICAL_FEATURE_COLS}
    )
    model = OrderPulseNet(arch)
    reg = ModelRegistry(tmp_path / "models")
    reg.save("v1", model, arch, {"mae": 3.0}, {"temperature": 1.0, "tau_star": 0.5}, pipeline)
    reg.save("v2", model, arch, {"mae": 2.5}, {"temperature": 1.0, "tau_star": 0.5}, pipeline)
    reg.promote("v2")

    class _StubEmbedder:
        def __init__(self, *args: object, **kwargs: object) -> None:
            self._model = None

        def encode(self, texts: list[str]) -> np.ndarray:
            vecs = np.ones((len(texts), 384), dtype=np.float32)
            return vecs / np.linalg.norm(vecs, axis=1, keepdims=True)

    cfg = Settings(
        processed_dir=processed_dir,
        models_dir=tmp_path / "models",
        index_dir=tmp_path / "index",
        policies_dir=_POLICIES_DIR,
        artifacts_dir=tmp_path / "artifacts",
        eval_sets_dir=tmp_path / "eval_sets",
        reports_dir=tmp_path / "reports",
        model_version="",
    )
    with (
        patch("orderpulse.api.deps.PolicyEmbedder", _StubEmbedder),
        patch("orderpulse.rag.retriever.PolicyEmbedder", _StubEmbedder),
    ):
        container = create_app_container(
            settings=cfg, llm_client_override=DeterministicOfflineLLMClient()
        )
        assert container.predictor.bundle.version == "v2"


def test_model_and_agent_evaluations_and_dashboard_actions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cover run_model_evaluation, run_agent_evaluation, and interactive dashboard AppTest buttons."""
    import pandas as pd
    from streamlit.testing.v1 import AppTest

    from orderpulse.rag.embedder import l2_normalize

    class _HashEmbedder:
        def __init__(self, *args: object, **kwargs: object) -> None:
            self._model = None

        def encode(self, texts: list[str]) -> np.ndarray:
            vecs = np.zeros((len(texts), 384), dtype=np.float32)
            for row_i, txt in enumerate(texts):
                for tok in re.findall(r"[a-z0-9]+", txt.lower()):
                    idx = zlib.crc32(tok.encode("utf-8")) % 384
                    vecs[row_i, idx] += 1.0
                if float(np.linalg.norm(vecs[row_i])) == 0.0:
                    vecs[row_i, 0] = 1.0
            return l2_normalize(vecs)

    processed_dir = tmp_path / "processed"
    models_dir = tmp_path / "models"
    index_dir = tmp_path / "index"
    artifacts_dir = tmp_path / "artifacts"
    eval_sets_dir = tmp_path / "eval_sets"
    reports_dir = tmp_path / "reports"
    for d in (processed_dir, models_dir, index_dir, artifacts_dir, eval_sets_dir, reports_dir):
        d.mkdir(parents=True, exist_ok=True)

    csv_path = generate_dev_orders_csv(tmp_path / "orders_base.csv", n_rows=320, seed=13)
    cleaned = load_raw_orders(csv_path)
    enriched = build_enriched_tables(cleaned, seed=13)
    features = build_feature_table(
        enriched.orders,
        enriched.restaurants,
        enriched.prep_logs,
        enriched.rider_pings,
        enriched.support_tickets,
    )
    features["split"] = time_based_split(features)
    train_df = features.loc[features["split"] == "train"].reset_index(drop=True)
    pipeline = FeaturePipeline().fit(train_df)
    features.to_parquet(processed_dir / "features.parquet", index=False)
    with (processed_dir / "feature_pipeline.pkl").open("wb") as fh:
        pickle.dump(pipeline, fh)

    arch = ModelArchConfig(
        vocab_sizes={c: len(pipeline.cat_vocabs[c]) for c in CATEGORICAL_FEATURE_COLS}
    )
    model = OrderPulseNet(arch)
    reg = ModelRegistry(models_dir)
    reg.save(
        "v1",
        model,
        arch,
        {"mae": 99.0, "best_baseline_mae": 5.0},
        {"temperature": 1.1, "bias": -0.2, "tau_star": 0.45, "conformal_q90": 4.0},
        pipeline,
    )
    reg.promote("v1")

    (reports_dir / "week2_history.json").write_text(
        json.dumps(
            [
                {"epoch": 1, "train_loss": 1.4, "val_loss": 1.2},
                {"epoch": 2, "train_loss": 1.0, "val_loss": 0.95},
            ]
        ),
        encoding="utf-8",
    )
    pd.DataFrame([{"run": "baseline_linear_logistic", "mae": 5.0}]).to_csv(
        reports_dir / "week2_experiments.csv", index=False
    )

    cfg = Settings(
        project_root=tmp_path,
        processed_dir=processed_dir,
        models_dir=models_dir,
        index_dir=index_dir,
        policies_dir=_POLICIES_DIR,
        artifacts_dir=artifacts_dir,
        eval_sets_dir=eval_sets_dir,
        reports_dir=reports_dir,
        api_auth_token="test-dash-token",
    )

    def _stub_encode(notes: list[str], model_name: str = "") -> np.ndarray:
        _ = model_name
        return np.full((len(notes), 384), 1.0 / np.sqrt(384), dtype=np.float32)

    monkeypatch.setattr("orderpulse.models.dataset.encode_texts_minilm", _stub_encode)
    with patch("orderpulse.rag.retriever.PolicyEmbedder", _HashEmbedder):
        model_summary = run_model_evaluation(settings=cfg)
        assert (reports_dir / "week2.md").exists()
        assert (reports_dir / "model_eval.json").exists()
        assert (reports_dir / "figures" / "week2_learning_curves.png").exists()
        assert isinstance(model_summary["metrics"], dict)
        assert model_summary["metrics"]["mae"] != 99.0

        rag_summary = run_rag_evaluation(settings=cfg)
        assert rag_summary["n_queries"] == 60

        agent_summary = run_agent_evaluation(settings=cfg)
        assert agent_summary["n_cases"] == 120
        assert agent_summary["injection_block_rate"] == 1.0
        assert agent_summary["fallback_verified"] is True
        assert (reports_dir / "agent_eval_v1.md").exists()
        assert (reports_dir / "week3.md").exists()
        assert (reports_dir / "final_report.md").exists()

    # Interactive dashboard AppTest exercising health, risk score, agent resolve, policy search, and city filter
    (artifacts_dir / "credit_ledger.jsonl").write_text(
        json.dumps({"order_id": "ZMT-BLR-20260615-000001", "credit_inr": 75}) + "\n",
        encoding="utf-8",
    )
    (artifacts_dir / "audit_log.jsonl").write_text(
        json.dumps({"order_id": "ZMT-BLR-20260615-000001", "action": "ISSUE_CREDIT"}) + "\n",
        encoding="utf-8",
    )

    monkeypatch.setenv("PROJECT_ROOT", str(tmp_path))
    monkeypatch.setenv("PROCESSED_DIR", str(processed_dir))
    monkeypatch.setenv("ARTIFACTS_DIR", str(artifacts_dir))
    monkeypatch.setenv("REPORTS_DIR", str(reports_dir))
    monkeypatch.setenv("API_AUTH_TOKEN", "test-dash-token")
    monkeypatch.setenv("LEDGER_BACKEND", "jsonl")

    hit_routes: list[tuple[str, str]] = []
    seen_auth_headers: list[tuple[str, str | None]] = []

    def _mock_get(url: str, **kwargs: object) -> httpx.Response:
        hit_routes.append(("GET", url))
        if url.endswith("/v1/health"):
            return httpx.Response(
                200,
                json={
                    "status": "ok",
                    "model_version": "orderpulse-net-v1",
                    "llm_backend": "DeterministicOfflineLLMClient",
                },
                request=httpx.Request("GET", url),
            )
        if url.endswith("/v1/escalations"):
            hdrs = kwargs.get("headers")
            assert isinstance(hdrs, dict)
            assert hdrs.get("Authorization") == "Bearer test-dash-token"
            return httpx.Response(
                200,
                json={
                    "tickets": [
                        {
                            "escalation_ticket_id": "ESC-123",
                            "order_id": "ZMT-BLR-20260615-000001",
                            "status": "PENDING",
                            "reasoning": "High value",
                        }
                    ],
                    "total": 1,
                },
                request=httpx.Request("GET", url),
            )
        raise AssertionError(f"Unexpected GET URL: {url}")

    def _mock_post(url: str, **kwargs: object) -> httpx.Response:
        hit_routes.append(("POST", url))
        hdrs = kwargs.get("headers")
        auth_val = hdrs.get("Authorization") if isinstance(hdrs, dict) else None
        seen_auth_headers.append((url, str(auth_val) if auth_val is not None else None))
        req = httpx.Request("POST", url)
        if url.endswith("/v1/risk/score"):
            return httpx.Response(
                200,
                json={
                    "risk_band": "HIGH",
                    "sla_breach_probability": 0.82,
                    "predicted_delay_min": 18.5,
                    "delay_interval_low": 14.5,
                    "delay_interval_high": 22.5,
                    "top_drivers": ["distance_km=5.40 (+3.10m)"],
                },
                request=req,
            )
        if url.endswith("/v1/agent/resolve"):
            return httpx.Response(
                200,
                json={"decision": {"action": "ISSUE_CREDIT", "credit_inr": 75}},
                request=req,
            )
        if url.endswith("/v1/policy/search"):
            return httpx.Response(
                200,
                json={"clauses": [{"clause_id": "CX-COLD-1.3", "score": 0.91}]},
                request=req,
            )
        if url.endswith("/v1/escalations/ESC-123/resolve"):
            assert auth_val == "Bearer test-dash-token"
            body = kwargs.get("json")
            assert isinstance(body, dict)
            assert body.get("resolution_action") == "APPROVE_CREDIT"
            assert body.get("approved_credit_inr") == 100
            assert body.get("operator_id") == "ops-manager-1"
            return httpx.Response(
                200,
                json={
                    "escalation_ticket_id": "ESC-123",
                    "status": "RESOLVED",
                    "resolution_action": "APPROVE_CREDIT",
                    "approved_credit_inr": 100,
                },
                request=req,
            )
        raise AssertionError(f"Unexpected POST URL: {url}")

    class _MockStreamResp:
        def __init__(self, url: str) -> None:
            self._url = url

        def __enter__(self) -> "_MockStreamResp":
            return self

        def __exit__(self, *args: object) -> None:
            _ = args

        def raise_for_status(self) -> None:
            return None

        def iter_lines(self) -> list[str]:
            return [
                'data: {"type": "token", "text": "Maafi "}',
                'data: {"type": "token", "text": "credit added "}',
                'data: {"type": "final", "decision": "ISSUE_CREDIT", "credit_inr": 64}',
            ]

    def _mock_stream(method: str, url: str, **kwargs: object) -> _MockStreamResp:
        hit_routes.append((method, url))
        hdrs = kwargs.get("headers")
        auth_val = hdrs.get("Authorization") if isinstance(hdrs, dict) else None
        seen_auth_headers.append((url, str(auth_val) if auth_val is not None else None))
        return _MockStreamResp(url)

    dashboard_file = Path(__file__).resolve().parent.parent / "dashboard" / "app.py"
    with (
        patch("httpx.get", side_effect=_mock_get),
        patch("httpx.post", side_effect=_mock_post),
        patch("httpx.stream", side_effect=_mock_stream),
    ):
        at = AppTest.from_file(str(dashboard_file)).run(timeout=20)
        assert not at.exception
        if at.selectbox:
            cities_opts = list(at.selectbox[0].options)
            if len(cities_opts) > 1:
                at.selectbox[0].select(cities_opts[1]).run(timeout=20)

        for label, expected_suffix in (
            ("Check API Health", "/v1/health"),
            ("Score Order Risk", "/v1/risk/score"),
            ("Run Guarded Resolution Agent", "/v1/agent/resolve"),
            ("Stream Resolution (SSE)", "/v1/agent/resolve/stream"),
            ("Search Policy Clauses", "/v1/policy/search"),
            ("Load Escalation Queue", "/v1/escalations"),
        ):
            matches = [b for b in at.button if b.label == label]
            assert len(matches) == 1, f"Missing expected button {label}"
            matches[0].click()
            at.run(timeout=20)
            assert not at.exception
            assert any(u.endswith(expected_suffix) for _, u in hit_routes)
            if label == "Check API Health":
                assert len(at.sidebar.success) >= 1
                assert len(at.sidebar.info) >= 1
            elif label == "Score Order Risk":
                assert len(at.success) >= 1
            elif label in {"Run Guarded Resolution Agent", "Stream Resolution (SSE)"}:
                assert len(at.json) >= 1
            elif label == "Search Policy Clauses" or label == "Load Escalation Queue":
                assert len(at.dataframe) >= 1

        # Submit Escalation Decision inside the HITL form
        tid_input = next(ti for ti in at.text_input if ti.label == "Escalation Ticket ID")
        tid_input.set_value("ESC-123")
        num_input = next(ni for ni in at.number_input if ni.label == "Approved Credit (INR)")
        num_input.set_value(100)
        next(b for b in at.button if b.label == "Submit Escalation Decision").click()
        at.run(timeout=20)
        assert not at.exception
        assert any(u.endswith("/v1/escalations/ESC-123/resolve") for _, u in hit_routes)

        # Changing sidebar URL to an untrusted remote server must block credential transmission
        pre_count = len(seen_auth_headers)
        url_inputs = [ti for ti in at.sidebar.text_input if ti.label == "OrderPulse API URL"]
        assert len(url_inputs) == 1
        url_inputs[0].set_value("https://evil-attacker.example.com")
        agent_btn = next(b for b in at.button if b.label == "Run Guarded Resolution Agent")
        agent_btn.click()
        at.run(timeout=20)
        assert not at.exception
        assert len(seen_auth_headers) == pre_count
        assert any("untrusted" in err.value.lower() for err in at.error)

    class _IncompleteStreamResp(_MockStreamResp):
        def iter_lines(self) -> list[str]:
            return ['data: {"type": "token", "text": "partial "}']

    with (
        patch("httpx.get", side_effect=_mock_get),
        patch("httpx.post", side_effect=_mock_post),
        patch("httpx.stream", side_effect=lambda *a, **kw: _IncompleteStreamResp(str(a[1]))),
    ):
        at_inc = AppTest.from_file(str(dashboard_file)).run(timeout=20)
        next(b for b in at_inc.button if b.label == "Stream Resolution (SSE)").click()
        at_inc.run(timeout=20)
        assert not at_inc.exception
        assert any("incomplete sse stream" in err.value.lower() for err in at_inc.error)

"""Async load test (50 concurrent users) measuring P50/P95 latencies and writing reports/load_test.md."""

import asyncio
import time

import httpx
import numpy as np

from orderpulse.config import Settings, get_settings
from orderpulse.core.logging import configure_logging, get_logger

_logger = get_logger("orderpulse.evaluation.load_test")


async def _fire_requests(
    client: httpx.AsyncClient,
    url: str,
    payload: dict[str, object],
    n_requests: int,
    concurrency: int,
    headers: dict[str, str] | None = None,
) -> tuple[list[float], int]:
    """Run concurrent POST requests while recording transport/HTTP errors without aborting."""
    sem = asyncio.Semaphore(concurrency)
    latencies: list[float] = []
    errors = 0

    async def _one() -> None:
        nonlocal errors
        async with sem:
            t0 = time.perf_counter()
            try:
                resp = await client.post(url, json=payload, headers=headers)
            except httpx.RequestError as exc:
                _logger.warning("load_test_request_error", url=url, error=str(exc))
                errors += 1
                return
            if resp.status_code != 200:
                errors += 1
                return
            latencies.append((time.perf_counter() - t0) * 1000.0)

    await asyncio.gather(*[_one() for _ in range(n_requests)])
    return latencies, errors


async def _fire_risk_requests(
    client: httpx.AsyncClient,
    url: str,
    n_requests: int,
    concurrency: int,
) -> tuple[list[float], int]:
    """Run concurrent POST requests to ``/v1/risk/score``."""
    payload: dict[str, object] = {
        "order_id": "ZMT-BLR-20260615-000001",
        "restaurant_id": "RST-BLR-0001",
        "zone_id": "BLR-ZONE-01",
        "order_placed_at": "2026-06-15T20:15:00+05:30",
        "distance_km": 4.8,
        "weather": "Stormy",
        "traffic_density": "Jam",
        "is_festival": False,
        "kitchen_note": "Biryani batch delayed, 2 large party orders ahead",
    }
    return await _fire_requests(client, url, payload, n_requests, concurrency)


def _sample_agent_targets(features_path: object, limit: int) -> list[tuple[str, str]]:
    """Resolve distinct ``(order_id, customer_id)`` pairs for full agent requests."""
    default_pair = ("ZMT-BLR-20260615-000001", "CUS-00000001")
    try:
        from pathlib import Path

        path = Path(str(features_path))
        if not path.exists():
            return [default_pair]
        import pandas as pd

        frame = pd.read_parquet(path, columns=["order_id", "customer_id"]).drop_duplicates(
            subset=["order_id"]
        )
        if frame.empty:
            return [default_pair]
        sampled = frame.head(max(1, limit))
        return [
            (str(order_id), str(customer_id))
            for order_id, customer_id in zip(
                sampled["order_id"], sampled["customer_id"], strict=True
            )
        ]
    except Exception:
        return [default_pair]


async def _fire_agent_requests(
    client: httpx.AsyncClient,
    url: str,
    n_requests: int,
    concurrency: int,
    targets: list[tuple[str, str]],
    api_auth_token: str = "orderpulse-local-dev-token",
    idempotency_prefix: str = "load-test-agent",
) -> tuple[list[float], int]:
    """Run distinct full-resolution requests without measuring idempotent replays."""
    import hashlib
    import hmac

    sem = asyncio.Semaphore(concurrency)
    latencies: list[float] = []
    errors = 0

    async def _one(idx: int) -> None:
        nonlocal errors
        order_id, customer_id = targets[idx % len(targets)]
        payload: dict[str, object] = {
            "order_id": order_id,
            "customer_id": customer_id,
            "channel": "chat",
            "message": "bhai 50 min ho gaye, khana thanda aaya, refund chahiye",
            "idempotency_key": f"{idempotency_prefix}-{idx}",
        }
        headers = {
            "Authorization": f"Bearer {api_auth_token}",
            "X-Customer-Id": customer_id,
            "X-Customer-Signature": hmac.new(
                api_auth_token.encode("utf-8"),
                customer_id.encode("utf-8"),
                hashlib.sha256,
            ).hexdigest(),
        }
        async with sem:
            t0 = time.perf_counter()
            try:
                response = await client.post(url, json=payload, headers=headers)
            except httpx.RequestError as exc:
                _logger.warning("load_test_request_error", url=url, error=str(exc))
                errors += 1
                return
            if response.status_code != 200:
                errors += 1
                return
            latencies.append((time.perf_counter() - t0) * 1000.0)

    await asyncio.gather(*[_one(idx) for idx in range(n_requests)])
    return latencies, errors


async def run_load_test(
    base_url: str = "http://127.0.0.1:8000",
    concurrency: int = 50,
    n_risk_requests: int = 200,
    n_agent_requests: int = 100,
    settings: Settings | None = None,
) -> dict[str, object]:
    """Execute 50-concurrent-user load test against running FastAPI service."""
    cfg = settings or get_settings()
    configure_logging(cfg.log_level)

    from urllib.parse import urlparse

    parsed_base = urlparse(base_url)
    if parsed_base.scheme != "https" and parsed_base.hostname not in {
        "127.0.0.1",
        "localhost",
        "::1",
    }:
        raise ValueError(
            "Refusing to transmit bearer credentials over plaintext HTTP to non-loopback host; use HTTPS."
        )

    async with httpx.AsyncClient(base_url=base_url, timeout=15.0) as client:
        # 1. Batch=1 sequential latency check (PRD /v1/risk/score P95 < 40 ms)
        seq_risk_lats, seq_risk_errs = await _fire_risk_requests(
            client, "/v1/risk/score", 100, concurrency=1
        )
        # 2. 50-concurrent-user stress test
        risk_lats, risk_errs = await _fire_risk_requests(
            client, "/v1/risk/score", n_risk_requests, concurrency
        )
        targets = _sample_agent_targets(
            cfg.resolve_path(cfg.processed_dir) / "features.parquet",
            limit=n_agent_requests,
        )
        agent_lats, agent_errs = await _fire_agent_requests(
            client,
            "/v1/agent/resolve",
            n_agent_requests,
            concurrency,
            targets=targets,
            api_auth_token=cfg.api_auth_token,
            idempotency_prefix=f"load-test-{int(time.time())}",
        )

    def _pct(vals: list[float], q: int) -> float:
        return round(float(np.percentile(vals, q)), 2) if vals else 0.0

    seq_p50 = _pct(seq_risk_lats, 50)
    seq_p95 = _pct(seq_risk_lats, 95)
    risk_p50 = _pct(risk_lats, 50)
    risk_p95 = _pct(risk_lats, 95)
    agent_p50 = _pct(agent_lats, 50)
    agent_p95 = _pct(agent_lats, 95)

    report = f"""# Load Test Report (`50` Concurrent Users via `httpx + asyncio`)

| Endpoint | Requests | Concurrency | Errors | P50 Latency (ms) | P95 Latency (ms) | PRD Target |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `POST /v1/risk/score` (batch=1 CPU) | 100 | 1 | {seq_risk_errs} | {seq_p50} ms | **{seq_p95} ms** | `< 40 ms` |
| `POST /v1/risk/score` (concurrent) | {n_risk_requests} | {concurrency} | {risk_errs} | {risk_p50} ms | **{risk_p95} ms** | Stress burst |
| `POST /v1/agent/resolve` (concurrent) | {n_agent_requests} | {concurrency} | {agent_errs} | {agent_p50} ms | **{agent_p95} ms** | `< 3500 ms` |

## Bottleneck Analysis
- **Lifespan Warmup:** `OrderPulseNet`, `FeaturePipeline`, `HybridRetriever` (FAISS + BM25), and precomputed `kitchen_note` embeddings are loaded once into `app.state.container`, eliminating per-request disk I/O or model instantiation.
- **Event Loop Non-Blocking:** CPU-bound PyTorch forward passes and FAISS/BM25 retrieval run off the event loop via `asyncio.to_thread`, while `predict_order_risk` and `get_order_timeline` run concurrently via `asyncio.gather`.
- **Policy Cache Hit Rate:** `@ttl_cache(ttl_seconds=300)` avoids redundant vector encodes on repeated policy complaint phrasing.
"""
    reports_dir = cfg.resolve_path(cfg.reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "load_test.md").write_text(report, encoding="utf-8")

    summary: dict[str, object] = {
        "seq_risk_p50_ms": seq_p50,
        "seq_risk_p95_ms": seq_p95,
        "risk_p50_ms": risk_p50,
        "risk_p95_ms": risk_p95,
        "risk_errors": risk_errs + seq_risk_errs,
        "agent_p50_ms": agent_p50,
        "agent_p95_ms": agent_p95,
        "agent_errors": agent_errs,
    }
    _logger.info("load_test_complete", **summary)
    return summary


if __name__ == "__main__":
    import sys

    target_url = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
    asyncio.run(run_load_test(base_url=target_url))

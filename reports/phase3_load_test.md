# Phase 3 — Multi-Process HTTP Load Test Report

> [!IMPORTANT]
> **Workload Disclosure:** `/v1/agent/resolve` load traffic used **`deterministic_offline`** (non-LLM rule-based baseline). Real LLM (`ollama qwen2.5:1.5b` or external API) was **not** used in this high-concurrency burst; see [Phase 2 Agent Evaluation](phase2_agent_evaluation.md) for measured real-LLM CPU latency (`P50 4,781.71 ms` / `P95 7,568.78 ms`). All customer notifications used **`local_recording`** (zero external customer messages sent).

## 1. Environment & Topology

- **Hardware:** macOS `27.3.1` (`arm64`), `10` CPU cores, `16 GiB` RAM
- **Backend:** Real **PostgreSQL `17.12`** + real **Redis `8.12.2`** (AOF enabled)
- **Processes:** `2` `uvicorn` API processes (`127.0.0.1:8011`, `127.0.0.1:8012`), `1` `orderpulse outbox` publisher process, `2` `orderpulse worker` processes
- **Dataset:** Real Kaggle orders loaded from `data/processed/features.parquet` (distinct `order_id`s with signed HMAC operator headers; `idempotency_key` unique per distinct request)

## 2. Measured HTTP Load Results (All Errors & Timeouts Included)

| Workload | LLM Mode | Requests | Concurrency | Succeeded | Errors | Timeouts | Error Rate | Duration (s) | Throughput (RPS) | P50 (ms) | P95 (ms) | P99 (ms) | Benchmark |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `POST /v1/risk/score` (batch=1, seq) | N/A (PyTorch `v2`) | `100` | `1` | `100` | `0` | `0` | `0.0%` | `0.211` | `473.62` | `2.03` | **`2.42`** | `3.47` | `< 40 ms` P95 (**MET**) |
| `POST /v1/risk/score` (concurrent, 2 procs) | N/A (PyTorch `v2`) | `300` | `30` | `300` | `0` | `0` | `0.0%` | `0.511` | `587.22` | `45.59` | **`88.40`** | `98.83` | Stress burst |
| `POST /v1/agent/resolve` (distinct orders, 2 procs) | `deterministic_offline` | `60` | `12` | `60` | `0` | `0` | `0.0%` | `0.686` | `87.50` | `115.21` | **`241.54`** | `268.05` | `< 3,500 ms` P95 (**MET offline**) |
| `POST /v1/agent/resolve` (deliberate replay, 2 procs) | Replay cache (DB) | `60` | `12` | `60` | `0` | `0` | `0.0%` | `0.144` | `417.45` | `25.75` | **`42.81`** | `57.58` | `60/60` replay-flagged |

## 3. Asynchronous Pipeline Drain & Financial Integrity Post-Load

- **Outbox Events:** `67 PUBLISHED`, `0 pending`, oldest pending age `0.0 s`
- **Background Jobs:** `67 succeeded`, `0 pending`, `0 running`, `0 failed`, `0 retries`
- **Notifications (`local_recording`):** `67 delivered` (zero external messages sent)
- **Duplicate Credits Blocked:** `2`
- **Financial Invariants:** `duplicate_autonomous_credit_orders = 0`, `negative_credit_rows = 0`, `orphan_operator_credits = 0`
- **Worker Pool After Drain:** `pool_size = 2`, `pool_in_use = 0`, `requests_waiting = 0`

## 4. Observations & Limitations

1. Distinct agent execution traffic (`P95 241.54 ms`, `87.50 RPS`) is ~`5.6x` slower than deliberate replay (`P95 42.81 ms`, `417.45 RPS`), confirming why full execution and replay traffic must be reported separately.
2. Under real CPU LLM inference (`ollama qwen2.5:1.5b`), P95 is dominated by token generation (~`5–7.6 s`) rather than PostgreSQL or Redis overhead.
3. Single-host loopback testing eliminates network RTT; production multi-AZ PostgreSQL/Redis deployments will add ~`1–5 ms` per transactional round-trip.
4. Docker Compose multi-container execution was validated via `docker compose config`; container runtime smoke was not executed on this host because Docker daemon was stopped and `/` had `6.5 GiB` free disk. Local real PostgreSQL `17.12` + Redis `8.12.2` binaries were used instead.

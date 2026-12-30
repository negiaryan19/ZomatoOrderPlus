# OrderPulse — Docker Runtime Verification Report

> **Date:** 2026-12-27 · **Base Commit:** `8027e14` (`origin/main`) · **Branch:** `verify/docker-runtime-and-final-gates` · **Compose Project:** `op-verify-20261227` (isolated volumes, torn down after verification) · **LLM Mode:** `LLM_PROVIDER=offline` (`DeterministicOfflineLLMClient`, zero external LLM calls) · **Notifications:** `NOTIFICATION_ADAPTER=local_recording` (zero real customer messages)

## 1. Environment & Resource Profile

- **Host:** macOS `27.3.1` (`arm64`), `10` CPU cores, `16 GiB` RAM
- **Docker Engine / Compose:** Docker `29.9.3`, Docker Compose `v5.7.0`, `10` VM CPUs, `~7.75 GiB` VM RAM (`8,319,438,848` bytes)
- **Disk constraint:** Host `/` had `3.5 GiB` free before startup (`1.5 GiB` free on `/System/Volumes/Data` after teardown). No unrelated containers, images, volumes, or build caches were pruned; only `op-verify-20261227` resources and `orderpulse-verify:local` were removed.
- **Unrelated containers & volumes left untouched:** `branchvoice-*`, `flowcast-*`, `sqlserver_data`, `zomatoorderplus_hf_cache`, and prior `zomatoorderplus-orderpulse-{api,dashboard}:latest`.

## 2. Compose Configuration Validation

All four Compose stacks validated cleanly via `docker compose config -q`:

| Stack | Command | Result |
| :--- | :--- | :--- |
| Base local stack | `docker compose -f docker-compose.yml config -q` | **PASS** (port `8501` confirmed absent) |
| Local stack + UI | `docker compose -f docker-compose.yml -f docker-compose.ui.yml config -q` | **PASS** (port `8501` confirmed present) |
| Hardened staging override | `docker compose -f docker-compose.yml -f deploy/docker-compose.staging.yml config -q` (synthetic check env vars) | **PASS** (confirmed missing `POSTGRES_USER`/`POSTGRES_DB`/`REDIS_PASSWORD`/`TRUSTED_API_BASE` fail interpolation) |
| Isolated verification overlay | `docker compose -f docker-compose.yml -f docker-compose.ui.yml -f scratch/docker-compose.verify.yml config -q` | **PASS** |

## 3. Image Build & Container Startup Topology

- **Image built:** `orderpulse-verify:local` (`3.3 GB`) built cleanly from [Dockerfile](../Dockerfile) (initial build + rebuild after the `orderpulse/persistence/postgres.py` pool/rollback fix).
- **Important caveat:** The `orderpulse/jobs/worker.py` `ensure_group()` retry-loop fix was committed *after* the second Docker image rebuild because of tight host disk space. It is verified via the unit regression test `test_worker_startup_survives_transient_broker_outage` and GitHub CI, not inside a third local Docker image rebuild.
- **Services launched (`op-verify-20261227`):**
  - `postgres:17-alpine` (`127.0.0.1:55433->5432`) — `healthy`
  - `redis:7-alpine` (`127.0.0.1:56380->6379`) — `healthy`
  - `orderpulse-migrate` — `Exited (0)` (applied migrations `001` → `002` → `003`)
  - `orderpulse-api` (`127.0.0.1:8021->8000`, `127.0.0.1:8502->8501`) — `healthy`
  - `orderpulse-api-2` (`127.0.0.1:8022->8000`) — `healthy`
  - `orderpulse-outbox` — `healthy` (real DB + Redis ping healthcheck)
  - `orderpulse-worker` — `healthy` (real DB + Redis ping healthcheck)
  - `orderpulse-worker-2` — ran during initial checks; exited `1` when restarted while Redis was stopped (which exposed the `worker.py` `ensure_group()` bug described in Section 6)
  - `orderpulse-dashboard` (sharing `orderpulse-api` loopback) — `healthy` (`/_stcore/health` → `ok`, HTML smoke passed)

## 4. End-to-End API, Concurrency, Recovery & Backup/Restore Results

All assertions ran in `verify_docker_stack.py` against the live containerized stack and exited `0` (saved in `scratch/docker_verify_results.json`):

| Check | Result |
| :--- | :--- |
| API health (`api1` & `api2`) | `ok`, `orderpulse-net-v2`, `44` policy clauses, `DeterministicOfflineLLMClient` |
| Dashboard health & HTML smoke | `/_stcore/health` → `ok`, Streamlit HTML present |
| Risk single & batch (`3` orders) | `200` / `200` (`3` results) |
| Policy search (`"khana spill ho gaya refund"`, `k=3`) | `200` (`3` clauses) |
| SSE streaming resolution | `200`, final event `"type": "final"` |
| Auth & ownership negative tests | `401` (missing token), `403` (bad token), `401` before body validation on `POST /v1/ops/feedback`, `403` wrong customer owner, `404` unknown order |
| Escalation race (`4` concurrent operators across `api1`/`api2`) | `[200, 409, 409, 409]` |
| Feedback capture & PII masking | `200`, phone masked to `[PHONE]`, raw digits absent |
| Audit history (`GET /v1/ops/audit`) | `200` (`3` audit events) |
| Prometheus metrics cardinality | `orderpulse_outbox_backlog_count` & `orderpulse_feedback_submissions_total` present; `order_id=` and `customer_id=` absent |
| Same-key concurrent race (`6` req across `api1`/`api2`) | `[200, 409, 409, 409, 409, 409]` |
| Payload mismatch with reused key | `409` |
| Cross-API idempotent replay | `200` with `idempotent_operation_replayed` flag |
| Competing keys on one order (`6` keys across `api1`/`api2`) | Credits `[0, 0, 0, 0, 0, 51]`, DB total `₹51` |
| Duplicate job delivery | Single notification row; `attempts` remained `1` |
| `worker-2` stop/restart drain | `worker-1` drained queued work cleanly |
| Redis outage (`docker compose stop redis`) | `/v1/health/ready` → `200 degraded` (`broker.ok=false`), outbox accumulated `pending=1`; recovered & drained in **`1.034 s`** after Redis restart |
| PostgreSQL outage (`docker compose stop postgres`) | `/v1/health/live` → `200`, `/v1/health/ready` → `503 not_ready`; transparently reconnected via `ConnectionPool.check_connection` after restart |
| DLQ operator retry | `401` unauthenticated; `200 queued` authenticated → transitioned to `succeeded` |
| SQLite-to-PostgreSQL import (temp fixture) | `--dry-run` `ok`, imported `1` row, repeat run `0` rows, source SQLite SHA-256 unchanged |
| Containerized `pg_dump -Fc` / `pg_restore` into temp DB | Source & restored `COUNT(*)|SUM(credit_inr)` matched identically: **`5|305`** |
| Container log secret scan | **`ZERO_CREDENTIAL_LEAKS_IN_LOGS`** (ephemeral test DB password and operator bearer token absent from all `op-verify-20261227` logs) |

## 5. Containerized HTTP Load Test Results

> **Workload Label:** `deterministic_offline` (`LLM_PROVIDER=offline`, non-LLM baseline) against **`2` Docker API containers** (`orderpulse-api` + `orderpulse-api-2`), `1` outbox container, `1` active worker container, PostgreSQL `17-alpine`, and Redis `7-alpine`. Warmup: `10` requests per API container. Distinct real Kaggle orders drawn from `data/processed/features.parquet`.

| Workload | Requests | Concurrency | Duration | Throughput | P50 | P95 | P99 | Errors / Timeouts |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `POST /v1/risk/score` (seq, `b=1`) | `100` | `1` | `0.441 s` | `226.89 rps` | `4.33 ms` | `5.31 ms` | `5.61 ms` | `0` / `0` (`0.0%`) |
| `POST /v1/risk/score` (conc, `2` APIs) | `300` | `30` | `0.754 s` | `397.90 rps` | `66.72 ms` | `162.54 ms` | `176.85 ms` | `0` / `0` (`0.0%`) |
| `POST /v1/agent/resolve` (distinct, offline) | `60` | `12` | `0.817 s` | `73.45 rps` | `97.78 ms` | `427.10 ms` | `431.66 ms` | `0` / `0` (`0.0%`) |
| `POST /v1/agent/resolve` (replay, cross-API) | `60` | `12` | `0.132 s` | `453.05 rps` | `18.81 ms` | `52.96 ms` | `63.70 ms` | `0` / `0` (`0.0%`) (`60/60` flagged) |

- **Post-load queue drain:** `0.513 s`
- **Final ops snapshot:** `outbox = {PUBLISHED: 73, pending: 0}`, `jobs = {succeeded: 73, pending: 0, running: 0, failed: 0, total_retries: 0}`, `notifications = {delivered: 72}`, `pool = {size: 2, in_use: 0, available: 2, max: 6, waiting: 0}`, `recent_errors = []`.
- **Financial invariants:** `duplicate_autonomous_credit_orders = 0`, `negative_credit_rows = 0`, `orphan_operator_credits = 0`.
- **Target comparison:** Sequential `/v1/risk/score` P95 (`5.31 ms`) is well under the `< 40 ms` target. Distinct offline agent P95 (`427.10 ms` under `c=12` across `2` containers on Docker VM) is well below the `3.5 s` agent latency target; real external/local LLM latencies remain governed by Phase 2 findings (`ollama qwen2.5:1.5b` CPU P95 `7,568.78 ms`).

## 6. Real Bugs Found & Fixed During Verification

1. **Secret-hygiene ignore gap (`.gitignore`, `.dockerignore`):** Only `.env` was ignored, leaving `deploy/.env.staging` and `.env.*` exposed to accidental staging or Docker build context inclusion. Fixed by ignoring `.env.*` and `deploy/.env.*` while preserving `!.env.example` and `!deploy/.env.staging.example`.
2. **Inherited HTTP `HEALTHCHECK` on non-HTTP Compose services (`docker-compose.yml`):** `orderpulse-migrate`, `orderpulse-outbox`, and `orderpulse-worker` inherited the Dockerfile's `127.0.0.1:8000/v1/health` probe. Disabled on one-shot `orderpulse-migrate` and added real PostgreSQL + Redis ping healthchecks on `orderpulse-outbox` and `orderpulse-worker`.
3. **Stale pooled PG connections & masked rollback errors (`orderpulse/persistence/postgres.py`):** During the live DB stop/restart drill, `conn.rollback()` raised `OperationalError: the connection is lost`, masking the original `AdminShutdown` error, and the pool did not validate idle sockets before checkout. Fixed by adding `check=ConnectionPool.check_connection` and `_safe_rollback(conn)` (`contextlib.suppress(psycopg.Error)` when open and not broken), verified by rebuild + live outage test + `test_pool_recovers_after_terminated_backend_and_safe_rollback`.
4. **Worker startup crash during Redis outage (`orderpulse/jobs/worker.py`):** Restarting `orderpulse-worker-2` while Redis was down raised `redis.exceptions.ConnectionError: Error -2 connecting to redis:6379. Name or service not known.` outside the retry loop, causing exit code `1`. Fixed by moving `broker.ensure_group()` inside `run_forever()`'s retry loop via `group_ready = False`, verified by `test_worker_startup_survives_transient_broker_outage`.

## 7. Known Limitations & Caveats

- **macOS VirtioFS / iCloud Desktop bind mount:** Bind-mounting `./data/policies:/app/data/policies:ro` from an iCloud-synced `~/Desktop` path triggered `OSError: [Errno 5] Input/output error` on `read_bytes()` inside containers. Containers should use the baked-in `/app/data/policies/` assets rather than host-mounting Desktop policy files.
- **Interactive browser verification:** **BLOCKED** — Chrome remote debugging was unavailable on this host (`DevToolsActivePort` `ENOENT`). UI verification relied on headless Streamlit 7-tab `AppTest` plus containerized `/_stcore/health` and HTML smoke checks.
- **Docker cleanup verified:** `docker compose -p op-verify-20261227 down -v --remove-orphans` and `docker rmi orderpulse-verify:local` succeeded. Zero `op-verify-20261227` containers, networks, or volumes remain; no stray listeners on `55432/55433/56379/56380/8021/8022/8502`; unrelated `branchvoice-*` containers and volumes remain intact.

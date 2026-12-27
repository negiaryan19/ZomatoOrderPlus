# Phase 3 — Production Reliability Summary Report

> **Branch:** `phase3/production-reliability` (branched from `origin/main` `1fa3886`, PR #14 merged) · **Preserved:** Phase 1 `promoted.json` (`v2`), Phase 2 eval sets & reports, existing API contracts, all financial guardrails, and user edits in `reports/phase2_runs/`. Phases 4–5 **not** started.

## 1. Delivered Capabilities

1. **PostgreSQL Persistence & Versioned Migrations (`orderpulse/persistence/`)**
   - `PostgresLedgerRepository` using `psycopg[binary,pool]` (`ConnectionPool`, parameterized `%s` SQL, statement timeouts, `asyncio.to_thread` off-event-loop calls) while retaining `SQLiteLedgerRepository` and JSONL compatibility.
   - Versioned, advisory-locked, SHA-256-checksummed SQL migrations: `001_initial_schema.sql` (v1 baseline) and `002_phase3_reliability.sql` (exact integer INR `CHECK` constraints, FK `credit_ledger.escalation_ticket_id -> escalations`, partial unique index `uq_one_autonomous_credit_per_order`, escalation lifecycle checks, `idempotent_operations`, `financial_audit_events`, `outbox_events`, `background_jobs`, `notification_deliveries`).
   - Read-only SQLite-to-PostgreSQL importer (`orderpulse db import-sqlite --source ... --dest ... [--dry-run]`) with dry-run validation, repeat-run safety, conflict rollback, row/total/state verification, and zero mutation of the source DB.
2. **Distributed Concurrency & Atomic Idempotency (`orderpulse/agent/graph.py`, `postgres.py`)**
   - Scoped `(operation_scope, idempotency_key)` leases with canonical SHA-256 request fingerprints (`IN_PROGRESS` → `409 Conflict` with `Retry-After: 1`; payload mismatch → `409 Conflict`; `COMPLETED` → committed replay).
   - Single ACID transaction commits `credit_ledger`/`escalations`, `idempotent_operations`, `financial_audit_events`, `outbox_events`, `notification_deliveries`, and `background_jobs` together.
   - Deterministic guardrails remain strictly before financial execution.
3. **Transactional Outbox & Durable Background Jobs (`orderpulse/jobs/`)**
   - Chose **Redis Streams (`redis>=5.0`) + authoritative PostgreSQL job/outbox tables** over Celery (strict `mypy` typing, minimal footprint, SQL lease reconciliation).
   - Explicit `queued`, `running`, `retrying`, `succeeded`, `failed` states; `FOR UPDATE SKIP LOCKED` lease reclamation; `XAUTOCLAIM` stale stream recovery; bounded exponential backoff with jitter; transient vs permanent failure classification; DLQ inspection & operator-authorized retry; graceful `SIGTERM`/`SIGINT` drain; zero worker authority to modify credits.
4. **Reliable Notification Adapter (`orderpulse/jobs/notifications.py`)**
   - `LocalRecordingNotificationAdapter` (`local_recording` / `recorded_locally_not_sent`) sends zero real customer messages, minimizes message content, preserves per-order sequence ordering, and deduplicates by `event_id`.
   - `DisabledNotificationAdapter` demonstrates optional outage handling without rolling back committed credits.
5. **Health, Observability, Alerts & Runbooks**
   - `GET /v1/health` (backward-compatible), `GET /v1/health/live`, `GET /v1/health/ready` (`503` on required DB outage; `200 degraded` on optional broker/notification outage).
   - Operator-authenticated `GET /v1/ops/status`, `GET /v1/ops/jobs`, `POST /v1/ops/jobs/{job_id}/retry`, `GET /v1/ops/notifications`.
   - Low-cardinality Prometheus gauges/counters (zero `order_id`, `customer_id`, or `trace_id` labels).
   - Extended `mask_pii()` to scrub Bearer tokens, API keys, and PostgreSQL/Redis DSN passwords.
   - Alert rules: [prometheus_alerts.yml](../ops/prometheus_alerts.yml) · Runbook: [phase3_operations.md](../docs/runbooks/phase3_operations.md) · Migration guide: [postgres_migration.md](../docs/migrations/postgres_migration.md).
6. **Dashboard & Local Infrastructure**
   - Added 7th Streamlit tab `"Phase 3: Production Ops"` in [app.py](../dashboard/app.py) fetching live `/v1/health/ready` and operator-authenticated `/v1/ops/*` data (zero placeholder live numbers).
   - Extended [docker-compose.yml](../docker-compose.yml) with `postgres`, `redis`, `orderpulse-migrate`, `orderpulse-api`, `orderpulse-outbox`, `orderpulse-worker` while keeping port `8501` strictly in `docker-compose.ui.yml`.
   - Updated [.github/workflows/ci.yml](../.github/workflows/ci.yml) with real `postgres:17-alpine` + `redis:7-alpine` service containers and `postgresql-client` (`pg_dump`/`pg_restore`).

## 2. Final Verification Results (Updated at Project Completion — Migration `003`)

| Gate | Command / Scope | Status |
| :--- | :--- | :--- |
| Ruff lint | `ruff check orderpulse tests dashboard` | **PASS** (`0` errors) |
| Ruff format | `ruff format --check orderpulse tests dashboard` | **PASS** (`81` files formatted) |
| Mypy strict | `mypy --strict orderpulse/` | **PASS** (`66` source files, `0` issues) |
| Full pytest + coverage (incl. live PG17 + Redis8 & 7-tab `AppTest`) | `pytest -q --cov=orderpulse` | **PASS** (**`86/86` passed, `86.61%` coverage**) |
| Real PG17 + Redis8 recovery & `pg_dump`/`pg_restore` | [phase3_recovery_test.md](phase3_recovery_test.md) | **PASS** (`12/12` scenarios + `001→002→003` upgrade) |
| Multi-process HTTP load test (2 APIs + outbox + 2 workers) | [phase3_load_test.md](phase3_load_test.md) | **PASS** (`0%` errors, `67/67` drained, `0` invariant violations) |
| Docker Compose validation (`base`, `ui`, `staging`) | `docker compose config` | **PASS** (`ALL_COMPOSE_CONFIGS_OK`) |
| Docker container runtime smoke | `docker compose up` | **SKIPPED locally** (Docker daemon stopped, `4.2 GiB` free disk; real Homebrew PG `17.12` + Redis `8.12.2` verified instead) |

## 3. Environment Variables (No Secret Values)

- **Backend / PostgreSQL:** `LEDGER_BACKEND` (`sqlite` \| `postgres` \| `jsonl`), `DATABASE_URL`, `DB_POOL_MIN_SIZE`, `DB_POOL_MAX_SIZE`, `DB_CONNECT_TIMEOUT_SECONDS`, `DB_STATEMENT_TIMEOUT_MS`, `IDEMPOTENCY_LEASE_SECONDS`
- **Outbox / Redis Jobs:** `REDIS_URL`, `JOB_STREAM_NAME`, `JOB_CONSUMER_GROUP`, `JOB_MAX_ATTEMPTS`, `JOB_LEASE_SECONDS`, `JOB_EXECUTION_TIMEOUT_SECONDS`, `OUTBOX_POLL_INTERVAL_SECONDS`, `OUTBOX_BATCH_SIZE`
- **Notifications / Auth:** `NOTIFICATION_ADAPTER` (`local_recording` \| `disabled`), `API_AUTH_TOKEN`, `API_CUSTOMER_TOKENS`, `TRUSTED_API_BASE`

## 4. Remaining Limitations & Manual Next Steps

1. **Docker container build/up smoke:** Run `docker compose -f docker-compose.yml -f docker-compose.ui.yml up --build` on a host with Docker Desktop running and sufficient disk.
2. **Real external notifications:** Only `local_recording` is implemented; plugging in SMS/push/email requires a paid provider decision, explicit credentials, and verifying provider-side idempotency.
3. **Distributed rate limiting:** `SlidingWindowRateLimiter` remains in-process per API worker; move to Redis-backed sliding window in a future phase if enforcing strict global RPM across many replicas.
4. **Carried-forward Phase 1 & Phase 2 items:** Human scoring of 36 CSV rows (`PENDING_HUMAN_REVIEW`), valid external LLM key for non-self judge & stronger-LLM comparison, raw-chat `Recall@3` query expansion, and Phase 1 `MAE 4.0491` / `PR-AUC 0.4956` on PRD thresholds.

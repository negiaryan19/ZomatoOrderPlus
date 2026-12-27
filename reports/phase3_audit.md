# Phase 3 — Production Reliability Repository & Infrastructure Audit

> **Audit Date:** 2026-12-27 · **Base Commit:** `origin/main` `1fa3886` (PR #14 merged, CI `SUCCESS`) · **Working Branch:** `phase3/production-reliability`

## 1. Phase 1 & Phase 2 Baseline Verification (From Repo Files & Commands)

- **Git & PR state:**
  - `origin/main` (`1fa3886`) includes merged **PR #13** (Phase 1 real Kaggle evaluation) and merged **PR #14** (Phase 2 multi-provider LLM reliability, CI run `52048828535` `SUCCESS`).
  - No `AGENTS.md` present in repository root.
  - Pre-existing uncommitted user changes preserved untouched: `reports/phase2_runs/index.json`, `reports/phase2_runs/20261227T033019Z_deterministic_offline_afecb5.json`, `reports/phase2_runs/20261227T033312Z_ollama_5b1ffe.json`, and untracked `data/processed/`.
- **Phase 1 artifacts verified on disk:**
  - `artifacts/models/promoted.json` → `{"version": "v2"}`
  - `artifacts/models/v2/{calibration.json,config.json,encoders.pkl,metrics.json,model.pt}`
  - `data/processed/dataset_provenance.json`, `reports/phase1_audit.md`, `reports/phase1_real_data_evaluation.md`, `reports/business_cost_evaluation.md`
- **Phase 2 artifacts verified on disk:**
  - `eval_sets/phase2_{dev_cases,eval_cases,adversarial}.jsonl` + `phase2_manifest.json` (`360` eval cases, `49.72%` Hinglish, `120` adversarial probes)
  - `reports/phase2_audit.md`, `reports/phase2_agent_evaluation.md`, `reports/adversarial_evaluation.md`, `reports/human_review_template.csv` (`PENDING_HUMAN_REVIEW`)
- **Baseline quality gates (before any Phase 3 edits):**
  - `ruff check orderpulse tests dashboard` — `All checks passed!`
  - `ruff format --check orderpulse tests dashboard` — `70 files already formatted`
  - `mypy --strict orderpulse/` — `Success: no issues found in 56 source files`
  - `pytest -q --cov=orderpulse --no-header` — **`78/78` passed, `88.93%` total coverage** (`>= 80%` required)

## 2. Existing Functionality & Current Failure Modes

| Component | Current State | Production Reliability Gap / Failure Mode |
| :--- | :--- | :--- |
| `orderpulse/agent/storage.py` | WAL-mode `SQLiteLedgerRepository` (`credit_ledger`, `escalations`, `schema_meta`) | Single-node SQLite file; no PostgreSQL pool, no FK between `credit_ledger` and `escalations`, no DB-level `CHECK` constraints or partial unique index enforcing 1 autonomous credit/order, blocking calls inside async handlers (`orderpulse/api/main.py`, `orderpulse/agent/graph.py`). |
| `orderpulse/agent/graph.py` | `ResolutionAgentGraph` checks `get_committed_operation(op_id)` before running LLM, then `execute_resolution_action` | **Check-then-insert TOCTOU race** across concurrent API processes; no canonical request fingerprint (reusing same `idempotency_key` with a different payload silently returns the old result instead of 409 Conflict!); no `IN_PROGRESS` lease; audit log writes to flat JSONL outside the DB transaction. |
| `orderpulse/agent/tools.py` | `NotifyCustomer` / `RerouteAlert` append to in-memory `store.notifications` list | **Ephemeral notifications lost on restart**, zero retry/backoff, zero outbox pattern, no delivery receipt or distinction between `queued` and `delivered`. |
| `orderpulse/api/main.py` | FastAPI with Bearer/HMAC auth, `X-Customer-Id`, `X-Customer-Signature`, single `/v1/health`, `/metrics` | No separate `/v1/health/live` vs `/v1/health/ready` (DB outage vs optional notification/broker degradation); no operator `/v1/ops/*` endpoints for DLQ/jobs/notifications; `SlidingWindowRateLimiter` is in-memory per process; low-cardinality Prometheus metrics lack DB pool, outbox, job, notification, and invariant counters. |
| `orderpulse/core/logging.py` | `structlog` JSON logger masking Indian phones & emails + binding `trace_id` | Should also scrub bearer tokens, API keys, and DSN passwords (`postgres://user:pass@...`) before emitting logs. |
| `docker-compose.yml` & CI | API-only Compose + optional `docker-compose.ui.yml` overlay; GitHub Actions runs ruff, mypy, pytest, compose config | No PostgreSQL, Redis, migration runner, outbox publisher, or durable worker services; CI lacks real PostgreSQL & Redis integration tests. |
| `dashboard/app.py` | 6 tabs (Zone Risk, Live Scorer, Agent Console, Escalations, Phase 1 Eval, Phase 2 LLM/Eval) | No operational readiness / outbox backlog / jobs DLQ / notification delivery / retry controls tab. |

## 3. Infrastructure & Tooling Audit

- **Host:** macOS `27.3.1` (`arm64`), `10` CPU cores, `16 GiB` RAM, **`6.5 GiB` free disk** on `/`.
- **Docker:** `docker` / `docker-compose` installed (`/Applications/Docker.app`), daemon **not running** (`Docker.raw` already ~13 GB; avoided pulling multi-GB container images on tight disk).
- **Local Services Installed via Homebrew (ephemeral scratch clusters used for tests, no background launchd daemons enabled):**
  - `postgresql@17` **`17.12`** (server + `initdb`, `pg_ctl`, `psql`, `pg_dump`, `pg_restore`)
  - `redis` **`8.12.2`** (`redis-server`, `redis-cli`)
  - Existing `libpq@18` client tooling also present.
- **Python packages installed into venv:**
  - `psycopg==3.3.11`, `psycopg-binary==3.3.11`, `psycopg-pool==3.3.4` (native `py.typed` typing, bounded pools, parameterized `%s` SQL, `dict_row`).
  - `redis==8.2.1` (Redis Streams `XADD`/`XREADGROUP`/`XACK`/`XAUTOCLAIM`).
- **Job System Choice (Concise Justification):**
  - Chose **Redis Streams (`redis>=5.0`) + authoritative PostgreSQL `background_jobs` / `outbox_events` state machine** rather than Celery. Celery brings heavy untyped transitive packages (`kombu`, `billiard`, `vine`, `amqp`) that conflict with `mypy --strict` and lack native SQL-transactional outbox/lease reconciliation. Redis Streams + PG leases provide explicit `queued`/`running`/`retrying`/`succeeded`/`failed` states, `FOR UPDATE SKIP LOCKED` lease recovery, bounded exponential backoff with jitter, dead-letter operator retry, graceful `SIGTERM` drain, and crash-window deduplication.

## 4. Proposed Architecture (Phase 3)

1. `orderpulse/persistence/`:
   - `migrations/001_initial_schema.sql` (v1 baseline) & `migrations/002_phase3_reliability.sql` (constraints, partial unique index, FK, `idempotent_operations`, `financial_audit_events`, `outbox_events`, `background_jobs`, `notification_deliveries`).
   - `migrations.py`: advisory-locked transactional SQL migration runner with SHA-256 checksums.
   - `postgres.py`: `PostgresLedgerRepository` using `psycopg_pool.ConnectionPool`, parameterized SQL, atomic single-transaction commit across ledger/escalation + idempotency + financial audit + outbox.
   - `importer.py`: read-only SQLite-to-PostgreSQL importer with `--dry-run`, conflict detection, repeat-run safety, and row/total/state verification.
2. `orderpulse/jobs/`:
   - `broker.py`: `JobBroker` protocol + `RedisStreamBroker` (`XADD`/`XREADGROUP`/`XACK`/`XAUTOCLAIM`).
   - `notifications.py`: `NotificationAdapter` protocol + `LocalRecordingNotificationAdapter` (explicitly labeled `local_recording`, zero external messages sent).
   - `outbox.py`: `OutboxPublisher` polling `outbox_events` under DB lease → publishing to Redis Stream → marking `PUBLISHED`.
   - `worker.py`: `JobWorker` handling `notification_delivery` & `eval_task` with timeout, retry classification, bounded backoff+jitter, lease reclamation, DLQ (`failed`), graceful shutdown, and zero credit-creation authority.
3. **Observability, Ops API, Alerts & Runbooks:**
   - `/v1/health/live`, `/v1/health/ready`, `/v1/ops/{status,jobs,jobs/{id}/retry,notifications}`.
   - Low-cardinality Prometheus counters/gauges/histograms, `ops/prometheus_alerts.yml`, `docs/runbooks/phase3_operations.md`, `docs/migrations/postgres_migration.md`.
4. **Dashboard & Local Compose:**
   - 7th Streamlit tab `"Phase 3: Production Ops"` reading live `/v1/ops/*` and `/v1/health/ready` (operator auth required, zero fake live placeholders).
   - Extended `docker-compose.yml` (`postgres`, `redis`, `orderpulse-migrate`, `orderpulse-api`, `orderpulse-outbox`, `orderpulse-worker`) + preserved `docker-compose.ui.yml` overlay (`8501` absent from base compose).

## 5. Milestone Checklist

- [x] Milestone 1 — Repository, Phase 1/2, infra audit & baseline tests
- [ ] Milestone 2 — PostgreSQL persistence, versioned migrations & SQLite importer
- [ ] Milestone 3 — Transactional concurrency, request fingerprinting & idempotency leases
- [ ] Milestone 4 — Durable outbox publisher & Redis Streams job worker
- [ ] Milestone 5 — Reliable notification adapter & delivery ledger
- [ ] Milestone 6 — Liveness/readiness, metrics, alerts & runbooks
- [ ] Milestone 7 — Operational dashboard tab & Docker Compose stack
- [ ] Milestone 8 — Real PG + Redis failure, recovery, backup/restore & multi-process load tests
- [ ] Milestone 9 — Final verification, CI update, PR creation & CI green check

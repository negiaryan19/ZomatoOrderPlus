# OrderPulse — Deployment Readiness & Verification Report

> **Verification Date:** 2026-12-27 · **Branch:** `verify/docker-runtime-and-final-gates` (PR #16 merged at `8027e14`)

## 1. Local & Staging Infrastructure Artifacts

| Artifact | Purpose | Validation Status |
| :--- | :--- | :--- |
| [docker-compose.yml](../docker-compose.yml) | Base local stack: `postgres` (`postgres:17-alpine`), `redis` (`redis:7-alpine`), `orderpulse-migrate`, `orderpulse-api`, `orderpulse-outbox`, `orderpulse-worker` (persistent volumes `pg_data`, `redis_data`, `hf_cache`; healthchecks; `stop_grace_period`) | **VALIDATED** (`docker compose config -q`; port `8501` confirmed absent) |
| [docker-compose.ui.yml](../docker-compose.ui.yml) | Optional Streamlit dashboard overlay (`8501`) sharing API loopback namespace | **VALIDATED** (`docker compose -f docker-compose.yml -f docker-compose.ui.yml config -q`; port `8501` confirmed present) |
| [deploy/docker-compose.staging.yml](../deploy/docker-compose.staging.yml) | Hardened staging override: `APP_ENV=production`, `:?required` secret interpolation, no exposed Postgres/Redis host ports, API bound to `127.0.0.1:8000`, `2` worker replicas, CPU/memory limits, rotating JSON logs, `NOTIFICATION_ADAPTER=local_recording` | **VALIDATED** (`docker compose -f docker-compose.yml -f deploy/docker-compose.staging.yml config -q` with synthetic env check vars) |
| [deploy/.env.staging.example](../deploy/.env.staging.example) | Documented staging environment template (no real secret values) | **READY** |
| [docs/deployment/staging_and_release.md](../docs/deployment/staging_and_release.md) | Reproducible startup, release checklist, `pg_dump`/`pg_restore` drill, rollback limitations, and cloud staging prerequisites | **READY** |
| [docs/migrations/postgres_migration.md](../docs/migrations/postgres_migration.md) | Versioned SQL migrations (`001`→`002`→`003`), read-only SQLite import, delivery guarantees | **READY** |
| [docs/runbooks/phase3_operations.md](../docs/runbooks/phase3_operations.md) & [ops/prometheus_alerts.yml](../ops/prometheus_alerts.yml) | Alert rules & incident response runbooks | **READY** |
| [.github/workflows/ci.yml](../.github/workflows/ci.yml) | CI pipeline running `ruff`, `mypy --strict`, real `postgres:17-alpine` + `redis:7-alpine` integration tests, `pg_dump`/`pg_restore`, coverage `>= 80%`, and Compose validation | **VALIDATED** (PR #15 run `52056885770` `SUCCESS`) |

## 2. Container Runtime Smoke vs Real Service Verification

- **`docker compose up --build` runtime smoke:** **VERIFIED** in isolated project `op-verify-20261227` (PostgreSQL `17-alpine`, Redis `7-alpine`, `orderpulse-migrate`, `2×` API containers, `orderpulse-outbox`, `2×` workers, `orderpulse-dashboard`), then cleanly torn down with zero unrelated containers/volumes touched. Full details: [docker_runtime_verification.md](docker_runtime_verification.md).
  - *MacOS VirtioFS caveat:* Use the image's baked-in `/app/data/policies/` rather than host-mounting from iCloud-synced `~/Desktop`.
  - *Image rebuild note:* The `orderpulse/jobs/worker.py` `ensure_group()` retry-loop fix landed after the 2nd local image rebuild due to tight host disk space (`1.5 GiB` free on `/System/Volumes/Data`); verified via unit regression test + GitHub CI.
  - *Interactive browser check:* **BLOCKED** — Chrome remote debugging unavailable (`DevToolsActivePort` `ENOENT`); 7-tab Streamlit `AppTest` + `/_stcore/health` + HTML smoke passed.
- **Real PostgreSQL `17.12` + Redis `8.12.2` verification:** **PASSED** via both isolated Docker runtime and ephemeral local Homebrew clusters (stopped cleanly after testing):
  - **`88/88` pytest passed (`0` skipped, `86.89%` coverage)**, `ruff check`/`format`, `mypy --strict` (`66` files) clean.
  - Versioned migration upgrade `001` → `002` → `003` (`agent_feedback`), checksum tamper rejection.
  - Read-only SQLite-to-PostgreSQL import (`--dry-run`, real import, repeat-run idempotency, conflict rollback, source SHA-256 unchanged).
  - Real `pg_dump -Fc` backup & `pg_restore` into a separate temporary database verified exact credit totals (`5|305` in Docker, matching host test) and `0` financial invariant violations.
  - Multi-process load test (`2` APIs + `1` outbox + `2` workers): see [docker_runtime_verification.md](docker_runtime_verification.md), [phase3_load_test.md](phase3_load_test.md), and [phase3_recovery_test.md](phase3_recovery_test.md).

## 3. Cloud Staging Environment Status

- **Status:** **NOT DEPLOYED** — no authorized staging cloud account, Terraform/Cloud Run config, or target URL exists in this repository. Per project rules, no infrastructure was purchased and no public service was published.
- **Required to deploy to hosted staging (e.g., Cloud Run + Cloud SQL PG17 + Memorystore Redis):**
  1. Authorized cloud account / project ID with billing enabled.
  2. Secret Manager values (`DATABASE_URL`, `REDIS_URL`, non-default `API_AUTH_TOKEN`, TLS domain, optional LLM API key).
  3. Explicit budget & deployment approval (~`\$30–\$100/month` for minimal managed staging footprint).
  4. Optional notification vendor approval if replacing `local_recording`.

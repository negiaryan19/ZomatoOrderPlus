# OrderPulse — Final Verification & Docker Runtime Checklist

> **Date:** 2026-12-27 · **Base Commit:** `origin/main` `8027e14` (PR #15 merged `43fbe1c`, PR #16 merged `8027e14`) · **Verification Branch:** `verify/docker-runtime-and-final-gates` · **Compose Project:** `op-verify-20261227` (isolated volumes; zero reuse of user DBs or unrelated containers)

## 1. Baseline Repository & Environment State

- `AGENTS.md`: not present in repository root.
- Uncommitted / untracked user files preserved untouched: `reports/phase2_runs/index.json`, `reports/phase2_runs/20261227T033019Z_deterministic_offline_afecb5.json`, `reports/phase2_runs/20261227T033312Z_ollama_5b1ffe.json`, `data/processed/`, `.agents/`, `.claude/`, `deploy/.env.staging` (local secret file — never read or committed).
- Security defect spotted immediately in Step 1: `.gitignore` and `.dockerignore` ignored `.env` only, **not** `deploy/.env.staging` / `.env.*` (fixed in this branch while preserving `!.env.example` and `!deploy/.env.staging.example`).
- Host resources: macOS `27.3.1` (`arm64`), `10` CPU cores, `16 GiB` host RAM, `3.5 GiB` free on `/`.
- Docker Desktop: started cleanly (`Docker 29.9.3`, `Docker Compose v5.7.0`, `aarch64`, `10` CPUs, `~7.75 GiB` VM RAM). Pre-cached images include `python:3.12-slim`, `postgres:17-alpine`, `redis:7-alpine`, and prior `zomatoorderplus-orderpulse-{api,dashboard}` builds.
- Local artifacts verified on disk: `artifacts/models/promoted.json` → `v2`, `artifacts/models/v2/*`, `artifacts/index/current_gen.json`, `data/processed/features.parquet`, `data/raw/orders_base.csv`.

## 2. Verification Matrix (Updated as Checks Execute)

| Check | Scope | Status | Evidence |
| :--- | :--- | :--- | :--- |
| Git & PR audit | Verify PR #15 & #16 merged into `origin/main` `8027e14` | **PASS** | `gh pr view 15/16` |
| Secret-hygiene ignore rules | Ignore `.env.*` / `deploy/.env.staging` in `.gitignore` & `.dockerignore` | **PASS** | `git diff .gitignore .dockerignore` |
| Ruff lint & format | `ruff check` + `ruff format --check` (`ruff 0.17.7`) | **PASS** | `All checks passed!`, `81 files already formatted` |
| Mypy strict | `mypy --strict orderpulse/` (`mypy 2.5.0`) | **PASS** | `Success: no issues found in 66 source files` |
| Unit & regression pytest (no PG/Redis) | `pytest -q --cov=orderpulse -rs` (without `ORDERPULSE_TEST_*` URLs) | **FAIL (expected)** | `81` passed, **`7` PG/Redis tests `SKIPPED`**, **`77.57%`** coverage (`< 80%`; skipped PG/Redis tests are NOT counted as passing integration verification) |
| Full pytest + PG17 & Redis 8.12.2 | `ORDERPULSE_TEST_POSTGRES_URL` + `ORDERPULSE_TEST_REDIS_URL` (`pytest 9.2.0`) | **PASS** | **`88/88` passed (`0` skipped), `86.89%` coverage** (`>= 80%`) |
| Compose syntax validation | `base`, `ui`, `deploy/docker-compose.staging.yml`, `scratch/docker-compose.verify.yml` | **PASS** | `docker compose config -q` clean; base omits `8501`, UI includes `8501`, staging fails closed on missing required vars |
| Docker image build | Build isolated `orderpulse-verify:local` from `Dockerfile` (`3.3 GB`) | **PASS** | Initial build + rebuild with `postgres.py` fix (*note: `worker.py` retry fix added after 2nd rebuild; verified via unit test + CI*) |
| Docker full-stack startup | PG17, Redis7, migrate, `2×` APIs, outbox, `2×` workers, dashboard (`op-verify-20261227`) | **PASS** | `migrate` exited `0`; APIs, outbox, `worker-1`, dashboard `healthy`; `worker-2` exit-`1` during Redis outage exposed `worker.py` bug (fixed) |
| End-to-end APIs & dashboard | Live/ready, risk single+batch, RAG, agent, SSE, escalations, ledger, audit, feedback, notifications, jobs/retry, metrics, 7-tab `AppTest` + HTML smoke | **PASS** *(browser **BLOCKED**)* | See [docker_runtime_verification.md](docker_runtime_verification.md); Chrome remote debugging unavailable (`DevToolsActivePort` `ENOENT`) |
| Containerized concurrency & recovery | Same-key race `[200,409×5]`, mismatch `409`, competing keys `₹51`, auth `401/403/404`, escalation race `[200,409×3]`, dup job `attempts=1`, `worker-2` stop, Redis outage (`1.034 s` drain), DB outage (`/live 200`, `/ready 503`), DLQ retry | **PASS** | Zero credential leaks in logs; `0` financial invariant violations |
| Migrations, SQLite import & backup/restore | `001→002→003`, checksum, dry-run/import/repeat/conflict, `pg_dump -Fc`/`pg_restore` into temp DB | **PASS** | Source SHA-256 unchanged; restored totals matched `5|305` |
| Containerized HTTP load test | Separate risk seq/conc, distinct agent (`deterministic_offline`), replay (`2` API containers) | **PASS** | `0%` errors/timeouts; risk seq P95 `5.31 ms`, distinct offline agent P95 `427.10 ms`, replay P95 `52.96 ms`, drain `0.513 s` |
| Isolated cleanup | Tear down `op-verify-20261227` + `orderpulse-verify:local` + ephemeral PG/Redis | **PASS** | Zero remaining task containers/volumes/listeners; unrelated `branchvoice-*` intact |
| Human review (`36` rows) | `reports/human_review_template.csv` | **NOT_RUN / PENDING** | Requires human annotator |
| External LLM providers & non-self judge | `anthropic` (`401`), `openai`/`gemini` (unset) | **NOT_RUN** | Missing/invalid credentials |
| Cloud staging deployment | Hosted staging (no account/budget configured) | **NOT_RUN** | External approval required |
| Carried-forward ML targets | Phase 1 `MAE 4.0491`, `PR-AUC 0.4956`, `ollama 1.5b` CPU `auto-res 0.1875`/`P95 7.57 s` | **KNOWN MISS** | See Phase 1/2 reports |

## 3. Known Blockers & Constraints

- Host `/` free disk is `3.5 GiB` — do NOT delete unrelated images, volumes, or user files; keep builds lean and reuse BuildKit cache.
- Unrelated Docker containers (`branchvoice-*`, `flowcast-*`, `sqlserver_data`, `zomatoorderplus_hf_cache`) must remain untouched.
- Scratch Python venv (`/Users/aryannegi/.gemini/antigravity/brain/2aa17726-4491-47e3-80aa-7c7b4dac000b/scratch/venv/bin`) is used instead of iCloud-evicted `.venv`.

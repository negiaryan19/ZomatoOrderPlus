# OrderPulse — Project Completion Report

> **Date:** 2026-12-27 · **Branch:** `feat/project-completion` (based on `phase3/production-reliability` `cef3424`, PR #15 CI `SUCCESS`) · **Model Promoted:** `v2` (`artifacts/models/promoted.json`; legacy synthetic `v1` unpromoted) · **Scope Note:** Honest end-to-end delivery across Phases 1–3, local + staging deployment configs, feedback capture, audit history, and automated verification. External cloud staging deployment, paid notification providers, human review scoring, and valid external LLM API keys remain explicit open external items.

## 1. Completed End-to-End Capabilities

- **Real-Data ML & Evaluation (Phase 1, preserved untouched):** Kaggle Indian food-delivery dataset (`45,593` raw / `40,353` cleaned rows, SHA-256 `d293b6fc7157aef3`, chronological `train/val/test` splits with zero date overlap, train-only preprocessing, synthetic supporting tables explicitly labeled). Held-out simulated business savings (`₹95/₹35/₹12`, **NOT** observed Zomato production savings): `22.49%` base case (`-30%`: `3.96%`, `+30%`: `32.48%`).
- **Policy RAG, Guardrails & Multi-Provider Agent (Phase 2 + Dev-Grounded Fix):**
  - `360`-case eval set (`120` dev + `240` held-out, `0` `order_id` overlap, `49.72%` Hinglish) + `120` adversarial probes (`120/120` blocked offline, `22/22` blocked on real local Ollama `qwen2.5:1.5b`, `₹0` leakage).
  - Multi-provider clients (`deterministic_offline`, local `ollama`, `openai`, `anthropic`, `gemini`) with `allow_fallback=False` eval discipline (`anthropic` HTTP 401, `openai`/`gemini` unset → `NOT_RUN`).
  - **Dev-set-grounded retrieval fix (`orderpulse/rag/retriever.py`):** Aligned default `HybridRetriever.alpha` from `0.7` to measured `best_alpha = 0.5` and added Hinglish/complaint cues (`spill`, `leak`, `leaked`, `pahuncha`, `der`) strictly from `phase2_dev_cases.jsonl` (**never** tuned on held-out `phase2_eval_cases.jsonl`):
    - DEV raw-chat `Recall@3`: `0.5889` → **`0.6083`** (`spillage`: `0.500` → **`0.700`**, `gold_membership`: `0.667` → **`0.700`**).
    - Curated `rag_eval.json` (`60` queries): **`Recall@3 = 0.975`**, **`HitRate@3 = 1.000`**, **`MRR = 0.900`**, **`P95 = 8.96 ms`** (down from `52.9 ms`).
- **Production Reliability (Phase 3 + Completion):**
  - `PostgresLedgerRepository` (`psycopg[binary,pool]`, bounded pool, parameterized `%s` SQL, statement timeouts, `asyncio.to_thread`), SQLite parity retained for local dev.
  - Versioned checksum-verified migrations **`001` → `002` → `003`** (`003_feedback_capture.sql` adds `agent_feedback` table with rating/category `CHECK` constraints).
  - Read-only SQLite importer (`orderpulse db import-sqlite --dry-run`), scoped `(operation_scope, idempotency_key)` leases + canonical request fingerprints, single-transaction ledger/escalation/idempotency/audit/outbox commit, transactional outbox (`orderpulse outbox`) + Redis Streams durable worker (`orderpulse worker`), `LocalRecordingNotificationAdapter` (zero real customer messages sent).
- **Operational Product Flow & Security:**
  - Auth-first FastAPI dependencies (`_require_operator` runs before Pydantic body parsing on `POST /v1/ops/feedback` so unauthenticated callers receive `401`, never `422` schema probes).
  - Operator-authenticated endpoints: `GET /v1/ops/status`, `GET /v1/ops/jobs`, `POST /v1/ops/jobs/{job_id}/retry`, `GET /v1/ops/notifications`, **`GET /v1/ops/audit`** (approval & adjustment history), **`POST/GET /v1/ops/feedback`** (PII-masked feedback capture).
  - All 7 Streamlit dashboard tabs verified via headless `AppTest` (Zone Risk, Live Scorer, Agent Console, Escalation Queue, Ledger & Benchmarks, Phase 2 LLM/Eval Suite, Phase 3 Production Ops with Audit History, Feedback Capture, and real Drift/Shadow panel).
  - `Makefile` fixed (`PYTHON ?= .venv/bin/python` + `PYTHONPATH=.` on `dashboard`).
- **Deployment Readiness & Observability:**
  - Local full stack: [docker-compose.yml](../docker-compose.yml) + [docker-compose.ui.yml](../docker-compose.ui.yml).
  - Hardened staging config: [deploy/docker-compose.staging.yml](../deploy/docker-compose.staging.yml) + [deploy/.env.staging.example](../deploy/.env.staging.example) + [staging_and_release.md](../docs/deployment/staging_and_release.md).
  - Low-cardinality Prometheus metrics (incl. `orderpulse_feedback_submissions_total{category}`), [prometheus_alerts.yml](../ops/prometheus_alerts.yml), [phase3_operations.md](../docs/runbooks/phase3_operations.md), [postgres_migration.md](../docs/migrations/postgres_migration.md).

## 2. Final Verification Results

| Gate | Status | Measured Output |
| :--- | :--- | :--- |
| Ruff lint & format | **PASS** | `All checks passed!`, `81 files already formatted` (`ruff 0.17.7`) |
| Mypy strict (`orderpulse/`) | **PASS** | `Success: no issues found in 66 source files` (`mypy 2.5.0`) |
| Full pytest + coverage (live PG17.12 + Redis 8.12.2) | **PASS** | **`88/88` passed (`0` skipped), `86.89%` coverage** (`>= 80%`) |
| 7-Tab Streamlit `AppTest` + HTML smoke | **PASS** *(browser **BLOCKED**)* | Zero exceptions; all 7 tabs rendered; Chrome remote debugging unavailable |
| Migration `001→002→003` + checksum + SQLite import | **PASS** | Real PostgreSQL `17.12` (host + containerized) |
| Backup & restore (`pg_dump -Fc` / `pg_restore`) | **PASS** | Restored temp DB matched exact totals (`5|305`) & `0` invariant violations |
| Multi-process recovery & HTTP load (`2` APIs + outbox + `2` workers) | **PASS** | Host & containerized (`0%` errors, risk seq P95 `5.31 ms` / offline agent P95 `427.10 ms` / replay P95 `52.96 ms`, drain `0.513 s`); see [docker_runtime_verification.md](docker_runtime_verification.md) |
| Compose validation (base, UI, staging, verify) | **PASS** | All `4` configs valid; staging fails closed on missing required env vars |
| `docker compose up --build` runtime smoke | **VERIFIED** | Full isolated stack (`op-verify-20261227`) built, tested, secret-scanned (`ZERO_CREDENTIAL_LEAKS_IN_LOGS`), and torn down cleanly; see [docker_runtime_verification.md](docker_runtime_verification.md) & [final_verification_checklist.md](final_verification_checklist.md) |

## 3. Honest Remaining Targets, Blockers & Manual Steps

- **Do NOT claim full production launch:** The following remain external/manual actions:
  1. **Cloud staging deployment:** Needs cloud account/project ID, Secret Manager credentials, budget approval (~`\$30–\$100/month`), and approval before publishing.
  2. **Interactive browser walkthrough:** Chrome remote debugging was unavailable on host (`DevToolsActivePort` `ENOENT`); headless `AppTest` + `/_stcore/health` + HTML smoke passed.
  3. **Docker rebuild note for `worker.py` retry fix:** `orderpulse/jobs/worker.py` (`ensure_group()` moved inside retry loop) was added after the 2nd local image rebuild due to tight host disk space (`1.5 GiB` free on `/System/Volumes/Data`); verified via unit regression test + GitHub CI.
  4. **Human review scoring:** `reports/human_review_template.csv` has `36` blank rows (`PENDING_HUMAN_REVIEW`).
  5. **Valid external LLM API key / GPU `8B+` model:** Required to benchmark `openai`/`anthropic`/`gemini` and run the independent non-self LLM judge.
  6. **Real notification provider:** Currently `local_recording` only (zero real customer messages).
  7. **Carried-forward ML/RAG targets:** Phase 1 `MAE 4.0491` (`<= 4.0`) & `PR-AUC 0.4956` (`>= 0.70`, train-only linear promise diagnostic `0.7011`); Phase 2 raw-chat `Recall@3` (`0.6083` dev after fix; curated RAG `0.975`) and `ollama qwen2.5:1.5b` CPU `auto-res 0.1875` / `P95 7.57 s`.
  8. **Distributed rate limiter:** `SlidingWindowRateLimiter` remains in-memory per API replica.
  9. **Local `.venv` & Desktop bind mounts on iCloud:** Use a venv outside `~/Desktop` and avoid host-mounting `~/Desktop/data/policies` into Docker (VirtioFS `Errno 5`).

# OrderPulse — Project Completion Audit

> **Audit Date:** 2026-12-27 · **Base State:** `phase3/production-reliability` (`cef3424`, PR #15 `OPEN`, CI `SUCCESS` on run `52056885770`), branched above `origin/main` `1fa3886` (PR #14 merged). New working branch: **`feat/project-completion`** (PR targets `main` so CI runs automatically; PR #15 commits `50a830f..cef3424` are direct ancestors). Uncommitted user files preserved untouched: `reports/phase2_runs/index.json`, `reports/phase2_runs/20261227T033019Z_deterministic_offline_afecb5.json`, `reports/phase2_runs/20261227T033312Z_ollama_5b1ffe.json`, `data/processed/`, `.agents/`, `.claude/`.

## 1. Implemented & Verified Capabilities (Verified From Repo Files)

| Area | Evidence Verified on Disk | Status |
| :--- | :--- | :--- |
| Real Kaggle data pipeline & provenance | `data/processed/dataset_provenance.json`, `orderpulse/features/pipeline.py` (train-only encoders/imputers/scalers, chronological `train/val/test` splits with zero date overlap, `CHECKOUT_*` vs `LIVE_ORDER_*` partitions, synthetic supporting tables explicitly labeled) | **VERIFIED** |
| Model registry & Phase 1 real-data eval | `artifacts/models/promoted.json` → `v2`; `artifacts/models/v2/*`; `reports/phase1_real_data_evaluation.md`; `reports/business_cost_eval.json` (`22.49%` simulated cost reduction, ₹95/₹35/₹12 disclaimer) | **VERIFIED** |
| Policy RAG & Phase 2 agent/LLM stack | `reports/rag_eval.json` (`Recall@3 = 0.975`, `best_alpha = 0.5`); `eval_sets/phase2_{dev_cases,eval_cases,adversarial}.jsonl` (`0` dev/eval `order_id` overlap); `reports/phase2_agent_evaluation.md`; `reports/adversarial_evaluation.md`; `reports/human_review_template.csv` (`36` blank rows, `PENDING_HUMAN_REVIEW`) | **VERIFIED** |
| Phase 3 PostgreSQL, idempotency, outbox, Redis Streams, observability | `orderpulse/persistence/*` (`001` & `002` migrations, `PostgresLedgerRepository`, `importer.py`), `orderpulse/jobs/*` (`RedisStreamBroker`, `OutboxPublisher`, `JobWorker`, `LocalRecordingNotificationAdapter`), `/v1/health/{live,ready}`, `/v1/ops/{status,jobs,notifications}`, `ops/prometheus_alerts.yml`, `docs/runbooks/phase3_operations.md`, `docker-compose.yml` | **VERIFIED** (PR #15 CI `SUCCESS`) |
| Baseline code quality (pre-edit) | `ruff check`: `0` errors; `ruff format --check`: `81` files formatted; `mypy --strict orderpulse/`: `66` files clean | **VERIFIED** |
| Existing Streamlit `AppTest` smoke tests | `tests/test_evaluation_and_clients.py` & `tests/test_shadow_and_ops.py` exist | **PARTIAL** (did not assert new Phase 2/3 tabs or feedback/audit endpoints) |

## 2. Missing or Defective Capabilities Identified

1. **`Makefile` `dashboard` target quirk (confirmed in user terminal):** Runs `.venv/bin/streamlit run dashboard/app.py` without `PYTHONPATH=.` (and `.venv` inside iCloud-synced `~/Desktop` hit `Errno 60` read timeouts).
2. **`HybridRetriever` default `alpha=0.7` vs `rag_eval.json` `best_alpha=0.5`:** Minor config mismatch between measured optimal alpha (`0.5`) and constructor default (`0.7`); plus raw-chat Hinglish/domain query expansion opportunities (to be investigated strictly on `phase2_dev_cases.jsonl`, **never** tuned on `phase2_eval_cases.jsonl`).
3. **Missing persistent feedback capture workflow (Step 5):** No `agent_feedback` table, migration (`003`), API endpoints (`POST/GET /v1/ops/feedback`), or UI form for reviewer/operator feedback capture suitable for later review.
4. **Missing approval & adjustment history endpoint + drift/shadow panel in Ops tab (Step 5):** `/v1/ops/audit` does not yet exist to expose sanitized `financial_audit_events` (PG) / SQLite ledger & audit history inside the `"Phase 3: Production Ops"` tab, and `reports/drift_report.json` + shadow model status are not surfaced there.
5. **Missing staging deployment config & release/rollback guide (Step 4):** No `deploy/docker-compose.staging.yml`, `deploy/.env.staging.example`, or `docs/deployment/staging_and_release.md`. No authorized staging cloud environment is configured in the repository (zero cloud deployment config files present).
6. **Missing completion reports (Step 8):** `reports/deployment_verification.md` and `reports/project_completion_report.md` do not yet exist.

## 3. Unmet Evaluation Targets (Preserved Honestly — Not Re-Tuned on Held-Out Test)

| Target | Measured | Note |
| :--- | :--- | :--- |
| Phase 1 Delay MAE `<= 4.0 min` | `4.0491 min` (`v2`) | `+0.049 min` above target; LightGBM baseline `3.5651 min` (`-13.58%`) |
| Phase 1 SLA Breach PR-AUC `>= 0.70` / F1 `>= 0.65` | `0.4956` / `0.4156` | Driven by PRD formula offset (`1.103%` breach rate); train-only linear promise diagnostic `0.7011` |
| Phase 1 Cost Sensitivity `-30%` | `3.96%` | Base case `22.49%` meets `>= 20%`, `-30%` misses, `+30%` `32.48%` |
| Phase 2 Raw-Chat `Recall@3 >= 0.90` | `0.6146` offline / `0.6042` Ollama | Curated `rag_queries.jsonl` meets `0.975`; raw chat scores top-3 against multi-clause gold sets |
| Phase 2 `ollama qwen2.5:1.5b` Auto-Res / P95 | `0.1875` / `7,568.78 ms` | CPU 1.5B over-conservative (`₹0` leakage, `100%` compliance) |
| Phase 2 Human Review Tone `>= 4.0/5` | `PENDING_HUMAN_REVIEW` | `36` blank rows — awaiting human reviewer |
| Phase 2 External APIs & Non-Self Judge | `NOT_RUN` | `ANTHROPIC_API_KEY` returned `HTTP 401`; `OPENAI_API_KEY` / `GEMINI_API_KEY` unset |

## 4. External Dependencies & Blockers

- **Local disk:** `4.2 GiB` free on `/` — Docker daemon stopped (`Docker.raw` already consumes space). Avoided pulling container images locally; using Homebrew PostgreSQL `17.12` + Redis `8.12.2` for real service verification.
- **Staging cloud environment:** None configured in repository; will deliver complete staging compose/env/release docs and list exact account, credentials, budget, and approval required.
- **LLM API credentials:** `ANTHROPIC_API_KEY` set but previously rejected (`HTTP 401`); `OPENAI_API_KEY`/`GEMINI_API_KEY` unset. Local Ollama (`127.0.0.1:11434`) is **running**.
- **Human review:** Requires a human annotator to score `reports/human_review_template.csv`.

## 5. Ordered Implementation Checklist

- [x] Step 1 — Audit repo, PRs, artifacts, baseline checks & write `reports/project_completion_audit.md`
- [ ] Step 2 — Check dev-set retrieval gaps (`phase2_dev_cases.jsonl` only); fix `alpha` default & dev-grounded Hinglish terms without touching held-out eval tuning; fix `Makefile` `PYTHONPATH=.`
- [ ] Step 3 — Add migration `003_feedback_capture.sql` (`agent_feedback`), SQLite parity, `POST/GET /v1/ops/feedback` & `GET /v1/ops/audit` + low-cardinality metric
- [ ] Step 4 — Add `deploy/docker-compose.staging.yml`, `deploy/.env.staging.example`, `docs/deployment/staging_and_release.md`
- [ ] Step 5 — Complete `"Phase 3: Production Ops"` dashboard tab (feedback capture, approval/adjustment history, drift & shadow summary) + automated `AppTest` smoke tests
- [ ] Step 6–7 — Re-run real PostgreSQL `17.12` + Redis `8.12.2` integration tests (`001→002→003` upgrade, feedback & audit endpoints, restore drill) + re-run `rag_eval` / `model_eval` / `drift` (without altering `v2` or held-out Phase 2 tuning)
- [ ] Step 8 — Write `reports/deployment_verification.md`, `reports/project_completion_report.md`, update `README.md` & `reports/phase3_production_reliability.md`, run all gates
- [ ] Step 9 — Clean commits, push `feat/project-completion`, open PR to `main`, wait for green CI, leave open

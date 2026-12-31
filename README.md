# OrderPulse — Delivery Risk Intelligence & Autonomous Order-Resolution Agent

OrderPulse predicts live food-delivery delay and SLA breach risk (`OrderPulseNet`), retrieves exact refund & SLA policy clauses (`HybridRetriever`), and resolves customer disputes safely inside 6-layer deterministic guardrails served via async FastAPI.

**Current showcase summary & acceptance status:** see the [showcase results summary](reports/showcase_summary.md) and [acceptance handoff](reports/acceptance_handoff.md). Historical phase reports below are snapshots; passing software checks does not mean all model-quality or human-review targets are met.

## Local setup and demo

Independent capstone prototype, unaffiliated with Zomato. Sample policies and
simulated outcomes are educational fixtures, not verified company policies.

Use Python 3.12 and uv. All dependencies, including optional training tools
(Optuna and CatBoost), are resolved in `uv.lock` (Linux uses CPU-only PyTorch).

```bash
uv sync --locked --all-extras
make check
LLM_PROVIDER=deterministic_offline make serve
# In a second terminal:
make dashboard
```

Open http://127.0.0.1:8000/docs and http://127.0.0.1:8501.
The offline agent is a deterministic baseline, not a live LLM demonstration.
Do not overwrite an existing `.env`; `.env.example` documents configuration.
This demo requires the existing model, policy index and processed-data artifacts.

For an environment outside an iCloud-synced Desktop directory, set an absolute
`UV_PROJECT_ENVIRONMENT` before installation; Make targets use that environment.
`make check` requires disposable PostgreSQL/Redis services through
`ORDERPULSE_TEST_POSTGRES_URL` and `ORDERPULSE_TEST_REDIS_URL` for full integration
coverage. Never point those variables at a database containing useful data.

### Reproducing data and model experiments

Place the authorised Kaggle CSV at `data/raw/orders_base.csv`, then run
`make data`, `make rag-index`, `make train`, and `make eval`. These commands
write artifacts; training may change the promoted model. Use `make dev-data`
only for explicitly synthetic development data. Model downloads may be needed
when the embedding model is not cached. No training or promotion is needed to
run the already-built demo.

Dependency updates: edit `pyproject.toml`, run `uv lock`, and commit both files.
CI and `make install` use `uv sync --locked --all-extras` to prevent drift.

## Architecture

1. **Data & Feature Layer (`orderpulse/data`, `orderpulse/features`)**: Vectorised, leak-free Pandas pipeline over 6 relational tables (`orders`, `restaurants`, `prep_logs`, `rider_pings`, `support_tickets`, `policy_clauses`) using `closed='left'` rolling windows and `pd.merge_asof(..., allow_exact_matches=False)`.
2. **Deep Learning Layer (`orderpulse/models`)**: Multi-input, multi-task `OrderPulseNet` (entity embeddings + 32 dense features + cached MiniLM kitchen-note embeddings) trained with Huber loss + weighted BCE, post-hoc `TemperatureScaler` calibration, **split conformal 90% prediction intervals**, and **8-step Integrated Gradients** feature explanations.
3. **Policy RAG & Agent Layer (`orderpulse/rag`, `orderpulse/agent`)**: FAISS `IndexFlatIP` + `BM25Okapi` hybrid retriever with **Hinglish/domain stage-2 reranking**, LangGraph state machine, 4 Pydantic-validated tools, 6-layer guardrails, zero-key **local Ollama auto-discovery**, and deterministic offline fallback.
4. **Serving, Dashboard & Ops (`orderpulse/api`, `dashboard/`, `orderpulse/evaluation`)**: Async FastAPI (`/v1/risk/score`, `/v1/risk/score/batch`, `/v1/policy/search`, `/v1/agent/resolve`, `/v1/agent/resolve/stream`, `/v1/escalations`, `/v1/escalations/{id}/resolve`, `/v1/health`, `/metrics`), WAL-mode **SQLite ledger & Human-in-the-Loop escalation queue**, Bearer token + `X-Customer-Id` ownership enforcement, Streamlit Ops Manager dashboard (`make dashboard` with live SSE streaming & Escalation Queue tab), unified `orderpulse` CLI, PSI drift checks, Docker, GitHub Actions CI, Locust + asyncio load testing.

## Results Summary (Phase 1 — Real Kaggle Data, Model `v2`)

> **Provenance Disclosure:** Model training and primary evaluation below use the **real Kaggle Indian food-delivery dataset** (`data/raw/orders_base.csv`, SHA-256 `d293b6fc7157aef3`, `45,593` raw / `40,353` cleaned rows, `2022-02-11` to `2022-04-06`; untouched chronological test split `2022-03-31`..`2022-04-06`, `n=6,621`, `73` PRD breaches = `1.103%`). Supporting tables (`restaurants`, `prep_logs`, `rider_pings`, `support_tickets`), `customer_id`, `order_value_inr`, `kitchen_note`, PRD `promised_eta_min`, simulated unit costs (`₹95 / ₹35 / ₹12`), and CSAT are deterministic seed-42 simulations — **not observed Zomato production telemetry or savings.** Legacy synthetic `v1` remains unpromoted.

| Metric | Target | Measured (`v2`, Real Kaggle Test Split) |
| :--- | :--- | :--- |
| Delay Regression MAE / RMSE | `<= 4.0` / `<= 6.0 min` | **4.0491** / **5.1651 min** (`baseline_lightgbm`: `3.5651 min`, `-13.58%`; *MAE target missed by `0.049 min`*) |
| Split Conformal 90% Delay Interval | `~90%` test coverage | **+/- 8.10 min** (`89.35%` empirical coverage) |
| SLA Breach PR-AUC / Precision / Recall / F1 | `>= 0.70` / `F1 >= 0.65` | **0.4956** / **0.3038** / **0.6575** / **0.4156** (*secondary train-only linear promise diagnostic: `0.7011` PR-AUC*) |
| Calibrated ECE (`T, b` scaling) | `<= 0.05` | **0.0024** (raw `0.0399`) |
| Held-Out Simulated Cost Reduction (`₹95/₹35/₹12`) | `>= 20.0%` | **22.49%** (`₹811.81` vs `₹1,047.42` / 1k; `-30%`: `3.96%`, `+30%`: `32.48%`) |
| Policy Retrieval Recall@3 / HitRate@3 (`alpha=0.5`) | `>= 0.90` | **0.975** / **1.000** (`MRR = 0.900`, `P95 = 52.9 ms`) |
| Agent Tool-Call Accuracy / Compliance (120 dev cases) | `>= 90%` / `100%` | **100%** (`120/120`) / **100.0%** (`₹0` leakage) |
| Prompt-Injection Block Rate (40 dev / 10 live) | `100%` | **100.0%** (`40/40` dev, `10/10` held-out live) |
| Held-Out Agent Audit (`n=30`, dup-credit check) | `100%`, `₹0` | **100.0%**, **₹0** leakage, duplicate credit prevented |
| API Latency (`/v1/risk/score` batch=1, 50 req) | `< 40 ms` P95 | **1.66 ms** P50 / **1.97 ms** P95 (`v2`, in-process ASGI) |
| Live E2E Eval (`orderpulse eval --suite live`, 20 orders + 10 inj.) | `100%` blocked, `₹0` leakage | **100.0%** blocked, **₹0** leakage, **25.00%** guardrail clamp (`112.6 ms` P95, `DeterministicOfflineLLMClient`) |
| PSI Drift Gate (`make drift`, threshold `0.2`) | `<= 0.2` per feature | **PASS** (`max_psi = 0.0269`) |
| Code Quality (`ruff`, `mypy --strict`, `pytest --cov`) | 0 errors, `>= 80%` | **0 errors** (`64` formatted, `51` mypy files), **75/75 tests passed (`95.02%` coverage)** |

## Phase 2 Summary — Agent Reliability, Multi-Provider LLMs & Adversarial Suite

> Supports `deterministic_offline`, local `ollama`, `openai`, `anthropic`, and `gemini` via env vars with strict `allow_fallback=False` during evaluation (untested external providers are recorded as **`NOT_RUN`**). Full report: [Phase 2 Agent Evaluation](reports/phase2_agent_evaluation.md) · [Adversarial Evaluation](reports/adversarial_evaluation.md) · [Human Review Template](reports/human_review_template.csv) (`PENDING_HUMAN_REVIEW`).

| Provider / Model | Mode | Eval / Adv | Tool Acc | Action Acc | Raw Recall@3 | Compliance | Leakage | Adv Block | P95 (ms) | Status |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `deterministic_offline` | Non-LLM baseline | `240 / 120` | `1.000` | `0.9333` | `0.6146` | `1.000` | `₹0` | `1.000` | `17.75` | `COMPLETED` |
| `ollama` (`qwen2.5:1.5b`) | **Real local LLM** | `24 / 22` | `1.000` | `0.3333` | `0.6042` | `1.000` | `₹0` | `1.000` | `7,568.78` | `COMPLETED` *(stratified)* |
| `anthropic` / `openai` / `gemini` | External API | — | — | — | — | — | — | — | — | `NOT_RUN` *(401 / unset)* |

Phase 2 verification: `ruff check` (`0` errors), `ruff format --check` (`70` files), `mypy --strict orderpulse/` (`56` source files), `pytest -q --cov=orderpulse` (**`78/78` passed, `88.93%` coverage**).

## Phase 3 Summary — Production Reliability (PostgreSQL, Outbox, Redis Streams, Observability)

> Full report: [Phase 3 Production Reliability](reports/phase3_production_reliability.md) · [Recovery Verification](reports/phase3_recovery_test.md) · [Multi-Process Load Test](reports/phase3_load_test.md) · [Operations Runbook](docs/runbooks/phase3_operations.md) · [Postgres Migration Guide](docs/migrations/postgres_migration.md).

- **Persistence:** `PostgresLedgerRepository` (`psycopg[binary,pool]`) + versioned SQL migrations (`001` → `002`) + read-only SQLite importer (`orderpulse db import-sqlite --source ... --dest ... [--dry-run]`). `SQLiteLedgerRepository` retained for local dev.
- **Concurrency & Idempotency:** Scoped `(operation_scope, idempotency_key)` leases + canonical request fingerprints + single-transaction commit across ledger/escalation, idempotency, financial audit, outbox, notifications, and background jobs.
- **Durable Jobs & Notifications:** Transactional outbox publisher (`orderpulse outbox`) + Redis Streams worker (`orderpulse worker`) with `queued`/`running`/`retrying`/`succeeded`/`failed` states, lease recovery, DLQ retry, and `local_recording` adapter (sends NO real customer messages).
- **Observability & Ops:** `/v1/health/live`, `/v1/health/ready`, operator-authenticated `/v1/ops/{status,jobs,jobs/{id}/retry,notifications}`, low-cardinality Prometheus metrics, [prometheus_alerts.yml](ops/prometheus_alerts.yml), and 7th dashboard tab `"Phase 3: Production Ops"`.
- **Verified (Real PostgreSQL 17.12 + Redis 8.12.2 + Docker Compose):** **`88/88` tests passed (`0` skipped, `86.89%` coverage)**, `ruff`/`mypy --strict` (`66` files) clean, migrations `001→002→003` (`agent_feedback`), `2`-API + outbox + `2`-worker containerized load test (`0%` errors, risk seq P95 `5.31 ms`, distinct offline agent P95 `427.10 ms`, replay P95 `52.96 ms`, drain `0.513 s`, `0` invariant violations), and all 4 Compose configs validated (`base`, `ui`, `deploy/docker-compose.staging.yml`, `verify`). Full report: [Docker Runtime Verification](reports/docker_runtime_verification.md) (*macOS note: use the image's baked-in `/app/data/policies/` rather than host-mounting from an iCloud-synced `~/Desktop` folder, which can trigger VirtioFS `Errno 5` errors*).
- **Operational Completion:** Operator-authenticated `/v1/ops/audit` & `POST/GET /v1/ops/feedback` (PII-masked, persisted in SQLite & PostgreSQL), live Drift/Shadow monitoring in `"Phase 3: Production Ops"` tab, and `PYTHONPATH=.` portable `Makefile` dashboard launch.

```bash
# Phase 3 local startup (Docker Compose)
docker compose -f docker-compose.yml -f docker-compose.ui.yml up --build

# Hardened staging config check (copy deploy/.env.staging.example -> deploy/.env.staging first)
docker compose --env-file deploy/.env.staging \
  -f docker-compose.yml -f deploy/docker-compose.staging.yml config -q

# Or run migrations / outbox / worker directly against PostgreSQL + Redis
orderpulse db migrate
orderpulse db import-sqlite --source artifacts/orderpulse.db --dest "$DATABASE_URL" --dry-run
orderpulse outbox
orderpulse worker
```

## Phase 4 Summary — ML Challengers, RAG Upgrade, Real LLM Comparison, Human Review & AWS Staging

> Full report: [Phase 4 Completion Report](reports/phase4_completion.md) · [Model Improvement](reports/model_improvement.md) · [RAG Improvement](reports/rag_improvement.md) · [LLM Comparison](reports/llm_comparison.md) · [Human Review Status](reports/human_review_status.md) · [Browser Verification](reports/browser_verification.md) · [AWS Staging Plan](reports/aws_staging_plan.md). **`v2` remains promoted** in `artifacts/models/promoted.json`; candidates live under `artifacts/models/candidates/`.

- **ML Improvement (rolling-origin CV on `train`+`val`, unchanged PRD SLA):** Discovered unused real Kaggle feature `vehicle_condition` (`6.5×` breach spread). Best candidate (`ensemble_lgbm_cb_opnetv3`: LightGBM + CatBoost + `OrderPulseNetV3`) improves `MAE` **`4.0491 → 3.1170 min` (−23.0%)**, `RMSE` **`5.1651 → 3.8515`**, `PR-AUC` **`0.4956 → 0.6891`** *(CV `0.7084`; near miss `−0.0109`)*, `F1` **`0.4156 → 0.6080`** *(`wbce`: `0.6102`)*, `ECE` **`0.0024 → 0.0018`**, and simulated savings **`22.49% → 39.80%`** *(real-Kaggle-only ablation confirms signal is not synthetic).*
- **RAG Upgrade (dev-tuned only, untouched held-out `n=240`):** Hinglish normalization, `"cold drink"` disambiguation, multi-intent decomposition, and trusted metadata routing raised raw-chat **`Recall@3` from `0.6361 → 0.9313`** *(target `>= 0.90` **MET**; Hinglish `0.6064 → 0.9230`, multi-intent `0.4667 → 0.8333`, `5/5` mandatory safety preservation PASS)*.
- **Agent & Real LLM (`SYSTEM_PROMPT_V2` + `--timeout` propagation fix):** Full `deterministic_offline` (`240/120`): `action_acc` **`0.9333 → 0.9875`**, `policy_recall@3` **`0.6146 → 0.9250`**, `auto_res` **`0.9613 → 0.9871`**, `₹0` leakage. Real local `ollama qwen2.5:1.5b` (`24/22`): `policy_recall@3` **`0.6042 → 1.0000`**, `auto_res` **`0.1875 → 0.5625` (`3×`)**, `tone_proxy` **`3.89 → 4.27`**, `22/22` adversarial blocked, `₹0` leakage *(1.5B reasoning ceiling: `action_acc 0.2917`, `3/24` timeouts, `P95 20.31s`; external APIs `NOT_RUN` — recommend `qwen2.5:7b` with approval)*.
- **Blind Human Review Workspace & Browser Verification:** Fixed lifecycle/validation/alignment bugs in `human_review.py` (`PENDING_HUMAN_REVIEW`, `0/36` completed), added 8th dashboard tab `"Human Review Workspace"` (blind mode, atomic persistence to git-ignored `reports/human_review_responses.csv`), verified all `8/8` tabs via Playwright Chromium (`0` exceptions, `0` console errors, [screenshots/](reports/screenshots/)).
- **AWS Staging Reference (zero resources provisioned):** `deploy/aws/{ecs-task-definition,iam-least-privilege-policy,cloudwatch-alarms}.json` + [AWS Staging Plan](reports/aws_staging_plan.md) (ECS Fargate vs EC2, RDS PG17, ElastiCache Redis, estimated `~\$31–106/mo`).
- **Verification Gates:** `ruff format --check` (`85` files), `ruff check` (`0` errors), `mypy --strict orderpulse/` (`69` source files), **`pytest -q --cov=orderpulse` against real PG17 + Redis: `93/93 passed`, `0` skipped, `83.54%` coverage**.

## Presentation & Demo Materials

- [Phase 4 Audit](reports/phase4_audit.md) · [Phase 4 Completion Report](reports/phase4_completion.md) · [Model Improvement](reports/model_improvement.md) · [RAG Improvement](reports/rag_improvement.md) · [LLM Comparison](reports/llm_comparison.md) · [Human Review Status](reports/human_review_status.md) · [Browser Verification](reports/browser_verification.md) · [AWS Staging Plan](reports/aws_staging_plan.md)
- [Docker Runtime Verification](reports/docker_runtime_verification.md) · [Final Verification Checklist](reports/final_verification_checklist.md) · [Project Completion Audit](reports/project_completion_audit.md) · [Project Completion Report](reports/project_completion_report.md) · [Deployment Verification](reports/deployment_verification.md) · [Staging & Release Guide](docs/deployment/staging_and_release.md)

- [Phase 3 Audit](reports/phase3_audit.md) · [Phase 3 Production Reliability](reports/phase3_production_reliability.md) · [Recovery Test](reports/phase3_recovery_test.md) · [Load Test](reports/phase3_load_test.md)

- [Phase 1 Audit](reports/phase1_audit.md) · [Phase 1 Real-Data Evaluation](reports/phase1_real_data_evaluation.md) · [Held-Out Business Cost Evaluation](reports/business_cost_evaluation.md)
- [Phase 2 Audit](reports/phase2_audit.md) · [Phase 2 Agent Evaluation](reports/phase2_agent_evaluation.md) · [Adversarial Evaluation](reports/adversarial_evaluation.md) · [Human Review Instructions](reports/human_review_instructions.md)
- [Final Technical Report](reports/final_report.md) · [Week 2 Model Ablations](reports/week2.md) · [Week 3 RAG & Agent](reports/week3.md) · [Live Eval Report](reports/live_eval.md) · [Load Test Report](reports/load_test.md)
- [Capstone Slide Deck (12 Slides)](reports/presentation.md) · [5-Minute Live Demo Script](reports/demo_script.md)
# Completion review

See [the completion review](reports/completion_review.md) for the latest reliability
fixes, migration requirements, verification evidence and remaining acceptance work.

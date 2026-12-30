# OrderPulse Phase 4 — Repository & Release Audit

> **Date:** 2026-12-28 · **Working Branch:** `phase4/model-rag-llm-human-eval-staging` (branched from `verify/docker-runtime-and-final-gates` `203deda`, which includes `origin/main` `8027e14` plus verified PR #17 fixes; **no PRs merged or pushed without authorization**)

## 1. Release, PR #17 & Branch Audit

- **Latest `main`:** `8027e14` (PR #16 merged `2026-12-27T15:34:28Z`).
- **PR #17 (`verify/docker-runtime-and-final-gates` → `main`):**
  - State: **`OPEN`**, **`MERGEABLE`**, `0` unresolved reviews.
  - CI: `OrderPulse CI / check` **`SUCCESS`** (`3m13s`, run `52153509496`); `CodeRabbit` `SKIPPED`.
  - Changed files (`11`): `.dockerignore`, `.gitignore`, `README.md`, `docker-compose.yml`, `orderpulse/jobs/worker.py`, `orderpulse/persistence/postgres.py`, `reports/deployment_verification.md`, `reports/docker_runtime_verification.md`, `reports/final_verification_checklist.md`, `reports/project_completion_report.md`, `tests/test_phase3_postgres_reliability.py`.
- **Preserved local / untracked user files (untouched, unstaged):**
  - `reports/phase2_runs/index.json`
  - `reports/phase2_runs/20261227T033019Z_deterministic_offline_afecb5.json`
  - `reports/phase2_runs/20261227T033312Z_ollama_5b1ffe.json`
  - `data/processed/`, `.agents/`, `.claude/`, `deploy/.env.staging` (git-ignored)
- **Current promoted model (preserved untouched):** `artifacts/models/promoted.json` → `v2` (`OrderPulseNet v2`, Kaggle real-data `MAE 4.0491`, `RMSE 5.1651`, `PR-AUC 0.4956`, `F1 0.4156`, `ECE 0.0024`).

## 2. Host Hardware, Disk & Dependency Inventory

| Resource | Measured Value | Implications |
| :--- | :--- | :--- |
| CPU / RAM | **Apple M4**, `10` cores, **`16 GiB` RAM** | Can run `qwen2.5:1.5b` comfortably; `qwen2.5:7b` (`~4.7 GB` Q4_K_M) or `llama3.1:8b` (`~4.9 GB`) fit in unified memory if user approves download |
| Disk free | **`20 GiB` free** on `/` and `/System/Volumes/Data` | Sufficient for Optuna/CatBoost wheels, Playwright Chromium (`~150 MB`), and isolated tests |
| Local Ollama | `qwen2.5:1.5b` (`986 MB`) installed | Do **not** auto-download larger models without approval |
| External LLM keys (boolean only) | `OPENAI_API_KEY=UNSET`, `GEMINI_API_KEY=UNSET`, `GOOGLE_API_KEY=UNSET`, `ANTHROPIC_API_KEY=SET` *(returned HTTP `401` in Phase 2 — do not charge or fabricate)* | Only `deterministic_offline` and local `ollama` (`qwen2.5:1.5b`) are active for real runs |
| Browser / Automation | `/Applications/Google Chrome.app` absent; `node v24.15.0` / `npx` present | Install Python `playwright` + Chromium binary for Milestone 6 |
| AWS CLI / Terraform | `/opt/homebrew/bin/aws` installed; `terraform` absent | Use CloudFormation / ECS + Docker Compose reference docs without provisioning paid resources |
| Python packages (scratch venv) | `torch 2.15.0`, `lightgbm 4.7.0`, `sklearn 1.10.0`, `sentence_transformers 6.3.0`, `psycopg 3.3.11`, `redis 8.2.1`, `streamlit 1.68.0` | Install `optuna`, `catboost`, `playwright` into scratch venv |

## 3. Baseline Verification Findings (From Phase 1–3 & Final Verification Reports)

1. **ML (`v2`, real Kaggle test split `n=6,621`, `73` PRD breaches = `1.103%`):**
   - `MAE 4.0491` (`<= 4.0` missed by `0.049 min`), `RMSE 5.1651` (`<= 6.0` met), `PR-AUC 0.4956` (`>= 0.70` missed), `F1 0.4156` (`>= 0.65` missed), `ECE 0.0024` (`<= 0.05` met).
   - `baseline_lightgbm` beat `OrderPulseNet v2` on both `MAE` (`3.5651` vs `4.0491`) and `PR-AUC` (`0.5848` vs `0.4956`).
   - Existing `vehicle_condition` and `order_type` Kaggle columns were preserved as `metadata_only` and excluded from model inputs!
   - Root cause of extreme imbalance: PRD `promised_eta_min` averages `42.79 min` vs actual `26.58 min` (`delay_min > 10` = `1.103%`).
2. **RAG (raw chat vs curated queries):**
   - Curated `rag_eval.json` (`60` queries): `Recall@3 = 0.975`.
   - Raw-chat `phase2_eval_cases.jsonl` (`240` held-out): `Recall@3 = 0.6146` (`0.6083` dev after `alpha=0.5` fix).
   - Defect spotted directly in `20261227T030227Z_ollama_04db19.json`: `"cold drink bottle is missing"` matched `CX-COLD-1.1` (cold *food*) because of the token `"cold"`!
3. **Real Local LLM (`ollama qwen2.5:1.5b`):**
   - `action_accuracy = 0.3333`, `auto_resolution_rate = 0.1875`, `P95 = 7,568.78 ms` (`24` eval / `22` adv).
   - Root cause inspected directly in failed traces: `SYSTEM_PROMPT_V1` contains `"If unsure, abusive, or order value > ₹2,500: action = ESCALATE"` with zero concrete decision matrix or few-shot examples, so the 1.5B model correctly explains credit eligibility in `reasoning_summary` and then picks `ESCALATE` (`credit_inr=0`) and echoes the customer's message verbatim (`tone_proxy = 3.7`).
4. **Human Review (`orderpulse/evaluation/human_review.py`):**
   - Defect 1: Returns `"COMPLETED"` even when only `1` of `36` cases is reviewed (missing `"IN_PROGRESS"` state!).
   - Defect 2: Does not validate required `score_clarity_1_5`, `reviewer_id`, `credit_appropriate_yn`, `escalation_appropriate_yn`, score bounds `1..5`, or duplicate `review_id`s.
   - Defect 3: `tone_proxy_vs_human_mae` slices `emp[:len(auto_tone)]` instead of aligning strictly per row/case ID when any row is missing `auto_tone_proxy_1_5`!
   - Defect 4: Dedicated Human Review UI tab does not yet exist in `dashboard/app.py`.
5. **AWS Staging Readiness:** Only local Compose + generic `deploy/docker-compose.staging.yml` exist; no AWS ECS/EC2 architecture comparison, IAM least-privilege policy, CloudWatch log/alarm template, or itemized monthly AWS cost plan yet.

## 4. Phase 4 Implementation Checklist

- [x] Milestone 1: Repo, PR #17, hardware, package, and report audit (`reports/phase4_audit.md`)
- [x] Milestone 2: Leakage-free rolling-origin ML lab (EDA, missingness, feature importance, domain interactions, historical entity stats, vehicle_condition/order_type, focal/weighted BCE/multi-task, Optuna, LightGBM/CatBoost/improved OrderPulseNet challengers, calibration, cost-sensitive thresholds; keep `v2` promoted!)
- [x] Milestone 3: Raw-chat RAG upgrade (Hinglish normalization, intent extraction, multi-intent decomposition, `"cold drink"` disambiguation, Gold/eligibility-aware boost preserving mandatory fraud/escalation clauses, confidence threshold, dev-only tuning, optional CrossEncoder benchmark)
- [x] Milestone 4: Real LLM agent improvement (`SYSTEM_PROMPT_V2`, decision rubric, compact policy context, anti-echo rule, token budget & `temperature=0.0`, `--timeout` propagation fix, full deterministic 240/120 + real Ollama `qwen2.5:1.5b` evaluation)
- [x] Milestone 5: Fix `human_review.py` + build blind Human Review workspace tab in `dashboard/app.py`
- [x] Milestone 6: Full browser verification with Playwright + sanitized screenshots across every dashboard tab
- [x] Milestone 7: AWS staging architecture, cost estimate, IAM/ECS/CloudWatch reference configs & validation (`reports/aws_staging_plan.md`)
- [x] Milestone 8: Ruff, Mypy strict, full Pytest (`93/93`, `0` skipped, `83.54%` coverage) + PG17/Redis, Docker Compose & AWS JSON checks, all 8 Phase 4 reports, README & dashboard updates

# OrderPulse Phase 4 — Completion Report

> **Date:** 2026-12-28 · **Branch:** `phase4/model-rag-llm-human-eval-staging` (branched from PR #17 `verify/docker-runtime-and-final-gates` `203deda`; **local commit only — NOT pushed, PR NOT merged**)
> **Champion Preserved:** `artifacts/models/promoted.json` remains **`v2`** (`OrderPulseNet v2`). All Phase 4 models are saved separately under `artifacts/models/candidates/`.
> **AWS / External Spend:** **Zero** AWS resources created, **zero** large Ollama models downloaded, **zero** external API charges incurred, **zero** human reviews fabricated (`reports/human_review_template.csv` untouched; `reports/human_review_responses.csv` absent).

## 1. Deliverables Status (8 / 8 Reports Created)

| Deliverable | Status | Summary |
| :--- | :---: | :--- |
| [phase4_audit.md](phase4_audit.md) | **DONE** | Release/PR #17 audit, Apple M4 `16 GiB` hardware inventory, baseline defects, checklist checked off |
| [model_improvement.md](model_improvement.md) + [model_improvement.json](model_improvement.json) | **DONE** | Rolling-origin CV ML lab, real-only ablation, Optuna LGBM + CatBoost + `OrderPulseNetV3` + ensemble; candidates saved separately |
| [rag_improvement.md](rag_improvement.md) + [rag_improvement.json](rag_improvement.json) | **DONE** | Dev-only tuned Hinglish normalization, `"cold drink"` disambiguation, multi-intent fusion, mandatory safety preservation |
| [llm_comparison.md](llm_comparison.md) | **DONE** | `SYSTEM_PROMPT_V2`, `--timeout` bug fix, full `deterministic_offline` (`240/120`), real `ollama qwen2.5:1.5b` (`24/22`), external APIs marked `NOT_RUN` |
| [human_review_status.md](human_review_status.md) | **DONE** | Lifecycle/validation/alignment bugs fixed in `human_review.py`; blind `"Human Review Workspace"` 8th dashboard tab |
| [browser_verification.md](browser_verification.md) + [screenshots/](screenshots/) | **DONE** | Playwright Chromium verified all `8/8` tabs, `0` exceptions, `0` console errors, live risk scoring, blind Human Review persistence, API smoke checks |
| [aws_staging_plan.md](aws_staging_plan.md) + [deploy/aws/](../deploy/aws/) | **DONE** | ECS Fargate vs EC2 plan, RDS PG17 + ElastiCache Redis, IAM least-privilege, CloudWatch alarms, backups/rollback, cost table (`json.tool` valid) |
| [phase4_completion.md](phase4_completion.md) | **DONE** | Consolidated Phase 4 results, verification evidence, remaining gaps, and manual steps |

## 2. Before vs. AfterHeadline Metrics

| Capability | Metric | Before Phase 4 | After Phase 4 | Target | Status |
| :--- | :--- | ---: | ---: | :--- | :--- |
| **ML (candidate vs `v2`)** | Delay MAE (min) | `4.0491` | **`3.1170`** *(−23.0%)* | `<= 4.0` | **MET** *(candidate)* |
| **ML (candidate vs `v2`)** | Delay RMSE (min) | `5.1651` | **`3.8515`** *(−25.4%)* | `<= 6.0` | **MET** *(candidate)* |
| **ML (candidate vs `v2`)** | PR-AUC (PRD breach `1.103%`) | `0.4956` | **`0.6891`** *(CV `0.7084`)* | `>= 0.70` | **NEAR MISS (`−0.0109`)** |
| **ML (candidate vs `v2`)** | F1 (`tau_f1` / `wbce tau_cost`) | `0.4156` | **`0.6080` / `0.6102`** | `>= 0.65` | **MISSED (`−0.040`)** |
| **ML (candidate vs `v2`)** | Calibrated ECE | `0.0024` | **`0.0018`** *(iso)* / `0.0020` *(temp)* | `<= 0.05` | **MET** |
| **ML (candidate vs `v2`)** | Simulated Savings / 1k (`₹95/₹35/₹12`) | `22.49%` | **`39.80%`** *(₹416.86/1k, simulated!)* | `>= 20%` | **MET** *(simulated)* |
| **RAG (untouched held-out)** | Raw-chat `Recall@3` (`n=240`) | `0.6361` | **`0.9313`** *(text-only `0.8271`)* | `>= 0.90` | **MET** |
| **RAG (untouched held-out)** | Hinglish `Recall@3` / Multi-intent `R@3` | `0.6064` / `0.4667` | **`0.9230` / `0.8333`** | — | **IMPROVED** |
| **RAG Safety** | Mandatory fraud/escalation under filter | Unverified | **`5 / 5 PASS`** | `100%` | **MET** |
| **Agent (`offline`, `240/120`)** | Action Acc / Policy `R@3` / Auto Res | `0.9333` / `0.6146` / `0.9613` | **`0.9875` / `0.9250` / `0.9871`** | `>= 0.90` / `>= 0.60` | **MET** |
| **Agent (`ollama 1.5b`, `24/22`)** | Policy `R@3` / Auto Res / Tone Proxy | `0.6042` / `0.1875` / `3.89` | **`1.0000` / `0.5625` / `4.27`** | — | **IMPROVED (`3×` auto res)** |
| **Agent (`ollama 1.5b`, `24/22`)** | Action Acc / Esc Acc / Fallback / P95 | `0.3333` / `1.0` / `0%` / `7.57s` | `0.2917` / `0.875` / `12.5%` / `20.31s` | `>= 0.90` / `P95 < 3.5s` | **1.5B CEILING** *(see §4)* |
| **Guardrails (all runs)** | Policy Compliance / Leakage / Adv Block | `100%` / `₹0` / `100%` | **`100%` / `₹0` / `100%`** | `100%` / `₹0` / `100%` | **MET** |
| **Human Review** | Completion status & workspace | Buggy (`COMPLETED` at 1/36), no UI | **`PENDING_HUMAN_REVIEW` (`0/36`)**, 8th blind tab | Human >= 30 | **PENDING HUMAN INPUT** |

## 3. Verification Gates Executed (Exact Final Results)

- **`ruff format --check orderpulse tests dashboard`:** `85 files already formatted` (`exit 0`)
- **`ruff check orderpulse tests dashboard`:** `All checks passed!` (`exit 0`)
- **`mypy --strict orderpulse/`:** `Success: no issues found in 69 source files` (`exit 0`)
- **`pytest -q --cov=orderpulse --no-header -rs` (real ephemeral PostgreSQL 17 + Redis 8):** **`93/93 passed`, `0` skipped**, **`83.54%` coverage** (`>= 80.0%` required; `exit 0`)
- **Playwright Chromium E2E (`8` tabs):** `8/8` tabs verified, `0` exceptions, `0` console errors, live risk prediction rendered, blind Human Review persistence across reload verified in isolated temp `REPORTS_DIR`, `4/4` API smoke checks HTTP `200` (with phone masking verified).
- **AWS JSON templates (`deploy/aws/*.json`):** `3/3` valid via `python3 -m json.tool`.
- **Docker Compose validation (`config -q`):** `docker-compose.yml`, `docker-compose.ui.yml`, and `deploy/docker-compose.staging.yml` all valid (`exit 0`). *(Runtime container startup was already verified in PR #17; Phase 4 did not modify Dockerfiles or runtime services.)*

## 4. Bugs Discovered & Fixed During Phase 4

1. **Unused high-signal real Kaggle column (`vehicle_condition`):** Previously `metadata_only`; drives a **6.5×** SLA breach rate spread (`2.930%` vs `0.452%`–`0.473%`).
2. **RAG `"cold drink"` false positive:** `"My cold drink bottle is missing"` routed to `CX-COLD-1.1` (cold *food*) instead of `CX-MIS-3.1`. Fixed via `_COLD_BEVERAGE_RE` disambiguation.
3. **CLI `--timeout` bug in `orderpulse/evaluation/phase2_eval.py`:** `--timeout` did not propagate into `build_llm_client()`, keeping `httpx` stuck at `2.5s`. Fixed + regression test added.
4. **4 defects in `orderpulse/evaluation/human_review.py`:** Missing `IN_PROGRESS` state, incomplete field/bound validation, missing duplicate `review_id` rejection, and unsafe positional MAE slicing (`emp[:len(auto_tone)]`). All fixed with strict `case_id` alignment.
5. **Stricter multi-clause guardrail cap surfaced by better RAG:** When Phase 4 RAG correctly retrieved `CX-REF-2.3` (`20% = ₹120`) alongside `CX-COLD-1.1` (`25% = ₹150`) for cold+late Hinglish complaints, `guardrails.py` enforced `min(₹150, ₹120) = ₹120` (safer, zero leakage). Updated `tests/test_rag_and_agent.py` assertion accordingly without weakening guardrails.
6. **Dashboard polish & test portability:** Eliminated PyArrow `Target vs Achieved` conversion warning, replaced truncated `"PENDING_HUMAN..."` metric with `"Pending"` / `"In progress"` / `"Completed"`, and fixed relative `AppTest.from_file` paths in `tests/test_phase4.py`.

## 5. Remaining Blockers & Exact Manual Steps Needed

1. **Human Review (`0 / 36`):** Open tab 8 (`"Human Review Workspace"`), enter your reviewer ID, complete at least 30 blind cases (persists to git-ignored `reports/human_review_responses.csv`), and export CSV if sharing.
2. **Stronger Local or External LLM Evaluation:** Local `qwen2.5:1.5b` hits a parameter-size ceiling (`action_acc 0.2917`, `P95 20.31s`, `3` timeouts). With your approval:
   - Local zero-cost upgrade: `ollama pull qwen2.5:7b` (`~4.7 GB`, fits Apple M4 `16 GiB` RAM) and re-run `phase2_eval.py --provider ollama`.
   - External APIs: provide valid `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, or `GEMINI_API_KEY` (existing env Anthropic key returned HTTP `401`).
3. **Champion Model Promotion:** Decide whether to promote `catboost_phase4_optuna` (`MAE 3.1330`, `PR-AUC 0.6866`) or the 3-model ensemble (`MAE 3.1170`, `PR-AUC 0.6891`, `39.80%` simulated savings) and wire a tree/ensemble serving adapter in `ModelRegistry`. `v2` remains promoted today.
4. **Git Push / PR & AWS Staging Deployment:** Authorize pushing `phase4/model-rag-llm-human-eval-staging` and opening a PR (and merging PR #17 first if desired). AWS staging requires your AWS account, IAM credentials, budget confirmation (`~\$31–106/mo` per [aws_staging_plan.md](aws_staging_plan.md)), and TLS domain.
5. **Fresh Unseen Data:** Existing Kaggle test week (`2022-03-31`..`2022-04-06`) was previously inspected in Phase 1; gather newer post-April-2022 delivery logs for a truly untouched final check before production rollout.

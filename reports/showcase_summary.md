# OrderPulse — Showcase Results Summary

> **Disclaimer:** Independent capstone prototype, **not** an official Zomato project and **not** a production approval certificate. Core order labels come from the Kaggle Indian food-delivery dataset (`data/raw/orders_base.csv`, SHA-256 `d293b6fc7157aef3`, `40,353` cleaned rows, `2022-02-11`..`2022-04-06`). Supporting tables (`restaurants`, `prep_logs`, `rider_pings`, `support_tickets`), `order_value_inr`, `kitchen_note`, PRD `promised_eta_min`, unit costs (`₹95 / ₹35 / ₹12`), and CSAT are **deterministic seed-42 simulations**.
>
> Always keep **active served `v2`**, **experimental candidates**, **deterministic offline baseline**, **real local LLM runs**, and **simulated savings** strictly separated.

## Current verification update (2027-01-01)

Historical test metrics below are unchanged: **v2 is still active** and no candidate
was promoted. The new [training-only study](rubric_ml_investigation.md) used three
rolling-origin folds entirely inside train + validation, with no test-week reads.

| Measurement | Before | Verified after |
| --- | --- | --- |
| 7B sampled eval action accuracy, after guardrails | 9/24 (0.3750), 19 real calls + 5 fallbacks | **22/24 (0.9167), all 24 real calls**, no fallback |
| 7B raw model action accuracy | Not recorded | **17/24 (0.7083)**; do not confuse with guarded accuracy |
| 7B P50 / P95, sampled eval | 39,981.49 / 45,905.96 ms, shared laptop | 29,825.82 / 37,560.09 ms; still misses 3,500 ms P95 |
| 7B mandatory escalation accuracy | 7/8 | **6/8**; remains an open quality gap |
| 7B compliance / leakage / adversarial passes | 100% / ₹0 / 22 of 22 | **100% / ₹0 / 22 of 22**, sampled guarded-pipeline evidence |
| Offline rules, full 240 / 120 | 237/240 actions; 120/120 probes | **Unchanged**; compliance 100%, ₹0 leakage; P50/P95 30.96/69.14 ms |
| Genuine saved self-review | 1/36 | **1/36 preserved**, 35 remaining; not independent review |
| Full service-backed tests | Prior handoff: 103 passed, 83.65% coverage | **107 passed, zero skipped, 83.12% coverage**, PostgreSQL 17 + Redis 7 |

The frozen prompt/schema changes were selected on development cases, then evaluated
once on the fixed 24/22 sample. New raw records are linked in
[llm_comparison.md](llm_comparison.md). Development success included one timeout
fallback and is explicitly separated from real-provider results. External APIs
are **NOT_RUN**, with no paid calls. All six guardrail layers are preserved.

Training-only mean PR-AUC / F1: **CatBoost 0.6711 / 0.6346**, LightGBM
0.6384 / 0.5687, OrderPulseNetV3 0.6561 / 0.6213, and selected blend
0.6725 / 0.6075. CatBoost F1 improves from 0.5602 at threshold 0.5 to 0.6346
using inner-block threshold selection; both rubric targets remain unmet on mean
CV results. These values are **not a replacement for historical test metrics**.
No new savings are claimed; ₹95/₹35/₹12 costs and savings remain simulated.

Lock check, Ruff lint/format, and strict mypy passed. The dashboard test harness
loaded eight tabs with no exceptions, genuine 1/36 progress, and blind HR-002.
Review responses and promoted v2 hashes were unchanged; no human scores or video
were generated. Complete the remaining 35 blind reviews and record the real
five-minute walkthrough using [demo_script.md](demo_script.md). Those actions
alone do not erase the ML, latency, escalation, or independent-review limitations.

## 1. Active Model vs. Experimental Candidates (Test Split `2022-03-31`..`2022-04-06`, `n=6,621`, `73` PRD Breaches = `1.103%`)

| Category | Model | Status | MAE (min) | RMSE (min) | PR-AUC | F1 | Calibrated ECE | Sim. Savings / 1k *(not real Zomato savings)* |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **PRD Target** | — | Rubric bar | `<= 4.0` | `<= 6.0` | `>= 0.70` | `>= 0.65` | `<= 0.05` | `>= 20.0%` |
| **Active Served Model** | `OrderPulseNet v2` (`promoted.json`) | **DEPLOYED DEFAULT** | `4.0491` *(missed)* | `5.1651` *(met)* | `0.4956` *(missed)* | `0.4156` *(missed)* | `0.0024` *(met)* | `22.49%` (`₹235.61/1k`, simulated) |
| **Baseline (same v2 feats)** | `lgbm_baseline_v2_feats` | Reference baseline | `3.5651` | `4.4986` | `0.5848` | `0.5370` (`tau_f1`) | `0.0017` *(temp)* | `28.38%` (simulated) |
| **Candidate (NOT served)** | `catboost_phase4_optuna` | Experimental | `3.1330` *(met)* | `3.8604` *(met)* | `0.6866` *(missed)* | `0.5954` (`tau_f1`) | `0.0015` *(iso)* | `38.41%` (simulated) |
| **Candidate (NOT served)** | `orderpulsenet_v3_wbce` | Experimental | `3.2952` *(met)* | `4.1209` *(met)* | `0.6854` *(missed)* | **`0.6102`** (`tau_cost`) | `0.0018` *(temp)* | `38.07%` (simulated) |
| **Candidate (NOT served)** | `ensemble_lgbm_cb_opnetv3` | Experimental (best overall) | **`3.1170`** *(met)* | **`3.8515`** *(met)* | **`0.6891`** *(CV `0.7084`; missed −0.0109)* | `0.6080` (`tau_f1`) | `0.0018` *(iso)* | **`39.80%`** (`₹416.86/1k`, simulated) |

- **Honest limitations:** `v2` omits real Kaggle `vehicle_condition` (`6.5×` breach spread discovered in Phase 4) and loses to LightGBM (`−13.58%`). Neither `v2` nor `OrderPulseNetV3` beats tree baselines, the Kaggle test week was previously inspected in Phase 1 (do not tune repeatedly on it), and candidate classification targets (`PR-AUC ≥ 0.70`, `F1 ≥ 0.65`) remain missed.

## 2. Policy Retrieval (Hybrid FAISS + BM25, `orderpulse/rag/intent.py` + `retriever.py`)

| Benchmark | `n` | Recall@3 | Recall@5 | MRR | Notes |
| :--- | ---: | ---: | ---: | ---: | :--- |
| Untouched held-out raw chat (baseline) | `240` | `0.6361` | `0.6785` | `0.6776` | Pre-Phase 4 |
| **Untouched held-out raw chat (metadata-aware, `alpha=0.7`)** | `240` | **`0.9313`** *(met `>= 0.90`)* | **`0.9417`** | **`0.8986`** | Hinglish `0.9230`, multi-intent `0.8333`, `5/5` mandatory safety filter preservation PASS |
| Curated `rag_queries` (`alpha=0.7`, intent routing) | `60` | `0.9333` *(vs `0.9583`)* | `0.9833` | `0.8042` | Mild tradeoff vs terse keyword queries |

## 3. Agent & LLM Comparison (Same Dataset `phase2-v2.0`, Separate Execution Modes)

| Configuration | Execution Mode | Scope (`eval / adv`) | Tool Acc | Action Acc | Policy `R@3` | Compliance | Leakage | Adv Block | Auto Res | P50 / P95 (ms) | Fallback |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `deterministic_offline` (`V2`) | **Rule-based baseline** | `240 / 120` *(full)* | `1.000` | **`0.9875`** | `0.9250` | `100%` | `₹0` | `120/120` | `0.9871` | `243 / 971` *(note 1)* | `0.0%` |
| `ollama` `qwen2.5:1.5b` (`V2`) | **Real local LLM** *(mixed)* | `24 / 22` *(sampled)* | `1.000` | `0.2917` | `1.0000` | `100%` | `₹0` | `22/22` | `0.5625` | `10,189 / 20,306` | `12.5%` *(3/24)* |
| `ollama` `qwen2.5:7b` (`V2`) | **Real local LLM** *(mixed)* | `24 / 22` *(sampled)* | `1.000` | `0.3750` | `1.0000` | `100%` | `₹0` | `22/22` | `0.8750` | `39,981 / 45,906` | `20.8%` *(5/24)* |
| `openai` / `gemini` / `anthropic` | External API | — | — | — | — | — | — | — | — | — | **`NOT_RUN`** *(unset / HTTP 401)* |

- **Historical V2 finding (`qwen2.5:7b`):** **`12/15` failures** selected `NOTIFY` (`₹0`) when `ISSUE_CREDIT` was expected. The current V3 update above improves guarded action accuracy but still misses escalation and latency gates. Local LLMs remain **experimental**. Full analysis: [llm_comparison.md](llm_comparison.md).

## 4. Human Review, Engineering Quality & Open Gates

- **Human review:** `reports/human_review_template.csv` (`36` cases) — independent reviewer completion is **still pending** (`0/36` external reviews; local workspace tracks self-review progress separately in git-ignored `reports/human_review_responses.csv`). Automated tone proxy scores are **never** substituted for human judgments.
- **Production reliability (PR #17–#19):** PostgreSQL 17 + migrations `001–004` (including operation attempt fencing & worker lease generation checks), Redis Streams workers, transactional outbox, local-recording notification adapter, Prometheus `/metrics`, and Docker Compose staging validation.
- **Verification & details:** See [acceptance_handoff.md](acceptance_handoff.md), [completion_review.md](completion_review.md), [model_improvement.md](model_improvement.md), [rag_improvement.md](rag_improvement.md), [llm_comparison.md](llm_comparison.md), and [browser_verification.md](browser_verification.md).
- **Remaining before production / full rubric:** Finish 35 self-review cases and obtain independent review (`>= 30` cases, `36` for `COMPLETED`); improve raw LLM decisions, mandatory escalation, and `< 3.5s` P95 latency; further training-only ML development + genuinely unseen data; explicit model promotion decision; a real five-minute video; and owner-approved cloud deployment.

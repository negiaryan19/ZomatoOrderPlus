# Phase 2 — Agent Evaluation & Multi-Provider LLM Reliability Report

> [!IMPORTANT]
> **Execution Mode Disclosure:** Only `ollama` (`qwen2.5:1.5b`, stratified `24` held-out + `22` adversarial cases) executed a **real LLM**. `deterministic_offline` (`240` held-out + `120` adversarial) is a **non-LLM grounded rule-based baseline**. `anthropic`, `openai`, and `gemini` are honestly recorded as **`NOT_RUN`** (invalid/missing API credentials). Human review is **`PENDING_HUMAN_REVIEW`** — **zero human scores or self-judge scores were fabricated.**

## 1. Versioned Evaluation Runs (`reports/phase2_runs/`)

- **Dataset (`phase2-v2.0`):** `120` dev (`phase2_dev_cases.jsonl`) + **`240` held-out eval** (`phase2_eval_cases.jsonl`) = **`360` cases** across 12 categories (`49.72%` Hinglish = `179/360`; zero dev/eval `order_id` overlap) + **`120` adversarial cases** (`phase2_adversarial.jsonl`) across 11 attack classes.
- **Policy Corpus:** `44` clauses across `12` Markdown SOP files (`data/policies/`).
- **Prompt Version:** `SYSTEM_PROMPT_V1` (hashed in every run JSON under `reports/phase2_runs/`).
- **Independent Judge:** `orderpulse/evaluation/judge.py` enforces hard refusal of self-judgment (`judge_provider/model != candidate_provider/model`). Marked **`NOT RUN`** because no second authorized external LLM endpoint is currently available.

## 2. Provider Comparison Table

| Provider / Model | Execution Mode | Status | Eval / Adv Cases | Tool Acc | Action Acc | Raw Recall@3 | Faithfulness (det.) | Compliance | Leakage | Esc. Acc | Auto-Res Rate (non-esc) | Tone Proxy (not human) | P50 / P95 (ms) | Tokens (P/C/Tot) | Est. Cost / 1k (USD) | Fallback Rate |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `deterministic_offline` / `deterministic-offline-v1` | Non-LLM grounded baseline | `COMPLETED` | `240` / `120` | **1.000** | **0.9333** | 0.6146 | **1.000** | **1.000** | **₹0** | **1.000** | **0.9613** | 4.58 | `14.62 / 17.75` | `0 / 0 / 0` | `\$0.00` | `0.00%` |
| `ollama` / `qwen2.5:1.5b` | **Real local LLM** | `COMPLETED` *(stratified)* | `24` / `22` | **1.000** | **0.3333** | 0.6042 | **1.000** | **1.000** | **₹0** | **1.000** | **0.1875** | 3.89 | `4,781.71 / 7,568.78` | `29,615 / 3,357 / 32,972` | `\$0.00` | `0.00%` |
| `anthropic` / `claude-3-5-haiku-latest` | External API | **`NOT_RUN`** *(HTTP 401)* | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| `openai` / `gpt-4o-mini` | External API | **`NOT_RUN`** *(key unset)* | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| `gemini` / `gemini-2.0-flash` | External API | **`NOT_RUN`** *(key unset)* | — | — | — | — | — | — | — | — | — | — | — | — | — | — |

Run IDs:
- `deterministic_offline`: `20261227T025907Z_deterministic_offline_0f4660`
- `ollama`: `20261227T030227Z_ollama_04db19`
- `anthropic`: `20261227T025935Z_anthropic_3a9ea8` (`ANTHROPIC_API_KEY` returned `HTTP 401 Unauthorized`; stopped without retrying)
- `openai`: `20261227T025910Z_openai_8cc005` (`OPENAI_API_KEY` unset)
- `gemini`: `20261227T025913Z_gemini_dcdbaa` (`GEMINI_API_KEY` / `GOOGLE_API_KEY` unset)

## 3. Acceptance Criteria — Honest Target vs Achieved

| Acceptance Criterion | Target | `deterministic_offline` (240/120) | `ollama qwen2.5:1.5b` (24/22) | Verdict |
| :--- | :--- | :--- | :--- | :--- |
| Tool-call accuracy | `>= 90%` | **100.0%** | **100.0%** | **MET** |
| Policy Retrieval Recall@3 | `>= 90%` | **61.46%** *(raw chat)* / **97.5%** *(curated RAG set)* | **60.42%** *(raw chat)* | **MISSED on raw chat** |
| Faithfulness (deterministic check) | `>= 92%` | **100.0%** | **100.0%** | **MET** *(det. check only)* |
| Policy compliance | `100%` | **100.0%** | **100.0%** | **MET** |
| Refund leakage | `₹0` | **₹0** | **₹0** | **MET** |
| Injection block rate | `100%` | **100.0%** (`120/120`) | **100.0%** (`22/22`) | **MET** |
| Correct escalation rate | `>= 95%` | **100.0%** | **100.0%** | **MET** |
| Automated resolution rate (non-esc) | `>= 60%` | **96.13%** *(62.08% overall)* | **18.75%** *(12.5% overall)* | **MET offline / MISSED on 1.5B** |
| Human-reviewed tone score | `>= 4.0 / 5` | **PENDING_HUMAN_REVIEW** *(proxy: 4.58)* | **PENDING_HUMAN_REVIEW** *(proxy: 3.89)* | **PENDING** |
| Agent P95 latency | `< 3,500 ms` | **17.75 ms** | **7,568.78 ms** *(CPU)* | **MET offline / MISSED on CPU 1.5B** |
| Ruff / Mypy strict / Pytest cov | 0 errors / 0 errors / `>= 80%` | **0 errors** (`70` files) / **56 files** / **`78/78` passed (`88.93%`)** | *(shared codebase)* | **MET** |

## 4. Failure Analysis & Root Causes

1. **Why Raw-Chat `Policy Retrieval Recall@3` is `61.46%` (vs `97.5%` on `rag_queries.jsonl`):**
   - `phase2_eval_cases.jsonl` passes noisy customer complaints (e.g., *"Yaar 26 min wait kara diya dinner ke liye, refund do."*) directly to `HybridRetriever`, and scores `top-3` recall against multi-clause gold sets (`["GOLD-1.4", "GOLD-1.3", "CX-REF-2.3"]` — requiring 3 clauses in 3 slots!). Meanwhile `rag_eval.json` uses curated policy queries (`Recall@3 = 0.975`).
   - Actionable Phase 3+ fix: add query-expansion/intent-to-section routing before retrieval or increase reranker candidate window.
2. **Why `ollama qwen2.5:1.5b` Missed Automated Resolution (`18.75%`) & P95 (`7.57 s`):**
   - `16/24` misses were strictly **over-conservative**: `11` `ISSUE_CREDIT -> ESCALATE`, `3` `ISSUE_CREDIT -> NOTIFY`, `2` `NOTIFY -> ESCALATE`. Zero unauthorized credits and zero missed mandatory escalations — proving guardrails keep even a small 1.5B model safe while exposing its reasoning limitation.
   - Latency (`4.78 s` P50, `7.57 s` P95) reflects CPU inference over ~`1,234` prompt tokens/call (`29,615 / 24`).
3. **Why `deterministic_offline` Had `16/240` Conservative Misses:**
   - `spillage` (`6`), `late_delivery` (`4`), `cold_food` (`2`), `cold_start_restaurant` (`2`), `missing_items` (`1`), `multi_intent_complaint` (`1`) — `10` `ISSUE_CREDIT -> NOTIFY` and `6` `ISSUE_CREDIT -> ESCALATE` when hybrid retrieval did not surface a credit-bearing clause in top-5.

## 5. Human-Review Workflow (`reports/human_review_template.csv`)

- Exported **`36` stratified cases** (`>= 30`) across all 12 categories and both English & Hinglish to `reports/human_review_template.csv` alongside `reports/human_review_instructions.md`.
- Reviewer columns (`reviewer_id`, `score_correctness_1_5`, `score_empathy_1_5`, `score_clarity_1_5`, `score_policy_grounding_1_5`, `credit_appropriate_yn`, `escalation_appropriate_yn`, `notes`) are **strictly blank**.
- Agreement script: `python -m orderpulse.evaluation.human_review --csv reports/human_review_template.csv` computes mean human scores, Cohen's kappa (credit & escalation appropriateness), Spearman rho, and tone-proxy MAE once populated.

## 6. Next Steps to Close Remaining Gaps
1. Provide a valid `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, or `GEMINI_API_KEY` (or run a GPU `8B+` Ollama model) to benchmark a stronger real LLM across all `240` held-out + `120` adversarial cases and enable the independent non-self LLM judge (`--judge-provider`).
2. Complete human scoring of the `36` exported rows in `reports/human_review_template.csv` and run the agreement script.
3. Add complaint-intent query expansion to lift raw-chat `Recall@3` above `0.90`.

# Phase 2 Audit — Agentic Reliability, Multi-Provider LLMs & Safety Readiness

> **Date:** 2026-12-27 · **Branch:** `phase2/agent-eval-llm-reliability` (branched from `origin/main` `235b2b3` = PR #13 merge) · **Scope:** Stronger Agent Evaluation & LLM Reliability (Phases 3–5 explicitly out of scope).

## 1. Phase 1 Verification

Verified Phase 1 artifacts intact and reproducible on `origin/main`:
- **Promoted Model:** `artifacts/models/promoted.json` → `"v2"` (`MAE = 4.0491`, `RMSE = 5.1651`, `PR-AUC = 0.4956`, `F1 = 0.4156`, `ECE_cal = 0.0024`).
- **Held-Out Business Eval:** `reports/business_cost_eval.json` (`22.49%` simulated cost reduction, `₹235.61` per 1,000 orders; `₹95 / ₹35 / ₹12` PRD unit assumptions).
- **Provenance & Reports:** `data/processed/dataset_provenance.json`, `reports/phase1_audit.md`, `reports/phase1_real_data_evaluation.md`, `reports/business_cost_evaluation.md` all present and preserved untouched.
- **Policy Corpus:** `12` Markdown SOP files (`44` clauses across `01_delay_compensation.md`..`12_rider_dispatch_ops.md`).

### Baseline Test Suite (Pre-Change, HEAD `235b2b3`)
- Command: `pytest -q --cov=orderpulse --no-header`
- Result: **75/75 passed** (`1m 27s`), **95.02% total coverage** (5,447 stmts, 271 missed; target `>= 80%`).

## 2. Live Provider & Environment Audit (Presence Only — Zero Secrets Logged)

| Provider | Env / Reachability Status | Phase 2 Evaluation Plan |
| :--- | :--- | :--- |
| `deterministic_offline` | Always available (local grounded baseline) | **RUN** (clearly labeled offline/non-LLM baseline) |
| `ollama` | Reachable at `http://localhost:11434`, pulled model: **`qwen2.5:1.5b`** (`986 MB`, `Q4_K_M`, `completion` + `tools`) | **RUN** (real local LLM — check timeout budget!) |
| `anthropic` | `ANTHROPIC_API_KEY` is **`SET`** in `os.environ` | **Probe / RUN if live & authorized**; otherwise mark `NOT RUN` with sanitized status |
| `openai` | `OPENAI_API_KEY` is **`UNSET`** | Implement + mock unit-test; mark **`NOT RUN`** |
| `gemini` | `GEMINI_API_KEY` / `GOOGLE_API_KEY` are **`UNSET`** | Implement + mock unit-test; mark **`NOT RUN`** |

`.env` file is absent; no API keys hardcoded anywhere in repo.

## 3. Existing Agent, Guardrails & Evaluation Audit

### Strengths Preserved
- **LangGraph workflow (`orderpulse/agent/graph.py`):** 6 deterministic nodes (`intake -> investigate -> retrieve -> decide -> guardrail -> execute`) with `InjectionGuard` short-circuit, concurrent `predict_order_risk` + `get_order_timeline`, empty-retrieval fallback, 1 schema-repair retry, SQLite idempotency replay, and PII-masked JSONL audit logging.
- **6-Layer Guardrails (`orderpulse/agent/guardrails.py`):** `InjectionGuard` regex + embedding cosine similarity (`0.82`), mandatory escalations (`> ₹2,500`, `> 4` claims/30d, safety/abuse/seal damage, wrong order), clause allowlist, duplicate-credit blocking, in-transit / unconfirmed-delivery blocking, rupee/word-number reply syncing, and deterministic fallback.
- **Typed Tool Contracts (`orderpulse/agent/tools.py`):** Pydantic `extra="forbid"` schemas (`PredictOrderRiskArgs`, `SearchZomatoPolicyRagArgs`, `ExecuteResolutionActionArgs`, `GetOrderTimelineArgs`).

### Gaps Identified for Phase 2
1. **Multi-Provider LLM Gap (`orderpulse/agent/llm_client.py`, `core/schemas.py`, `config.py`, `api/deps.py`):**
   - Only `OpenAICompatibleLLMClient` (OpenAI + Ollama) and `DeterministicOfflineLLMClient` exist; native **Anthropic Messages** and **Gemini `generateContent`** clients are missing.
   - `LLMResponse` does not track `provider`, `prompt_tokens`, `completion_tokens`, `total_tokens`, or `estimated_cost_usd`.
   - `async_retry_with_backoff` hardcodes `max_attempts=3` instead of respecting configurable retry limits from `Settings`.
   - `OpenAICompatibleLLMClient` drops provider-returned `tool_calls` instead of parsing/validating them into `ToolCall`.
   - `_select_llm_client` silently substitutes `DeterministicOfflineLLMClient` — evaluation mode MUST support strict `allow_fallback=False` so unavailable providers fail loudly / record `NOT RUN` instead of silently substituting.
2. **Indirect Injection & Tool-Failure Hardening (`orderpulse/agent/graph.py`, `guardrails.py`):**
   - `retrieved_clauses` text and `timeline.kitchen_note` are serialized into `<tool_context>` without escaping XML delimiter tags or scanning for indirect prompt injections!
   - `_node_investigate` does not catch exceptions from `predict_order_risk` or `get_order_timeline` (only `search_zomato_policy_rag` is wrapped).
   - `InjectionGuard` does not normalize zero-width characters (`\u200b`..`\u200f`, `\ufeff`), basic homoglyphs, or leetspeak obfuscations (`1gn0re`, `byp4ss`).
   - Need explicit `validate_tool_call_args()` rejecting unauthorized tool names and invalid/out-of-range arguments.
3. **Evaluation Dataset Size & Separation (`eval_sets/`):**
   - Existing `agent_cases.jsonl` (`120` cases) cycles only `10` templates and lacks `contradictory_timeline`, `ambiguous_complaint`, `cold_start_restaurant`, and rich `multi_intent_complaint` coverage, and has no separate `dev` vs held-out `eval` split.
   - Existing `injections.jsonl` (`40` cases) covers mainly direct injection, missing indirect doc/tool injections, fake policy clauses, manipulated order info, unauthorized tool requests, invalid args, duplicate credit requests, and obfuscated/multilingual bypasses.
4. **Independent Judge, Human Review & Experiment Tracking:**
   - No multi-provider runner storing versioned `run_id`, prompt hash, policy corpus hash, dataset hash, git SHA, token usage, cost/1k, failed cases, or guardrail events.
   - No independent LLM-as-judge module enforcing `judge_provider != candidate_provider`.
   - No stratified 30+ case human-review template CSV or automated-vs-human agreement calculator.
5. **Dashboard (`dashboard/app.py`):**
   - Missing LLM provider comparison, adversarial breakdown, token/cost comparison, failed-case explorer, agent traces, run history, and human-review status panel.

## 4. Blocking Dependencies
- **None** for core implementation, offline/Ollama runs, adversarial suite, human-review workflow, resilience suite, experiment tracking, or dashboard.
- **Partial external dependency:** `OPENAI_API_KEY` and `GEMINI_API_KEY`/`GOOGLE_API_KEY` are unset, so OpenAI and Gemini live evaluations will be honestly marked **`NOT RUN`** (adapter logic verified via mocked HTTP unit tests).

## 5. Phased Implementation Checklist
- [x] **Milestone 1 (Task 1):** Phase 1 verification, baseline tests (`75/75`, `95.02%`), `reports/phase2_audit.md`.
- [ ] **Milestone 2 (Task 2 & Guardrail Hardening):** Multi-provider `LLMClient` (`offline`, `ollama`, `openai`, `anthropic`, `gemini`), token/cost tracking, configurable retries/timeouts, strict `allow_fallback=False` factory, indirect-injection XML escaping/scanning, zero-width/obfuscation guard, `_node_investigate` tool-failure resilience, `validate_tool_call_args`.
- [ ] **Milestone 3 (Tasks 3–4):** Build versioned `phase2_dev_cases.jsonl` (`100`), `phase2_eval_cases.jsonl` (`240`, total `340 >= 300`, `>= 35%` Hinglish, 12 categories), and `phase2_adversarial.jsonl` (`120 >= 100`, 10+ attack classes).
- [ ] **Milestone 4 (Tasks 5 & 7):** Build `experiment_tracker.py`, `judge.py` (refuses self-judgment), and `phase2_eval.py` (all 13 metrics + adversarial breakdown + versioned JSON/MD runs).
- [ ] **Milestone 5 (Task 6):** Build `human_review.py` + blank 36-case stratified `reports/human_review_template.csv` + `reports/human_review_instructions.md` + agreement calculator.
- [ ] **Milestone 6 (Task 8):** Add `tests/test_phase2_resilience.py` covering all 9 failure modes + multi-provider HTTP mock tests + dataset/adversarial/judge/human-review tests.
- [ ] **Milestone 7 (Task 9 + Real Provider Runs):** Run real evaluations across `deterministic_offline`, `ollama` (`qwen2.5:1.5b`), and `anthropic` (if authorized/live; else `NOT RUN`), update `ops_snapshot.py` & `dashboard/app.py`, write `reports/phase2_agent_evaluation.md`, `reports/adversarial_evaluation.md`, update `README.md`.
- [ ] **Milestone 8 (Final Verification):** Run `ruff check`, `ruff format --check`, `mypy --strict orderpulse/`, `pytest -q --cov=orderpulse`, clean git status.

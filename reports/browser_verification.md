# OrderPulse Phase 4 — Browser Verification Report

> **Date:** 2026-12-28 · **Tool:** Playwright Chromium (`1.66.1`, headless `1440×900`) against isolated FastAPI (`http://127.0.0.1:8031`, temporary SQLite DB, `LLM_PROVIDER=offline`, `orderpulse-net-v2`) and Streamlit (`http://127.0.0.1:8531`, isolated `REPORTS_DIR` copy — zero mutations to `reports/human_review_template.csv` or `reports/human_review_responses.csv`).
> **Disclosure:** Browser checks ran against `DeterministicOfflineLLMClient` and an isolated empty SQLite ledger so no operational data or real customer messages were touched.

## 1. All 8 Dashboard Tabs Verified

| # | Tab | Exceptions | Console Errors | Screenshot | Notes |
| :---: | :--- | :---: | :---: | :--- | :--- |
| 1 | Zone Risk Heatmap | `0` | `0` | [01_zone_risk_heatmap.png](screenshots/01_zone_risk_heatmap.png) | Provenance banner, KPI cards, map, and city filter render cleanly |
| 2 | Live Risk + Conformal Scorer | `0` | `0` | [02_live_risk_scorer.png](screenshots/02_live_risk_scorer.png) | Button click returned live `v2` prediction (`Risk: HIGH · SLA Breach Prob: 97.26% · Predicted Delay: 21.0 min (90% CI: [12.9, 29.1] min)`) *(note: Streamlit renders the result alert below the `900px` inner `<section class="stMain">` scroll fold)* |
| 3 | Guarded Agent Tester | `0` | `0` | [03_agent_console.png](screenshots/03_agent_console.png) | Hinglish presets, message editor, sync & SSE streaming buttons render cleanly |
| 4 | Escalation Queue | `0` | `0` | [04_escalation_queue.png](screenshots/04_escalation_queue.png) | Status filter and queue loader render cleanly |
| 5 | Credit Ledger & Eval Benchmarks | `0` | `0` | [05_ledger_and_benchmarks.png](screenshots/05_ledger_and_benchmarks.png) | Empty tables expected (isolated temp DB); PyArrow `Target vs Achieved` warning eliminated by casting values to `str` |
| 6 | Phase 2: LLM & Eval Suite | `0` | `0` | [06_phase2_llm_eval.png](screenshots/06_phase2_llm_eval.png) | Displays new Phase 4 runs (`20261228T181517Z_ollama_47232b` & `20261228T175613Z_deterministic_offline_ee3e7a`) at top of run table |
| 7 | Phase 3: Production Ops | `0` | `0` | [07_phase3_production_ops.png](screenshots/07_phase3_production_ops.png) | Operator Bearer token input (masked), operator ID, and live telemetry layout render cleanly |
| 8 | Human Review Workspace | `0` | `0` | [08_human_review_workspace.png](screenshots/08_human_review_workspace.png) | Shows `"Pending"` (non-truncated), `"0 / 36"`, `"Canonical status: PENDING_HUMAN_REVIEW"`, blind mode active |

## 2. Interactive & API Smoke Checks

| Check | Result | Evidence |
| :--- | :---: | :--- |
| `tabs_verified` | **`8 / 8`** | All tabs clicked with `0` `stException` widgets |
| `console_errors` | **`0`** | Clean browser console across all interactions |
| `live_risk_score_rendered` | **PASS** | `Risk: HIGH · SLA Breach Prob: 97.26% · Predicted Delay: 21.0 min (90% CI: [12.9, 29.1] min)` |
| `hr_blind_mode_hides_expected` | **PASS** | `Expected action` and `Auto tone proxy` absent before submission |
| `hr_saved_to_disk` | **PASS** | Form submission wrote `human_review_responses.csv` inside isolated temp `REPORTS_DIR` |
| `hr_persisted_after_reload` | **PASS** | Full browser reload preserved `IN_PROGRESS` and `1 / 36` |
| `hr_real_template_untouched` | **PASS** | Repo `reports/human_review_responses.csv` does **not** exist; `human_review_template.csv` remains blank |
| `POST /v1/policy/search` | **PASS** | HTTP `200` (`"khana spill ho gaya"`) |
| `GET /v1/escalations` | **PASS** | HTTP `200` (operator-authenticated) |
| `POST /v1/ops/feedback` | **PASS** | HTTP `200` with phone masked (`"[PHONE]"`) |
| `GET /v1/ops/audit` | **PASS** | HTTP `200` (operator-authenticated) |

## 3. UI & Verification Issues Caught and Fixed

1. **Truncated Human Review status metric:** Shortened card display from `"PENDING_HUMAN..."` to `"Pending"` / `"In progress"` / `"Completed"`, with the canonical enum shown cleanly beneath as `Canonical status: PENDING_HUMAN_REVIEW`.
2. **PyArrow conversion warning on `Target vs Achieved` table:** Cast mixed numeric/`"-13.58%"` string column values explicitly to `str` in [dashboard/app.py](../dashboard/app.py).
3. **Playwright WebSocket reload & BaseWeb radio interaction:** Replaced `wait_until="networkidle"` (hangs on Streamlit's persistent `/_stcore/stream` WebSocket) with `wait_until="domcontentloaded"`, targeted clickable BaseWeb `<label>` wrappers for hidden radio `<input>`s, and tightened tab 2 assertions so they match the live API alert instead of the header subtitle `"Conformal Intervals"`.
4. **Known visual note:** In [02_live_risk_scorer.png](screenshots/02_live_risk_scorer.png), Playwright's `full_page=True` captures only the outer `1440×900` frame because Streamlit scrolls inside `<section class="stMain">`; the live `st.success(...)` prediction card was verified via DOM assertion above.

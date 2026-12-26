# Phase 1 Repository Audit & Real-Data Readiness Report

> **Date:** 2026-12-27 · **Branch:** `phase1/real-data-evaluation` (HEAD `db081ab`, 2 commits ahead of `origin/main` `a1d66ff`) · **Phase Scope:** Real Data Evaluation & Held-Out Business KPI Validation (Phases 2–5 explicitly out of scope).

## 1. Repository Architecture Inventory

The existing codebase preserves a clean modular layout (50 Python modules under `orderpulse/`, 10 pytest modules under `tests/`, Streamlit dashboard in `dashboard/app.py`, unified `orderpulse` CLI):

| Package | Modules | Current Status |
| :--- | :--- | :--- |
| `orderpulse/core` | `decorators.py`, `logging.py`, `protocols.py`, `schemas.py` | Complete (93–100% coverage) |
| `orderpulse/data` | `dev_seed.py`, `enrich.py`, `loaders.py`, `validation.py` | Complete schema pipeline; gaps listed in Section 4 |
| `orderpulse/features` | `geo.py`, `pipeline.py`, `rolling.py`, `temporal.py` | Complete leak-free pipeline; lacks checkout vs live-order partition & provenance JSON |
| `orderpulse/models` | `calibration.py`, `dataset.py`, `network.py`, `registry.py`, `shadow.py`, `trainer.py` | Complete `OrderPulseNet` + baselines + registry; gaps listed in Section 4 |
| `orderpulse/rag` | `chunker.py`, `embedder.py`, `index.py`, `retriever.py` | Complete FAISS + BM25 + Stage-2 Hinglish reranker (44 clauses) |
| `orderpulse/agent` | `graph.py`, `guardrails.py`, `llm_client.py`, `prompts.py`, `state.py`, `storage.py`, `tools.py` | Complete 6-layer guarded LangGraph agent + SQLite WAL ledger |
| `orderpulse/api` | `deps.py`, `main.py`, `schemas.py` | Complete async FastAPI server (contracts preserved) |
| `orderpulse/evaluation` | `agent_eval.py`, `drift.py`, `eval_data_builder.py`, `live_eval.py`, `load_test.py`, `model_eval.py`, `ops_snapshot.py`, `rag_eval.py` | Missing dedicated `business_eval.py` for held-out PRD cost KPIs |
| `dashboard/` | `app.py` | Working Ops dashboard; lacks provenance, splits, baselines, savings & target-vs-achieved |

### Recent Pre-Phase-1 Commits on This Branch
- `855a60a` (`fix: enforce safe order resolution invariants`) — tightened `guardrails.py`, `storage.py`, `tools.py`, `graph.py`, `llm_client.py`, `api/main.py`, `models/registry.py`.
- `db081ab` (`fix: measure real agent execution in evaluations`) — updated `agent_eval.py` to validate real `tool_calls`, `clause_grounding_rate`, `tone_proxy_score`, and `scenario_cost_reduction_pct`, and updated `load_test.py` to use distinct order/customer pairs.

## 2. Baseline Test Suite (Pre-Change, HEAD `db081ab`)

Command run via clean scratch venv (`pytest -q --cov=orderpulse --no-header`):
- **Result:** **69 passed, 1 failed** out of 70 tests (`17m 28s` under heavy host memory/CPU pressure, load avg `~190`, `15G/15G` RAM used by external host apps).
- **Total Coverage:** **96.68%** (5,091 statements, 168 missed; target `>= 80%`).
- **Single Failure:** `tests/test_evaluation_and_clients.py::test_ollama_auto_discovery_and_ops_snapshot_and_dashboard` — `RuntimeError: AppTest script run timed out after 20(s)` inside Streamlit `LocalScriptRunner` due to host load contention (all assertions prior to `AppTest.run(timeout=20)` passed).
- **Note:** One non-fatal `CoverageWarning` (`Errno 60` timeout reading `orderpulse/evaluation/rag_eval.py` on iCloud-backed Desktop).

## 3. Real Kaggle Dataset Profile (`data/raw/orders_base.csv`)

Verified present on disk (`7,772,212` bytes, modified `Dec 27 00:55`, CRLF line endings):
- **SHA-256:** `d293b6fc7157aef30fb34301216a3432ec895d407ce2ea9edddf942b416cdde1`
- **Shape:** `45,593` raw rows × `20` columns (`ID` unique: `45,593`, `Delivery_person_ID` unique: `1,320`).
- **Date Range:** `2022-02-11` to `2022-04-06` (`44` unique calendar dates, zero malformed dates).
- **Formatting Quirks & Raw Nulls:**
  - Trailing whitespace on `ID`, `Delivery_person_ID`, `Road_traffic_density`, `Type_of_order`, `Type_of_vehicle`, `Festival`, `City`.
  - Prefixes: `"conditions "` on `Weatherconditions`, `"(min) "` on `Time_taken(min)`.
  - Typo: `"Metropolitian"` in `City` (`34,093` rows).
  - Null counts in raw CSV: `Delivery_person_Age` (`1,854`), `Delivery_person_Ratings` (`1,908`), `Time_Orderd` (`1,731`), `Time_Order_picked` (`0`), `Weatherconditions` (`616` as `"conditions NaN"`), `Road_traffic_density` (`601`), `multiple_deliveries` (`993`), `Festival` (`228`), `City` (`1,200`).
  - Midnight rollovers (`picked < placed`): `831` rows.
  - Invalid `(0.0, 0.0)` / out-of-bbox coordinates: `3,640` rows dropped; negative restaurant coords inside India bbox repaired via `abs()` (`431` lat, `162` lon).
- **Target Label (`Time_taken(min)`):** `0` missing; `min=10`, `Q1=19`, `median=26`, `Q3=32`, `max=54`, `mean=26.29` raw (`26.31` cleaned), `std=9.38` raw (`9.37` cleaned).
- **Cleaned Rows Through Existing Pipeline:** **`40,353`** (`45,593 - 3,640` invalid coords `- 1,600` remaining missing `Time_Orderd`).

### Critical Finding: PRD `promised_eta_min` Formula vs Real Kaggle Delivery Times
On real Kaggle data:
- PRD formula `promised_eta_min = clip(round(8 + 2.6 * distance_km + city_base), 20, 55)` has **`mean = 41.50 min`** (`std = 11.26`).
- Real Kaggle `actual_delivery_min` has **`mean = 26.31 min`** (`std = 9.37`, `max = 54`).
- Resulting `delay_min = actual_delivery_min - promised_eta_min` has **`mean = -15.19 min`** (`std = 12.03`), leaving **`sla_breach (delay_min > 10)` = `1.30%`** overall (`train`: `1.29%`, `val`: `1.59%`, `test`: `1.10%`).
- **Implication:** Exact PRD target definitions are preserved honestly as the **primary evaluation** (never warped to hit metrics). A clearly labeled **secondary diagnostic sensitivity** (actual delivery-time regression & train-calibrated SLA promise sensitivity) will be reported alongside to explain class-imbalance impact on PR-AUC and `₹95 / ₹35 / ₹12` cost savings.

### Real vs Synthetic Data Provenance Inventory
- **Kaggle Original Fields:** `ID` (`source_id`), `Delivery_person_ID` (`rider_id`), `Delivery_person_Age` (`rider_age`), `Delivery_person_Ratings` (`rider_rating`), `Restaurant_latitude/longitude`, `Delivery_location_latitude/longitude`, `Order_Date`, `Time_Orderd`, `Time_Order_picked`, `Weatherconditions` (`weather`), `Road_traffic_density` (`traffic_density`), `Vehicle_condition` *(currently dropped — to be preserved)*, `Type_of_order` *(currently dropped — to be preserved)*, `Type_of_vehicle` (`vehicle_type`), `multiple_deliveries`, `Festival` (`is_festival`), `Time_taken(min)` (`actual_delivery_min`).
- **Deterministic Derived Fields:** `city` (nearest Indian city center), `zone_id` (per-city lat/lon grid), `restaurant_id` (rounded coord hash), `order_id`, `distance_km` (Haversine), `promised_eta_min` (PRD formula), `delay_min`, `sla_breach`, temporal flags (11 cyclical/meal/match cols), `kitchen_load_30m`, `zone_density_60m`, `kitchen_utilization_ratio`, `traffic_ord`, `is_stormy_or_fog`, interaction terms.
- **Synthetic Supporting Tables & Outcomes (Seed 42 — NOT Real Zomato Production Data):** `customer_id`, `restaurants` (`cuisine_primary`, `avg_prep_time_min`, `kitchen_capacity`, `rating`, `is_cloud_kitchen`), `order_value_inr`, `prep_logs` (`accepted_at`, `food_ready_at`, `kitchen_note`), `rider_pings` (and derived `rider_rolling_speed_kmph`), `support_tickets` (`is_gold_member`, `created_at`, `message`, `intent`, `resolution`, `credit_inr`, `csat`, and derived `refund_claimed` / `refund_count_30d`), plus PRD cost assumptions (`₹95 / ₹35 / ₹12`).

## 4. Technical Gaps Identified

1. **Stale Synthetic Outputs:** `data/processed/*`, `artifacts/models/v1/*`, and `reports/*` are still from the prior synthetic `dev_seed` run (`Dec 20`).
2. **`orderpulse/data/loaders.py` Bugs & Omissions:**
   - `"conditions NaN"` becomes literal `"NaN"` after `str.replace(r"^conditions\s+", "")` instead of `pd.NA` (must clean `"NaN"` after stripping prefix).
   - Drops original Kaggle columns `Vehicle_condition` and `Type_of_order`.
   - `pd.to_datetime(..., format="mixed")` is unnecessarily slow vs explicit `%d-%m-%Y %H:%M:%S` with `mixed` fallback.
3. **Checkout vs Live-Order Feature Separation (`orderpulse/features/pipeline.py`):**
   - `kitchen_note` is generated from `picked_up_at - accepted_at` (post-acceptance live-order telemetry, not checkout-time), and rider-assignment fields (`rider_id`, `rider_age`, `rider_rating`, `vehicle_type`, `multiple_deliveries`, `rider_rolling_speed_kmph`, `batch_x_distance`) are live-order fields. Need explicit `CHECKOUT_*`, `LIVE_ORDER_*`, `FORBIDDEN_POST_OUTCOME_COLS`, `FEATURE_PROVENANCE`, and `dataset_provenance.json`.
4. **Model Training & Evaluation Gaps (`orderpulse/models/trainer.py`, `orderpulse/evaluation/model_eval.py`):**
   - Missing `precision` and `recall` metrics across baselines, sweeps, and promoted model.
   - Missing performance slices by `weather`, `traffic_density`, `city_type`, and `is_festival`.
   - `_train_tabular_baselines` uses hardcoded threshold `0.5` instead of validation-selected `tau*` (unfair comparison).
   - Missing `ablation_checkout_only` run quantifying live-order + kitchen-note lift.
   - Need train-only calibrated SLA diagnostic sensitivity (strictly separate from primary PRD metrics).
5. **Missing Held-Out Business Evaluation Module:** No `orderpulse/evaluation/business_eval.py` computing proactive notification rate, false notification rate, policy compliance, refund leakage, correct escalation rate, and `±30%` reactive sensitivity strictly on untouched held-out `test` orders (`reports/business_cost_eval.json` & `reports/business_cost_evaluation.md`).
6. **Hardcoded Synthetic Provenance in `agent_eval.py`:** `agent_eval.py` overwrites `reports/final_report.md` with hardcoded `"synthetic dev dataset"` prose.
7. **Dashboard Gaps (`dashboard/app.py`):** Missing dataset provenance banner, train/val/test date ranges, promoted model version badge, precision/recall, baseline comparison table, business cost savings card, and Target vs Achieved table.

## 5. Phased Implementation Checklist

- [x] **Milestone 1 (Task 1):** Repository audit, Kaggle CSV profiling, baseline pytest run, `reports/phase1_audit.md`.
- [ ] **Milestone 2 (Tasks 2–3):** Real data loader fixes (`conditions NaN`, fast timestamp parse, preserve `vehicle_condition`/`order_type`), checkout vs live-order partition, `FEATURE_PROVENANCE`, `dataset_provenance.json`, leakage tests, execute `run_data_pipeline()` on real Kaggle CSV.
- [ ] **Milestone 3 (Task 4):** Update `trainer.py` & `model_eval.py` (val-tuned baseline thresholds, precision/recall, slices, `ablation_checkout_only`, secondary diagnostic), retrain `OrderPulseNet` on real Kaggle data, promote real-data model `v2` (preserving legacy `v1` unpromoted or cleanly marked), generate plots & `reports/week2.md`.
- [ ] **Milestone 4 (Task 5):** Add `orderpulse/evaluation/business_eval.py` + unit tests; run held-out test business simulation (`₹95 / ₹35 / ₹12` + `±30%`) & duplicate-credit/guardrail checks; write `reports/business_cost_evaluation.md`.
- [ ] **Milestone 5 (Tasks 6–7):** Fix `agent_eval.py` dynamic provenance note; rerun `rag_eval`, `agent_eval`, `live_eval`, `drift`, and measure CPU API `/v1/risk/score` latency.
- [ ] **Milestone 6 (Task 8):** Update `ops_snapshot.py`, `dashboard/app.py`, `reports/phase1_real_data_evaluation.md`, and `README.md`.
- [ ] **Milestone 7 (Task 9):** Run full verification (`ruff`, `mypy --strict`, `pytest --cov`, integration/smoke checks), clean status, final honest summary.

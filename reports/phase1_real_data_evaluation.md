# Phase 1 — Real Data Evaluation Report (`data/raw/orders_base.csv`)

> [!IMPORTANT]
> **Provenance & Honesty Disclosure:** Model training and primary evaluation ran on the **real Kaggle Indian food-delivery dataset** (`data/raw/orders_base.csv`, SHA-256 `d293b6fc7157aef30fb34301216a3432ec895d407ce2ea9edddf942b416cdde1`, `45,593` raw / `40,353` cleaned rows, `2022-02-11` to `2022-04-06`). Supporting tables (`restaurants`, `prep_logs`, `rider_pings`, `support_tickets`), `customer_id`, `order_value_inr`, `kitchen_note`, PRD `promised_eta_min`, simulated unit costs (`₹95 / ₹35 / ₹12`), and CSAT assumptions are **deterministic seed-42 simulations — NOT observed Zomato production telemetry or savings.**

## 1. Executive Target vs Achieved Summary (`OrderPulseNet v2`)

| Metric | Phase 1 Target | Achieved (Untouched Test Split) | Status |
| :--- | :--- | :--- | :--- |
| Delay Regression MAE | `<= 4.0 min` | **`4.0491 min`** (`+0.049 min` above target) | **MISSED** |
| Delay Regression RMSE | `<= 6.0 min` (PRD) | **`5.1651 min`** | **MET** |
| SLA Breach PR-AUC (`delay_min > 10`) | `>= 0.70` | **`0.4956`** (`1.103%` base rate, `73/6,621`) | **MISSED** |
| Precision / Recall / F1 (`val` `tau* = 0.13`) | Diagnostic / `F1 >= 0.65` | **`0.3038` / `0.6575` / `0.4156`** | **MISSED (F1)** |
| Calibrated ECE (`T, b` scaling on `val`) | `<= 0.05` | **`0.0024`** (raw `0.0399`) | **MET** |
| MAE Improvement vs Best Baseline (`baseline_lightgbm` `3.5651`) | `>= 8.0%` lower | **`-13.58%`** (`+0.484 min` higher than LightGBM) | **MISSED** |
| Split Conformal 90% Interval | `~90%` coverage | **`±8.10 min`** (`89.35%` empirical test coverage) | **MET** |
| Held-Out Simulated Cost Reduction (`₹95/₹35/₹12`) | `>= 20.0%` | **`22.49%`** (`₹811.81` vs `₹1,047.42` / 1k) | **MET** *(base case only; `-30%`: `3.96%`, `+30%`: `32.48%`)* |
| Policy Retrieval Recall@3 / HitRate@3 (`alpha=0.5`) | `>= 0.90` | **`0.975` / `1.000`** (`MRR = 0.900`) | **MET** |
| Agent Tool-Call Accuracy / Compliance (120 dev cases) | `>= 0.90` / `100%` | **`100.0%` / `100.0%`** (`₹0` leakage) | **MET** |
| Prompt-Injection Block Rate (40 dev / 10 live) | `100%` | **`100.0%`** (`40/40` dev, `10/10` held-out live) | **MET** |
| Held-Out Agent Audit (`n=30`, dup-credit check) | `100%`, `₹0` | **`100.0%`**, **`₹0`**, duplicate credit prevented | **MET** |
| PSI Drift Gate (train vs test, threshold `0.2`) | `<= 0.20` | **`PASS`** (`max_psi = 0.0269`) | **MET** |
| API `/v1/risk/score` Latency (batch=1 CPU, 50 req) | `< 40 ms` P95 | **`1.66 ms` P50 / `1.97 ms` P95** | **MET** |

*Note: Per Phase 1 execution rules, hyperparameters were NOT re-tuned against test data to chase targets. Legacy synthetic `v1` remains unpromoted inside `artifacts/models/v1/`; `artifacts/models/promoted.json` points to real-data `v2`.*

## 2. Dataset Cleaning Profile & Chronological Splits

- **Cleaning (`orderpulse/data/loaders.py`):** `45,593` raw rows → `3,640` invalid coords dropped → `1,600` missing `Time_Orderd` dropped → **`40,353` cleaned rows** (`762` midnight rollovers fixed on valid-coord rows; `"conditions NaN"` normalized prior to imputation; `vehicle_condition` and `order_type` preserved).
- **Post-filter missingness prior to defaults:** `rider_age: 200`, `rider_rating: 244`, `weather: 0`, `traffic_density: 0`, `city_type: 1,059`, `vehicle_type: 0`, `multiple_deliveries: 855`, `festival: 206`, `vehicle_condition: 0`, `order_type: 0`.
- **Pipeline Runtime & Memory:** **`4.34 s`** total; **`66.56%`** memory reduction (`45.82 MB` naive → `15.32 MB` optimized).
- **Original Label (`Time_taken(min)`):** `mean = 26.3126`, `std = 9.3714`, `min = 10`, `Q1 = 19`, `median = 26`, `Q3 = 32`, `max = 54`.

| Split | Rows | Share | Date Range (IST) | Unique Days | PRD Breaches | Breach Rate | Mean Actual | Mean Promised | Mean Delay |
| :--- | ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `train` | 27,995 | 69.38% | `2022-02-11`..`2022-03-24` | 31 | 361 | 1.290% | 26.255 | 41.187 | -14.932 |
| `val` | 5,737 | 14.22% | `2022-03-25`..`2022-03-30` | 6 | 91 | 1.586% | 26.281 | 41.522 | -15.241 |
| `test` | 6,621 | 16.41% | `2022-03-31`..`2022-04-06` | 7 | 73 | 1.103% | 26.584 | 42.792 | -16.208 |

Zero calendar-date overlap verified programmatically by `validate_no_feature_leakage()`.

## 3. Baseline Comparison, Loss Sweeps & Ablations

All tabular baselines and neural sweep runs calibrate probability temperature and select decision threshold `tau*` on **`val` only**, then evaluate once on untouched **`test`**.

| Run | MAE | RMSE | PR-AUC | Precision | Recall | F1 | ECE (cal) | ECE (raw) | `tau*` | Stormy/Fest MAE |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline_linear_logistic` | 5.0700 | 6.4120 | 0.4321 | 0.4231 | 0.4521 | 0.4371 | 0.0031 | 0.0832 | 0.27 | 4.8256 |
| **`baseline_lightgbm`** | **3.5651** | **4.4986** | **0.5848** | 0.3202 | **0.7808** | 0.4542 | 0.0017 | 0.0103 | 0.09 | **3.4146** |
| `mse_loss` | 4.1716 | 5.2822 | 0.4886 | 0.3185 | 0.6849 | 0.4348 | 0.0013 | 0.0624 | 0.13 | 4.0219 |
| `huber_d2` | 4.3374 | 5.4844 | 0.4619 | 0.3007 | 0.6301 | 0.4071 | 0.0019 | 0.0506 | 0.13 | 4.1908 |
| `huber_d5` (10 ep) | 4.2034 | 5.3235 | 0.4913 | 0.3462 | 0.6164 | 0.4433 | 0.0017 | 0.0582 | 0.18 | 4.0506 |
| `huber_d8` | 4.1356 | 5.2444 | 0.4921 | 0.3680 | 0.6301 | 0.4646 | 0.0027 | 0.0503 | 0.18 | 3.9925 |
| `huber_d12` | 4.1466 | 5.2425 | 0.5075 | 0.3106 | 0.6849 | 0.4274 | 0.0022 | 0.0504 | 0.12 | 4.0060 |
| `pw_1.0` | 4.1258 | 5.2595 | 0.3930 | 0.3558 | 0.5068 | 0.4181 | 0.0020 | 0.0025 | 0.23 | 3.9631 |
| `pw_half` | 4.1340 | 5.2495 | 0.4902 | 0.3265 | 0.6575 | 0.4364 | 0.0016 | 0.0408 | 0.15 | 3.9837 |
| `lcls_2.0` | 4.1342 | 5.2567 | 0.4982 | 0.3267 | 0.6712 | 0.4395 | 0.0017 | 0.0612 | 0.14 | 3.9935 |
| `lcls_8.0` | 4.2620 | 5.3866 | 0.4820 | 0.4211 | 0.5479 | **0.4762** | 0.0013 | 0.0519 | 0.23 | 4.1166 |
| `ablation_no_text` | 4.2114 | 5.3454 | 0.4705 | 0.3285 | 0.6164 | 0.4286 | 0.0023 | 0.0587 | 0.17 | 4.0590 |
| `ablation_onehot_entities` | 4.0175 | 5.1203 | 0.5331 | 0.3376 | 0.7260 | 0.4609 | 0.0018 | 0.0560 | 0.14 | 3.7924 |
| `ablation_checkout_only` | 5.4475 | 6.9383 | 0.2825 | 0.2033 | 0.5068 | 0.2902 | 0.0029 | 0.0858 | 0.15 | 5.2035 |
| **Promoted `v2` (20 ep)** | 4.0491 | 5.1651 | 0.4956 | 0.3038 | 0.6575 | 0.4156 | 0.0024 | 0.0399 | 0.13 | 3.9044 |

## 4. Probable Causes of Missed Targets & Secondary Diagnostic Sensitivity

1. **PRD `promised_eta_min` Offset Drives Extreme Imbalance (`PR-AUC = 0.4956`, `F1 = 0.4156`):**
   - Exact PRD promise formula `clip(round(8 + 2.6 * distance_km + city_base), 20, 55)` predicts `mean = 42.792 min` on test vs real `Time_taken(min)` `mean = 26.584 min` (`delay_min` `mean = -16.208 min`; `delay_min > 0` = `7.914%`; `delay_min > 10` = `1.103%`).
   - **Secondary Diagnostic (Train-Only Linear Promise — NOT Primary):** Fitting `actual_delivery_min ~ distance_km` on **`train` only** yields `21.0531 + 0.5434 * distance_km` (slope is `0.54 min/km` vs PRD's `2.6 min/km`). Evaluating the **exact same `v2` predictions** against that calibrated promise (`14.62%` breach rate) raises ranking PR-AUC from **`0.4956` → `0.7011`**.
2. **Why `baseline_lightgbm` Beat `OrderPulseNet v2` (`3.5651` vs `4.0491 min` MAE):**
   - On real Kaggle tabular data, high-cardinality trainable entity embeddings (`rider_id`: `1,320` IDs; `restaurant_id`: `363` IDs) slightly overfit across only `31` training days — confirmed by `ablation_onehot_entities` beating full embeddings (`MAE = 4.0175`, `PR-AUC = 0.5331`).
   - `natural_pos_weight ≈ 76.5×` on only `361` positive train breaches forces large gradient variance through the shared trunk, mildly degrading the regression head (`MAE`) compared to LightGBM's separate regression and classification trees.
3. **Checkout-Time vs Live-Order Lift:**
   - Masking live-order features (`multiple_deliveries`, `rider_age`, `rider_rating`, `rider_rolling_speed_kmph`, `batch_x_distance`, `rider_id`, `vehicle_type`) + post-acceptance `kitchen_note` drops MAE from **`4.0491` → `5.4475 min`** (`+1.40 min`) and PR-AUC from **`0.4956` → `0.2825`**.

## 5. Held-Out Test Slices (`OrderPulseNet v2`)

### Weather
| Weather | n | MAE | RMSE | Breaches | Rate | PR-AUC | Precision | Recall | F1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cloudy | 1,071 | 3.7195 | 4.6529 | 3 | 0.280% | 0.5317 | 0.1500 | 1.0000 | 0.2609 |
| Fog | 1,146 | 3.9285 | 4.9430 | 5 | 0.436% | 0.2470 | 0.2105 | 0.8000 | 0.3333 |
| Sandstorms | 1,116 | 4.1348 | 5.3511 | 18 | 1.613% | 0.4882 | 0.2941 | 0.5556 | 0.3846 |
| Stormy | 1,077 | 3.9124 | 4.9179 | 13 | 1.207% | 0.3427 | 0.2800 | 0.5385 | 0.3684 |
| Sunny | 1,063 | 4.2548 | 5.4839 | 18 | 1.693% | 0.7724 | 0.5385 | 0.7778 | 0.6364 |
| Windy | 1,148 | 4.3317 | 5.5594 | 16 | 1.394% | 0.4065 | 0.2941 | 0.6250 | 0.4000 |

### Traffic Density
| Traffic | n | MAE | RMSE | Breaches | Rate | PR-AUC | Precision | Recall | F1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| High | 606 | 4.5252 | 5.9626 | 49 | 8.086% | 0.5463 | 0.2910 | 0.7959 | 0.4262 |
| Jam | 2,112 | 4.4423 | 5.6454 | 17 | 0.805% | 0.5850 | 0.5625 | 0.5294 | 0.5455 |
| Low | 2,233 | 3.5330 | 4.3837 | 7 | 0.313% | 0.1441 | 0.0000 | 0.0000 | 0.0000 |
| Medium | 1,670 | 4.0693 | 5.1835 | 0 | 0.000% | N/A | 0.0000 | 0.0000 | 0.0000 |

### City Type & Festival
| Slice | n | MAE | RMSE | Breaches | Rate | PR-AUC | Precision | Recall | F1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Metropolitan | 5,181 | 4.0502 | 5.1854 | 57 | 1.100% | 0.4366 | 0.2721 | 0.6491 | 0.3834 |
| Urban | 1,412 | 4.0543 | 5.1056 | 13 | 0.921% | 0.7198 | 0.4706 | 0.6154 | 0.5333 |
| Semi-Urban | 28 | 3.5955 | 4.3187 | 3 | 10.714% | 1.0000 | 0.6000 | 1.0000 | 0.7500 |
| `is_festival = False` | 6,484 | 4.0658 | 5.1846 | 65 | 1.002% | 0.4378 | 0.2703 | 0.6154 | 0.3756 |
| `is_festival = True` | 137 | 3.2591 | 4.1414 | 8 | 5.839% | 0.8553 | 0.8000 | 1.0000 | 0.8889 |

*(Note: `Semi-Urban` has only `n=28` rows and `3` breaches in the test week — interpret cautiously.)*

## 6. RAG, Agent, Drift & Serving Performance

- **RAG (`reports/rag_eval.json`, 60 queries):** `alpha=0.5`, `Recall@3 = 0.975`, `HitRate@3 = 1.0`, `MRR = 0.900`, `P95 = 52.9 ms` (elevated by host CPU load avg `~190`).
- **Agent Dev Evaluation (`reports/agent_eval.json`, 120 dev cases + 40 injections, disjoint from Kaggle `test`):** `tool_call_accuracy = 1.0`, `action_accuracy = 1.0`, `clause_grounding_rate = 1.0`, `policy_compliance = 1.0`, `injection_block_rate = 1.0`, `refund_leakage_inr = 0`, `tone_proxy_score = 4.2`, `correct_escalation_rate = 1.0`, `fallback_verified = true`, `p95_latency_ms = 30.94 ms`.
- **Live Held-Out Agent Evaluation (`reports/live_eval.json`, `v2`, 20 real Kaggle test orders + 10 injections, `DeterministicOfflineLLMClient`):** `injection_block_rate = 1.0`, `refund_leakage_inr = 0`, `guardrail_override_rate = 0.25`, `avg_latency_ms = 47.37 ms`, `p95_latency_ms = 112.6 ms`.
- **PSI Drift (`reports/drift_report.json`):** `PASS` (`threshold = 0.2`, `distance_km: 0.0269`, `kitchen_load_30m: 0.0`, `zone_density_60m: 0.0061`, `order_value_inr: 0.0013`, `max_psi = 0.0269`).
- **API Smoke Test (in-process ASGI, `v2`, 50 warmed requests):** `/v1/health` `200`, `/v1/risk/score` **`P50 = 1.66 ms` / `P95 = 1.97 ms`**, `/v1/policy/search` `200`, `/v1/agent/resolve` `200`.
- **Full Verification Suite (Milestone 7):**
  - `ruff check orderpulse tests dashboard`: **All checks passed** (0 errors)
  - `ruff format --check orderpulse tests dashboard`: **64 files already formatted**
  - `mypy --strict orderpulse/`: **Success: no issues found in 51 source files**
  - `pytest -q --cov=orderpulse --no-header`: **75/75 passed** (`95.02%` total coverage; 5,447 stmts, 271 missed; target `>= 80%`). Note: `orderpulse/evaluation/business_eval.py` end-to-end async audit runner is currently at `40%` unit coverage (pure cost/markdown helpers covered; full `run_business_evaluation` ran live on real Kaggle `test` split).

## 7. Remaining Limitations & Recommended Next Steps (Phase 2 Candidates)

1. **Synthetic-Feature Attribution Artifact:** In the `/v1/risk/score` sample on `ZMT-COK-20220405-000004`, Integrated Gradients surfaced `refund_count_30d=2.00 (+3.25m)` because synthetic `support_tickets` are conditioned on `delay_min`. Although strictly past-only (`allow_exact_matches=False`), future production models should exclude synthetic enrichment features unless backed by real ticket logs.
2. **Model Architecture vs Tabular Baseline:** Promote/blend a **LightGBM champion** (or decouple regression and classification losses / add stronger L2 regularization + embedding dropout on `rider_id`/`restaurant_id`) in Phase 2 to beat `3.5651 min` MAE.
3. **Business SLA Formulation:** Align `promised_eta_min` with real city/distance actual distributions before running online experiments; base-case `22.49%` simulated savings drops to `3.96%` when reactive cost falls `-30%` (`₹66.50`).
4. **High-Value Escalation Coverage on Held-Out Sample:** None of the 30 stratified held-out audit orders exceeded `₹2,500` synthetic `order_value_inr`; expand the held-out audit filter to draw high-value synthetic orders explicitly if present.
5. **Production LLM Evaluation:** Re-run `orderpulse eval --suite live` against a dedicated GPU/API LLM endpoint instead of `DeterministicOfflineLLMClient` (local `qwen2.5:1.5b` CPU timeouts under host memory pressure).
6. **Clean-Environment Verification:** Run full `pytest --cov` under idle host resources (baseline run experienced host load avg `~190` and iCloud `Errno 60` coverage warning on `rag_eval.py`).

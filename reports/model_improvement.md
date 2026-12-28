# OrderPulse Phase 4 — Machine Learning Improvement Report

> **Champion Preserved:** `artifacts/models/promoted.json` remains **`v2`** (`OrderPulseNet v2`) untouched. All Phase 4 models are registered separately under `artifacts/models/candidates/` pending explicit promotion approval.
> **Provenance & Disclosure:** Uses the original Kaggle Indian food-delivery CSV (`data/raw/orders_base.csv`, `40,353` cleaned rows, untouched `promised_eta_min` and `sla_breach = delay_min > 10` definitions). Optuna hyperparameter tuning ran strictly on **3 expanding rolling-origin chronological folds within `train`+`val` dates (`2022-02-11`..`2022-03-30`)** — never on `test` (`2022-03-31`..`2022-04-06`). Because the `test` week was previously inspected in Phase 1 (no newer Kaggle dates exist), this disclosure is preserved honestly alongside the rolling-origin CV metrics. Full JSON: [model_improvement.json](model_improvement.json).

## 1. Root-Cause Diagnosis of Weak Phase 1 Performance (`v2`)

1. **Unused high-signal real Kaggle feature (`vehicle_condition`):** Preserved as `metadata_only` in Phase 1, yet on **`train` only** it drives a **6.5× SLA breach rate difference**:
   - `vehicle_condition = 0` (`n=9,385`): `29.954 min` mean actual, **`2.930%`** breach rate
   - `vehicle_condition = 1` (`n=9,300`): `24.334 min` mean actual, **`0.452%`** breach rate
   - `vehicle_condition = 2` (`n=9,310`): `24.445 min` mean actual, **`0.473%`** breach rate
2. **Missing interaction & temporal harmonics:** No `weather × traffic`, `traffic × is_bad_vehicle`, `distance × weather`, `promised_per_km`, or 2nd-harmonic cyclical hour terms (`hour_sin2`/`hour_cos2`).
3. **High-cardinality embedding overfitting in `OrderPulseNet v2`:** Trainable `rider_id` (`1,170` IDs) and `restaurant_id` (`363` IDs) embeddings overfit across `31` training days, and `natural_pos_weight = 76.55×` injected high gradient variance into the shared trunk.
4. **PRD `promised_eta_min` offset:** `mean promised = 42.792 min` vs `mean actual = 26.584 min` on test (`1.103%` breaches = `73/6,621`).
5. **Missingness & leakage audit:** `0` missing values post-pipeline; `0` forbidden post-outcome columns used. All historical entity stats (`restaurant`, `rider`, `zone`) enforce `completed_at = order_placed_at + actual_delivery_min < curr_order_placed_at` via min-heap queue (zero in-flight or future leakage — verified by `test_strict_past_completed_stats_blocks_inflight_and_future_leakage`).

## 2. Full Model Comparison Table (Same Splits & Unchanged PRD SLA Target)

| Model | MAE (min) | RMSE (min) | PR-AUC | `tau_cost` / P / R / F1 | `tau_f1` / P / R / F1 | ECE (Raw / Temp / Platt / Iso) | Conf. 90% (`cov`) | Sim Savings / 1k (`%`) |
| :--- | ---: | ---: | ---: | :--- | :--- | :--- | :--- | :--- |
| **`v2` Champion (ref, untouched)** | `4.0491` | `5.1651` | `0.4956` | `0.13` / `0.304` / `0.658` / `0.416` | — | `0.0399` / `0.0024` / — / — | `±8.10` (`89.35%`) | `₹235.61` (`22.49%`) |
| `lgbm_baseline_v2_feats` | `3.5651` | `4.4986` | `0.5848` | `0.09` / `0.320` / `0.781` / `0.454` | `0.30` / `0.484` / `0.603` / `0.537` | `0.0103` / `0.0017` / `0.0017` / `0.0041` | `±7.05` (`89.47%`) | `₹297.24` (`28.38%`) |
| `lgbm_phase4_engineered` | `3.1855` | `3.9377` | `0.6467` | `0.10` / `0.392` / `0.767` / `0.519` | `0.20` / `0.457` / `0.658` / `0.539` | `0.0060` / `0.0034` / `0.0034` / `0.0034` | `±6.25` (`89.68%`) | `₹349.80` (`33.40%`) |
| `lgbm_phase4_real_only` *(no synth)* | `3.1859` | `3.9326` | `0.6403` | `0.15` / `0.442` / `0.726` / `0.549` | `0.25` / `0.500` / `0.644` / `0.563` | `0.0061` / `0.0035` / `0.0036` / `0.0031` | `±6.21` (`89.10%`) | `₹358.86` (`34.26%`) |
| `lgbm_phase4_optuna` *(16 trials CV)* | `3.1458` | `3.8930` | `0.6662` | `0.05` / `0.321` / `0.959` / `0.481` | `0.32` / `0.535` / `0.630` / `0.579` | `0.0070` / `0.0030` / `0.0029` / `0.0018` | `±6.13` (`89.35%`) | `₹366.11` (`34.95%`) |
| `catboost_phase4` | `3.1901` | `3.9363` | `0.6866` | `0.14` / `0.395` / `0.877` / `0.545` | `0.42` / `0.672` / `0.534` / `0.595` | `0.0150` / `0.0032` / `0.0031` / `0.0015` | `±6.21` (`89.64%`) | `₹402.36` (`38.41%`) |
| `catboost_phase4_optuna` | `3.1330` | `3.8604` | `0.6866` | `0.14` / `0.395` / `0.877` / `0.545` | `0.42` / `0.672` / `0.534` / `0.595` | `0.0150` / `0.0032` / `0.0031` / `0.0015` | `±6.11` (`89.37%`) | `₹402.36` (`38.41%`) |
| `orderpulsenet_v3_focal` | `3.3103` | `4.1410` | `0.6722` | `0.24` / `0.477` / `0.712` / `0.571` | `0.30` / `0.520` / `0.699` / `0.597` | `0.0280` / `0.0022` / `0.0020` / `0.0033` | `±6.58` (`89.29%`) | `₹367.92` (`35.13%`) |
| `orderpulsenet_v3_wbce` | `3.2952` | `4.1209` | `0.6854` | `0.28` / `0.519` / `0.740` / **`0.610`** | `0.37` / `0.548` / `0.630` / `0.586` | `0.0109` / `0.0018` / `0.0020` / `0.0026` | `±6.54` (`89.55%`) | `₹398.73` (`38.07%`) |
| **`ensemble_lgbm_cb_opnetv3`** | **`3.1170`** | **`3.8515`** | **`0.6891`** | `0.14` / `0.426` / `0.863` / `0.570` | `0.53` / **`0.731`** / `0.521` / **`0.608`** | `0.0089` / `0.0020` / `0.0020` / **`0.0018`** | **`±6.12` (`89.82%`)** | **`₹416.86` (`39.80%`)** |
| `ensemble_reg_gaussian_exceed` | `3.1170` | `3.8515` | `0.6646` | `0.11` / `0.393` / `0.877` / `0.542` | `0.37` / `0.594` / `0.562` / `0.578` | `0.0030` / `0.0023` / `0.0025` / `0.0021` | `±6.12` (`89.82%`) | `₹400.54` (`38.24%`) |

- **Optuna Rolling-Origin CV (`train`+`val` only):** `lgbm` achieved best CV **`MAE = 3.0801 min`** and CV **`PR-AUC = 0.7084`**.
- **Real-only ablation (`lgbm_phase4_real_only`):** Dropping ALL synthetic enrichment columns changed MAE by only `+0.0004 min` (`3.1855` → `3.1859`) and actually improved `F1` (`0.5393` → `0.5629`) — confirming improvements stem strictly from **real Kaggle features**.
- **Secondary Train-Only Linear Promise Sensitivity (NOT primary):** Evaluating the exact same ensemble predictions against `21.0531 + 0.5434 × distance_km` (`14.62%` breach rate) lifts `PR-AUC` from `0.7011` (`v2`) → **`0.8111`**.
- **Business savings caveat:** `39.80%` (`₹630.57` vs `₹1,047.42`/1k) is a **deterministic simulation** under PRD `₹95/₹35/₹12` unit costs, **NOT** observed Zomato production savings.

## 3. Target vs. Achieved (`ensemble_lgbm_cb_opnetv3` Candidate vs. `v2` Champion)

| Target | Phase 1 `v2` (Promoted) | Phase 4 Best Candidate | Status |
| :--- | ---: | ---: | :--- |
| `MAE <= 4.0 min` | `4.0491` (MISSED) | **`3.1170`** (**−23.0%**) | **MET** |
| `RMSE <= 6.0 min` | `5.1651` (MET) | **`3.8515`** (**−25.4%**) | **MET** |
| `PR-AUC >= 0.70` | `0.4956` (MISSED) | **`0.6891`** *(CV `0.7084`; gap `-0.0109` on test week)* | **NEAR MISS (`-0.011`)** |
| `F1 >= 0.65` | `0.4156` (MISSED) | **`0.6102`** (`opnet_v3_wbce`) / **`0.6080`** (ens) | **MISSED (`-0.040`)** |
| `ECE <= 0.05` | `0.0024` (MET) | **`0.0018`** (isotonic) / **`0.0020`** (temp) | **MET** |

## 4. Top LightGBM Feature Importances (Gain)

- **Regression top 10:** `promised_eta_min`, `weather_x_traffic_ord`, `rider_rating`, `rider_age`, `weather`, `traffic_x_vehicle_bad`, `distance_km`, `vehicle_condition_f`, `weather_x_traffic`, `multiple_deliveries`.
- **Classification top 6:** `hour_cos`, `rider_rating`, `promised_per_km`, `promised_eta_min`, `traffic_x_vehicle_bad`, `weather`.

## 5. Held-Out Error Slices (`ensemble_lgbm_cb_opnetv3`, `tau_cost=0.14`)

- **By `vehicle_condition`:** `0` (`n=2,160`, `61/73` breaches): `MAE 3.4719`, `PR-AUC 0.7242`, `F1 0.5930` · `1` (`n=2,226`, `7` breaches): `MAE 2.9682`, `PR-AUC 0.5523` · `2` (`n=2,235`, `5` breaches): `MAE 2.9222`, `PR-AUC 0.4857`.
- **By `traffic_density`:** `High` (`n=606`, `49` breaches): `PR-AUC 0.7508`, `F1 0.5949` · `Jam` (`n=2,112`, `17` breaches): `PR-AUC 0.6574`, `F1 0.6000` · `Low` (`n=2,233`, `7` breaches): `MAE 2.6403`, `PR-AUC 0.2778` · `Medium` (`n=1,670`, `0` breaches).
- **By `is_festival`:** `True` (`n=137`, `8` breaches): `MAE 2.7693`, **`PR-AUC 0.9526`**, **`F1 0.8421`**.
- **By `weather`:** `Sunny` (`PR-AUC 0.8962`, `F1 0.7500`), `Fog` (`0.8333`, `0.6667`), `Stormy` (`0.6572`, `0.5500`), `Windy` (`0.6196`, `0.5490`), `Sandstorms` (`0.6162`, `0.5000`), `Cloudy` (`3` breaches, `0.3214`).

## 6. Candidate Artifacts Saved (Zero Changes to `promoted.json`)

- `artifacts/models/candidates/lgbm_v3_candidate/` (`bundle.pkl`, `metrics.json`)
- `artifacts/models/candidates/catboost_v3_candidate/` (`reg.cbm`, `cls.cbm`, `metrics.json`)
- `artifacts/models/candidates/orderpulsenet_v3_candidate/` (`model.pt`, `metrics.json`)
- **Promotion recommendation:** Request explicit approval to promote either `catboost_phase4_optuna` (single fast model, `MAE 3.1330`, `PR-AUC 0.6866`, `38.41%` savings) or the 3-model ensemble (`MAE 3.1170`, `PR-AUC 0.6891`, `39.80%` savings) after adapting `ModelRegistry` serving wrapper for tree/ensemble bundles.

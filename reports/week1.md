# Week 1 Report — Data Engineering, Enrichment, Feature Pipeline & Maths Foundations

## 1. Real Dataset Profile & Data Quality Fixes (`orderpulse/data/loaders.py`)
- **Raw file:** `data/raw/orders_base.csv` (SHA-256 prefix `d293b6fc7157aef3`, `45,593` raw rows, `2022-02-11` to `2022-04-06`).
1. **Trailing whitespace & literal `"NaN "` / `"conditions NaN"` nulls:** Stripped `"conditions "` before normalizing `"NaN"`, `"nan"`, `"None"`, and empty strings to real `pd.NA`.
2. **Source category spelling & prefixes:** Corrected `"Metropolitian"` -> `"Metropolitan"`, preserved original Kaggle `Vehicle_condition` (`vehicle_condition`) and `Type_of_order` (`order_type`), and stripped `"(min) "` from `Time_taken(min)`.
3. **Midnight roll-over timestamps:** Fast `%d-%m-%Y %H:%M:%S` parsing (with `format="mixed"` fallback) in `Asia/Kolkata`, adding `pd.Timedelta(days=1)` across **762** midnight rollovers where `picked_up_at < order_placed_at`.
4. **Coordinate repair:** Applied `abs()` to negative coordinates falling inside the India bounding box (`lat in [6.0, 38.0]`, `lon in [68.0, 98.0]`) and dropped **3640** unrecoverable `(0.0, 0.0)` / out-of-bbox rows.
5. **Typed schema enforcement (`orderpulse/data/validation.py`):** Pandera `DataFrameModel` schemas validate `orders`, `restaurants`, and `support_tickets`, plus foreign-key referential checks across `prep_logs` and `rider_pings`.
- **Provenance boundary:** Supporting tables (`restaurants`, `prep_logs`, `rider_pings`, `support_tickets`), `customer_id`, `order_value_inr`, `kitchen_note`, and PRD `promised_eta_min` are deterministic/seeded (seed 42) — not observed Zomato production telemetry. See `data/processed/dataset_provenance.json`.

## 2. Memory Optimization & Vectorisation (`orderpulse/data/loaders.py`)
- Replaced `object` string columns (excluding IDs and free-text columns) with `category`, downcast `float64 -> float32`, and downcast integer columns to `int8`/`int16`/`Int8`.
- **No row-wise loops:** All cleaning, Haversine distance (`orderpulse/features/geo.py`), `rider_pings` trajectory interpolation (`orderpulse/data/enrich.py`), and rolling windows (`orderpulse/features/rolling.py`) use vectorised NumPy/Pandas operations (row iteration via `iterrows` and `itertuples` is explicitly banned and unit-tested against).
- **Memory savings:** Observed **66.56% reduction** on the 40,353-row cleaned feature table (2,267 synthetic support tickets; 1.30% PRD SLA breach rate; `45.82 MB` naive `object`/`float64`/`int64` -> `15.32 MB` optimized, completed in **4.34 s**; target `>= 60%` and `< 90 s`).

## 3. Leakage Prevention Proof & Prediction-Time Partition (`orderpulse/features/rolling.py`, `pipeline.py`)
- **Time-based rolling windows with `closed='left'`:** `kitchen_load_30m` and `zone_density_60m` compute counts strictly over `[t - window, t)`, excluding the current order and any future or same-timestamp orders.
- **Backward `pd.merge_asof(..., allow_exact_matches=False)`:** Both `rider_rolling_speed_kmph` and `refund_count_30d` (computed as $C(u, t) - C(u, t - 30\text{d})$) strictly exclude events at or after `order_placed_at`.
- **Checkout vs Live-Order Separation:** 27 dense + 6 categorical checkout-time features (`CHECKOUT_*`) are strictly separated from 5 dense + 2 categorical live-order features (`LIVE_ORDER_*`) plus post-acceptance `kitchen_note`, and `validate_no_feature_leakage()` asserts zero overlap with `FORBIDDEN_POST_OUTCOME_COLS`.
- **Chronological split (`time_based_split`):** Splits `train` (70%), `val` (15%), and `test` (15%) snapped to calendar date boundaries so there is zero date overlap across splits.
- **Negative leakage tests (`tests/test_data_and_features.py`):** Verify rolling invariance to future orders/same-timestamp tickets, `FeaturePipeline.fit` invariance to mutated val/test rows, and forbidden-column exclusion.

## 4. Maths Foundations
- **Haversine (`features/geo.py`):** Pure NumPy implementation ($R = 6371\text{ km}$) validated within `1e-3 km` against `math` reference scalar calculation.
- **L2 Normalisation & Cosine Similarity:** For vectors $\mathbf{a}, \mathbf{b}$ L2-normalised once ($\hat{\mathbf{a}} = \mathbf{a}/\|\mathbf{a}\|_2$, $\hat{\mathbf{b}} = \mathbf{b}/\|\mathbf{b}\|_2$), their Euclidean norms equal $1$, so $\cos(\mathbf{a}, \mathbf{b}) = \frac{\mathbf{a}\cdot\mathbf{b}}{\|\mathbf{a}\|_2\|\mathbf{b}\|_2} = \hat{\mathbf{a}}\cdot\hat{\mathbf{b}}$. This lets FAISS `IndexFlatIP` compute exact cosine similarity using fast inner-product dot products.

# Week 1 Report — Data Engineering, Enrichment, Feature Pipeline & Maths Foundations

## 1. Data Quality Issues Identified & Fixed (`orderpulse/data/loaders.py`)
1. **Trailing whitespace & literal `"NaN "` nulls:** Normalized all string columns with `.str.strip()` and converted `"NaN"`, `"nan"`, `"None"`, and empty strings to real `pd.NA` before numeric casting.
2. **Source category spelling & prefixes:** Corrected `"Metropolitian"` -> `"Metropolitan"`, stripped `"conditions "` from weather labels, and stripped `"(min) "` from `Time_taken(min)`.
3. **Midnight roll-over timestamps:** Combined `Order_Date` + `Time_Orderd` / `Time_Order_picked` in `Asia/Kolkata`, adding `pd.Timedelta(days=1)` wherever `picked_up_at < order_placed_at` (e.g., placed `23:52`, picked `00:05`).
4. **Coordinate repair:** Applied `abs()` to negative coordinates falling inside the India bounding box (`lat in [6.0, 38.0]`, `lon in [68.0, 98.0]`) and dropped unrecoverable `(0.0, 0.0)` coordinates.
5. **Typed schema enforcement (`orderpulse/data/validation.py`):** Pandera `DataFrameModel` schemas validate `orders`, `restaurants`, and `support_tickets`, plus foreign-key referential checks across `prep_logs` and `rider_pings`.

## 2. Memory Optimization & Vectorisation (`orderpulse/data/loaders.py`)
- Replaced `object` string columns (excluding IDs and free-text columns) with `category`, downcast `float64 -> float32`, and downcast integer columns to `int8`/`int16`/`Int8`.
- **No row-wise loops:** All cleaning, Haversine distance (`orderpulse/features/geo.py`), `rider_pings` trajectory interpolation (`orderpulse/data/enrich.py`), and rolling windows (`orderpulse/features/rolling.py`) use vectorised NumPy/Pandas operations (row iteration via `iterrows` and `itertuples` is explicitly banned and unit-tested against).
- **Memory savings:** Observed **64.90% reduction** on the 45,592-row cleaned feature table (9,296 support tickets; 43.47% SLA breach rate; `49.18 MB` naive `object`/`float64`/`int64` -> `17.26 MB` optimized, completed in **2.67 s**; target `>= 60%` and `< 90 s`). *(Replace `data/raw/orders_base.csv` with the Kaggle CSV and run `make data` to refresh for real Kaggle rows.)*

## 3. Leakage Prevention Proof (`orderpulse/features/rolling.py`)
- **Time-based rolling windows with `closed='left'`:** `kitchen_load_30m` and `zone_density_60m` compute counts strictly over `[t - window, t)`, excluding the current order and any future or same-timestamp orders.
- **Backward `pd.merge_asof(..., allow_exact_matches=False)`:** Both `rider_rolling_speed_kmph` and `refund_count_30d` (computed as $C(u, t) - C(u, t - 30\text{d})$) strictly exclude events at or after `order_placed_at`.
- **Chronological split (`time_based_split`):** Splits `train` (70%), `val` (15%), and `test` (15%) snapped to calendar date boundaries so there is zero date overlap across splits.
- **Negative leakage test (`tests/test_data_and_features.py`):** Injects future orders and same-timestamp refund tickets after $t_1$ and asserts that historical rolling features at $t_0, t_1$ remain bit-for-bit identical.

## 4. Maths Foundations
- **Haversine (`features/geo.py`):** Pure NumPy implementation ($R = 6371\text{ km}$) validated within `1e-3 km` against `math` reference scalar calculation.
- **L2 Normalisation & Cosine Similarity:** For vectors $\mathbf{a}, \mathbf{b}$ L2-normalised once ($\hat{\mathbf{a}} = \mathbf{a}/\|\mathbf{a}\|_2$, $\hat{\mathbf{b}} = \mathbf{b}/\|\mathbf{b}\|_2$), their Euclidean norms equal $1$, so $\cos(\mathbf{a}, \mathbf{b}) = \frac{\mathbf{a}\cdot\mathbf{b}}{\|\mathbf{a}\|_2\|\mathbf{b}\|_2} = \hat{\mathbf{a}}\cdot\hat{\mathbf{b}}$. This lets FAISS `IndexFlatIP` compute exact cosine similarity using fast inner-product dot products.

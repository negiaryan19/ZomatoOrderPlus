"""End-to-end feature pipeline with fit/transform state, imputation, split, and memory tracking."""

import pickle
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from orderpulse.config import Settings, get_settings
from orderpulse.core.logging import configure_logging, get_logger
from orderpulse.data.enrich import build_enriched_tables
from orderpulse.data.loaders import load_raw_orders, optimize_dataframe_memory
from orderpulse.data.validation import validate_supporting_tables
from orderpulse.features.geo import haversine_km
from orderpulse.features.rolling import compute_rolling_features
from orderpulse.features.temporal import add_temporal_features

_logger = get_logger("orderpulse.features.pipeline")

CATEGORICAL_FEATURE_COLS: tuple[str, ...] = (
    "restaurant_id",
    "zone_id",
    "rider_id",
    "city",
    "city_type",
    "weather",
    "traffic_density",
    "vehicle_type",
)

DENSE_FEATURE_COLS: tuple[str, ...] = (
    "distance_km",
    "promised_eta_min",
    "order_value_inr",
    "multiple_deliveries",
    "is_festival_int",
    "rider_age",
    "rider_rating",
    "avg_prep_time_min",
    "kitchen_capacity",
    "restaurant_rating",
    "is_cloud_kitchen_int",
    "hour_sin",
    "hour_cos",
    "day_of_week_sin",
    "day_of_week_cos",
    "is_weekend",
    "is_breakfast",
    "is_lunch",
    "is_evening_snack",
    "is_dinner",
    "is_late_night",
    "is_match_window",
    "kitchen_load_30m",
    "zone_density_60m",
    "kitchen_utilization_ratio",
    "rider_rolling_speed_kmph",
    "refund_count_30d",
    "traffic_ord",
    "is_stormy_or_fog",
    "storm_x_zone_density",
    "distance_x_traffic",
    "batch_x_distance",
)

_TRAFFIC_ORD_MAP: dict[str, float] = {"Low": 0.0, "Medium": 1.0, "High": 2.0, "Jam": 3.0}


def build_feature_table(
    orders: pd.DataFrame,
    restaurants: pd.DataFrame,
    prep_logs: pd.DataFrame,
    rider_pings: pd.DataFrame,
    support_tickets: pd.DataFrame,
) -> pd.DataFrame:
    """Assemble the complete leak-free feature DataFrame from enriched relational tables.

    Args:
        orders: Cleaned & enriched orders DataFrame.
        restaurants: Restaurant metadata DataFrame.
        prep_logs: Kitchen prep log DataFrame (only ``kitchen_note`` is kept as pre-order input).
        rider_pings: Rider ping telemetry DataFrame.
        support_tickets: Customer support ticket DataFrame.

    Returns:
        Feature-engineered DataFrame containing raw identifiers, 32 dense features,
        categorical features, ``kitchen_note``, and targets.
    """
    rest_cols = [
        "restaurant_id",
        "cuisine_primary",
        "avg_prep_time_min",
        "kitchen_capacity",
        "rating",
        "is_cloud_kitchen",
    ]
    base = orders.merge(
        restaurants[rest_cols].rename(columns={"rating": "restaurant_rating"}),
        on="restaurant_id",
        how="left",
    )
    base = base.merge(prep_logs[["order_id", "kitchen_note"]], on="order_id", how="left")
    base["kitchen_note"] = base["kitchen_note"].fillna("").astype("string")

    base["distance_km"] = haversine_km(
        base["restaurant_lat"].to_numpy(dtype=np.float64),
        base["restaurant_lon"].to_numpy(dtype=np.float64),
        base["drop_lat"].to_numpy(dtype=np.float64),
        base["drop_lon"].to_numpy(dtype=np.float64),
    )

    base = add_temporal_features(base)
    base = compute_rolling_features(base, rider_pings=rider_pings, support_tickets=support_tickets)

    base["is_festival_int"] = base["is_festival"].astype(np.int8)
    base["is_cloud_kitchen_int"] = base["is_cloud_kitchen"].fillna(False).astype(np.int8)
    base["kitchen_utilization_ratio"] = (
        base["kitchen_load_30m"].to_numpy(dtype=np.float32)
        / np.maximum(base["kitchen_capacity"].fillna(8).to_numpy(dtype=np.float32), np.float32(1.0))
    ).astype(np.float32)

    traffic_ord = (
        base["traffic_density"]
        .astype(str)
        .map(_TRAFFIC_ORD_MAP)
        .fillna(1.0)
        .to_numpy(dtype=np.float32)
    )
    base["traffic_ord"] = traffic_ord

    weather_str = base["weather"].astype(str)
    is_stormy_or_fog = weather_str.isin(["Stormy", "Fog"]).astype(np.int8)
    base["is_stormy_or_fog"] = is_stormy_or_fog
    base["storm_x_zone_density"] = (
        is_stormy_or_fog.to_numpy(dtype=np.float32)
        * base["zone_density_60m"].to_numpy(dtype=np.float32)
    ).astype(np.float32)
    base["distance_x_traffic"] = (
        base["distance_km"].to_numpy(dtype=np.float32) * (traffic_ord + np.float32(1.0))
    ).astype(np.float32)
    base["batch_x_distance"] = (
        base["multiple_deliveries"].to_numpy(dtype=np.float32)
        * base["distance_km"].to_numpy(dtype=np.float32)
    ).astype(np.float32)

    return optimize_dataframe_memory(base)


def time_based_split(
    df: pd.DataFrame,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
) -> pd.Series:
    """Assign chronological ``train`` / ``val`` / ``test`` splits with zero date overlap.

    When multiple dates exist, split thresholds snap to whole calendar days so the
    same date never straddles two splits. Falls back to strict timestamp quantile
    boundaries only when fewer than 3 distinct dates exist.

    Args:
        df: Feature DataFrame containing ``order_placed_at``.
        train_frac: Target fraction for the training split.
        val_frac: Target fraction for the validation split.

    Returns:
        Series aligned to ``df.index`` with values ``"train"``, ``"val"``, ``"test"``.
    """
    ts = df["order_placed_at"]
    dates = ts.dt.tz_convert("Asia/Kolkata").dt.date if ts.dt.tz is not None else ts.dt.date
    unique_dates = np.sort(dates.unique())

    if len(unique_dates) >= 3:
        counts = dates.value_counts().sort_index()
        cum_frac = counts.cumsum() / len(df)
        train_end_pos = int(np.searchsorted(cum_frac.to_numpy(), train_frac, side="right"))
        train_end_pos = max(1, min(train_end_pos, len(unique_dates) - 2))
        val_end_pos = int(np.searchsorted(cum_frac.to_numpy(), train_frac + val_frac, side="right"))
        val_end_pos = max(train_end_pos + 1, min(val_end_pos, len(unique_dates) - 1))

        train_cutoff = unique_dates[train_end_pos - 1]
        val_cutoff = unique_dates[val_end_pos - 1]
        split = np.where(
            dates <= train_cutoff,
            "train",
            np.where(dates <= val_cutoff, "val", "test"),
        )
        return pd.Series(split, index=df.index, name="split", dtype="string")

    # Fallback for tiny fixtures (< 3 days): strict ordered quantile without index overlap
    order_rank = ts.rank(method="first", pct=True)
    split = np.where(
        order_rank <= train_frac,
        "train",
        np.where(order_rank <= train_frac + val_frac, "val", "test"),
    )
    return pd.Series(split, index=df.index, name="split", dtype="string")


@dataclass
class FeaturePipeline:
    """Sklearn-style ``fit`` / ``transform`` state managing imputation, encoding, and scaling.

    Reserves index ``0`` for ``"unknown"`` in every categorical vocabulary so unseen IDs
    at inference time never crash embedding lookups.
    """

    group_medians: dict[str, dict[tuple[str, str], float]] = field(default_factory=dict)
    global_medians: dict[str, float] = field(default_factory=dict)
    cat_vocabs: dict[str, dict[str, int]] = field(default_factory=dict)
    scaler: StandardScaler = field(default_factory=StandardScaler)
    fitted: bool = False

    def fit(self, train_df: pd.DataFrame) -> "FeaturePipeline":
        """Fit imputation medians, categorical vocabularies, and dense scaler on ``train_df``.

        Args:
            train_df: Training split DataFrame only (never val/test).

        Returns:
            Fitted ``FeaturePipeline`` instance.
        """
        city_s = train_df["city"].astype("string").fillna("unknown").astype(str)
        weather_s = train_df["weather"].astype("string").fillna("unknown").astype(str)

        work = train_df[list(DENSE_FEATURE_COLS)].copy()
        work["_city"] = city_s
        work["_weather"] = weather_s

        self.group_medians = {}
        self.global_medians = {}
        for col in DENSE_FEATURE_COLS:
            numeric_col = pd.to_numeric(work[col], errors="coerce")
            g_med = float(numeric_col.median()) if numeric_col.notna().any() else 0.0
            self.global_medians[col] = g_med
            grouped = numeric_col.groupby([work["_city"], work["_weather"]]).median().dropna()
            col_map: dict[tuple[str, str], float] = {}
            for key, val in grouped.items():
                if isinstance(key, tuple) and len(key) == 2:
                    col_map[(str(key[0]), str(key[1]))] = float(val)
            self.group_medians[col] = col_map

        self.cat_vocabs = {}
        for col in CATEGORICAL_FEATURE_COLS:
            vals = sorted({str(v) for v in train_df[col].dropna().unique() if str(v) != "unknown"})
            vocab = {"unknown": 0}
            for idx, val in enumerate(vals, start=1):
                vocab[val] = idx
            self.cat_vocabs[col] = vocab

        imputed = self._impute_dense(train_df)
        self.scaler.fit(imputed)
        self.fitted = True
        return self

    def _impute_dense(self, df: pd.DataFrame) -> np.ndarray:
        """Fill numeric nulls using ``(city, weather)`` median then global median."""
        city_vals = df["city"].astype("string").fillna("unknown").astype(str).tolist()
        weather_vals = df["weather"].astype("string").fillna("unknown").astype(str).tolist()
        pairs = list(zip(city_vals, weather_vals, strict=True))

        cols_arr: list[np.ndarray] = []
        for col in DENSE_FEATURE_COLS:
            arr = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float32)
            nan_idx = np.flatnonzero(np.isnan(arr))
            if len(nan_idx) > 0:
                col_group_map = self.group_medians[col]
                fallback = self.global_medians[col]
                for i in nan_idx:
                    arr[i] = np.float32(col_group_map.get(pairs[i], fallback))
            cols_arr.append(arr)
        return np.column_stack(cols_arr).astype(np.float32)

    def encode_categoricals(self, df: pd.DataFrame) -> dict[str, np.ndarray]:
        """Map categorical string columns to integer IDs with ``0`` for unknown values.

        Args:
            df: Feature DataFrame.

        Returns:
            Dictionary mapping each categorical column name to an ``int64`` index array.
        """
        if not self.fitted:
            raise RuntimeError("FeaturePipeline must be fitted before encoding.")
        encoded: dict[str, np.ndarray] = {}
        for col in CATEGORICAL_FEATURE_COLS:
            vocab = self.cat_vocabs[col]
            series_str = df[col].astype("string").fillna("unknown")
            encoded[col] = series_str.map(vocab).fillna(0).to_numpy(dtype=np.int64)
        return encoded

    def transform_dense(self, df: pd.DataFrame) -> np.ndarray:
        """Impute and standardise the 32 dense features using training statistics.

        Args:
            df: Feature DataFrame.

        Returns:
            Standardised ``float32`` matrix of shape ``(len(df), 32)``.
        """
        if not self.fitted:
            raise RuntimeError("FeaturePipeline must be fitted before transform.")
        imputed = self._impute_dense(df)
        scaled: np.ndarray = self.scaler.transform(imputed).astype(np.float32)
        return scaled

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Impute numeric columns and normalize unknown categories in-place on a copy.

        Args:
            df: Feature DataFrame.

        Returns:
            Cleaned feature DataFrame with imputed dense columns and ``"unknown"``
            mapped categoricals.
        """
        if not self.fitted:
            raise RuntimeError("FeaturePipeline must be fitted before transform.")
        out = df.copy()
        imputed = self._impute_dense(out)
        for idx, col in enumerate(DENSE_FEATURE_COLS):
            out[col] = imputed[:, idx]

        for col in CATEGORICAL_FEATURE_COLS:
            vocab = self.cat_vocabs[col]
            s = out[col].astype("string").fillna("unknown")
            out[col] = s.where(s.isin(vocab), "unknown").astype("category")
        return optimize_dataframe_memory(out)


def _write_week1_report(
    reports_dir: Path,
    rows: int,
    tickets: int,
    breach_rate_pct: float,
    naive_memory_mb: float,
    optimized_memory_mb: float,
    memory_reduction_pct: float,
    elapsed_seconds: float,
) -> Path:
    """Persist refreshed ``reports/week1.md`` summarizing memory reduction and anti-leakage checks."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    week1_md = f"""# Week 1 Report — Data Engineering, Enrichment, Feature Pipeline & Maths Foundations

## 1. Data Quality Issues Identified & Fixed (`orderpulse/data/loaders.py`)
1. **Trailing whitespace & literal `"NaN "` nulls:** Normalized all string columns with `.str.strip()` and converted `"NaN"`, `"nan"`, `"None"`, and empty strings to real `pd.NA` before numeric casting.
2. **Source category spelling & prefixes:** Corrected `"Metropolitian"` -> `"Metropolitan"`, stripped `"conditions "` from weather labels, and stripped `"(min) "` from `Time_taken(min)`.
3. **Midnight roll-over timestamps:** Combined `Order_Date` + `Time_Orderd` / `Time_Order_picked` in `Asia/Kolkata`, adding `pd.Timedelta(days=1)` wherever `picked_up_at < order_placed_at` (e.g., placed `23:52`, picked `00:05`).
4. **Coordinate repair:** Applied `abs()` to negative coordinates falling inside the India bounding box (`lat in [6.0, 38.0]`, `lon in [68.0, 98.0]`) and dropped unrecoverable `(0.0, 0.0)` coordinates.
5. **Typed schema enforcement (`orderpulse/data/validation.py`):** Pandera `DataFrameModel` schemas validate `orders`, `restaurants`, and `support_tickets`, plus foreign-key referential checks across `prep_logs` and `rider_pings`.

## 2. Memory Optimization & Vectorisation (`orderpulse/data/loaders.py`)
- Replaced `object` string columns (excluding IDs and free-text columns) with `category`, downcast `float64 -> float32`, and downcast integer columns to `int8`/`int16`/`Int8`.
- **No row-wise loops:** All cleaning, Haversine distance (`orderpulse/features/geo.py`), `rider_pings` trajectory interpolation (`orderpulse/data/enrich.py`), and rolling windows (`orderpulse/features/rolling.py`) use vectorised NumPy/Pandas operations (row iteration via `iterrows` and `itertuples` is explicitly banned and unit-tested against).
- **Memory savings:** Observed **{memory_reduction_pct:.2f}% reduction** on the {rows:,}-row cleaned feature table ({tickets:,} support tickets; {breach_rate_pct:.2f}% SLA breach rate; `{naive_memory_mb:.2f} MB` naive `object`/`float64`/`int64` -> `{optimized_memory_mb:.2f} MB` optimized, completed in **{elapsed_seconds:.2f} s**; target `>= 60%` and `< 90 s`). *(Replace `data/raw/orders_base.csv` with the Kaggle CSV and run `make data` to refresh for real Kaggle rows.)*

## 3. Leakage Prevention Proof (`orderpulse/features/rolling.py`)
- **Time-based rolling windows with `closed='left'`:** `kitchen_load_30m` and `zone_density_60m` compute counts strictly over `[t - window, t)`, excluding the current order and any future or same-timestamp orders.
- **Backward `pd.merge_asof(..., allow_exact_matches=False)`:** Both `rider_rolling_speed_kmph` and `refund_count_30d` (computed as $C(u, t) - C(u, t - 30\\text{{d}})$) strictly exclude events at or after `order_placed_at`.
- **Chronological split (`time_based_split`):** Splits `train` (70%), `val` (15%), and `test` (15%) snapped to calendar date boundaries so there is zero date overlap across splits.
- **Negative leakage test (`tests/test_data_and_features.py`):** Injects future orders and same-timestamp refund tickets after $t_1$ and asserts that historical rolling features at $t_0, t_1$ remain bit-for-bit identical.

## 4. Maths Foundations
- **Haversine (`features/geo.py`):** Pure NumPy implementation ($R = 6371\\text{{ km}}$) validated within `1e-3 km` against `math` reference scalar calculation.
- **L2 Normalisation & Cosine Similarity:** For vectors $\\mathbf{{a}}, \\mathbf{{b}}$ L2-normalised once ($\\hat{{\\mathbf{{a}}}} = \\mathbf{{a}}/\\|\\mathbf{{a}}\\|_2$, $\\hat{{\\mathbf{{b}}}} = \\mathbf{{b}}/\\|\\mathbf{{b}}\\|_2$), their Euclidean norms equal $1$, so $\\cos(\\mathbf{{a}}, \\mathbf{{b}}) = \\frac{{\\mathbf{{a}}\\cdot\\mathbf{{b}}}}{{\\|\\mathbf{{a}}\\|_2\\|\\mathbf{{b}}\\|_2}} = \\hat{{\\mathbf{{a}}}}\\cdot\\hat{{\\mathbf{{b}}}}$. This lets FAISS `IndexFlatIP` compute exact cosine similarity using fast inner-product dot products.
"""
    out_path = reports_dir / "week1.md"
    out_path.write_text(week1_md, encoding="utf-8")
    return out_path


def run_data_pipeline(settings: Settings | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run the full Week 1 ingestion, enrichment, validation, and feature pipeline.

    Args:
        settings: Optional application settings instance.

    Returns:
        Tuple of ``(features_df, tickets_df)`` saved to ``data/processed/``.
    """
    cfg = settings or get_settings()
    configure_logging(cfg.log_level)
    t0 = time.perf_counter()

    raw_path = cfg.resolve_path(cfg.raw_orders_path)
    processed_dir = cfg.resolve_path(cfg.processed_dir)
    reports_dir = cfg.resolve_path(cfg.reports_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)

    cleaned = load_raw_orders(raw_path)
    enriched = build_enriched_tables(cleaned, seed=cfg.random_seed)
    validate_supporting_tables(
        orders=enriched.orders,
        restaurants=enriched.restaurants,
        prep_logs=enriched.prep_logs,
        rider_pings=enriched.rider_pings,
        support_tickets=enriched.support_tickets,
    )

    features = build_feature_table(
        orders=enriched.orders,
        restaurants=enriched.restaurants,
        prep_logs=enriched.prep_logs,
        rider_pings=enriched.rider_pings,
        support_tickets=enriched.support_tickets,
    )
    features["split"] = time_based_split(features)

    pipeline = FeaturePipeline().fit(features.loc[features["split"] == "train"])
    features = pipeline.transform(features)

    # Measure apples-to-apples naive memory (object/float64/int64) vs optimized memory
    naive_df = features.copy()
    for col in naive_df.columns:
        if isinstance(naive_df[col].dtype, pd.CategoricalDtype) or pd.api.types.is_string_dtype(
            naive_df[col].dtype
        ):
            naive_df[col] = naive_df[col].astype(object)
        elif pd.api.types.is_float_dtype(naive_df[col].dtype):
            naive_df[col] = naive_df[col].astype(np.float64)
        elif pd.api.types.is_integer_dtype(naive_df[col].dtype):
            naive_df[col] = naive_df[col].astype(np.int64)
    naive_mem_bytes = int(naive_df.memory_usage(deep=True).sum())
    opt_mem_bytes = int(features.memory_usage(deep=True).sum())
    mem_reduction_pct = (1.0 - opt_mem_bytes / max(naive_mem_bytes, 1)) * 100.0

    features.to_parquet(processed_dir / "features.parquet", index=False)
    enriched.support_tickets.to_parquet(processed_dir / "tickets.parquet", index=False)
    enriched.restaurants.to_parquet(processed_dir / "restaurants.parquet", index=False)
    enriched.prep_logs.to_parquet(processed_dir / "prep_logs.parquet", index=False)
    enriched.rider_pings.to_parquet(processed_dir / "rider_pings.parquet", index=False)
    with Path(processed_dir / "feature_pipeline.pkl").open("wb") as fh:
        pickle.dump(pipeline, fh)

    elapsed_s = time.perf_counter() - t0
    naive_mb = round(naive_mem_bytes / 1_048_576, 2)
    opt_mb = round(opt_mem_bytes / 1_048_576, 2)
    reduction_rounded = round(mem_reduction_pct, 2)
    breach_rate_pct = float(features["sla_breach"].mean() * 100.0) if len(features) else 0.0
    _write_week1_report(
        reports_dir=reports_dir,
        rows=len(features),
        tickets=len(enriched.support_tickets),
        breach_rate_pct=breach_rate_pct,
        naive_memory_mb=naive_mb,
        optimized_memory_mb=opt_mb,
        memory_reduction_pct=reduction_rounded,
        elapsed_seconds=round(elapsed_s, 2),
    )

    _logger.info(
        "feature_pipeline_complete",
        rows=len(features),
        tickets=len(enriched.support_tickets),
        elapsed_seconds=round(elapsed_s, 2),
        naive_memory_mb=naive_mb,
        optimized_memory_mb=opt_mb,
        memory_reduction_pct=reduction_rounded,
    )
    return features, enriched.support_tickets


if __name__ == "__main__":
    from orderpulse.features.pipeline import run_data_pipeline as _cli_run

    _cli_run()

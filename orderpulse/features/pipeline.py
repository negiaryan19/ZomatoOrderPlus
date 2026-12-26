"""End-to-end feature pipeline with fit/transform state, imputation, split, and memory tracking."""

import json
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
from orderpulse.data.loaders import (
    load_raw_orders_with_profile,
    optimize_dataframe_memory,
)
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

# Explicit prediction-time stage partition (checkout vs post-assignment live-order)
CHECKOUT_CATEGORICAL_FEATURE_COLS: tuple[str, ...] = (
    "restaurant_id",
    "zone_id",
    "city",
    "city_type",
    "weather",
    "traffic_density",
)

LIVE_ORDER_CATEGORICAL_FEATURE_COLS: tuple[str, ...] = (
    "rider_id",
    "vehicle_type",
)

CHECKOUT_DENSE_FEATURE_COLS: tuple[str, ...] = (
    "distance_km",
    "promised_eta_min",
    "order_value_inr",
    "is_festival_int",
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
    "refund_count_30d",
    "traffic_ord",
    "is_stormy_or_fog",
    "storm_x_zone_density",
    "distance_x_traffic",
)

LIVE_ORDER_DENSE_FEATURE_COLS: tuple[str, ...] = (
    "multiple_deliveries",
    "rider_age",
    "rider_rating",
    "rider_rolling_speed_kmph",
    "batch_x_distance",
)

# Columns derived from actual delivery completion, post-acceptance timestamps, or post-order support
FORBIDDEN_POST_OUTCOME_COLS: tuple[str, ...] = (
    "actual_delivery_min",
    "delay_min",
    "sla_breach",
    "picked_up_at",
    "food_ready_at",
    "accepted_at",
    "refund_claimed",
    "credit_inr",
    "csat",
    "resolution",
    "intent",
)

FEATURE_PROVENANCE: dict[str, dict[str, str]] = {
    "restaurant_id": {
        "source": "derived_deterministic",
        "stage": "checkout",
        "note": "Rounded restaurant lat/lon hash bucketed per city (<=1,200 slots)",
    },
    "zone_id": {
        "source": "derived_deterministic",
        "stage": "checkout",
        "note": "Per-city lat/lon grid cell (<=180 zones)",
    },
    "city": {
        "source": "derived_deterministic",
        "stage": "checkout",
        "note": "Nearest Indian city center from Restaurant_latitude/longitude",
    },
    "city_type": {
        "source": "kaggle_original",
        "stage": "checkout",
        "note": "Kaggle City ('Metropolitian' normalized to 'Metropolitan')",
    },
    "weather": {
        "source": "kaggle_original",
        "stage": "checkout",
        "note": "Kaggle Weatherconditions ('conditions ' prefix stripped, 'NaN' normalized)",
    },
    "traffic_density": {
        "source": "kaggle_original",
        "stage": "checkout",
        "note": "Kaggle Road_traffic_density",
    },
    "rider_id": {
        "source": "kaggle_original",
        "stage": "live_order",
        "note": "Kaggle Delivery_person_ID (available upon rider assignment)",
    },
    "vehicle_type": {
        "source": "kaggle_original",
        "stage": "live_order",
        "note": "Kaggle Type_of_vehicle (available upon rider assignment)",
    },
    "vehicle_condition": {
        "source": "kaggle_original",
        "stage": "metadata_only",
        "note": "Preserved Kaggle Vehicle_condition (not fed into 32-dim model vector)",
    },
    "order_type": {
        "source": "kaggle_original",
        "stage": "metadata_only",
        "note": "Preserved Kaggle Type_of_order (not fed into 32-dim model vector)",
    },
    "distance_km": {
        "source": "derived_deterministic",
        "stage": "checkout",
        "note": "Haversine km from Kaggle restaurant and delivery coordinates",
    },
    "promised_eta_min": {
        "source": "derived_deterministic",
        "stage": "checkout",
        "note": "PRD formula clip(round(8 + 2.6 * distance_km + city_base), 20, 55)",
    },
    "order_value_inr": {
        "source": "synthetic_enrichment",
        "stage": "checkout",
        "note": "Seed-42 log-normal basket value conditioned on synthetic cuisine",
    },
    "multiple_deliveries": {
        "source": "kaggle_original",
        "stage": "live_order",
        "note": "Kaggle multiple_deliveries (batch count on assigned rider)",
    },
    "is_festival_int": {
        "source": "kaggle_original",
        "stage": "checkout",
        "note": "Binary flag derived from Kaggle Festival ('Yes' -> 1)",
    },
    "rider_age": {
        "source": "kaggle_original",
        "stage": "live_order",
        "note": "Kaggle Delivery_person_Age",
    },
    "rider_rating": {
        "source": "kaggle_original",
        "stage": "live_order",
        "note": "Kaggle Delivery_person_Ratings",
    },
    "avg_prep_time_min": {
        "source": "synthetic_enrichment",
        "stage": "checkout",
        "note": "Seed-42 restaurants table synthetic average prep time",
    },
    "kitchen_capacity": {
        "source": "synthetic_enrichment",
        "stage": "checkout",
        "note": "Seed-42 restaurants table synthetic capacity",
    },
    "restaurant_rating": {
        "source": "synthetic_enrichment",
        "stage": "checkout",
        "note": "Seed-42 restaurants table synthetic rating",
    },
    "is_cloud_kitchen_int": {
        "source": "synthetic_enrichment",
        "stage": "checkout",
        "note": "Seed-42 restaurants table synthetic cloud kitchen indicator",
    },
    "hour_sin": {
        "source": "derived_deterministic",
        "stage": "checkout",
        "note": "Cyclical sine of Asia/Kolkata order_placed_at hour",
    },
    "hour_cos": {
        "source": "derived_deterministic",
        "stage": "checkout",
        "note": "Cyclical cosine of Asia/Kolkata order_placed_at hour",
    },
    "day_of_week_sin": {
        "source": "derived_deterministic",
        "stage": "checkout",
        "note": "Cyclical sine of Asia/Kolkata day of week",
    },
    "day_of_week_cos": {
        "source": "derived_deterministic",
        "stage": "checkout",
        "note": "Cyclical cosine of Asia/Kolkata day of week",
    },
    "is_weekend": {
        "source": "derived_deterministic",
        "stage": "checkout",
        "note": "Saturday/Sunday flag from order_placed_at",
    },
    "is_breakfast": {
        "source": "derived_deterministic",
        "stage": "checkout",
        "note": "07:00-11:00 IST flag",
    },
    "is_lunch": {
        "source": "derived_deterministic",
        "stage": "checkout",
        "note": "11:30-15:30 IST flag",
    },
    "is_evening_snack": {
        "source": "derived_deterministic",
        "stage": "checkout",
        "note": "16:00-19:00 IST flag",
    },
    "is_dinner": {
        "source": "derived_deterministic",
        "stage": "checkout",
        "note": "19:00-23:00 IST flag",
    },
    "is_late_night": {
        "source": "derived_deterministic",
        "stage": "checkout",
        "note": "23:00-04:00 IST flag",
    },
    "is_match_window": {
        "source": "derived_deterministic",
        "stage": "checkout",
        "note": "19:30-23:30 IST peak window flag",
    },
    "kitchen_load_30m": {
        "source": "derived_deterministic",
        "stage": "checkout",
        "note": "Rolling 30-min prior restaurant order count (closed='left')",
    },
    "zone_density_60m": {
        "source": "derived_deterministic",
        "stage": "checkout",
        "note": "Rolling 60-min prior zone order count (closed='left')",
    },
    "kitchen_utilization_ratio": {
        "source": "synthetic_enrichment",
        "stage": "checkout",
        "note": "kitchen_load_30m / synthetic kitchen_capacity",
    },
    "rider_rolling_speed_kmph": {
        "source": "synthetic_enrichment",
        "stage": "live_order",
        "note": "Backward merge_asof (allow_exact_matches=False) over synthetic rider_pings",
    },
    "refund_count_30d": {
        "source": "synthetic_enrichment",
        "stage": "checkout",
        "note": "Backward merge_asof (allow_exact_matches=False) over synthetic support_tickets",
    },
    "traffic_ord": {
        "source": "derived_deterministic",
        "stage": "checkout",
        "note": "Ordinal encoding Low=0..Jam=3 of Kaggle Road_traffic_density",
    },
    "is_stormy_or_fog": {
        "source": "derived_deterministic",
        "stage": "checkout",
        "note": "Indicator for Kaggle weather in {'Stormy', 'Fog'}",
    },
    "storm_x_zone_density": {
        "source": "derived_deterministic",
        "stage": "checkout",
        "note": "Interaction is_stormy_or_fog * zone_density_60m",
    },
    "distance_x_traffic": {
        "source": "derived_deterministic",
        "stage": "checkout",
        "note": "Interaction distance_km * (traffic_ord + 1)",
    },
    "batch_x_distance": {
        "source": "derived_deterministic",
        "stage": "live_order",
        "note": "Interaction multiple_deliveries * distance_km",
    },
    "kitchen_note": {
        "source": "synthetic_enrichment",
        "stage": "live_order",
        "note": "Seed-42 English/Hinglish note conditioned on picked_up_at - accepted_at (post-acceptance)",
    },
    "actual_delivery_min": {
        "source": "kaggle_original",
        "stage": "target_only",
        "note": "Original Kaggle Time_taken(min) label (never used as input feature)",
    },
    "delay_min": {
        "source": "derived_deterministic",
        "stage": "target_only",
        "note": "actual_delivery_min - promised_eta_min (primary regression target)",
    },
    "sla_breach": {
        "source": "derived_deterministic",
        "stage": "target_only",
        "note": "int(delay_min > 10) (primary classification target)",
    },
}


def validate_no_feature_leakage(features: pd.DataFrame) -> None:
    """Assert partition completeness, forbidden-column exclusion, and zero split date overlap."""
    dense_checkout = set(CHECKOUT_DENSE_FEATURE_COLS)
    dense_live = set(LIVE_ORDER_DENSE_FEATURE_COLS)
    if dense_checkout & dense_live:
        raise ValueError(f"Checkout/live dense overlap: {sorted(dense_checkout & dense_live)}")
    if (dense_checkout | dense_live) != set(DENSE_FEATURE_COLS):
        raise ValueError("Checkout + live dense feature partition must equal DENSE_FEATURE_COLS")

    cat_checkout = set(CHECKOUT_CATEGORICAL_FEATURE_COLS)
    cat_live = set(LIVE_ORDER_CATEGORICAL_FEATURE_COLS)
    if cat_checkout & cat_live:
        raise ValueError(f"Checkout/live categorical overlap: {sorted(cat_checkout & cat_live)}")
    if (cat_checkout | cat_live) != set(CATEGORICAL_FEATURE_COLS):
        raise ValueError(
            "Checkout + live categorical partition must equal CATEGORICAL_FEATURE_COLS"
        )

    model_inputs = set(DENSE_FEATURE_COLS) | set(CATEGORICAL_FEATURE_COLS)
    leaked = model_inputs & set(FORBIDDEN_POST_OUTCOME_COLS)
    if leaked:
        raise ValueError(f"Post-outcome leakage columns present in model inputs: {sorted(leaked)}")

    if "split" in features.columns and "order_placed_at" in features.columns:
        ts = features["order_placed_at"]
        dates = ts.dt.tz_convert("Asia/Kolkata").dt.date if ts.dt.tz is not None else ts.dt.date
        if dates.nunique() >= 3:
            train_dates = set(dates[features["split"] == "train"])
            val_dates = set(dates[features["split"] == "val"])
            test_dates = set(dates[features["split"] == "test"])
            if not (
                train_dates.isdisjoint(val_dates)
                and val_dates.isdisjoint(test_dates)
                and train_dates.isdisjoint(test_dates)
            ):
                raise ValueError("Chronological split contains overlapping calendar dates.")
            if not (max(train_dates) < min(val_dates) and max(val_dates) < min(test_dates)):
                raise ValueError("Chronological split dates are not strictly ordered.")


def _summarize_splits(features: pd.DataFrame) -> dict[str, dict[str, object]]:
    """Compute per-split row counts, calendar date bounds, and target summaries."""
    ts = features["order_placed_at"]
    dates = ts.dt.tz_convert("Asia/Kolkata").dt.date if ts.dt.tz is not None else ts.dt.date
    summary: dict[str, dict[str, object]] = {}
    for split_name in ("train", "val", "test"):
        mask = features["split"] == split_name
        sub = features.loc[mask]
        sub_dates = dates.loc[mask]
        summary[split_name] = {
            "rows": len(sub),
            "share_pct": round((len(sub) / max(len(features), 1)) * 100.0, 2),
            "date_min": str(sub_dates.min()) if len(sub) else "",
            "date_max": str(sub_dates.max()) if len(sub) else "",
            "unique_dates": int(sub_dates.nunique()) if len(sub) else 0,
            "sla_breach_count": int(sub["sla_breach"].sum()) if len(sub) else 0,
            "sla_breach_rate_pct": round(float(sub["sla_breach"].mean() * 100.0), 3)
            if len(sub)
            else 0.0,
            "mean_actual_min": round(float(sub["actual_delivery_min"].mean()), 3)
            if len(sub)
            else 0.0,
            "mean_promised_eta_min": round(float(sub["promised_eta_min"].mean()), 3)
            if len(sub)
            else 0.0,
            "mean_delay_min": round(float(sub["delay_min"].mean()), 3) if len(sub) else 0.0,
        }
    return summary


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
    provenance: dict[str, object] | None = None,
) -> Path:
    """Persist refreshed ``reports/week1.md`` summarizing provenance, memory reduction, and anti-leakage checks."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    raw_profile_obj = provenance.get("raw_profile") if isinstance(provenance, dict) else None
    raw_info: dict[str, object] = raw_profile_obj if isinstance(raw_profile_obj, dict) else {}
    sha_short = str(raw_info.get("sha256", "unknown"))[:16]
    date_min = str(raw_info.get("date_min", "unknown"))
    date_max = str(raw_info.get("date_max", "unknown"))
    raw_rows = raw_info.get("raw_rows", rows)
    rollovers = raw_info.get("midnight_rollovers", "N/A")
    dropped_coords = raw_info.get("dropped_invalid_coords", "N/A")
    week1_md = f"""# Week 1 Report — Data Engineering, Enrichment, Feature Pipeline & Maths Foundations

## 1. Real Dataset Profile & Data Quality Fixes (`orderpulse/data/loaders.py`)
- **Raw file:** `data/raw/{raw_info.get("raw_file", "orders_base.csv")}` (SHA-256 prefix `{sha_short}`, `{raw_rows:,}` raw rows, `{date_min}` to `{date_max}`).
1. **Trailing whitespace & literal `"NaN "` / `"conditions NaN"` nulls:** Stripped `"conditions "` before normalizing `"NaN"`, `"nan"`, `"None"`, and empty strings to real `pd.NA`.
2. **Source category spelling & prefixes:** Corrected `"Metropolitian"` -> `"Metropolitan"`, preserved original Kaggle `Vehicle_condition` (`vehicle_condition`) and `Type_of_order` (`order_type`), and stripped `"(min) "` from `Time_taken(min)`.
3. **Midnight roll-over timestamps:** Fast `%d-%m-%Y %H:%M:%S` parsing (with `format="mixed"` fallback) in `Asia/Kolkata`, adding `pd.Timedelta(days=1)` across **{rollovers}** midnight rollovers where `picked_up_at < order_placed_at`.
4. **Coordinate repair:** Applied `abs()` to negative coordinates falling inside the India bounding box (`lat in [6.0, 38.0]`, `lon in [68.0, 98.0]`) and dropped **{dropped_coords}** unrecoverable `(0.0, 0.0)` / out-of-bbox rows.
5. **Typed schema enforcement (`orderpulse/data/validation.py`):** Pandera `DataFrameModel` schemas validate `orders`, `restaurants`, and `support_tickets`, plus foreign-key referential checks across `prep_logs` and `rider_pings`.
- **Provenance boundary:** Supporting tables (`restaurants`, `prep_logs`, `rider_pings`, `support_tickets`), `customer_id`, `order_value_inr`, `kitchen_note`, and PRD `promised_eta_min` are deterministic/seeded (seed 42) — not observed Zomato production telemetry. See `data/processed/dataset_provenance.json`.

## 2. Memory Optimization & Vectorisation (`orderpulse/data/loaders.py`)
- Replaced `object` string columns (excluding IDs and free-text columns) with `category`, downcast `float64 -> float32`, and downcast integer columns to `int8`/`int16`/`Int8`.
- **No row-wise loops:** All cleaning, Haversine distance (`orderpulse/features/geo.py`), `rider_pings` trajectory interpolation (`orderpulse/data/enrich.py`), and rolling windows (`orderpulse/features/rolling.py`) use vectorised NumPy/Pandas operations (row iteration via `iterrows` and `itertuples` is explicitly banned and unit-tested against).
- **Memory savings:** Observed **{memory_reduction_pct:.2f}% reduction** on the {rows:,}-row cleaned feature table ({tickets:,} synthetic support tickets; {breach_rate_pct:.2f}% PRD SLA breach rate; `{naive_memory_mb:.2f} MB` naive `object`/`float64`/`int64` -> `{optimized_memory_mb:.2f} MB` optimized, completed in **{elapsed_seconds:.2f} s**; target `>= 60%` and `< 90 s`).

## 3. Leakage Prevention Proof & Prediction-Time Partition (`orderpulse/features/rolling.py`, `pipeline.py`)
- **Time-based rolling windows with `closed='left'`:** `kitchen_load_30m` and `zone_density_60m` compute counts strictly over `[t - window, t)`, excluding the current order and any future or same-timestamp orders.
- **Backward `pd.merge_asof(..., allow_exact_matches=False)`:** Both `rider_rolling_speed_kmph` and `refund_count_30d` (computed as $C(u, t) - C(u, t - 30\\text{{d}})$) strictly exclude events at or after `order_placed_at`.
- **Checkout vs Live-Order Separation:** 27 dense + 6 categorical checkout-time features (`CHECKOUT_*`) are strictly separated from 5 dense + 2 categorical live-order features (`LIVE_ORDER_*`) plus post-acceptance `kitchen_note`, and `validate_no_feature_leakage()` asserts zero overlap with `FORBIDDEN_POST_OUTCOME_COLS`.
- **Chronological split (`time_based_split`):** Splits `train` (70%), `val` (15%), and `test` (15%) snapped to calendar date boundaries so there is zero date overlap across splits.
- **Negative leakage tests (`tests/test_data_and_features.py`):** Verify rolling invariance to future orders/same-timestamp tickets, `FeaturePipeline.fit` invariance to mutated val/test rows, and forbidden-column exclusion.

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

    cleaned, raw_profile = load_raw_orders_with_profile(raw_path)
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
    validate_no_feature_leakage(features)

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

    provenance: dict[str, object] = {
        "raw_profile": raw_profile,
        "seed": cfg.random_seed,
        "table_counts": {
            "orders": len(enriched.orders),
            "restaurants": len(enriched.restaurants),
            "prep_logs": len(enriched.prep_logs),
            "rider_pings": len(enriched.rider_pings),
            "support_tickets": len(enriched.support_tickets),
        },
        "synthetic_tables": [
            "restaurants",
            "prep_logs",
            "rider_pings",
            "support_tickets",
        ],
        "synthetic_order_fields": [
            "customer_id",
            "order_value_inr",
            "refund_claimed",
        ],
        "splits": _summarize_splits(features),
        "checkout_dense_features": list(CHECKOUT_DENSE_FEATURE_COLS),
        "live_order_dense_features": list(LIVE_ORDER_DENSE_FEATURE_COLS),
        "checkout_categorical_features": list(CHECKOUT_CATEGORICAL_FEATURE_COLS),
        "live_order_categorical_features": list(LIVE_ORDER_CATEGORICAL_FEATURE_COLS),
        "forbidden_post_outcome_cols": list(FORBIDDEN_POST_OUTCOME_COLS),
        "feature_provenance": FEATURE_PROVENANCE,
        "pipeline_metrics": {
            "elapsed_seconds": round(elapsed_s, 2),
            "naive_memory_mb": naive_mb,
            "optimized_memory_mb": opt_mb,
            "memory_reduction_pct": reduction_rounded,
        },
    }
    (processed_dir / "dataset_provenance.json").write_text(
        json.dumps(provenance, indent=2), encoding="utf-8"
    )

    _write_week1_report(
        reports_dir=reports_dir,
        rows=len(features),
        tickets=len(enriched.support_tickets),
        breach_rate_pct=breach_rate_pct,
        naive_memory_mb=naive_mb,
        optimized_memory_mb=opt_mb,
        memory_reduction_pct=reduction_rounded,
        elapsed_seconds=round(elapsed_s, 2),
        provenance=provenance,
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

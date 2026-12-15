"""Vectorised temporal, cyclical, meal-slot, and IPL match-window features."""

import numpy as np
import pandas as pd


def add_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add cyclical hour/day encodings, meal-slot flags, and IPL match window flags.

    Args:
        df: Orders DataFrame containing ``order_placed_at`` (tz-aware ``Asia/Kolkata``).

    Returns:
        Copy of ``df`` augmented with temporal feature columns.
    """
    out = df.copy()
    ts = out["order_placed_at"]
    local_ts = ts.dt.tz_convert("Asia/Kolkata") if ts.dt.tz is not None else ts

    hours = local_ts.dt.hour.to_numpy(dtype=np.float32)
    minutes = local_ts.dt.minute.to_numpy(dtype=np.float32)
    frac_hour = hours + minutes / np.float32(60.0)
    dow = local_ts.dt.dayofweek.to_numpy(dtype=np.float32)

    out["hour_sin"] = np.sin(2.0 * np.pi * frac_hour / 24.0).astype(np.float32)
    out["hour_cos"] = np.cos(2.0 * np.pi * frac_hour / 24.0).astype(np.float32)
    out["day_of_week_sin"] = np.sin(2.0 * np.pi * dow / 7.0).astype(np.float32)
    out["day_of_week_cos"] = np.cos(2.0 * np.pi * dow / 7.0).astype(np.float32)
    out["is_weekend"] = (dow >= 5).astype(np.int8)

    # Meal-slot flags (Asia/Kolkata local time)
    out["is_breakfast"] = ((frac_hour >= 7.0) & (frac_hour < 11.0)).astype(np.int8)
    out["is_lunch"] = ((frac_hour >= 11.5) & (frac_hour < 15.5)).astype(np.int8)
    out["is_evening_snack"] = ((frac_hour >= 16.0) & (frac_hour < 19.0)).astype(np.int8)
    out["is_dinner"] = ((frac_hour >= 19.0) & (frac_hour < 23.0)).astype(np.int8)
    out["is_late_night"] = ((frac_hour >= 23.0) | (frac_hour < 4.0)).astype(np.int8)

    # IPL match night burst window: 19:30 to 23:30
    out["is_match_window"] = ((frac_hour >= 19.5) & (frac_hour <= 23.5)).astype(np.int8)
    return out

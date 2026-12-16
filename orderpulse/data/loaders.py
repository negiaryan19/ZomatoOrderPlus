"""Typed raw data loaders, cleaning routines, and chunked ping generators."""

import datetime
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd

from orderpulse.core.logging import get_logger

_logger = get_logger("orderpulse.data.loaders")

# Approximate Indian city centers for deterministic coordinate-to-city assignment
_CITY_CENTERS: dict[str, tuple[float, float]] = {
    "Bengaluru": (12.9716, 77.5946),
    "Mumbai": (19.0760, 72.8777),
    "Delhi NCR": (28.6139, 77.2090),
    "Hyderabad": (17.3850, 78.4867),
    "Pune": (18.5204, 73.8567),
    "Chennai": (13.0827, 80.2707),
    "Kolkata": (22.5726, 88.3639),
    "Jaipur": (26.9124, 75.7873),
    "Ahmedabad": (23.0225, 72.5714),
    "Kochi": (9.9312, 76.2673),
    "Chandigarh": (30.7333, 76.7794),
    "Indore": (22.7196, 75.8577),
    "Lucknow": (26.8467, 80.9462),
}

CITY_CODES: dict[str, str] = {
    "Bengaluru": "BLR",
    "Mumbai": "BOM",
    "Delhi NCR": "DEL",
    "Hyderabad": "HYD",
    "Pune": "PNQ",
    "Chennai": "MAA",
    "Kolkata": "CCU",
    "Jaipur": "JAI",
    "Ahmedabad": "AMD",
    "Kochi": "COK",
    "Chandigarh": "IXC",
    "Indore": "IDR",
    "Lucknow": "LKO",
}

TRAFFIC_CATEGORIES = ["Low", "Medium", "High", "Jam"]
CITY_TYPE_CATEGORIES = ["Metropolitan", "Urban", "Semi-Urban"]

RAW_ORDER_DTYPES: dict[str, str] = {
    "ID": "string",
    "Delivery_person_ID": "string",
    "Delivery_person_Age": "string",
    "Delivery_person_Ratings": "string",
    "Restaurant_latitude": "float32",
    "Restaurant_longitude": "float32",
    "Delivery_location_latitude": "float32",
    "Delivery_location_longitude": "float32",
    "Order_Date": "string",
    "Time_Orderd": "string",
    "Time_Order_picked": "string",
    "Weatherconditions": "string",
    "Road_traffic_density": "string",
    "Vehicle_condition": "Int8",
    "Type_of_order": "string",
    "Type_of_vehicle": "string",
    "multiple_deliveries": "string",
    "Festival": "string",
    "City": "string",
    "Time_taken(min)": "string",
}


def optimize_dataframe_memory(df: pd.DataFrame) -> pd.DataFrame:
    """Downcast float64/int64 columns and convert low-cardinality strings to category.

    Args:
        df: Input DataFrame to optimize in place on a copy.

    Returns:
        Memory-optimized DataFrame.
    """
    out = df.copy()
    for col in out.columns:
        series = out[col]
        if pd.api.types.is_float_dtype(series.dtype):
            out[col] = series.astype(np.float32)
        elif pd.api.types.is_integer_dtype(series.dtype) and not isinstance(
            series.dtype, pd.CategoricalDtype
        ):
            if str(series.dtype).startswith("Int"):
                # Keep nullable Int8/Int16 compact
                if series.dropna().empty:
                    out[col] = series.astype("Int8")
                else:
                    min_v, max_v = int(series.min()), int(series.max())
                    if min_v >= -128 and max_v <= 127:
                        out[col] = series.astype("Int8")
                    elif min_v >= -32768 and max_v <= 32767:
                        out[col] = series.astype("Int16")
                    else:
                        out[col] = series.astype("Int32")
            else:
                out[col] = pd.to_numeric(series, downcast="integer")
        elif (
            (
                pd.api.types.is_object_dtype(series.dtype)
                or pd.api.types.is_string_dtype(series.dtype)
            )
            and not col.endswith("_id")
            and col
            not in {
                "kitchen_note",
                "message",
                "text",
            }
        ):
            n_rows = max(len(series), 1)
            if series.nunique(dropna=True) / n_rows <= 0.5:
                out[col] = series.astype("category")
    return out


def _assign_nearest_city(lats: np.ndarray, lons: np.ndarray) -> pd.Categorical:
    """Assign each coordinate pair to the nearest Indian city center via vectorized NumPy."""
    city_names = list(_CITY_CENTERS.keys())
    centers = np.array([_CITY_CENTERS[c] for c in city_names], dtype=np.float32)
    pts = np.column_stack([lats, lons]).astype(np.float32)
    diff = pts[:, None, :] - centers[None, :, :]
    sq_dist = np.sum(diff * diff, axis=2)
    nearest_idx = np.argmin(sq_dist, axis=1)
    assigned = np.array(city_names, dtype=object)[nearest_idx]
    return pd.Categorical(assigned, categories=city_names)


def _repair_india_coordinates(df: pd.DataFrame) -> pd.DataFrame:
    """Repair negative coordinates inside the India bounding box and drop invalid points."""
    coord_cols = [
        "Restaurant_latitude",
        "Restaurant_longitude",
        "Delivery_location_latitude",
        "Delivery_location_longitude",
    ]
    out = df.copy()
    for col in coord_cols:
        vals = pd.to_numeric(out[col], errors="coerce").astype(np.float32)
        out[col] = np.abs(vals)

    valid_mask = (
        out["Restaurant_latitude"].between(6.0, 38.0)
        & out["Delivery_location_latitude"].between(6.0, 38.0)
        & out["Restaurant_longitude"].between(68.0, 98.0)
        & out["Delivery_location_longitude"].between(68.0, 98.0)
    )
    dropped = int((~valid_mask).sum())
    if dropped > 0:
        _logger.info("dropped_invalid_coordinates", count=dropped)
    return out.loc[valid_mask].copy()


def _clean_string_nulls(df: pd.DataFrame) -> pd.DataFrame:
    """Strip whitespace from string columns and normalize literal ``NaN`` strings to ``pd.NA``."""
    out = df.copy()
    for col in out.columns:
        if pd.api.types.is_string_dtype(out[col].dtype) or pd.api.types.is_object_dtype(
            out[col].dtype
        ):
            stripped = out[col].astype("string").str.strip()
            out[col] = stripped.replace({"NaN": pd.NA, "nan": pd.NA, "None": pd.NA, "": pd.NA})
    return out


def load_raw_orders(path: Path) -> pd.DataFrame:
    """Load and clean the raw Kaggle food-delivery CSV into typed columns.

    Args:
        path: Filesystem path to ``orders_base.csv``.

    Returns:
        Cleaned raw orders DataFrame with parsed timestamps, repaired coordinates,
        normalized categories, and ``Asia/Kolkata`` localization.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"Raw orders file not found at {path}. "
            "Download 'gauravmalik26/food-delivery-dataset' and save to data/raw/orders_base.csv."
        )

    raw = pd.read_csv(path, dtype=RAW_ORDER_DTYPES, na_values=["NaN", "NaN ", "nan", "NA", ""])
    before_bytes = int(raw.memory_usage(deep=True).sum())

    cleaned = _clean_string_nulls(raw)
    cleaned = _repair_india_coordinates(cleaned)

    # Parse Order_Date + Time_Orderd and Time_Order_picked with Asia/Kolkata timezone
    placed_str = (
        cleaned["Order_Date"].astype("string") + " " + cleaned["Time_Orderd"].astype("string")
    )
    picked_str = (
        cleaned["Order_Date"].astype("string") + " " + cleaned["Time_Order_picked"].astype("string")
    )

    placed_naive = pd.to_datetime(placed_str, format="mixed", dayfirst=True, errors="coerce")
    picked_naive = pd.to_datetime(picked_str, format="mixed", dayfirst=True, errors="coerce")
    valid_ts = placed_naive.notna() & picked_naive.notna()
    cleaned = cleaned.loc[valid_ts].copy()
    placed_naive = placed_naive.loc[valid_ts]
    picked_naive = picked_naive.loc[valid_ts]

    # Midnight roll-over fix: picked up next morning (e.g. order 23:52, picked 00:05)
    rollover_mask = picked_naive < placed_naive
    picked_naive = picked_naive.where(~rollover_mask, picked_naive + datetime.timedelta(days=1))

    order_placed_at = placed_naive.dt.tz_localize(
        "Asia/Kolkata", nonexistent="shift_forward", ambiguous="NaT"
    )
    picked_up_at = picked_naive.dt.tz_localize(
        "Asia/Kolkata", nonexistent="shift_forward", ambiguous="NaT"
    )
    tz_valid = order_placed_at.notna() & picked_up_at.notna()
    cleaned = cleaned.loc[tz_valid].copy()
    cleaned["order_placed_at"] = order_placed_at.loc[tz_valid]
    cleaned["picked_up_at"] = picked_up_at.loc[tz_valid]

    # Clean weather, traffic, city_type, vehicle_type, festival, multiple_deliveries, time taken
    weather_clean = (
        cleaned["Weatherconditions"]
        .astype("string")
        .str.replace(r"^conditions\s+", "", regex=True)
        .str.strip()
        .fillna("Sunny")
    )
    traffic_clean = cleaned["Road_traffic_density"].astype("string").str.strip().fillna("Medium")
    traffic_clean = traffic_clean.where(traffic_clean.isin(TRAFFIC_CATEGORIES), "Medium")

    city_type_clean = (
        cleaned["City"]
        .astype("string")
        .str.strip()
        .replace({"Metropolitian": "Metropolitan"})
        .fillna("Metropolitan")
    )
    city_type_clean = city_type_clean.where(city_type_clean.isin(CITY_TYPE_CATEGORIES), "Urban")

    vehicle_clean = cleaned["Type_of_vehicle"].astype("string").str.strip().fillna("motorcycle")
    festival_clean = (
        cleaned["Festival"].astype("string").str.strip().str.lower().eq("yes").fillna(False)
    )
    mult_deliv = (
        pd.to_numeric(cleaned["multiple_deliveries"], errors="coerce")
        .fillna(0)
        .clip(0, 3)
        .astype(np.int8)
    )
    actual_min = (
        cleaned["Time_taken(min)"]
        .astype("string")
        .str.replace(r"\(min\)\s*", "", regex=True)
        .str.strip()
    )
    actual_num = pd.to_numeric(actual_min, errors="coerce")
    cleaned = cleaned.loc[actual_num.notna()].copy()
    actual_num = actual_num.loc[cleaned.index].clip(1, 180).astype(np.int16)

    rest_lat = cleaned["Restaurant_latitude"].astype(np.float32)
    rest_lon = cleaned["Restaurant_longitude"].astype(np.float32)
    drop_lat = cleaned["Delivery_location_latitude"].astype(np.float32)
    drop_lon = cleaned["Delivery_location_longitude"].astype(np.float32)

    out = pd.DataFrame(
        {
            "source_id": cleaned["ID"].astype("string"),
            "rider_id": cleaned["Delivery_person_ID"].fillna("unknown").astype("category"),
            "rider_age": pd.to_numeric(cleaned["Delivery_person_Age"], errors="coerce")
            .fillna(28)
            .astype(np.int8),
            "rider_rating": pd.to_numeric(cleaned["Delivery_person_Ratings"], errors="coerce")
            .fillna(4.5)
            .astype(np.float32),
            "city": _assign_nearest_city(rest_lat.to_numpy(), rest_lon.to_numpy()),
            "city_type": pd.Categorical(
                city_type_clean.loc[cleaned.index], categories=CITY_TYPE_CATEGORIES
            ),
            "order_placed_at": cleaned["order_placed_at"],
            "picked_up_at": cleaned["picked_up_at"],
            "restaurant_lat": rest_lat,
            "restaurant_lon": rest_lon,
            "drop_lat": drop_lat,
            "drop_lon": drop_lon,
            "weather": weather_clean.loc[cleaned.index].astype("category"),
            "traffic_density": pd.Categorical(
                traffic_clean.loc[cleaned.index],
                categories=TRAFFIC_CATEGORIES,
                ordered=True,
            ),
            "vehicle_type": vehicle_clean.loc[cleaned.index].astype("category"),
            "multiple_deliveries": mult_deliv.loc[cleaned.index],
            "is_festival": festival_clean.loc[cleaned.index].astype(bool),
            "actual_delivery_min": actual_num,
        }
    ).reset_index(drop=True)

    after_bytes = int(out.memory_usage(deep=True).sum())
    _logger.info(
        "loaded_raw_orders",
        rows=len(out),
        raw_memory_mb=round(before_bytes / 1_048_576, 2),
        clean_memory_mb=round(after_bytes / 1_048_576, 2),
    )
    return out


def iter_ping_chunks(path: Path, chunksize: int = 50_000) -> Iterator[pd.DataFrame]:
    """Stream large ``rider_pings`` tables in fixed-size Parquet or CSV chunks.

    Args:
        path: Path to a ``rider_pings`` Parquet or CSV file.
        chunksize: Maximum rows yielded per chunk.

    Yields:
        Typed DataFrame chunks containing rider ping rows.
    """
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq

        parquet_file = pq.ParquetFile(path)
        for batch in parquet_file.iter_batches(batch_size=chunksize):
            yield batch.to_pandas()
        return

    reader = pd.read_csv(
        path,
        chunksize=chunksize,
        dtype={
            "order_id": "string",
            "rider_id": "category",
            "lat": "float32",
            "lon": "float32",
            "speed_kmph": "float32",
        },
        parse_dates=["ping_ts"],
    )
    yield from reader

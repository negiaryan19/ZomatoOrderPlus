"""Generate a realistic 45,593-row synthetic dev dataset matching Kaggle food-delivery schema.

Strictly for offline development/testing when the real Kaggle ``orders_base.csv`` is
not yet placed in ``data/raw/``. Models real delivery physics (distance, weather,
traffic, festival surge, batching, restaurant prep, and hourly load) so downstream ML
models, calibration, and agent workflows can be trained and verified end-to-end.
"""

import datetime
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from orderpulse.config import get_settings
from orderpulse.core.logging import configure_logging, get_logger
from orderpulse.features.geo import haversine_km

_logger = get_logger("orderpulse.data.dev_seed")


def generate_dev_orders_csv(
    output_path: Path,
    n_rows: int = 45_593,
    seed: int = 42,
    overwrite: bool = False,
) -> Path:
    """Create a realistic schema-exact ``orders_base.csv`` for offline dev runs.

    Args:
        output_path: Destination CSV path (usually ``data/raw/orders_base.csv``).
        n_rows: Number of rows (default 45,593 matching Kaggle dataset size).
        seed: Deterministic RNG seed.
        overwrite: Allow replacing an already-existing CSV file.

    Returns:
        Path to the written CSV file.
    """
    if output_path.exists() and not overwrite:
        raise FileExistsError(
            f"Refusing to overwrite existing orders CSV at {output_path}. "
            "Pass overwrite=True or --force to replace it."
        )
    rng = np.random.default_rng(seed)

    cities = [
        (12.9716, 77.5946, "Metropolitian "),
        (19.0760, 72.8777, "Metropolitian "),
        (28.6139, 77.2090, "Metropolitian "),
        (17.3850, 78.4867, "Metropolitian "),
        (18.5204, 73.8567, "Urban "),
        (13.0827, 80.2707, "Metropolitian "),
        (22.5726, 88.3639, "Metropolitian "),
        (26.9124, 75.7873, "Semi-Urban "),
    ]
    weathers = [
        "conditions Sunny",
        "conditions Cloudy",
        "conditions Windy",
        "conditions Fog",
        "conditions Stormy",
        "conditions Sandstorms",
    ]
    weather_probs = [0.30, 0.25, 0.15, 0.14, 0.11, 0.05]
    traffics = ["Low ", "Medium ", "High ", "Jam "]
    vehicles = ["motorcycle ", "scooter ", "electric_scooter ", "bicycle "]
    vehicle_probs = [0.58, 0.26, 0.12, 0.04]

    # 30-day span so chronological train/val/test split has clean day boundaries
    day_offsets = rng.integers(0, 30, size=n_rows)
    start_date = pd.Timestamp("2026-06-01")
    dates = [
        (start_date + datetime.timedelta(days=int(d))).strftime("%d-%m-%Y") for d in day_offsets
    ]

    # Realistic meal-hour distribution (peaks at lunch 12-14 and dinner 19-22)
    hour_choices = np.array([8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23])
    hour_weights = np.array(
        [
            0.02,
            0.03,
            0.03,
            0.05,
            0.10,
            0.11,
            0.07,
            0.04,
            0.04,
            0.05,
            0.07,
            0.11,
            0.13,
            0.09,
            0.04,
            0.02,
        ]
    )
    hour_weights = hour_weights / hour_weights.sum()
    hours = rng.choice(hour_choices, size=n_rows, p=hour_weights)
    mins = rng.choice([0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55], size=n_rows)

    placed_times = [f"{int(h):02d}:{int(m):02d}:00" for h, m in zip(hours, mins, strict=True)]
    prep_mins = rng.integers(6, 19, size=n_rows)
    picked_times: list[str] = []
    for h, m, p in zip(hours, mins, prep_mins, strict=True):
        total_m = int(h) * 60 + int(m) + int(p)
        ph, pm = (total_m // 60) % 24, total_m % 60
        picked_times.append(f"{ph:02d}:{pm:02d}:00")

    city_idx = rng.integers(0, len(cities), size=n_rows)
    # Create ~150 clusters per city for restaurant coordinates
    rest_cluster = rng.integers(0, 150, size=n_rows)
    cluster_lat_offsets = rng.normal(0.0, 0.045, size=(len(cities), 150)).astype(np.float32)
    cluster_lon_offsets = rng.normal(0.0, 0.045, size=(len(cities), 150)).astype(np.float32)
    cluster_prep_bias = rng.normal(0.0, 3.2, size=(len(cities), 150)).astype(np.float32)

    rest_lat = (
        np.array([cities[c][0] for c in city_idx], dtype=np.float32)
        + cluster_lat_offsets[city_idx, rest_cluster]
    )
    rest_lon = (
        np.array([cities[c][1] for c in city_idx], dtype=np.float32)
        + cluster_lon_offsets[city_idx, rest_cluster]
    )
    city_type_vals = [cities[c][2] for c in city_idx]

    # Delivery distance 0.6 to 10 km
    drop_lat = rest_lat + rng.uniform(-0.045, 0.045, size=n_rows).astype(np.float32)
    drop_lon = rest_lon + rng.uniform(-0.045, 0.045, size=n_rows).astype(np.float32)
    dist_km = haversine_km(
        rest_lat.astype(np.float64),
        rest_lon.astype(np.float64),
        drop_lat.astype(np.float64),
        drop_lon.astype(np.float64),
    )

    weather_vals = rng.choice(weathers, size=n_rows, p=weather_probs)
    # Traffic correlated with dinner/lunch rush
    is_peak = ((hours >= 19) & (hours <= 22)) | ((hours >= 12) & (hours <= 14))
    traffic_vals = np.where(
        is_peak,
        rng.choice(traffics, size=n_rows, p=[0.10, 0.25, 0.38, 0.27]),
        rng.choice(traffics, size=n_rows, p=[0.42, 0.35, 0.17, 0.06]),
    )
    vehicle_vals = rng.choice(vehicles, size=n_rows, p=vehicle_probs)
    mult_deliv_num = rng.choice([0, 1, 2, 3], size=n_rows, p=[0.42, 0.40, 0.14, 0.04])
    is_fest_bool = (day_offsets % 8 == 5) | (rng.random(n_rows) < 0.06)
    festival_vals = np.where(is_fest_bool, "Yes ", "No ")

    rider_ids = [
        f"IND{city_idx[i]:02d}RES{int(rng.integers(1, 35)):02d}DEL{int(rng.integers(1, 5)):02d}"
        for i in range(n_rows)
    ]
    ages = rng.integers(20, 42, size=n_rows)
    ratings = np.clip(rng.normal(4.55, 0.32, size=n_rows), 2.5, 5.0).round(1)

    # Physics-inspired nonlinear ground-truth delivery time so baselines + OrderPulseNet learn signal
    weather_penalty = np.select(
        [
            weather_vals == "conditions Stormy",
            weather_vals == "conditions Fog",
            weather_vals == "conditions Sandstorms",
            weather_vals == "conditions Cloudy",
        ],
        [10.5, 7.2, 6.0, 1.8],
        default=0.0,
    )
    traffic_penalty = np.select(
        [
            traffic_vals == "Jam ",
            traffic_vals == "High ",
            traffic_vals == "Medium ",
        ],
        [9.0, 5.0, 2.0],
        default=0.0,
    )
    city_base_eta = np.select(
        [
            np.array(city_type_vals) == "Metropolitian ",
            np.array(city_type_vals) == "Urban ",
        ],
        [10.0, 12.0],
        default=16.0,
    )
    # Nonlinear interaction terms + restaurant latent prep bias + weather*traffic surge
    interaction_surge = (
        0.55 * (weather_penalty > 5.0) * (traffic_penalty >= 5.0) * dist_km
        + 2.8 * (is_fest_bool & is_peak)
        + 1.7 * (mult_deliv_num >= 2) * (dist_km > 3.5)
        + 0.35 * np.maximum(0.0, 4.3 - ratings) * 5.0
    )
    true_time = (
        8.0
        + 2.6 * dist_km
        + city_base_eta
        + cluster_prep_bias[city_idx, rest_cluster]
        + weather_penalty
        + traffic_penalty
        + 2.4 * mult_deliv_num
        + interaction_surge
        + rng.normal(0.0, 2.1, size=n_rows)
    )
    # Occasional heavy tail outliers (flooded underpass etc.) to test Huber vs MSE
    outlier_mask = rng.random(n_rows) < 0.025
    true_time[outlier_mask] += rng.uniform(18.0, 38.0, size=int(outlier_mask.sum()))
    time_taken_int = np.clip(np.round(true_time), 10, 115).astype(int)

    # Inject small percentage of Kaggle raw quirks for loader resilience
    age_str = [str(int(a)) for a in ages]
    rating_str = [f"{r:.1f}" for r in ratings]
    mult_str = [str(int(m)) for m in mult_deliv_num]
    for idx in rng.choice(n_rows, size=min(250, n_rows), replace=False):
        age_str[idx] = "NaN "
    for idx in rng.choice(n_rows, size=min(250, n_rows), replace=False):
        rating_str[idx] = "NaN "
    for idx in rng.choice(n_rows, size=min(120, n_rows), replace=False):
        mult_str[idx] = "NaN "

    # Negative coords inside India bbox + 10 invalid zero coords
    rest_lat_out = rest_lat.copy()
    neg_idx = rng.choice(n_rows, size=min(40, n_rows), replace=False)
    rest_lat_out[neg_idx] = -rest_lat_out[neg_idx]
    rest_lat_out[0] = 0.0

    df = pd.DataFrame(
        {
            "ID": [f"0x{i:05x}" for i in range(n_rows)],
            "Delivery_person_ID": rider_ids,
            "Delivery_person_Age": age_str,
            "Delivery_person_Ratings": rating_str,
            "Restaurant_latitude": rest_lat_out,
            "Restaurant_longitude": rest_lon,
            "Delivery_location_latitude": drop_lat,
            "Delivery_location_longitude": drop_lon,
            "Order_Date": dates,
            "Time_Orderd": placed_times,
            "Time_Order_picked": picked_times,
            "Weatherconditions": weather_vals,
            "Road_traffic_density": traffic_vals,
            "Vehicle_condition": rng.integers(0, 3, size=n_rows),
            "Type_of_order": rng.choice(["Snack", "Meal", "Drinks", "Buffet"], size=n_rows),
            "Type_of_vehicle": vehicle_vals,
            "multiple_deliveries": mult_str,
            "Festival": festival_vals,
            "City": city_type_vals,
            "Time_taken(min)": [f"(min) {t}" for t in time_taken_int],
        }
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    _logger.info("generated_dev_orders_csv", path=str(output_path), rows=len(df))
    return output_path


if __name__ == "__main__":
    cfg = get_settings()
    configure_logging(cfg.log_level)
    force = "--force" in sys.argv[1:] or "--overwrite" in sys.argv[1:]
    generate_dev_orders_csv(
        cfg.resolve_path(cfg.raw_orders_path),
        seed=cfg.random_seed,
        overwrite=force,
    )

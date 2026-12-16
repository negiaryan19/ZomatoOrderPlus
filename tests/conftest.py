"""Shared pytest fixtures generating schema-exact raw order data for offline testing."""

import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


def generate_synthetic_raw_orders_csv(path: Path, n_rows: int = 1200, seed: int = 42) -> Path:
    """Create a synthetic raw CSV mirroring all quirks of the Kaggle food-delivery dataset.

    Includes ``"NaN "`` strings, ``"Metropolitian"`` spelling, ``"conditions "`` weather
    prefixes, ``"(min) "`` time strings, midnight rollovers, negative India coordinates,
    and one out-of-bounds zero coordinate row.

    Args:
        path: Target CSV path.
        n_rows: Number of rows to generate.
        seed: Deterministic seed.

    Returns:
        Path to generated CSV.
    """
    rng = np.random.default_rng(seed)
    city_centers = [
        (12.9716, 77.5946),
        (19.0760, 72.8777),
        (28.6139, 77.2090),
        (17.3850, 78.4867),
    ]
    weathers = [
        "conditions Sunny",
        "conditions Cloudy",
        "conditions Fog",
        "conditions Stormy",
        "conditions Windy",
        "conditions Sandstorms",
    ]
    traffics = ["Low ", "Medium ", "High ", "Jam "]
    city_types = ["Metropolitian ", "Urban ", "Semi-Urban "]
    vehicles = ["motorcycle ", "scooter ", "electric_scooter "]

    start_date = pd.Timestamp("2026-06-01")
    dates = [
        (start_date + datetime.timedelta(days=int(d))).strftime("%d-%m-%Y")
        for d in rng.integers(0, 30, size=n_rows)
    ]

    hours = rng.integers(8, 24, size=n_rows)
    mins = rng.choice([0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55], size=n_rows)
    # Force a few midnight roll-overs (ordered at 23:52, picked at 00:05)
    hours[:5] = 23
    mins[:5] = 52

    placed_times = [f"{int(h):02d}:{int(m):02d}:00" for h, m in zip(hours, mins, strict=True)]
    picked_times: list[str] = []
    for idx, (h, m) in enumerate(zip(hours, mins, strict=True)):
        if idx < 5:
            picked_times.append("00:05:00")
        else:
            total_m = int(h) * 60 + int(m) + int(rng.integers(5, 18))
            ph, pm = (total_m // 60) % 24, total_m % 60
            picked_times.append(f"{ph:02d}:{pm:02d}:00")

    center_idx = rng.integers(0, len(city_centers), size=n_rows)
    rest_lat = np.array([city_centers[i][0] for i in center_idx], dtype=np.float32) + rng.normal(
        0.0, 0.03, size=n_rows
    ).astype(np.float32)
    rest_lon = np.array([city_centers[i][1] for i in center_idx], dtype=np.float32) + rng.normal(
        0.0, 0.03, size=n_rows
    ).astype(np.float32)
    drop_lat = rest_lat + rng.uniform(-0.04, 0.04, size=n_rows).astype(np.float32)
    drop_lon = rest_lon + rng.uniform(-0.04, 0.04, size=n_rows).astype(np.float32)

    # Inject negative India coordinates (repairable via abs) and 1 zero coordinate (droppable)
    rest_lat[10:15] = -rest_lat[10:15]
    rest_lat[20] = 0.0
    rest_lon[20] = 0.0

    rider_ids = [
        f"BANRES{int(rng.integers(1, 80)):02d}DEL{int(rng.integers(1, 4)):02d}"
        for _ in range(n_rows)
    ]
    ages = [str(int(a)) for a in rng.integers(20, 40, size=n_rows)]
    ratings = [f"{r:.1f}" for r in rng.uniform(3.8, 5.0, size=n_rows)]
    ages[25] = "NaN "
    ratings[26] = "NaN "

    mult_deliv = [
        str(int(x)) for x in rng.choice([0, 1, 2, 3], size=n_rows, p=[0.4, 0.45, 0.12, 0.03])
    ]
    mult_deliv[30] = "NaN "
    festivals = rng.choice(["No ", "Yes "], size=n_rows, p=[0.9, 0.1])
    time_taken = [f"(min) {int(t)}" for t in rng.integers(15, 58, size=n_rows)]

    df = pd.DataFrame(
        {
            "ID": [f"0x{i:04x}" for i in range(n_rows)],
            "Delivery_person_ID": rider_ids,
            "Delivery_person_Age": ages,
            "Delivery_person_Ratings": ratings,
            "Restaurant_latitude": rest_lat,
            "Restaurant_longitude": rest_lon,
            "Delivery_location_latitude": drop_lat,
            "Delivery_location_longitude": drop_lon,
            "Order_Date": dates,
            "Time_Orderd": placed_times,
            "Time_Order_picked": picked_times,
            "Weatherconditions": rng.choice(weathers, size=n_rows),
            "Road_traffic_density": rng.choice(traffics, size=n_rows),
            "Vehicle_condition": rng.integers(0, 3, size=n_rows),
            "Type_of_order": rng.choice(["Snack", "Meal", "Drinks", "Buffet"], size=n_rows),
            "Type_of_vehicle": rng.choice(vehicles, size=n_rows),
            "multiple_deliveries": mult_deliv,
            "Festival": festivals,
            "City": rng.choice(city_types, size=n_rows),
            "Time_taken(min)": time_taken,
        }
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


@pytest.fixture
def sample_raw_csv(tmp_path: Path) -> Path:
    """Provide a realistic 1,200-row synthetic raw orders CSV path."""
    return generate_synthetic_raw_orders_csv(tmp_path / "orders_base.csv", n_rows=1200, seed=42)

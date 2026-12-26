"""Tests for data loading, enrichment, validation, maths, anti-leakage, and feature pipeline."""

import datetime
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics.pairwise import cosine_similarity

from orderpulse.config import Settings
from orderpulse.data.enrich import build_enriched_tables
from orderpulse.data.loaders import iter_ping_chunks, load_raw_orders, optimize_dataframe_memory
from orderpulse.data.validation import validate_orders_table, validate_supporting_tables
from orderpulse.features.geo import cosine_similarity_numpy, haversine_km
from orderpulse.features.pipeline import (
    CATEGORICAL_FEATURE_COLS,
    CHECKOUT_CATEGORICAL_FEATURE_COLS,
    CHECKOUT_DENSE_FEATURE_COLS,
    DENSE_FEATURE_COLS,
    FEATURE_PROVENANCE,
    FORBIDDEN_POST_OUTCOME_COLS,
    LIVE_ORDER_CATEGORICAL_FEATURE_COLS,
    LIVE_ORDER_DENSE_FEATURE_COLS,
    FeaturePipeline,
    build_feature_table,
    run_data_pipeline,
    time_based_split,
    validate_no_feature_leakage,
)
from orderpulse.features.rolling import compute_rolling_features


def _haversine_reference_scalar(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Pure math library reference Haversine distance in km."""
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2.0 * r * math.asin(math.sqrt(a))


def test_haversine_and_cosine_against_references() -> None:
    """Verify hand-coded NumPy Haversine and cosine similarity against reference math."""
    lat1 = np.array([12.9716, 19.0760], dtype=np.float64)
    lon1 = np.array([77.5946, 72.8777], dtype=np.float64)
    lat2 = np.array([12.9352, 19.1136], dtype=np.float64)
    lon2 = np.array([77.6245, 72.8697], dtype=np.float64)

    dists = haversine_km(lat1, lon1, lat2, lon2)
    for i in range(2):
        ref = _haversine_reference_scalar(lat1[i], lon1[i], lat2[i], lon2[i])
        assert abs(float(dists[i]) - ref) < 1e-3

    a = np.array([1.0, -2.5, 3.2, 0.4], dtype=np.float64)
    b = np.array([0.8, -1.0, 2.0, 1.5], dtype=np.float64)
    got_cos = cosine_similarity_numpy(a, b)
    ref_cos = float(cosine_similarity(a.reshape(1, -1), b.reshape(1, -1))[0, 0])
    assert abs(got_cos - ref_cos) < 1e-6
    assert cosine_similarity_numpy(np.zeros(4), b) == 0.0


def test_load_clean_enrich_and_validate(sample_raw_csv: Path, tmp_path: Path) -> None:
    """Verify cleaning fixes typos/rollovers/coords and enrichment builds valid 6-table data."""
    cleaned = load_raw_orders(sample_raw_csv)
    # Row 20 had (0.0, 0.0) coordinates so should be dropped
    assert len(cleaned) == 1199
    assert "Metropolitian" not in set(cleaned["city_type"].astype(str))
    assert (cleaned["picked_up_at"] >= cleaned["order_placed_at"]).all()
    assert cleaned["restaurant_lat"].between(6.0, 38.0).all()

    enriched = build_enriched_tables(cleaned, seed=42)
    assert enriched.orders["restaurant_id"].nunique() <= 1200
    assert enriched.orders["zone_id"].nunique() <= 180
    validate_supporting_tables(
        orders=enriched.orders,
        restaurants=enriched.restaurants,
        prep_logs=enriched.prep_logs,
        rider_pings=enriched.rider_pings,
        support_tickets=enriched.support_tickets,
    )

    pings_parquet = tmp_path / "pings.parquet"
    enriched.rider_pings.to_parquet(pings_parquet, index=False)
    chunks = list(iter_ping_chunks(pings_parquet, chunksize=1000))
    assert sum(len(c) for c in chunks) == len(enriched.rider_pings)


def test_rolling_features_strictly_leak_free() -> None:
    """Modifying future orders or tickets must NEVER change past order rolling features."""
    t0 = pd.Timestamp("2026-06-10 19:00:00", tz="Asia/Kolkata")
    t1 = pd.Timestamp("2026-06-10 19:15:00", tz="Asia/Kolkata")
    t2 = pd.Timestamp("2026-06-10 19:20:00", tz="Asia/Kolkata")

    orders = pd.DataFrame(
        {
            "order_id": [
                "ZMT-BLR-20260610-000001",
                "ZMT-BLR-20260610-000002",
                "ZMT-BLR-20260610-000003",
            ],
            "restaurant_id": ["RST-1", "RST-1", "RST-1"],
            "zone_id": ["BLR-ZONE-01", "BLR-ZONE-01", "BLR-ZONE-01"],
            "rider_id": ["RDR-1", "RDR-1", "RDR-1"],
            "customer_id": ["CUS-00000001", "CUS-00000001", "CUS-00000001"],
            "order_placed_at": [t0, t1, t2],
        }
    )
    tickets_base = pd.DataFrame(
        {
            "customer_id": ["CUS-00000001"],
            "created_at": [t0 + datetime.timedelta(minutes=5)],
            "resolution": ["credit"],
        }
    )
    pings_base = pd.DataFrame(
        {
            "rider_id": ["RDR-1", "RDR-1"],
            "ping_ts": [t0 - datetime.timedelta(minutes=5), t1 + datetime.timedelta(minutes=1)],
            "speed_kmph": [22.0, 45.0],
        }
    )

    base_out = compute_rolling_features(
        orders, rider_pings=pings_base, support_tickets=tickets_base
    )

    # Inject extra future orders & refund tickets AFTER t1 (at t2) -> t0 and t1 must be invariant!
    orders_future = pd.concat(
        [
            orders,
            pd.DataFrame(
                {
                    "order_id": ["ZMT-BLR-20260610-000004"],
                    "restaurant_id": ["RST-1"],
                    "zone_id": ["BLR-ZONE-01"],
                    "rider_id": ["RDR-1"],
                    "customer_id": ["CUS-00000001"],
                    "order_placed_at": [t2],
                }
            ),
        ],
        ignore_index=True,
    )
    tickets_future = pd.concat(
        [
            tickets_base,
            pd.DataFrame(
                {
                    "customer_id": ["CUS-00000001"],
                    "created_at": [
                        t1
                    ],  # exact same ts as order 2 -> allow_exact_matches=False excludes it!
                    "resolution": ["refund"],
                }
            ),
        ],
        ignore_index=True,
    )
    future_out = compute_rolling_features(
        orders_future, rider_pings=pings_base, support_tickets=tickets_future
    )

    assert base_out.loc[0, "kitchen_load_30m"] == 0.0
    assert base_out.loc[1, "kitchen_load_30m"] == 1.0
    assert base_out.loc[1, "refund_count_30d"] == 1.0
    assert base_out.loc[0, "rider_rolling_speed_kmph"] == 22.0

    # Invariance for t0 and t1
    for col in ("kitchen_load_30m", "zone_density_60m", "refund_count_30d"):
        assert float(base_out.loc[0, col]) == float(future_out.loc[0, col])
        assert float(base_out.loc[1, col]) == float(future_out.loc[1, col])


def test_time_based_split_zero_date_overlap(sample_raw_csv: Path) -> None:
    """Time-based split must have zero calendar date overlap across train/val/test."""
    cleaned = load_raw_orders(sample_raw_csv)
    enriched = build_enriched_tables(cleaned, seed=42)
    features = build_feature_table(
        enriched.orders,
        enriched.restaurants,
        enriched.prep_logs,
        enriched.rider_pings,
        enriched.support_tickets,
    )
    split = time_based_split(features)
    dates = features["order_placed_at"].dt.tz_convert("Asia/Kolkata").dt.date

    train_dates = set(dates[split == "train"])
    val_dates = set(dates[split == "val"])
    test_dates = set(dates[split == "test"])

    assert train_dates and val_dates and test_dates
    assert train_dates.isdisjoint(val_dates)
    assert val_dates.isdisjoint(test_dates)
    assert train_dates.isdisjoint(test_dates)
    assert max(train_dates) < min(val_dates)
    assert max(val_dates) < min(test_dates)


def test_memory_optimization_and_no_row_loops() -> None:
    """Verify >=60% DataFrame memory reduction and absence of iterrows/itertuples in package."""
    n = 4000
    naive = pd.DataFrame(
        {
            "city": np.random.default_rng(42)
            .choice(["Bengaluru", "Mumbai", "Delhi NCR"], size=n)
            .astype(object),
            "weather": np.random.default_rng(42)
            .choice(["Sunny", "Stormy", "Fog"], size=n)
            .astype(object),
            "traffic": np.random.default_rng(42)
            .choice(["Low", "Medium", "High", "Jam"], size=n)
            .astype(object),
            "val_a": np.ones(n, dtype=np.float64),
            "val_b": np.arange(n, dtype=np.int64),
        }
    )
    before = int(naive.memory_usage(deep=True).sum())
    after = int(optimize_dataframe_memory(naive).memory_usage(deep=True).sum())
    reduction = 1.0 - after / before
    assert reduction >= 0.60

    package_root = Path(__file__).resolve().parent.parent / "orderpulse"
    for py_file in package_root.rglob("*.py"):
        text = py_file.read_text(encoding="utf-8")
        assert ".iterrows(" not in text, f".iterrows found in {py_file}"
        assert ".itertuples(" not in text, f".itertuples found in {py_file}"


def test_run_data_pipeline_end_to_end(sample_raw_csv: Path, tmp_path: Path) -> None:
    """Run full Week 1 pipeline and verify Parquet outputs, 32 dense features, and unknown ID index 0."""
    processed_dir = tmp_path / "processed"
    reports_dir = tmp_path / "reports"
    cfg = Settings(
        raw_orders_path=sample_raw_csv,
        processed_dir=processed_dir,
        reports_dir=reports_dir,
        random_seed=42,
    )
    features, tickets = run_data_pipeline(cfg)

    assert len(DENSE_FEATURE_COLS) == 32
    assert (processed_dir / "features.parquet").exists()
    assert (processed_dir / "tickets.parquet").exists()
    assert (processed_dir / "feature_pipeline.pkl").exists()
    assert (processed_dir / "dataset_provenance.json").exists()
    assert (reports_dir / "week1.md").exists()
    assert "Memory savings" in (reports_dir / "week1.md").read_text(encoding="utf-8")
    assert not features[list(DENSE_FEATURE_COLS)].isna().any().any()
    assert len(tickets) > 0

    # Verify unknown entity IDs safely encode to index 0
    pipeline = FeaturePipeline().fit(features.loc[features["split"] == "train"])
    unseen = features.iloc[:2].copy()
    unseen["restaurant_id"] = "RST-UNSEEN-99999"
    unseen["zone_id"] = "UNSEEN-ZONE-99"
    encoded = pipeline.encode_categoricals(unseen)
    assert (encoded["restaurant_id"] == 0).all()
    assert (encoded["zone_id"] == 0).all()
    dense_mat = pipeline.transform_dense(unseen)
    assert dense_mat.shape == (2, 32)


def test_rolling_interleaved_entities_alignment() -> None:
    """Interleaved entity rows (A, B, A, B) must align rolling counts to original row positions."""
    t0 = pd.Timestamp("2026-06-10 19:00:00", tz="Asia/Kolkata")
    orders = pd.DataFrame(
        {
            "order_id": ["O0", "O1", "O2", "O3", "O4"],
            "restaurant_id": ["RST-A", "RST-B", "RST-A", "RST-B", "RST-A"],
            "zone_id": ["Z-1", "Z-2", "Z-1", "Z-2", "Z-1"],
            "rider_id": ["R-1", "R-2", "R-1", "R-2", "R-1"],
            "customer_id": ["C-1", "C-2", "C-1", "C-2", "C-1"],
            "order_placed_at": [
                t0,
                t0 + datetime.timedelta(minutes=5),
                t0 + datetime.timedelta(minutes=10),
                t0 + datetime.timedelta(minutes=15),
                t0 + datetime.timedelta(minutes=20),
            ],
        }
    )
    out = compute_rolling_features(orders)
    assert list(out["kitchen_load_30m"].astype(int)) == [0, 0, 1, 1, 2]
    assert list(out["zone_density_60m"].astype(int)) == [0, 0, 1, 1, 2]


def test_dev_seed_refuses_silent_overwrite(tmp_path: Path) -> None:
    """Seeding must refuse to overwrite an existing orders CSV unless overwrite=True."""
    from orderpulse.data.dev_seed import generate_dev_orders_csv

    out_csv = tmp_path / "orders_base.csv"
    out_csv.write_text("existing-real-data\n", encoding="utf-8")
    with pytest.raises(FileExistsError):
        generate_dev_orders_csv(out_csv, n_rows=10, seed=42)
    assert out_csv.read_text(encoding="utf-8") == "existing-real-data\n"


def test_festival_distribution_delivery_timestamps_and_pipeline_na(tmp_path: Path) -> None:
    """Verify balanced festival days across splits, post-placement ping/ticket bounds, and NA city/weather."""
    from orderpulse.data.dev_seed import generate_dev_orders_csv

    csv_path = generate_dev_orders_csv(tmp_path / "orders_base.csv", n_rows=1200, seed=11)
    cleaned = load_raw_orders(csv_path)
    enriched = build_enriched_tables(cleaned, seed=11)
    features = build_feature_table(
        enriched.orders,
        enriched.restaurants,
        enriched.prep_logs,
        enriched.rider_pings,
        enriched.support_tickets,
    )
    split = time_based_split(features)
    for sp in ("train", "val", "test"):
        rate = float(features.loc[split == sp, "is_festival"].mean())
        assert rate > 0.02, f"Missing festival orders in split {sp}: {rate}"

    # Verify ping and ticket timestamps align with order_placed_at + actual_delivery_min
    order_lookup = enriched.orders.set_index("order_id")
    first_ticket = enriched.support_tickets.iloc[0]
    t_ord = order_lookup.loc[str(first_ticket["order_id"])]
    min_ticket_ts = t_ord["order_placed_at"] + datetime.timedelta(
        minutes=int(t_ord["actual_delivery_min"])
    )
    max_ticket_ts = min_ticket_ts + datetime.timedelta(minutes=25)
    assert min_ticket_ts <= first_ticket["created_at"] <= max_ticket_ts

    # Rider pings for eligible post-pickup rides must end by order_placed_at + actual_delivery_min
    ping_max_by_order = enriched.rider_pings.groupby("order_id")["ping_ts"].max()
    eligible_checked = 0
    for oid_raw, placed_at, act_deliv, picked_at in zip(
        enriched.orders["order_id"],
        enriched.orders["order_placed_at"],
        enriched.orders["actual_delivery_min"],
        enriched.orders["picked_up_at"],
        strict=True,
    ):
        oid = str(oid_raw)
        delivered_ts = placed_at + datetime.timedelta(minutes=int(act_deliv))
        ride_min = (delivered_ts - picked_at).total_seconds() / 60.0
        if ride_min >= 1.0 and oid in ping_max_by_order.index:
            assert ping_max_by_order[oid] <= delivered_ts
            eligible_checked += 1
            if eligible_checked >= 15:
                break
    assert eligible_checked >= 1

    # Missing city/weather values must fall back to "unknown" and group medians must be used over global median
    na_df = features.iloc[:4].copy()
    na_df["city"] = pd.Series(
        [pd.NA, None, "Bengaluru", "Mumbai"], index=na_df.index, dtype="object"
    )
    na_df["weather"] = pd.Categorical([None, "Sunny", None, "Rainy"])
    na_df["distance_km"] = [2.0, 4.0, 20.0, 6.0]
    pipeline = FeaturePipeline().fit(na_df)
    grp_keys = set(pipeline.group_medians["distance_km"].keys())
    assert {("unknown", "unknown"), ("unknown", "Sunny"), ("Bengaluru", "unknown")} <= grp_keys
    assert "<NA>" not in {k[0] for k in grp_keys} | {k[1] for k in grp_keys}

    probe = na_df.iloc[[2]].copy()
    probe["distance_km"] = np.nan
    imputed = pipeline._impute_dense(probe)
    dist_idx = list(DENSE_FEATURE_COLS).index("distance_km")
    assert imputed[0, dist_idx] == pytest.approx(20.0)
    assert pipeline.global_medians["distance_km"] != pytest.approx(20.0)
    transformed = pipeline.transform_dense(na_df)
    assert np.isfinite(transformed).all()


def test_loaders_and_validation_edge_cases(tmp_path: Path) -> None:
    """Cover nullable Int8/Int16/Int32 downcasting, CSV ping chunking, and FK validation raises."""
    with pytest.raises(FileNotFoundError, match="Raw orders file not found"):
        load_raw_orders(tmp_path / "missing_orders.csv")

    mem_df = pd.DataFrame(
        {
            "all_na_int": pd.Series([pd.NA, pd.NA], dtype="Int64"),
            "small_int": pd.Series([10, pd.NA], dtype="Int64"),
            "mid_int": pd.Series([25000, -1000], dtype="Int64"),
            "big_int": pd.Series([100000, 200000], dtype="Int64"),
        }
    )
    opt_df = optimize_dataframe_memory(mem_df)
    assert str(opt_df["all_na_int"].dtype) == "Int8"
    assert str(opt_df["small_int"].dtype) == "Int8"
    assert str(opt_df["mid_int"].dtype) == "Int16"
    assert str(opt_df["big_int"].dtype) == "Int32"

    pings_csv = tmp_path / "pings.csv"
    pd.DataFrame(
        {
            "order_id": ["O-1", "O-2", "O-3"],
            "rider_id": ["R-1", "R-1", "R-2"],
            "lat": [12.9, 12.91, 12.92],
            "lon": [77.6, 77.61, 77.62],
            "speed_kmph": [22.0, 24.0, 18.0],
            "ping_ts": [
                "2026-06-15T12:00:00Z",
                "2026-06-15T12:05:00Z",
                "2026-06-15T12:10:00Z",
            ],
        }
    ).to_csv(pings_csv, index=False)
    chunks = list(iter_ping_chunks(pings_csv, chunksize=2))
    assert [len(c) for c in chunks] == [2, 1]

    from orderpulse.data.dev_seed import generate_dev_orders_csv

    raw_csv = generate_dev_orders_csv(tmp_path / "orders_base.csv", n_rows=20, seed=5)
    cleaned = load_raw_orders(raw_csv)
    enriched = build_enriched_tables(cleaned, seed=5)
    bad_orders = enriched.orders.copy()
    bad_orders.loc[bad_orders.index[0], "picked_up_at"] = bad_orders.loc[
        bad_orders.index[0], "order_placed_at"
    ] - datetime.timedelta(minutes=5)
    with pytest.raises(ValueError, match="picked_up_at must be >="):
        validate_orders_table(bad_orders)

    validate_supporting_tables(
        enriched.orders,
        enriched.restaurants,
        enriched.prep_logs,
        enriched.rider_pings,
        enriched.support_tickets,
    )

    orphan_rest_orders = enriched.orders.copy()
    orphan_rest_orders["restaurant_id"] = orphan_rest_orders["restaurant_id"].astype("string")
    orphan_rest_orders.loc[orphan_rest_orders.index[0], "restaurant_id"] = "RST-MISSING"
    with pytest.raises(ValueError, match="restaurant_id missing"):
        validate_supporting_tables(
            orphan_rest_orders,
            enriched.restaurants,
            enriched.prep_logs,
            enriched.rider_pings,
            enriched.support_tickets,
        )

    orphan_prep = enriched.prep_logs.copy()
    orphan_prep.loc[orphan_prep.index[0], "order_id"] = "O-ORPHAN"
    with pytest.raises(ValueError, match="prep_logs contains orphan"):
        validate_supporting_tables(
            enriched.orders,
            enriched.restaurants,
            orphan_prep,
            enriched.rider_pings,
            enriched.support_tickets,
        )

    orphan_pings = enriched.rider_pings.copy()
    orphan_pings.loc[orphan_pings.index[0], "order_id"] = "O-ORPHAN"
    with pytest.raises(ValueError, match="rider_pings contains orphan"):
        validate_supporting_tables(
            enriched.orders,
            enriched.restaurants,
            enriched.prep_logs,
            orphan_pings,
            enriched.support_tickets,
        )

    orphan_tickets = enriched.support_tickets.copy()
    orphan_tickets.loc[orphan_tickets.index[0], "order_id"] = "ZMT-BLR-20260615-999999"
    with pytest.raises(ValueError, match="support_tickets contains orphan"):
        validate_supporting_tables(
            enriched.orders,
            enriched.restaurants,
            enriched.prep_logs,
            enriched.rider_pings,
            orphan_tickets,
        )


def test_conditions_nan_rollover_and_preserved_columns(tmp_path: Path) -> None:
    """Verify 'conditions NaN' normalization, midnight rollover, and Kaggle metadata preservation."""
    from orderpulse.data.loaders import load_raw_orders_with_profile

    csv_path = tmp_path / "edge_orders.csv"
    csv_path.write_text(
        "ID,Delivery_person_ID,Delivery_person_Age,Delivery_person_Ratings,"
        "Restaurant_latitude,Restaurant_longitude,Delivery_location_latitude,Delivery_location_longitude,"
        "Order_Date,Time_Orderd,Time_Order_picked,Weatherconditions,Road_traffic_density,"
        "Vehicle_condition,Type_of_order,Type_of_vehicle,multiple_deliveries,Festival,City,Time_taken(min)\n"
        "0x1 ,RDR1 ,29,4.6,12.9716,77.5946,12.9916,77.6146,19-03-2022,23:55:00,00:08:00,"
        "conditions NaN,NaN ,2,Snack ,scooter ,1,No ,Metropolitian ,(min) 24\n"
        "0x2 ,RDR2 ,31,4.8,19.0760,72.8777,19.1060,72.9077,20-03-2022,12:10:00,12:25:00,"
        "conditions Stormy,Jam ,0,Meal ,motorcycle ,0,Yes ,Urban ,(min) 35\n",
        encoding="utf-8",
    )
    cleaned, profile = load_raw_orders_with_profile(csv_path)
    assert len(cleaned) == 2
    assert "NaN" not in set(cleaned["weather"].astype(str))
    assert profile["midnight_rollovers"] == 1
    assert profile["raw_null_counts"]["Weatherconditions"] == 1  # type: ignore[index]
    assert int(cleaned.loc[0, "vehicle_condition"]) == 2
    assert str(cleaned.loc[0, "order_type"]) == "Snack"
    delta_min = (
        cleaned.loc[0, "picked_up_at"] - cleaned.loc[0, "order_placed_at"]
    ).total_seconds() / 60.0
    assert delta_min == pytest.approx(13.0)


def test_feature_provenance_partition_and_fit_invariance(sample_raw_csv: Path) -> None:
    """Verify checkout/live partition, forbidden-column exclusion, and train-only fit invariance."""
    cleaned = load_raw_orders(sample_raw_csv)
    enriched = build_enriched_tables(cleaned, seed=42)
    features = build_feature_table(
        enriched.orders,
        enriched.restaurants,
        enriched.prep_logs,
        enriched.rider_pings,
        enriched.support_tickets,
    )
    features["split"] = time_based_split(features)

    assert set(CHECKOUT_DENSE_FEATURE_COLS).isdisjoint(set(LIVE_ORDER_DENSE_FEATURE_COLS))
    assert set(CHECKOUT_DENSE_FEATURE_COLS) | set(LIVE_ORDER_DENSE_FEATURE_COLS) == set(
        DENSE_FEATURE_COLS
    )
    assert set(CHECKOUT_CATEGORICAL_FEATURE_COLS).isdisjoint(
        set(LIVE_ORDER_CATEGORICAL_FEATURE_COLS)
    )
    assert set(CHECKOUT_CATEGORICAL_FEATURE_COLS) | set(LIVE_ORDER_CATEGORICAL_FEATURE_COLS) == set(
        CATEGORICAL_FEATURE_COLS
    )
    assert (set(DENSE_FEATURE_COLS) | set(CATEGORICAL_FEATURE_COLS)).isdisjoint(
        set(FORBIDDEN_POST_OUTCOME_COLS)
    )
    for col in (*DENSE_FEATURE_COLS, *CATEGORICAL_FEATURE_COLS, "kitchen_note"):
        assert col in FEATURE_PROVENANCE

    validate_no_feature_leakage(features)

    # Confirm FeaturePipeline.fit(train) is bit-for-bit invariant to mutated val/test rows
    base_pipe = FeaturePipeline().fit(features.loc[features["split"] == "train"])
    mutated = features.copy()
    mutated.loc[mutated["split"] != "train", "distance_km"] = 9999.0
    mutated.loc[mutated["split"] != "train", "order_value_inr"] = 99999.0
    mutated["weather"] = mutated["weather"].astype("string")
    mutated.loc[mutated["split"] != "train", "weather"] = "UNSEEN_EXTREME"
    mut_pipe = FeaturePipeline().fit(mutated.loc[mutated["split"] == "train"])
    assert base_pipe.global_medians == mut_pipe.global_medians
    assert base_pipe.cat_vocabs == mut_pipe.cat_vocabs
    np.testing.assert_array_equal(base_pipe.scaler.mean_, mut_pipe.scaler.mean_)

    # Confirm date-overlap detection raises ValueError
    bad_split = features.copy()
    first_val_idx = bad_split.index[bad_split["split"] == "val"][0]
    first_train_ts = bad_split.loc[bad_split["split"] == "train", "order_placed_at"].iloc[0]
    bad_split.loc[first_val_idx, "order_placed_at"] = first_train_ts
    with pytest.raises(ValueError, match="overlapping calendar dates"):
        validate_no_feature_leakage(bad_split)

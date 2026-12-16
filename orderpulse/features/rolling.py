"""Leak-free, time-windowed rolling and as-of historical feature computations."""

import datetime

import numpy as np
import pandas as pd


def compute_rolling_features(
    orders: pd.DataFrame,
    rider_pings: pd.DataFrame | None = None,
    support_tickets: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Compute leak-free historical rolling features strictly prior to ``order_placed_at``.

    Uses ``closed='left'`` time-based rolling windows and backward ``merge_asof`` with
    ``allow_exact_matches=False`` so neither same-timestamp nor future events ever leak.

    Args:
        orders: Orders DataFrame with ``order_id``, ``restaurant_id``, ``zone_id``,
            ``rider_id``, ``customer_id``, and ``order_placed_at``.
        rider_pings: Optional rider GPS ping DataFrame.
        support_tickets: Optional historical support ticket DataFrame.

    Returns:
        Copy of ``orders`` with ``kitchen_load_30m``, ``zone_density_60m``,
        ``rider_rolling_speed_kmph``, and ``refund_count_30d``.
    """
    out = orders.copy()
    out["_orig_pos"] = np.arange(len(out), dtype=np.int64)

    sorted_df = out.sort_values(["order_placed_at", "_orig_pos"]).reset_index(drop=True)
    sorted_df["_ones"] = np.float32(1.0)

    # 1. Trailing 30-min kitchen load per restaurant_id (sort by entity + time + _orig_pos so
    #    groupby().rolling() aligns 1-to-1 with row order before mapping back via unique _orig_pos)
    rest_sorted = sorted_df[["_orig_pos", "restaurant_id", "order_placed_at", "_ones"]].sort_values(
        ["restaurant_id", "order_placed_at", "_orig_pos"], kind="mergesort"
    )
    kitchen_roll = (
        rest_sorted.set_index("order_placed_at")
        .groupby("restaurant_id", sort=False, observed=True)["_ones"]
        .rolling("30min", closed="left")
        .sum()
    )
    rest_sorted["kitchen_load_30m"] = kitchen_roll.to_numpy(dtype=np.float32)
    kitchen_map = rest_sorted.set_index("_orig_pos")["kitchen_load_30m"]
    sorted_df["kitchen_load_30m"] = (
        sorted_df["_orig_pos"].map(kitchen_map).fillna(0.0).astype(np.float32)
    )

    # 2. Trailing 60-min zone order density per zone_id (closed='left' -> strictly < t)
    zone_sorted = sorted_df[["_orig_pos", "zone_id", "order_placed_at", "_ones"]].sort_values(
        ["zone_id", "order_placed_at", "_orig_pos"], kind="mergesort"
    )
    zone_roll = (
        zone_sorted.set_index("order_placed_at")
        .groupby("zone_id", sort=False, observed=True)["_ones"]
        .rolling("60min", closed="left")
        .sum()
    )
    zone_sorted["zone_density_60m"] = zone_roll.to_numpy(dtype=np.float32)
    zone_map = zone_sorted.set_index("_orig_pos")["zone_density_60m"]
    sorted_df["zone_density_60m"] = (
        sorted_df["_orig_pos"].map(zone_map).fillna(0.0).astype(np.float32)
    )

    # 3. Latest rider speed strictly before order_placed_at via pd.merge_asof
    if rider_pings is not None and not rider_pings.empty:
        pings = rider_pings[["rider_id", "ping_ts", "speed_kmph"]].copy()
        pings["rider_id"] = pings["rider_id"].astype("string")
        pings = pings.sort_values("ping_ts").reset_index(drop=True)

        # Compute trailing 3-ping mean speed per rider up to each ping_ts
        pings["rider_speed_smooth"] = (
            pings.groupby("rider_id", observed=True)["speed_kmph"]
            .transform(lambda s: s.rolling(window=3, min_periods=1).mean())
            .astype(np.float32)
        )

        left_orders = pd.DataFrame(
            {
                "_orig_pos": sorted_df["_orig_pos"].to_numpy(),
                "rider_id": sorted_df["rider_id"].astype("string"),
                "order_placed_at": sorted_df["order_placed_at"],
            }
        ).sort_values("order_placed_at")

        merged_pings = pd.merge_asof(
            left_orders,
            pings[["rider_id", "ping_ts", "rider_speed_smooth"]],
            left_on="order_placed_at",
            right_on="ping_ts",
            by="rider_id",
            direction="backward",
            allow_exact_matches=False,
            tolerance=datetime.timedelta(hours=2),
        )
        speed_map = merged_pings.set_index("_orig_pos")["rider_speed_smooth"]
        sorted_df["rider_rolling_speed_kmph"] = (
            sorted_df["_orig_pos"].map(speed_map).astype(np.float32)
        )
    else:
        sorted_df["rider_rolling_speed_kmph"] = np.float32(np.nan)

    # 4. Customer refund_count_30d strictly before order_placed_at
    if support_tickets is not None and not support_tickets.empty:
        claims = support_tickets.loc[
            support_tickets["resolution"].isin(["credit", "refund"]),
            ["customer_id", "created_at"],
        ].copy()
        if not claims.empty:
            claims["customer_id"] = claims["customer_id"].astype("string")
            claims = claims.sort_values("created_at").reset_index(drop=True)
            claims["_cum_claims"] = claims.groupby("customer_id").cumcount() + 1

            cust_orders = pd.DataFrame(
                {
                    "_orig_pos": sorted_df["_orig_pos"].to_numpy(),
                    "customer_id": sorted_df["customer_id"].astype("string"),
                    "t_now": sorted_df["order_placed_at"],
                    "t_30d_ago": sorted_df["order_placed_at"] - datetime.timedelta(days=30),
                }
            )

            now_asof = pd.merge_asof(
                cust_orders[["_orig_pos", "customer_id", "t_now"]].sort_values("t_now"),
                claims[["customer_id", "created_at", "_cum_claims"]],
                left_on="t_now",
                right_on="created_at",
                by="customer_id",
                direction="backward",
                allow_exact_matches=False,
            )
            ago_asof = pd.merge_asof(
                cust_orders[["_orig_pos", "customer_id", "t_30d_ago"]].sort_values("t_30d_ago"),
                claims[["customer_id", "created_at", "_cum_claims"]],
                left_on="t_30d_ago",
                right_on="created_at",
                by="customer_id",
                direction="backward",
                allow_exact_matches=False,
            )
            c_now = now_asof.set_index("_orig_pos")["_cum_claims"].fillna(0)
            c_ago = ago_asof.set_index("_orig_pos")["_cum_claims"].fillna(0)
            diff = (c_now - c_ago).clip(lower=0)
            sorted_df["refund_count_30d"] = (
                sorted_df["_orig_pos"].map(diff).fillna(0).astype(np.float32)
            )
        else:
            sorted_df["refund_count_30d"] = np.float32(0.0)
    else:
        sorted_df["refund_count_30d"] = np.float32(0.0)

    restored = (
        sorted_df.drop(columns=["_ones"])
        .sort_values("_orig_pos")
        .drop(columns=["_orig_pos"])
        .reset_index(drop=True)
    )
    return restored

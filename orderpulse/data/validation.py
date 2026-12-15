"""Pandera schema validation checks for cleaned and enriched tables."""

import pandas as pd
import pandera.pandas as pa
from pandera.typing import Series


class OrdersTableSchema(pa.DataFrameModel):
    """Pandera schema contract for the enriched ``orders`` table."""

    order_id: Series[str] = pa.Field(str_matches=r"^ZMT-[A-Z]+-\d{8}-\d{6}$", unique=True)
    customer_id: Series[str] = pa.Field(str_matches=r"^CUS-\d{8}$")
    restaurant_id: Series[str] = pa.Field(nullable=False)
    zone_id: Series[str] = pa.Field(nullable=False)
    rider_id: Series[str] = pa.Field(nullable=False)
    city: Series[str] = pa.Field(nullable=False)
    city_type: Series[str] = pa.Field(isin=["Metropolitan", "Urban", "Semi-Urban"])
    restaurant_lat: Series[float] = pa.Field(ge=6.0, le=38.0)
    restaurant_lon: Series[float] = pa.Field(ge=68.0, le=98.0)
    drop_lat: Series[float] = pa.Field(ge=6.0, le=38.0)
    drop_lon: Series[float] = pa.Field(ge=68.0, le=98.0)
    multiple_deliveries: Series[int] = pa.Field(ge=0, le=3)
    order_value_inr: Series[float] = pa.Field(gt=0.0, le=10000.0)
    promised_eta_min: Series[int] = pa.Field(ge=20, le=55)
    actual_delivery_min: Series[int] = pa.Field(ge=1, le=180)
    delay_min: Series[int] = pa.Field(ge=-60, le=160)
    sla_breach: Series[int] = pa.Field(isin=[0, 1])


class RestaurantsTableSchema(pa.DataFrameModel):
    """Pandera schema contract for the ``restaurants`` dimension table."""

    restaurant_id: Series[str] = pa.Field(unique=True)
    cuisine_primary: Series[str] = pa.Field(nullable=False)
    avg_prep_time_min: Series[float] = pa.Field(ge=5.0, le=90.0)
    kitchen_capacity: Series[int] = pa.Field(ge=1, le=100)
    rating: Series[float] = pa.Field(ge=1.0, le=5.0)


class SupportTicketsTableSchema(pa.DataFrameModel):
    """Pandera schema contract for the ``support_tickets`` table."""

    ticket_id: Series[str] = pa.Field(str_matches=r"^TKT-\d{8}$", unique=True)
    order_id: Series[str] = pa.Field(str_matches=r"^ZMT-[A-Z]+-\d{8}-\d{6}$")
    customer_id: Series[str] = pa.Field(str_matches=r"^CUS-\d{8}$")
    intent: Series[str] = pa.Field(
        isin=[
            "late_delivery",
            "cold_food",
            "missing_item",
            "spillage",
            "wrong_order",
            "refund_abuse",
        ]
    )
    resolution: Series[str] = pa.Field(
        isin=["no_action", "apology", "credit", "refund", "escalated"]
    )
    credit_inr: Series[float] = pa.Field(ge=0.0, le=5000.0)


def validate_orders_table(df: pd.DataFrame) -> pd.DataFrame:
    """Validate enriched ``orders`` DataFrame types, ranges, and timestamp ordering.

    Args:
        df: Enriched orders DataFrame.

    Returns:
        Validated DataFrame.

    Raises:
        ValueError: If ``picked_up_at < order_placed_at`` on any row.
    """
    check_df = df.copy()
    for col in (
        "order_id",
        "customer_id",
        "restaurant_id",
        "zone_id",
        "rider_id",
        "city",
        "city_type",
    ):
        check_df[col] = check_df[col].astype("string")
    for col in ("restaurant_lat", "restaurant_lon", "drop_lat", "drop_lon", "order_value_inr"):
        check_df[col] = check_df[col].astype(float)
    for col in (
        "multiple_deliveries",
        "promised_eta_min",
        "actual_delivery_min",
        "delay_min",
        "sla_breach",
    ):
        check_df[col] = check_df[col].astype(int)

    OrdersTableSchema.validate(check_df, lazy=True)

    if bool((df["picked_up_at"] < df["order_placed_at"]).any()):
        raise ValueError("picked_up_at must be >= order_placed_at for all orders")
    return df


def validate_supporting_tables(
    orders: pd.DataFrame,
    restaurants: pd.DataFrame,
    prep_logs: pd.DataFrame,
    rider_pings: pd.DataFrame,
    support_tickets: pd.DataFrame,
) -> None:
    """Validate referential integrity and schema constraints across all generated tables.

    Args:
        orders: Enriched ``orders`` DataFrame.
        restaurants: Enriched ``restaurants`` DataFrame.
        prep_logs: Enriched ``prep_logs`` DataFrame.
        rider_pings: Enriched ``rider_pings`` DataFrame.
        support_tickets: Enriched ``support_tickets`` DataFrame.

    Raises:
        ValueError: If foreign keys do not cleanly join to parent keys.
    """
    validate_orders_table(orders)

    rest_check = restaurants.copy()
    rest_check["restaurant_id"] = rest_check["restaurant_id"].astype("string")
    rest_check["cuisine_primary"] = rest_check["cuisine_primary"].astype("string")
    rest_check["avg_prep_time_min"] = rest_check["avg_prep_time_min"].astype(float)
    rest_check["kitchen_capacity"] = rest_check["kitchen_capacity"].astype(int)
    rest_check["rating"] = rest_check["rating"].astype(float)
    RestaurantsTableSchema.validate(rest_check, lazy=True)

    if not support_tickets.empty:
        ticket_check = support_tickets.copy()
        for col in ("ticket_id", "order_id", "customer_id", "intent", "resolution"):
            ticket_check[col] = ticket_check[col].astype("string")
        ticket_check["credit_inr"] = ticket_check["credit_inr"].astype(float)
        SupportTicketsTableSchema.validate(ticket_check, lazy=True)

    order_ids = set(orders["order_id"].astype(str))
    rest_ids = set(restaurants["restaurant_id"].astype(str))

    if not set(orders["restaurant_id"].astype(str)).issubset(rest_ids):
        raise ValueError("orders contains restaurant_id missing from restaurants")
    if not set(prep_logs["order_id"].astype(str)).issubset(order_ids):
        raise ValueError("prep_logs contains orphan order_id")
    if not set(rider_pings["order_id"].astype(str)).issubset(order_ids):
        raise ValueError("rider_pings contains orphan order_id")
    if not set(support_tickets["order_id"].astype(str)).issubset(order_ids):
        raise ValueError("support_tickets contains orphan order_id")

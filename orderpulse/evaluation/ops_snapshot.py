"""Pure typed Ops Manager aggregation helpers powering the Streamlit risk & audit dashboard."""

import json
from pathlib import Path
from typing import cast

import pandas as pd


def compute_zone_risk_summary(features_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate order counts, average delay, SLA breach rate, and coordinates per zone."""
    if features_df.empty:
        return pd.DataFrame(
            columns=[
                "zone_id",
                "city",
                "orders",
                "avg_delay_min",
                "sla_breach_rate",
                "avg_zone_density_60m",
                "lat",
                "lon",
            ]
        )

    agg = (
        features_df.groupby("zone_id", observed=True, as_index=False)
        .agg(
            city=("city", "first"),
            orders=("order_id", "count"),
            avg_delay_min=("delay_min", "mean"),
            sla_breach_rate=("sla_breach", "mean"),
            avg_zone_density_60m=("zone_density_60m", "mean"),
            lat=("drop_lat", "mean"),
            lon=("drop_lon", "mean"),
        )
        .sort_values(["sla_breach_rate", "avg_delay_min"], ascending=False)
        .reset_index(drop=True)
    )
    for col in ("avg_delay_min", "sla_breach_rate", "avg_zone_density_60m", "lat", "lon"):
        agg[col] = agg[col].astype("float64")
    agg["avg_delay_min"] = agg["avg_delay_min"].round(2)
    agg["sla_breach_rate"] = (agg["sla_breach_rate"] * 100.0).round(2)
    agg["avg_zone_density_60m"] = agg["avg_zone_density_60m"].round(2)
    agg["orders"] = agg["orders"].astype("int64")
    return agg


def pick_sample_delayed_order(
    features_df: pd.DataFrame,
    min_delay_min: int = 18,
    default: tuple[str, str] = ("ZMT-CCU-20260621-000007", "CUS-00000774"),
) -> tuple[str, str]:
    """Select an existing delayed ``(order_id, customer_id)`` pair for dashboard demos."""
    if features_df.empty or not {"order_id", "customer_id"}.issubset(features_df.columns):
        return default
    candidates = features_df
    if "delay_min" in features_df.columns:
        delayed = features_df.loc[features_df["delay_min"] >= min_delay_min]
        if not delayed.empty:
            candidates = delayed
    row = candidates.iloc[0]
    return str(row["order_id"]), str(row["customer_id"])


def read_recent_jsonl(path: Path, limit: int = 100) -> list[dict[str, object]]:
    """Load the latest ``limit`` valid JSON records from a JSONL ledger or audit file."""
    if not path.exists():
        return []
    records: list[dict[str, object]] = []
    for raw in path.read_text(encoding="utf-8").splitlines()[-limit:]:
        if not raw.strip():
            continue
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            records.append(cast(dict[str, object], parsed))
    return list(reversed(records))


def load_eval_reports(reports_dir: Path) -> dict[str, dict[str, object]]:
    """Load saved JSON evaluation reports from ``reports/`` if present."""
    loaded: dict[str, dict[str, object]] = {}
    for name in ("model_eval", "rag_eval", "agent_eval"):
        p = reports_dir / f"{name}.json"
        if p.exists():
            loaded[name] = cast(dict[str, object], json.loads(p.read_text(encoding="utf-8")))
    return loaded

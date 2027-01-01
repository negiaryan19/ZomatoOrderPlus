"""Pure typed Ops Manager aggregation helpers powering the Streamlit risk & audit dashboard."""

import json
from collections.abc import Iterable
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
    for name in (
        "model_eval",
        "rag_eval",
        "agent_eval",
        "drift_report",
        "live_eval",
        "business_cost_eval",
        "dataset_provenance",
    ):
        p = reports_dir / f"{name}.json"
        if p.exists():
            loaded[name] = cast(dict[str, object], json.loads(p.read_text(encoding="utf-8")))
    return loaded


def load_experiments_table(reports_dir: Path) -> pd.DataFrame:
    """Load ``reports/week2_experiments.csv`` when available."""
    csv_path = reports_dir / "week2_experiments.csv"
    if not csv_path.exists():
        return pd.DataFrame()
    return pd.read_csv(csv_path)


def load_phase2_eval_state(reports_dir: Path) -> dict[str, object]:
    """Load Phase 2 run index, latest completed run details, and human-review status."""
    from orderpulse.evaluation.experiment_tracker import load_phase2_runs
    from orderpulse.evaluation.human_review import compute_human_auto_agreement

    runs_dir = reports_dir / "phase2_runs"
    index_rows = [
        row for row in load_phase2_runs(runs_dir) if row.get("evaluation_split", "eval") == "eval"
    ]
    latest_details: list[dict[str, object]] = []
    for row in index_rows[:10]:
        fname = str(row.get("file") or "")
        run_path = runs_dir / fname
        if fname and run_path.exists():
            latest_details.append(
                cast(dict[str, object], json.loads(run_path.read_text(encoding="utf-8")))
            )
    hr_csv = reports_dir / "human_review_template.csv"
    try:
        hr_summary = compute_human_auto_agreement(
            hr_csv, responses_csv=reports_dir / "human_review_responses.csv"
        )
    except ValueError as exc:
        hr_summary = {"status": "INVALID_REVIEW_DATA", "note": str(exc)}
    return {
        "index": index_rows,
        "details": latest_details,
        "human_review": hr_summary,
    }


def parse_sse_resolution_events(
    lines: Iterable[str],
) -> tuple[str, dict[str, object] | None, str | None]:
    """Parse SSE ``data:`` lines from ``/v1/agent/resolve/stream`` into text, final payload, and error."""
    tokens: list[str] = []
    final_payload: dict[str, object] | None = None
    error_detail: str | None = None

    for raw in lines:
        stripped = raw.strip()
        if not stripped.startswith("data:"):
            continue
        body = stripped[5:].strip()
        if not body:
            continue
        try:
            event = json.loads(body)
        except json.JSONDecodeError:
            continue
        if not isinstance(event, dict):
            continue
        ev_type = event.get("type")
        if ev_type == "token":
            tokens.append(str(event.get("text", "")))
        elif ev_type == "final":
            final_payload = cast(dict[str, object], event)
        elif ev_type == "error":
            error_detail = str(event.get("detail") or "Stream resolution failed")

    return "".join(tokens).strip(), final_payload, error_detail

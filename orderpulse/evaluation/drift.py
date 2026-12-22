"""Automated Population Stability Index (PSI) drift check and CI/ops gate."""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Sequence

import numpy as np
import pandas as pd

from orderpulse.config import Settings, get_settings
from orderpulse.core.logging import configure_logging, get_logger
from orderpulse.evaluation.model_eval import compute_psi

_logger = get_logger("orderpulse.evaluation.drift")

DEFAULT_DRIFT_FEATURES: tuple[str, ...] = (
    "distance_km",
    "kitchen_load_30m",
    "zone_density_60m",
    "order_value_inr",
)


def run_drift_check(
    settings: Settings | None = None,
    threshold: float = 0.2,
    features: tuple[str, ...] = DEFAULT_DRIFT_FEATURES,
    write_report: bool = True,
) -> dict[str, object]:
    """Compare train vs. test feature distributions with PSI and evaluate alert threshold.

    Args:
        settings: Optional application settings overriding defaults.
        threshold: Maximum allowed PSI per feature before flagging drift.
        features: Numeric feature column names to monitor.
        write_report: When ``True``, write JSON report to ``reports/drift_report.json``.

    Returns:
        Structured drift report dict containing ``psi``, ``max_psi``, ``alerts``, and ``passed``.
    """
    if not math.isfinite(threshold) or threshold < 0.0:
        raise ValueError(f"Drift threshold must be a finite non-negative number, got {threshold}")

    cfg = settings or get_settings()
    configure_logging(cfg.log_level)

    processed_dir = cfg.resolve_path(cfg.processed_dir)
    feat_path = processed_dir / "features.parquet"
    if not feat_path.exists():
        raise FileNotFoundError(
            f"Features table not found at {feat_path}. Run `orderpulse data` first."
        )

    df = pd.read_parquet(feat_path)
    if "split" not in df.columns:
        raise ValueError("features.parquet is missing required 'split' column.")

    train_df = df.loc[df["split"] == "train"]
    test_df = df.loc[df["split"] == "test"]
    if train_df.empty or test_df.empty:
        raise ValueError(
            f"Drift check requires non-empty train and test splits (train={len(train_df)}, test={len(test_df)})."
        )

    psi_values: dict[str, float] = {}
    raw_scores: list[float] = []
    alerts: list[str] = []
    skipped_features: list[str] = []

    for col in features:
        if col not in df.columns:
            skipped_features.append(col)
            continue
        exp = pd.to_numeric(train_df[col], errors="coerce").to_numpy(dtype=np.float64)
        act = pd.to_numeric(test_df[col], errors="coerce").to_numpy(dtype=np.float64)
        exp = exp[np.isfinite(exp)]
        act = act[np.isfinite(act)]
        if exp.size == 0 or act.size == 0:
            skipped_features.append(col)
            continue
        raw_score = compute_psi(exp, act)
        raw_scores.append(raw_score)
        psi_values[col] = round(raw_score, 4)
        if raw_score > threshold:
            alerts.append(col)

    if not psi_values:
        raise ValueError(f"No valid numeric drift feature columns found among {list(features)}.")

    max_psi = round(max(raw_scores), 4)
    passed = len(alerts) == 0
    report: dict[str, object] = {
        "threshold": float(threshold),
        "train_rows": len(train_df),
        "test_rows": len(test_df),
        "psi": psi_values,
        "skipped_features": skipped_features,
        "max_psi": max_psi,
        "alerts": alerts,
        "passed": passed,
    }

    if write_report:
        reports_dir = cfg.resolve_path(cfg.reports_dir)
        reports_dir.mkdir(parents=True, exist_ok=True)
        out_path = reports_dir / "drift_report.json"
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    log_fn = _logger.info if passed else _logger.warning
    log_fn(
        "drift_check_complete",
        passed=passed,
        threshold=float(threshold),
        max_psi=max_psi,
        alerts=alerts,
        psi=psi_values,
    )
    return report


def main(argv: Sequence[str] | None = None, settings: Settings | None = None) -> int:
    """CLI entrypoint exiting ``0`` when drift check passes and ``1`` on alert."""
    parser = argparse.ArgumentParser(
        prog="orderpulse-drift",
        description="Run automated PSI feature drift check between train and test splits.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.2,
        help="Maximum allowed PSI per feature before triggering a drift alert.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    report = run_drift_check(settings=settings, threshold=float(args.threshold))
    return 0 if bool(report["passed"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())

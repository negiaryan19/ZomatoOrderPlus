"""Champion vs. challenger model shadow comparison and automated promotion gate."""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Sequence
from typing import cast

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    mean_absolute_error,
    root_mean_squared_error,
)
from torch.utils.data import DataLoader

from orderpulse.config import Settings, get_settings
from orderpulse.core.logging import configure_logging, get_logger
from orderpulse.models.calibration import (
    calibrate_logits,
    conformal_interval_coverage,
    ece,
    evaluate_cost_at_threshold,
)
from orderpulse.models.dataset import (
    OrderBatch,
    OrderDataset,
    order_collate_fn,
    precompute_kitchen_note_embeddings,
)
from orderpulse.models.registry import LoadedModelBundle, ModelRegistry
from orderpulse.models.trainer import predict_dataset

_logger = get_logger("orderpulse.models.shadow")


def _evaluate_bundle_on_test(
    bundle: LoadedModelBundle,
    test_df: pd.DataFrame,
    test_text_embs: np.ndarray,
) -> dict[str, object]:
    """Compute standardized offline test metrics for a single registry bundle."""
    ds = OrderDataset(test_df, bundle.pipeline, test_text_embs)
    loader: DataLoader[OrderBatch] = DataLoader(
        ds,
        batch_size=1024,
        shuffle=False,
        collate_fn=order_collate_fn,
    )
    preds_reg, logits, y_reg, y_cls = predict_dataset(bundle.model, loader)
    cal_probs = calibrate_logits(logits, bundle.temperature, bundle.calibration_bias)
    preds_bin = (cal_probs >= bundle.optimal_threshold).astype(np.int32)

    mae = float(mean_absolute_error(y_reg, preds_reg))
    rmse = float(root_mean_squared_error(y_reg, preds_reg))
    pr_auc = float(average_precision_score(y_cls, cal_probs)) if len(np.unique(y_cls)) > 1 else 0.0
    f1 = float(f1_score(y_cls, preds_bin, zero_division=0))
    ece_cal = float(ece(cal_probs, y_cls))

    stormy_mask = (test_df["weather"].astype(str) == "Stormy").to_numpy()
    fest_mask = test_df["is_festival"].astype(bool).to_numpy()
    sf_mask = stormy_mask & fest_mask
    stormy_festival_mae = (
        float(mean_absolute_error(y_reg[sf_mask], preds_reg[sf_mask])) if sf_mask.any() else mae
    )

    _, _, savings_1k = evaluate_cost_at_threshold(
        cal_probs, y_cls, threshold=bundle.optimal_threshold
    )
    conformal_cov = (
        float(conformal_interval_coverage(preds_reg, y_reg, bundle.conformal_q90))
        if bundle.conformal_q90 is not None
        else None
    )

    return {
        "version": bundle.version,
        "mae": mae,
        "rmse": rmse,
        "pr_auc": pr_auc,
        "f1": f1,
        "ece_calibrated": ece_cal,
        "stormy_festival_mae": stormy_festival_mae,
        "conformal_q90": bundle.conformal_q90,
        "conformal_test_coverage": conformal_cov,
        "tau_star": float(bundle.optimal_threshold),
        "test_savings_per_1k_inr": float(savings_1k),
    }


def _round_metrics_for_report(metrics: dict[str, object]) -> dict[str, object]:
    """Return display-rounded copy of raw evaluation metrics."""

    def _opt_round(val: object, digits: int = 4) -> float | None:
        if val is None:
            return None
        return round(float(cast(int | float, val)), digits)

    return {
        "version": metrics["version"],
        "mae": _opt_round(metrics["mae"], 4),
        "rmse": _opt_round(metrics["rmse"], 4),
        "pr_auc": _opt_round(metrics["pr_auc"], 4),
        "f1": _opt_round(metrics["f1"], 4),
        "ece_calibrated": _opt_round(metrics["ece_calibrated"], 4),
        "stormy_festival_mae": _opt_round(metrics["stormy_festival_mae"], 4),
        "conformal_q90": _opt_round(metrics["conformal_q90"], 4),
        "conformal_test_coverage": _opt_round(metrics["conformal_test_coverage"], 4),
        "tau_star": _opt_round(metrics["tau_star"], 4),
        "test_savings_per_1k_inr": _opt_round(metrics["test_savings_per_1k_inr"], 2),
    }


def evaluate_promotion_gates(
    champion: dict[str, object],
    challenger: dict[str, object],
    max_mae_regression: float = 0.0,
    max_ece_regression: float = 0.005,
    max_stormy_mae_regression: float = 0.10,
    max_pr_auc_regression: float = 0.01,
) -> list[str]:
    """Return gate failure descriptions comparing challenger against champion metrics."""
    for name, val in (
        ("max_mae_regression", max_mae_regression),
        ("max_ece_regression", max_ece_regression),
        ("max_stormy_mae_regression", max_stormy_mae_regression),
        ("max_pr_auc_regression", max_pr_auc_regression),
    ):
        if not math.isfinite(val) or val < 0.0:
            raise ValueError(f"{name} must be a finite non-negative number, got {val}")

    def _num(d: dict[str, object], key: str) -> float:
        raw = d[key]
        return float(cast(int | float, raw))

    failures: list[str] = []
    mae_limit = _num(champion, "mae") + max_mae_regression
    if _num(challenger, "mae") > mae_limit:
        failures.append(
            f"MAE regressed: challenger={_num(challenger, 'mae'):.4f} > limit={mae_limit:.4f}"
        )

    ece_limit = _num(champion, "ece_calibrated") + max_ece_regression
    if _num(challenger, "ece_calibrated") > ece_limit:
        failures.append(
            f"Calibrated ECE regressed: challenger={_num(challenger, 'ece_calibrated'):.4f} > limit={ece_limit:.4f}"
        )

    sf_limit = _num(champion, "stormy_festival_mae") + max_stormy_mae_regression
    if _num(challenger, "stormy_festival_mae") > sf_limit:
        failures.append(
            f"Stormy/Festival MAE regressed: challenger={_num(challenger, 'stormy_festival_mae'):.4f} > limit={sf_limit:.4f}"
        )

    pr_limit = _num(champion, "pr_auc") - max_pr_auc_regression
    if _num(challenger, "pr_auc") < pr_limit:
        failures.append(
            f"PR-AUC regressed: challenger={_num(challenger, 'pr_auc'):.4f} < limit={pr_limit:.4f}"
        )

    return failures


def _render_shadow_markdown(report: dict[str, object]) -> str:
    """Render concise Markdown comparison report for champion vs. challenger."""
    champ = cast(dict[str, object], report["champion"])
    chall = cast(dict[str, object], report["challenger"])
    deltas = cast(dict[str, float], report["deltas"])
    passed = bool(report["passed"])
    failures = cast(list[str], report["failures"])

    verdict = "PASS — eligible for promotion" if passed else "BLOCKED — gate regression detected"
    lines = [
        "# OrderPulse Shadow / Challenger Evaluation Report",
        "",
        f"- **Champion:** `{champ['version']}`",
        f"- **Challenger:** `{chall['version']}`",
        f"- **Test rows:** `{report['test_rows']}`",
        f"- **Verdict:** **{verdict}**",
        "",
        "| Metric | Champion | Challenger | Delta (Challenger - Champion) |",
        "| :--- | ---: | ---: | ---: |",
        f"| Delay MAE (min) | {champ['mae']} | {chall['mae']} | {deltas['mae']:+.4f} |",
        f"| Delay RMSE (min) | {champ['rmse']} | {chall['rmse']} | {deltas['rmse']:+.4f} |",
        f"| Stormy/Festival MAE (min) | {champ['stormy_festival_mae']} | {chall['stormy_festival_mae']} | {deltas['stormy_festival_mae']:+.4f} |",
        f"| SLA Breach PR-AUC | {champ['pr_auc']} | {chall['pr_auc']} | {deltas['pr_auc']:+.4f} |",
        f"| SLA Breach F1 | {champ['f1']} | {chall['f1']} | {deltas['f1']:+.4f} |",
        f"| Calibrated ECE | {champ['ece_calibrated']} | {chall['ece_calibrated']} | {deltas['ece_calibrated']:+.4f} |",
        f"| Savings / 1k Orders (INR) | ₹{champ['test_savings_per_1k_inr']} | ₹{chall['test_savings_per_1k_inr']} | ₹{deltas['test_savings_per_1k_inr']:+.2f} |",
        "",
    ]
    if failures:
        lines.append("## Gate Failures")
        lines.append("")
        for msg in failures:
            lines.append(f"- {msg}")
        lines.append("")
    return "\n".join(lines)


def compare_champion_vs_challenger(
    challenger_version: str,
    champion_version: str | None = None,
    settings: Settings | None = None,
    write_report: bool = True,
    max_mae_regression: float = 0.0,
    max_ece_regression: float = 0.005,
    max_stormy_mae_regression: float = 0.10,
    max_pr_auc_regression: float = 0.01,
) -> dict[str, object]:
    """Evaluate champion and challenger registry versions on identical test data and gate promotion."""
    chall_ver = challenger_version.strip()
    if not chall_ver:
        raise ValueError("challenger_version must be a non-empty registry version tag.")

    cfg = settings or get_settings()
    configure_logging(cfg.log_level)

    processed_dir = cfg.resolve_path(cfg.processed_dir)
    feat_path = processed_dir / "features.parquet"
    if not feat_path.exists():
        raise FileNotFoundError(
            f"Features table not found at {feat_path}. Run `orderpulse data` first."
        )

    features = pd.read_parquet(feat_path)
    if "split" not in features.columns:
        raise ValueError("features.parquet is missing required 'split' column.")
    test_mask = (features["split"] == "test").to_numpy()
    test_df = features.loc[test_mask].reset_index(drop=True)
    if test_df.empty:
        raise ValueError("Shadow evaluation requires a non-empty 'test' split.")

    registry = ModelRegistry(cfg.resolve_path(cfg.models_dir))
    champ_ver = (champion_version or "").strip() or registry.get_promoted_version()
    champ_bundle = registry.load(champ_ver)
    chall_bundle = registry.load(chall_ver)

    text_embs = precompute_kitchen_note_embeddings(
        features,
        cache_path=processed_dir / "kitchen_note_embeddings.parquet",
        model_name=cfg.embedding_model_name,
    )
    test_text = text_embs[test_mask]

    champ_metrics = _evaluate_bundle_on_test(champ_bundle, test_df, test_text)
    chall_metrics = _evaluate_bundle_on_test(chall_bundle, test_df, test_text)
    failures = evaluate_promotion_gates(
        champion=champ_metrics,
        challenger=chall_metrics,
        max_mae_regression=max_mae_regression,
        max_ece_regression=max_ece_regression,
        max_stormy_mae_regression=max_stormy_mae_regression,
        max_pr_auc_regression=max_pr_auc_regression,
    )

    def _diff(key: str, digits: int = 4) -> float:
        return round(
            float(cast(int | float, chall_metrics[key]))
            - float(cast(int | float, champ_metrics[key])),
            digits,
        )

    deltas: dict[str, float] = {
        "mae": _diff("mae"),
        "rmse": _diff("rmse"),
        "stormy_festival_mae": _diff("stormy_festival_mae"),
        "pr_auc": _diff("pr_auc"),
        "f1": _diff("f1"),
        "ece_calibrated": _diff("ece_calibrated"),
        "test_savings_per_1k_inr": _diff("test_savings_per_1k_inr", digits=2),
    }
    passed = len(failures) == 0
    report: dict[str, object] = {
        "test_rows": len(test_df),
        "champion": _round_metrics_for_report(champ_metrics),
        "challenger": _round_metrics_for_report(chall_metrics),
        "deltas": deltas,
        "gates": {
            "max_mae_regression": max_mae_regression,
            "max_ece_regression": max_ece_regression,
            "max_stormy_mae_regression": max_stormy_mae_regression,
            "max_pr_auc_regression": max_pr_auc_regression,
        },
        "failures": failures,
        "passed": passed,
    }

    if write_report:
        reports_dir = cfg.resolve_path(cfg.reports_dir)
        reports_dir.mkdir(parents=True, exist_ok=True)
        (reports_dir / "shadow_eval.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        (reports_dir / "shadow_eval.md").write_text(
            _render_shadow_markdown(report), encoding="utf-8"
        )

    log_fn = _logger.info if passed else _logger.warning
    log_fn(
        "shadow_eval_complete",
        champion=champ_ver,
        challenger=chall_ver,
        passed=passed,
        failures=failures,
        deltas=deltas,
    )
    return report


def main(argv: Sequence[str] | None = None, settings: Settings | None = None) -> int:
    """CLI entrypoint exiting ``0`` when challenger passes all gates and ``1`` otherwise."""
    parser = argparse.ArgumentParser(
        prog="orderpulse-shadow-eval",
        description="Compare champion and challenger model versions on the test split.",
    )
    parser.add_argument("--champion", type=str, default=None)
    parser.add_argument("--challenger", type=str, required=True)
    parser.add_argument("--max-mae-regression", type=float, default=0.0)
    parser.add_argument("--max-ece-regression", type=float, default=0.005)
    parser.add_argument("--max-stormy-mae-regression", type=float, default=0.10)
    parser.add_argument("--max-pr-auc-regression", type=float, default=0.01)
    args = parser.parse_args(list(argv) if argv is not None else None)
    report = compare_champion_vs_challenger(
        challenger_version=str(args.challenger),
        champion_version=str(args.champion) if args.champion else None,
        settings=settings,
        max_mae_regression=float(args.max_mae_regression),
        max_ece_regression=float(args.max_ece_regression),
        max_stormy_mae_regression=float(args.max_stormy_mae_regression),
        max_pr_auc_regression=float(args.max_pr_auc_regression),
    )
    return 0 if bool(report["passed"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())

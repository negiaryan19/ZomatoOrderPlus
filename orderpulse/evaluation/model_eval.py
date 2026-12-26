"""Model offline evaluation, PSI drift check, Week 2 plots, and Week 2 report writer."""

import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    mean_absolute_error,
    precision_recall_curve,
    precision_score,
    recall_score,
    root_mean_squared_error,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

from orderpulse.config import Settings, get_settings
from orderpulse.core.logging import configure_logging, get_logger
from orderpulse.models.calibration import (
    calibrate_logits,
    conformal_interval_coverage,
    cost_optimal_threshold,
    ece,
    evaluate_cost_at_threshold,
)
from orderpulse.models.dataset import (
    OrderBatch,
    OrderDataset,
    order_collate_fn,
    precompute_kitchen_note_embeddings,
)
from orderpulse.models.registry import ModelRegistry
from orderpulse.models.trainer import (
    compute_secondary_diagnostics,
    compute_slice_metrics,
    predict_dataset,
)

_logger = get_logger("orderpulse.evaluation.model_eval")


def compute_psi(
    expected: NDArray[np.floating],
    actual: NDArray[np.floating],
    bins: int = 10,
) -> float:
    """Compute Population Stability Index (PSI) between reference and target distributions.

    Args:
        expected: Reference (train) numeric array.
        actual: Target (test/festival) numeric array.
        bins: Number of quantile bins.

    Returns:
        Scalar PSI value (alert threshold ``> 0.2``).
    """
    exp = np.asarray(expected, dtype=np.float64)
    act = np.asarray(actual, dtype=np.float64)
    if exp.size == 0 or act.size == 0:
        return 0.0
    quantiles = np.linspace(0.0, 100.0, bins + 1)
    edges = np.unique(np.percentile(exp, quantiles))
    if len(edges) < 3:
        unique_vals = np.unique(exp)
        if len(unique_vals) == 1:
            ref_val = unique_vals[0]
            if np.all(act == ref_val):
                return 0.0
            exp_counts = np.array([len(exp), 0], dtype=np.float64)
            act_counts = np.array(
                [np.sum(act == ref_val), np.sum(act != ref_val)], dtype=np.float64
            )
        else:
            mid = float((unique_vals[0] + unique_vals[-1]) / 2.0)
            binary_edges = np.array([-np.inf, mid, np.inf], dtype=np.float64)
            raw_exp, _ = np.histogram(exp, bins=binary_edges)
            raw_act, _ = np.histogram(act, bins=binary_edges)
            exp_counts = raw_exp.astype(np.float64)
            act_counts = raw_act.astype(np.float64)
    else:
        edges[0] = -np.inf
        edges[-1] = np.inf
        raw_exp, _ = np.histogram(exp, bins=edges)
        raw_act, _ = np.histogram(act, bins=edges)
        exp_counts = raw_exp.astype(np.float64)
        act_counts = raw_act.astype(np.float64)

    exp_pct = np.clip(exp_counts / max(len(exp), 1), 1e-4, 1.0)
    act_pct = np.clip(act_counts / max(len(act), 1), 1e-4, 1.0)
    psi = np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct))
    return float(psi)


def _plot_reliability(
    raw_probs: NDArray[np.floating],
    cal_probs: NDArray[np.floating],
    labels: NDArray[np.floating],
    out_path: Path,
) -> None:
    """Plot before vs after temperature-scaling reliability diagram."""
    edges = np.linspace(0.0, 1.0, 11)
    centers = (edges[:-1] + edges[1:]) / 2.0

    def _bin_acc(p: NDArray[np.floating]) -> list[float]:
        accs: list[float] = []
        for i in range(10):
            mask = (
                (p >= edges[i]) & (p <= edges[i + 1])
                if i == 0
                else (p > edges[i]) & (p <= edges[i + 1])
            )
            accs.append(float(labels[mask].mean()) if mask.any() else float("nan"))
        return accs

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration")
    ax.plot(centers, _bin_acc(raw_probs), "o-", label="Before temperature scaling")
    ax.plot(centers, _bin_acc(cal_probs), "s-", label="After temperature scaling")
    ax.set_xlabel("Predicted Probability")
    ax.set_ylabel("Observed Breach Frequency")
    ax.set_title("SLA Breach Reliability Diagram (Test Split)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def run_model_evaluation(settings: Settings | None = None) -> dict[str, object]:
    """Generate Week 2 figures, PSI drift report, festival slice metrics, and ``reports/week2.md``."""
    cfg = settings or get_settings()
    configure_logging(cfg.log_level)

    processed_dir = cfg.resolve_path(cfg.processed_dir)
    models_dir = cfg.resolve_path(cfg.models_dir)
    reports_dir = cfg.resolve_path(cfg.reports_dir)
    fig_dir = reports_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    features = pd.read_parquet(processed_dir / "features.parquet")
    text_embs = precompute_kitchen_note_embeddings(
        features,
        cache_path=processed_dir / "kitchen_note_embeddings.parquet",
        model_name=cfg.embedding_model_name,
    )

    bundle = ModelRegistry(models_dir).load(cfg.model_version.strip() or None)
    train_df = features.loc[features["split"] == "train"].reset_index(drop=True)
    test_mask = (features["split"] == "test").to_numpy()
    test_df = features.loc[test_mask].reset_index(drop=True)
    test_ds = OrderDataset(test_df, bundle.pipeline, text_embs[test_mask])
    test_loader: DataLoader[OrderBatch] = DataLoader(
        test_ds,
        batch_size=1024,
        shuffle=False,
        collate_fn=order_collate_fn,
    )

    te_reg, te_logits, te_y_reg, te_y_cls = predict_dataset(bundle.model, test_loader)
    raw_probs = calibrate_logits(te_logits, 1.0)
    cal_probs = calibrate_logits(te_logits, bundle.temperature, bundle.calibration_bias)
    preds_bin = (cal_probs >= bundle.optimal_threshold).astype(np.int32)
    recomputed_mae = float(mean_absolute_error(te_y_reg, te_reg))
    recomputed_rmse = float(root_mean_squared_error(te_y_reg, te_reg))
    recomputed_pr_auc = (
        float(average_precision_score(te_y_cls, cal_probs))
        if len(np.unique(te_y_cls)) > 1
        else 0.0
    )
    recomputed_precision = float(precision_score(te_y_cls, preds_bin, zero_division=0))
    recomputed_recall = float(recall_score(te_y_cls, preds_bin, zero_division=0))
    recomputed_f1 = float(f1_score(te_y_cls, preds_bin, zero_division=0))
    recomputed_ece_raw = ece(raw_probs, te_y_cls)
    recomputed_ece_cal = ece(cal_probs, te_y_cls)
    slice_metrics = compute_slice_metrics(
        test_df, te_y_reg, te_reg, te_y_cls, cal_probs, bundle.optimal_threshold
    )
    secondary_diagnostics = compute_secondary_diagnostics(train_df, test_df, te_reg)
    prov_path = processed_dir / "dataset_provenance.json"
    provenance_meta: dict[str, object] = (
        json.loads(prov_path.read_text(encoding="utf-8")) if prov_path.exists() else {}
    )
    current_metrics: dict[str, object] = dict(bundle.metrics)
    current_metrics.update(
        {
            "model_version": bundle.version,
            "mae": round(recomputed_mae, 4),
            "rmse": round(recomputed_rmse, 4),
            "pr_auc": round(recomputed_pr_auc, 4),
            "precision": round(recomputed_precision, 4),
            "recall": round(recomputed_recall, 4),
            "f1": round(recomputed_f1, 4),
            "ece_raw": round(recomputed_ece_raw, 4),
            "ece_calibrated": round(recomputed_ece_cal, 4),
        }
    )
    best_baseline_raw = current_metrics.get("best_baseline_mae")
    if isinstance(best_baseline_raw, int | float) and not isinstance(best_baseline_raw, bool):
        imp_pct = (1.0 - recomputed_mae / max(float(best_baseline_raw), 1e-6)) * 100.0
        current_metrics["mae_improvement_vs_baseline_pct"] = round(imp_pct, 2)
    cost_curve_res = cost_optimal_threshold(cal_probs, te_y_cls)
    test_cost_1k, test_base_1k, test_savings_1k = evaluate_cost_at_threshold(
        cal_probs, te_y_cls, threshold=bundle.optimal_threshold
    )
    _, _, savings_low_1k = evaluate_cost_at_threshold(
        cal_probs, te_y_cls, threshold=bundle.optimal_threshold, c_reactive=95.0 * 0.7
    )
    _, _, savings_high_1k = evaluate_cost_at_threshold(
        cal_probs, te_y_cls, threshold=bundle.optimal_threshold, c_reactive=95.0 * 1.3
    )

    # Figures
    # 1. Reliability diagram
    _plot_reliability(raw_probs, cal_probs, te_y_cls, fig_dir / "week2_reliability_diagram.png")

    # 2. Precision-Recall curve
    prec, rec, _ = precision_recall_curve(te_y_cls, cal_probs)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(rec, prec, lw=2)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(f"Precision-Recall Curve (PR-AUC = {current_metrics.get('pr_auc')})")
    plt.tight_layout()
    plt.savefig(fig_dir / "week2_pr_curve.png", dpi=150)
    plt.close(fig)

    # 3. Cost(tau) curve
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(cost_curve_res.curve["tau"], cost_curve_res.curve["cost_per_1k"], lw=2)
    ax.axvline(
        bundle.optimal_threshold,
        color="r",
        linestyle="--",
        label=f"val tau* = {bundle.optimal_threshold}",
    )
    ax.set_xlabel("Threshold (tau)")
    ax.set_ylabel("Expected Cost per 1,000 Orders (INR)")
    ax.set_title("Cost-Optimal Threshold Optimization")
    ax.legend()
    plt.tight_layout()
    plt.savefig(fig_dir / "week2_cost_curve.png", dpi=150)
    plt.close(fig)

    # 4. Weather / Festival error slice
    slice_df = pd.DataFrame(
        {
            "weather": test_df["weather"].astype(str),
            "abs_err": np.abs(te_y_reg - te_reg),
        }
    )
    weather_mae = slice_df.groupby("weather")["abs_err"].mean().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(7, 5))
    weather_mae.plot(kind="bar", ax=ax)
    ax.set_ylabel("MAE (minutes)")
    ax.set_title("Delay MAE by Weather Condition (Test Split)")
    plt.tight_layout()
    plt.savefig(fig_dir / "week2_weather_slice.png", dpi=150)
    plt.close(fig)

    # 5. Learning curves
    hist_path = reports_dir / "week2_history.json"
    if hist_path.exists():
        hist_df = pd.DataFrame(json.loads(hist_path.read_text(encoding="utf-8")))
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.plot(hist_df["epoch"], hist_df["train_loss"], label="Train Loss")
        ax.plot(hist_df["epoch"], hist_df["val_loss"], label="Val Loss")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Combined Multi-Task Loss")
        ax.set_title("OrderPulseNet Learning Curves")
        ax.legend()
        plt.tight_layout()
        plt.savefig(fig_dir / "week2_learning_curves.png", dpi=150)
        plt.close(fig)

    # PSI Drift check on key features (train vs test)
    psi_features = ["distance_km", "kitchen_load_30m", "zone_density_60m", "order_value_inr"]
    psi_report = {
        col: round(
            compute_psi(
                train_df[col].to_numpy(dtype=np.float64),
                test_df[col].to_numpy(dtype=np.float64),
            ),
            4,
        )
        for col in psi_features
    }
    fest_mask = test_df["is_festival"].astype(bool).to_numpy()
    festival_mae = (
        float(np.mean(np.abs(te_y_reg[fest_mask] - te_reg[fest_mask]))) if fest_mask.any() else 0.0
    )
    conformal_cov = (
        conformal_interval_coverage(te_reg, te_y_reg, bundle.conformal_q90)
        if bundle.conformal_q90 is not None
        else None
    )

    exp_csv = reports_dir / "week2_experiments.csv"
    exp_md = pd.read_csv(exp_csv).to_markdown(index=False) if exp_csv.exists() else ""
    slice_sections: list[str] = []
    for dim_name, dim_rows in slice_metrics.items():
        slice_sections.append(f"### Slice: `{dim_name}`\n{pd.DataFrame(dim_rows).to_markdown(index=False)}")
    slice_md = "\n\n".join(slice_sections) if slice_sections else "_No slice metrics recorded._"

    week2_md = f"""# Week 2 Report — PyTorch Deep Learning, Calibration & Model Registry

## 1. Promoted Model Summary (`artifacts/models/{bundle.version}/`)
- **Delay MAE:** {current_metrics.get("mae")} min (Best baseline: {current_metrics.get("best_baseline_mae")} min; improvement: **{current_metrics.get("mae_improvement_vs_baseline_pct")}%**)
- **Delay RMSE:** {current_metrics.get("rmse")} min
- **SLA Breach PR-AUC / Precision / Recall / F1:** {current_metrics.get("pr_auc")} / {current_metrics.get("precision")} / {current_metrics.get("recall")} / {current_metrics.get("f1")}
- **Calibration (Temperature Scaling `T = {bundle.temperature:.4f}`, `b = {bundle.calibration_bias:+.4f}`):** ECE reduced from `{current_metrics.get("ece_raw")}` -> **`{current_metrics.get("ece_calibrated")}`**
- **Festival Slice MAE:** {festival_mae:.3f} min
- **Split Conformal 90% Interval Half-Width (`q_hat`):** {f"+/- {bundle.conformal_q90:.2f} min (empirical test coverage: {conformal_cov * 100:.2f}%)" if bundle.conformal_q90 is not None and conformal_cov is not None else "N/A"}
- **Cost-Optimal Threshold (`tau*`):** `{bundle.optimal_threshold}` -> Expected Savings: **₹{test_savings_1k:.2f} per 1,000 orders** (Baseline: ₹{test_base_1k:.2f}, Optimal: ₹{test_cost_1k:.2f})
- **Reactive Cost +/-30% Sensitivity:** Low (`C_reactive=₹66.5`): ₹{savings_low_1k:.2f} / 1k orders | High (`C_reactive=₹123.5`): ₹{savings_high_1k:.2f} / 1k orders

## 2. Loss Reasoning
- **Huber Loss (`delta=5`) over MSE:** Delivery latency contains severe outliers (e.g., flooded underpasses adding 20-40 min). Squared error grows quadratically on tail incidents and pulls trunk weights away from median accuracy, whereas Huber transitions smoothly to linear slope beyond `delta`, protecting overall MAE and stormy/festival slices simultaneously.
- **Weighted BCE (`pos_weight = N_neg / N_pos`):** SLA breaches are the minority class, so unweighted BCE under-predicts positive breach risk. Weighting misses proportionally raises recall, and post-hoc temperature scaling restores calibrated probabilities (`ECE <= 0.05`).

## 3. Experiment & Ablation Table
> *Note: Baseline and ablation sweep runs train up to 10 epochs for rapid comparison (with baseline probability calibration and decision thresholds selected on `val` only), while the promoted `OrderPulseNet` bundle (`artifacts/models/{bundle.version}/`) trains up to 20 epochs with `EarlyStopping(patience=5)` on the identical splits and Stormy/Festival slice.*

{exp_md}

## 4. Test Performance Slices
{slice_md}

## 5. PSI Drift Check (Train vs Test, alert > 0.2)
{json.dumps(psi_report, indent=2)}
"""
    (reports_dir / "week2.md").write_text(week2_md, encoding="utf-8")

    summary: dict[str, object] = {
        "model_version": bundle.version,
        "dataset_provenance": {
            "raw_file": provenance_meta.get("raw_profile", {}).get("raw_file")
            if isinstance(provenance_meta.get("raw_profile"), dict)
            else None,
            "sha256": provenance_meta.get("raw_profile", {}).get("sha256")
            if isinstance(provenance_meta.get("raw_profile"), dict)
            else None,
            "splits": provenance_meta.get("splits"),
        },
        "metrics": current_metrics,
        "slices": slice_metrics,
        "secondary_diagnostics": secondary_diagnostics,
        "festival_mae": round(festival_mae, 4),
        "conformal_q90": bundle.conformal_q90,
        "conformal_test_coverage": round(conformal_cov, 4) if conformal_cov is not None else None,
        "psi": psi_report,
        "savings_per_1k": round(test_savings_1k, 2),
        "savings_low_1k": round(savings_low_1k, 2),
        "savings_high_1k": round(savings_high_1k, 2),
    }
    (reports_dir / "model_eval.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _logger.info("model_eval_complete", festival_mae=round(festival_mae, 3), psi=psi_report)
    return summary


if __name__ == "__main__":
    run_model_evaluation()

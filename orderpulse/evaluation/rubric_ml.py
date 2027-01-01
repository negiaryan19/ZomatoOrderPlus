"""Training-only chronological investigation; never fits or evaluates the test week."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from numpy.typing import NDArray
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, f1_score, mean_absolute_error

from orderpulse.models.phase4_ml import _TabularEncoder, _train_opnet_v3, make_rolling_origin_folds

# Static prediction-time inputs only: no full-training target priors or entity histories.
DENSE = (
    "distance_km",
    "promised_eta_min",
    "multiple_deliveries",
    "is_festival_int",
    "rider_age",
    "rider_rating",
    "hour_sin",
    "hour_cos",
    "day_of_week_sin",
    "day_of_week_cos",
    "traffic_ord",
    "is_stormy_or_fog",
    "distance_x_traffic",
    "batch_x_distance",
    "vehicle_condition",
)
CATS = ("city", "city_type", "weather", "traffic_density", "vehicle_type", "order_type")


def load_development_features(path: Path) -> pd.DataFrame:
    """Filter at Parquet read time and fail closed on unexpected split/date values."""
    df = pd.read_parquet(path, filters=[("split", "in", ["train", "val"])])
    if df.empty or not df["split"].isin(["train", "val"]).all():
        raise ValueError("Expected only nonempty train/val rows")
    if df["order_placed_at"].max() >= pd.Timestamp("2022-03-31", tz="Asia/Kolkata"):
        raise ValueError("Training-only investigation cannot include the test week")
    return df.sort_values("order_placed_at").reset_index(drop=True)


def select_threshold(y: NDArray[Any], probabilities: NDArray[Any]) -> float:
    """Pick an F1 threshold on the inner calibration block, including rare-event scores."""
    from sklearn.metrics import precision_recall_curve

    precision, recall, thresholds = precision_recall_curve(y, probabilities)
    if not len(thresholds):
        return 0.5
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    return float(thresholds[int(np.argmax(f1))])


def run_investigation(path: Path, output: Path, epochs: int = 16) -> dict[str, Any]:
    """Compare fixed models, calibration, and blends on three untouched outer CV blocks."""
    import lightgbm as lgb
    from catboost import CatBoostClassifier, CatBoostRegressor

    df = load_development_features(path)
    results: list[dict[str, Any]] = []
    predictions: list[dict[str, Any]] = []
    for fold, (train_mask, valid_mask) in enumerate(make_rolling_origin_folds(df), 1):
        train = df.loc[train_mask]
        valid = df.loc[valid_mask]
        days = train["order_placed_at"].dt.floor("D")
        cutoff = sorted(days.unique())[-4]
        fit, cal = train.loc[days < cutoff], train.loc[days >= cutoff]
        if (
            not fit["order_placed_at"].max()
            < cal["order_placed_at"].min()
            < valid["order_placed_at"].min()
        ):
            raise ValueError("Non-chronological fold")
        # Even late completions cannot put a future label into the earlier fit block.
        fit = fit.loc[
            fit["order_placed_at"] + pd.to_timedelta(fit["actual_delivery_min"], unit="m")
            < cal["order_placed_at"].min()
        ]
        cal = cal.loc[
            cal["order_placed_at"] + pd.to_timedelta(cal["actual_delivery_min"], unit="m")
            < valid["order_placed_at"].min()
        ]
        enc = _TabularEncoder.fit(fit, DENSE, CATS)
        fd, fc = enc.transform_split(fit)
        cd, cc = enc.transform_split(cal)
        vd, vc = enc.transform_split(valid)
        fx, cx, vx = (
            np.hstack([d, c]).astype(np.float32) for d, c in [(fd, fc), (cd, cc), (vd, vc)]
        )
        fy, cy, vy = (f["sla_breach"].to_numpy(dtype=np.float32) for f in [fit, cal, valid])
        fr, cr, vr = (f["delay_min"].to_numpy(dtype=np.float32) for f in [fit, cal, valid])
        preds: dict[str, tuple[NDArray[Any], NDArray[Any], NDArray[Any]]] = {}
        for name in ["lightgbm", "catboost"]:
            if name == "lightgbm":
                classifier = lgb.LGBMClassifier(
                    n_estimators=350,
                    num_leaves=15,
                    learning_rate=0.04,
                    min_child_samples=40,
                    n_jobs=1,
                    random_state=42,
                    verbosity=-1,
                )
                regressor = lgb.LGBMRegressor(
                    n_estimators=350,
                    num_leaves=31,
                    learning_rate=0.04,
                    n_jobs=1,
                    random_state=42,
                    verbosity=-1,
                )
            else:
                classifier = CatBoostClassifier(
                    iterations=350,
                    depth=6,
                    learning_rate=0.04,
                    thread_count=2,
                    random_seed=42,
                    verbose=False,
                    allow_writing_files=False,
                )
                regressor = CatBoostRegressor(
                    iterations=350,
                    depth=6,
                    learning_rate=0.04,
                    thread_count=2,
                    random_seed=42,
                    verbose=False,
                    allow_writing_files=False,
                )
            classifier.fit(fx, fy)
            regressor.fit(fx, fr)
            preds[name] = (
                np.asarray(classifier.predict_proba(cx))[:, 1],
                np.asarray(classifier.predict_proba(vx))[:, 1],
                np.asarray(regressor.predict(vx)),
            )
        model, _, logits = _train_opnet_v3(
            fd,
            fc,
            fr,
            fy,
            cd,
            cc,
            cr,
            cy,
            enc.vocab_sizes(),
            loss_mode="wbce",
            epochs=epochs,
            patience=5,
            seed=42,
        )
        with torch.no_grad():
            nr, nl = model(torch.from_numpy(vd), torch.from_numpy(vc))
        preds["orderpulsenet_v3"] = (
            1 / (1 + np.exp(-logits)),
            torch.sigmoid(nl).numpy(),
            nr.numpy(),
        )
        # Choose weights ONLY using inner calibration labels. Outer labels are never selected on.
        names = list(preds)
        weights = [(a / 4, b / 4, (4 - a - b) / 4) for a in range(5) for b in range(5 - a)]
        best_weights = max(
            weights,
            key=lambda w: average_precision_score(
                cy, sum(w[i] * preds[n][0] for i, n in enumerate(names))
            ),
        )
        preds["calibration_selected_blend"] = tuple(
            np.asarray(sum(best_weights[i] * preds[n][j] for i, n in enumerate(names)))
            for j in range(3)
        )  # type: ignore[assignment]
        for name, (cp, vp, reg) in preds.items():
            for calibration in ["raw", "isotonic"]:
                calibrator = (
                    IsotonicRegression(out_of_bounds="clip").fit(cp, cy)
                    if calibration == "isotonic"
                    else None
                )
                cp_used = calibrator.predict(cp) if calibrator is not None else cp
                vp_used = calibrator.predict(vp) if calibrator is not None else vp
                threshold = select_threshold(cy, cp_used)
                results.append(
                    {
                        "fold": fold,
                        "model": name,
                        "calibration": calibration,
                        "n_fit": len(fit),
                        "n_calibration": len(cal),
                        "n_validation": len(valid),
                        "positive_validation": int(vy.sum()),
                        "fit_end": str(fit["order_placed_at"].max()),
                        "calibration_start": str(cal["order_placed_at"].min()),
                        "calibration_end": str(cal["order_placed_at"].max()),
                        "validation_start": str(valid["order_placed_at"].min()),
                        "validation_end": str(valid["order_placed_at"].max()),
                        "threshold": threshold,
                        "pr_auc": float(average_precision_score(vy, vp_used)),
                        "f1": float(f1_score(vy, vp_used >= threshold, zero_division=0)),
                        "f1_at_05": float(f1_score(vy, vp_used >= 0.5, zero_division=0)),
                        "mae_min": float(mean_absolute_error(vr, reg)),
                        "blend_weights": dict(zip(names, best_weights, strict=True))
                        if name == "calibration_selected_blend"
                        else None,
                    }
                )
                predictions.extend(
                    {
                        "fold": fold,
                        "model": name,
                        "calibration": calibration,
                        "order_id": str(oid),
                        "label": int(y),
                        "probability": float(p),
                    }
                    for oid, y, p in zip(valid["order_id"], vy, vp_used, strict=True)
                )
        print(f"Completed development fold {fold}", flush=True)
    summary = (
        pd.DataFrame(results)
        .groupby(["model", "calibration"])[["pr_auc", "f1", "f1_at_05", "mae_min"]]
        .mean()
        .reset_index()
        .to_dict(orient="records")
    )
    report = {
        "scope": "train+val rolling-origin only; no test-week metrics",
        "seed": 42,
        "epochs": epochs,
        "features": list(DENSE + CATS),
        "feature_limitations": "Includes simulated promised_eta_min target definition; no entity target-history features. Same static inputs for every model.",
        "selection": "Fixed hyperparameters; threshold and blend weights selected on the last four days of outer training only; neural early stopping uses that same inner block.",
        "promoted_model": "unchanged v2",
        "fold_results": results,
        "mean_outer_fold_metrics": summary,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2))
    pd.DataFrame(predictions).to_csv(
        output.with_suffix(".predictions.csv.gz"), index=False, compression="gzip"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("reports/rubric_ml_cv.json"))
    parser.add_argument("--epochs", type=int, default=16)
    args = parser.parse_args()
    print(
        json.dumps(
            run_investigation(args.features, args.output, args.epochs)["mean_outer_fold_metrics"],
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

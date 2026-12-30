"""Training loop, baselines, loss sweeps, ablations, and promoted model registration."""

import copy
import json
import pickle
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from numpy.typing import NDArray
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    mean_absolute_error,
    precision_score,
    recall_score,
    root_mean_squared_error,
)
from torch import nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from orderpulse.config import Settings, get_settings
from orderpulse.core.logging import configure_logging, get_logger
from orderpulse.features.pipeline import (
    CATEGORICAL_FEATURE_COLS,
    DENSE_FEATURE_COLS,
    LIVE_ORDER_CATEGORICAL_FEATURE_COLS,
    LIVE_ORDER_DENSE_FEATURE_COLS,
    FeaturePipeline,
)
from orderpulse.models.calibration import (
    TemperatureScaler,
    calibrate_logits,
    conformal_interval_coverage,
    cost_optimal_threshold,
    ece,
    evaluate_cost_at_threshold,
    fit_conformal_quantile,
)
from orderpulse.models.dataset import (
    OrderBatch,
    OrderDataset,
    order_collate_fn,
    precompute_kitchen_note_embeddings,
)
from orderpulse.models.network import ModelArchConfig, OrderPulseNet
from orderpulse.models.registry import ModelRegistry

_logger = get_logger("orderpulse.models.trainer")


def seed_everything(seed: int = 42) -> None:
    """Fix seeds across Python random, NumPy, and PyTorch for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)


class EarlyStopping:
    """Monitor validation loss and halt training after ``patience`` non-improving epochs."""

    def __init__(self, patience: int = 5, min_delta: float = 1e-4) -> None:
        """Initialize early stopping tracker."""
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = float("inf")
        self.counter = 0
        self.should_stop = False

    def step(self, val_loss: float) -> bool:
        """Record latest validation loss and return ``True`` if training should stop."""
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            return False
        self.counter += 1
        if self.counter >= self.patience:
            self.should_stop = True
        return self.should_stop


class Checkpointer:
    """Track and retain the best model state dict observed on validation loss."""

    def __init__(self) -> None:
        """Initialize empty best checkpoint."""
        self.best_loss = float("inf")
        self.best_state: dict[str, torch.Tensor] | None = None

    def update(self, val_loss: float, model: nn.Module) -> bool:
        """Clone state dict if ``val_loss`` improves over prior best."""
        if val_loss < self.best_loss:
            self.best_loss = val_loss
            self.best_state = copy.deepcopy(model.state_dict())
            return True
        return False


@dataclass(frozen=True)
class TrainConfig:
    """Hyperparameters controlling ``OrderPulseNet`` multi-task optimization."""

    epochs: int = 18
    batch_size: int = 512
    lr: float = 2e-3
    weight_decay: float = 1e-4
    huber_delta: float | None = 5.0  # None selects plain MSELoss
    lambda_reg: float = 1.0
    lambda_cls: float = 5.0
    pos_weight: float = 4.0
    patience: int = 5
    max_grad_norm: float = 1.0


@dataclass(frozen=True)
class EvalResult:
    """Evaluation summary across regression, classification, calibration, and storm slice."""

    mae: float
    rmse: float
    pr_auc: float
    f1: float
    precision: float
    recall: float
    ece_raw: float
    ece_calibrated: float
    stormy_festival_mae: float
    temperature: float
    bias: float = 0.0
    val_tau_star: float = 0.5


class Trainer:
    """PyTorch training loop with AdamW, OneCycleLR, gradient clipping, and TensorBoard."""

    def __init__(
        self,
        model: OrderPulseNet,
        config: TrainConfig,
        log_dir: Path | None = None,
    ) -> None:
        """Initialize optimizer, loss functions, early stopping, and checkpointer."""
        self.model = model
        self.config = config
        self.reg_loss_fn: nn.Module = (
            nn.MSELoss() if config.huber_delta is None else nn.HuberLoss(delta=config.huber_delta)
        )
        self.cls_loss_fn = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor([config.pos_weight], dtype=torch.float32)
        )
        self.optimizer = torch.optim.AdamW(
            model.parameters(), lr=config.lr, weight_decay=config.weight_decay
        )
        self.early_stopping = EarlyStopping(patience=config.patience)
        self.checkpointer = Checkpointer()
        self.writer = SummaryWriter(log_dir=str(log_dir)) if log_dir is not None else None
        self.history: list[dict[str, float]] = []

    def _run_epoch(
        self,
        loader: DataLoader[OrderBatch],
        scheduler: torch.optim.lr_scheduler.OneCycleLR | None,
        train: bool,
    ) -> tuple[float, float, float]:
        """Execute one training or validation pass over ``loader``."""
        self.model.train(train)
        total_reg = 0.0
        total_cls = 0.0
        total_loss = 0.0
        total_samples = 0

        ctx = torch.enable_grad() if train else torch.no_grad()
        with ctx:
            for batch in loader:
                cats = batch["categoricals"]
                dense = batch["dense"]
                text_emb = batch["text_emb"]
                y_reg = batch["delay_min"]
                y_cls = batch["sla_breach"]
                batch_rows = int(y_reg.shape[0])
                if batch_rows == 0:
                    continue

                if train:
                    self.optimizer.zero_grad()

                pred_reg, pred_logit = self.model(cats, dense, text_emb)
                l_reg: torch.Tensor = self.reg_loss_fn(pred_reg, y_reg)
                l_cls: torch.Tensor = self.cls_loss_fn(pred_logit, y_cls)
                loss = self.config.lambda_reg * l_reg + self.config.lambda_cls * l_cls

                if train:
                    loss.backward()  # type: ignore[no-untyped-call]
                    nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)
                    self.optimizer.step()
                    if scheduler is not None:
                        scheduler.step()

                total_reg += float(l_reg.item()) * batch_rows
                total_cls += float(l_cls.item()) * batch_rows
                total_loss += float(loss.item()) * batch_rows
                total_samples += batch_rows

        if total_samples == 0:
            raise ValueError("Epoch DataLoader yielded zero samples.")
        return (
            total_loss / total_samples,
            total_reg / total_samples,
            total_cls / total_samples,
        )

    def fit(
        self,
        train_loader: DataLoader[OrderBatch],
        val_loader: DataLoader[OrderBatch],
    ) -> OrderPulseNet:
        """Fit ``OrderPulseNet`` until completion or early stopping and restore best weights."""
        if len(train_loader) == 0:
            raise ValueError("Training DataLoader must contain at least one batch.")
        if len(val_loader) == 0:
            raise ValueError("Validation DataLoader must contain at least one batch.")
        steps_per_epoch = len(train_loader)
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            self.optimizer,
            max_lr=self.config.lr,
            epochs=self.config.epochs,
            steps_per_epoch=steps_per_epoch,
        )

        for epoch in range(1, self.config.epochs + 1):
            tr_loss, tr_reg, tr_cls = self._run_epoch(train_loader, scheduler, train=True)
            va_loss, va_reg, va_cls = self._run_epoch(val_loader, None, train=False)

            self.history.append(
                {
                    "epoch": float(epoch),
                    "train_loss": tr_loss,
                    "train_reg": tr_reg,
                    "train_cls": tr_cls,
                    "val_loss": va_loss,
                    "val_reg": va_reg,
                    "val_cls": va_cls,
                }
            )
            if self.writer is not None:
                self.writer.add_scalar("loss/train_total", tr_loss, epoch)
                self.writer.add_scalar("loss/train_huber", tr_reg, epoch)
                self.writer.add_scalar("loss/train_wbce", tr_cls, epoch)
                self.writer.add_scalar("loss/val_total", va_loss, epoch)
                self.writer.add_scalar("loss/val_huber", va_reg, epoch)
                self.writer.add_scalar("loss/val_wbce", va_cls, epoch)

            self.checkpointer.update(va_loss, self.model)
            if self.early_stopping.step(va_loss):
                break

        if self.checkpointer.best_state is not None:
            self.model.load_state_dict(self.checkpointer.best_state)
        if self.writer is not None:
            self.writer.close()
        return self.model


@torch.no_grad()
def predict_dataset(
    model: OrderPulseNet,
    loader: DataLoader[OrderBatch],
) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.float32], NDArray[np.float32]]:
    """Run batched evaluation inference returning ``(delay_pred, logits, delay_true, breach_true)``."""
    model.eval()
    preds_reg: list[np.ndarray] = []
    preds_logit: list[np.ndarray] = []
    trues_reg: list[np.ndarray] = []
    trues_cls: list[np.ndarray] = []

    for batch in loader:
        cats = batch["categoricals"]
        dense = batch["dense"]
        text_emb = batch["text_emb"]
        d_pred, b_logit = model(cats, dense, text_emb)
        preds_reg.append(d_pred.numpy())
        preds_logit.append(b_logit.numpy())
        trues_reg.append(batch["delay_min"].numpy())
        trues_cls.append(batch["sla_breach"].numpy())

    if not preds_reg:
        raise ValueError("Cannot evaluate predictions on an empty DataLoader.")

    return (
        np.concatenate(preds_reg).astype(np.float32),
        np.concatenate(preds_logit).astype(np.float32),
        np.concatenate(trues_reg).astype(np.float32),
        np.concatenate(trues_cls).astype(np.float32),
    )


def run_one_batch_overfit_test(
    dataset: OrderDataset,
    arch: ModelArchConfig,
    steps: int = 120,
) -> tuple[float, float]:
    """Prove model wiring by driving loss near zero on a single mini-batch."""
    if len(dataset) < 2:
        raise ValueError("One-batch overfit test requires at least 2 samples for BatchNorm.")
    seed_everything(42)
    batch = order_collate_fn([dataset[i] for i in range(min(32, len(dataset)))])
    model = OrderPulseNet(arch)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    reg_fn = nn.HuberLoss(delta=5.0)
    cls_fn = nn.BCEWithLogitsLoss()

    cats = batch["categoricals"]
    dense = batch["dense"]
    text_emb = batch["text_emb"]
    y_reg = batch["delay_min"]
    y_cls = batch["sla_breach"]

    initial_loss = 0.0
    final_loss = 0.0
    for step in range(steps):
        optimizer.zero_grad()
        p_reg, p_logit = model(cats, dense, text_emb)
        loss = reg_fn(p_reg, y_reg) + cls_fn(p_logit, y_cls)
        if step == 0:
            initial_loss = float(loss.item())
        loss.backward()
        optimizer.step()
        final_loss = float(loss.item())
    return initial_loss, final_loss


def _evaluate_predictions(
    val_logits: NDArray[np.float32],
    val_y_cls: NDArray[np.float32],
    test_delay_pred: NDArray[np.float32],
    test_logits: NDArray[np.float32],
    test_y_reg: NDArray[np.float32],
    test_y_cls: NDArray[np.float32],
    stormy_fest_mask: NDArray[np.bool_],
) -> EvalResult:
    """Calibrate temperature on val logits and compute full test metrics."""
    raw_probs = calibrate_logits(test_logits, 1.0)
    scaler = TemperatureScaler()
    temp = scaler.fit(val_logits, val_y_cls)
    bias = scaler.bias_value
    cal_probs = calibrate_logits(test_logits, temp, bias)

    val_cal_probs = calibrate_logits(val_logits, temp, bias)
    cost_info = cost_optimal_threshold(val_cal_probs, val_y_cls)
    preds_bin = (cal_probs >= cost_info.optimal_threshold).astype(np.int32)

    sf_mae = (
        float(mean_absolute_error(test_y_reg[stormy_fest_mask], test_delay_pred[stormy_fest_mask]))
        if stormy_fest_mask.any()
        else float(mean_absolute_error(test_y_reg, test_delay_pred))
    )
    pr_auc_val = (
        float(average_precision_score(test_y_cls, cal_probs))
        if len(np.unique(test_y_cls)) > 1
        else 0.0
    )

    return EvalResult(
        mae=float(mean_absolute_error(test_y_reg, test_delay_pred)),
        rmse=float(root_mean_squared_error(test_y_reg, test_delay_pred)),
        pr_auc=pr_auc_val,
        f1=float(f1_score(test_y_cls, preds_bin, zero_division=0)),
        precision=float(precision_score(test_y_cls, preds_bin, zero_division=0)),
        recall=float(recall_score(test_y_cls, preds_bin, zero_division=0)),
        ece_raw=ece(raw_probs, test_y_cls),
        ece_calibrated=ece(cal_probs, test_y_cls),
        stormy_festival_mae=sf_mae,
        temperature=temp,
        bias=bias,
        val_tau_star=cost_info.optimal_threshold,
    )


def compute_slice_metrics(
    df: pd.DataFrame,
    y_reg: NDArray[np.float32],
    pred_reg: NDArray[np.float32],
    y_cls: NDArray[np.float32],
    cal_probs: NDArray[np.float32],
    threshold: float,
) -> dict[str, list[dict[str, object]]]:
    """Compute held-out test metrics sliced by weather, traffic, city type, and festival."""
    preds_bin = (cal_probs >= threshold).astype(np.int32)
    slices: dict[str, list[dict[str, object]]] = {}
    for col in ("weather", "traffic_density", "city_type", "is_festival"):
        if col not in df.columns:
            continue
        series = df[col].astype(str)
        rows: list[dict[str, object]] = []
        for group_val in sorted(series.unique().tolist()):
            mask = (series == group_val).to_numpy()
            if not mask.any():
                continue
            yg = y_reg[mask]
            pg = pred_reg[mask]
            yc = y_cls[mask]
            pc = cal_probs[mask]
            pb = preds_bin[mask]
            pr_val = (
                round(float(average_precision_score(yc, pc)), 4) if len(np.unique(yc)) > 1 else None
            )
            rows.append(
                {
                    "slice": group_val,
                    "n": int(mask.sum()),
                    "mae": round(float(mean_absolute_error(yg, pg)), 4),
                    "rmse": round(float(root_mean_squared_error(yg, pg)), 4),
                    "breach_count": int(yc.sum()),
                    "breach_rate_pct": round(float(yc.mean() * 100.0), 3),
                    "pr_auc": pr_val,
                    "precision": round(float(precision_score(yc, pb, zero_division=0)), 4),
                    "recall": round(float(recall_score(yc, pb, zero_division=0)), 4),
                    "f1": round(float(f1_score(yc, pb, zero_division=0)), 4),
                }
            )
        slices[col] = rows
    return slices


def compute_secondary_diagnostics(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    pred_delay: NDArray[np.float32],
) -> dict[str, object]:
    """Compute non-primary diagnostic checks explaining PRD promise offset vs actual delivery time."""
    if not {"actual_delivery_min", "promised_eta_min", "distance_km"}.issubset(train_df.columns):
        return {}
    actual_tr = train_df["actual_delivery_min"].to_numpy(dtype=np.float64)
    prom_tr = train_df["promised_eta_min"].to_numpy(dtype=np.float64)
    actual_te = test_df["actual_delivery_min"].to_numpy(dtype=np.float64)
    prom_te = test_df["promised_eta_min"].to_numpy(dtype=np.float64)
    delay_te = actual_te - prom_te
    pred_actual_te = prom_te + pred_delay.astype(np.float64)

    # Fit train-only linear promise baseline actual ~ distance_km (never touches val/test)
    lin_prom = Ridge(alpha=1.0).fit(
        train_df[["distance_km"]].to_numpy(dtype=np.float64),
        actual_tr,
    )
    cal_prom_te = lin_prom.predict(test_df[["distance_km"]].to_numpy(dtype=np.float64))
    cal_delay_te = actual_te - cal_prom_te
    cal_breach_te = (cal_delay_te > 10.0).astype(np.int32)
    cal_score_te = pred_actual_te - cal_prom_te
    cal_pr_auc = (
        round(float(average_precision_score(cal_breach_te, cal_score_te)), 4)
        if len(np.unique(cal_breach_te)) > 1
        else None
    )

    return {
        "note": (
            "Diagnostic only; primary evaluation strictly uses exact PRD promised_eta_min "
            "and sla_breach = (delay_min > 10)."
        ),
        "train_mean_actual_min": round(float(actual_tr.mean()), 3),
        "train_mean_promised_eta_min": round(float(prom_tr.mean()), 3),
        "train_mean_delay_min": round(float((actual_tr - prom_tr).mean()), 3),
        "test_mean_actual_min": round(float(actual_te.mean()), 3),
        "test_std_actual_min": round(float(actual_te.std()), 3),
        "test_mean_promised_eta_min": round(float(prom_te.mean()), 3),
        "test_mean_delay_min": round(float(delay_te.mean()), 3),
        "test_actual_mae_min": round(float(mean_absolute_error(actual_te, pred_actual_te)), 4),
        "test_delay_gt_0_rate_pct": round(float((delay_te > 0.0).mean() * 100.0), 3),
        "test_prd_breach_gt_10_rate_pct": round(float((delay_te > 10.0).mean() * 100.0), 3),
        "train_linear_promise_sensitivity": {
            "coef_distance_km": round(float(lin_prom.coef_[0]), 4),
            "intercept_min": round(float(lin_prom.intercept_), 4),
            "test_calibrated_delay_gt_10_rate_pct": round(float(cal_breach_te.mean() * 100.0), 3),
            "test_ranking_pr_auc_using_same_delay_model": cal_pr_auc,
        },
    }


def _prob_to_logits(probs: NDArray[np.floating]) -> NDArray[np.float32]:
    """Convert probabilities in (0, 1) to numerically stable log-odds logits."""
    clipped = np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    return np.asarray(np.log(clipped / (1.0 - clipped)), dtype=np.float32)


def _mask_live_order_dataset(dataset: OrderDataset) -> OrderDataset:
    """Clone an ``OrderDataset`` with live-order features and ``kitchen_note`` zeroed out."""
    masked = copy.copy(dataset)
    masked.categoricals = {
        col: (
            torch.zeros_like(tensor)
            if col in LIVE_ORDER_CATEGORICAL_FEATURE_COLS
            else tensor.clone()
        )
        for col, tensor in dataset.categoricals.items()
    }
    dense_clone = dataset.dense.clone()
    for col in LIVE_ORDER_DENSE_FEATURE_COLS:
        dense_clone[:, list(DENSE_FEATURE_COLS).index(col)] = 0.0
    masked.dense = dense_clone
    masked.text_emb = torch.zeros_like(dataset.text_emb)
    return masked


def _train_tabular_baselines(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    pipeline: FeaturePipeline,
    stormy_fest_mask: NDArray[np.bool_] | None = None,
    val_df: pd.DataFrame | None = None,
) -> list[dict[str, object]]:
    """Train Linear+Logistic and LightGBM baselines with optional validation-only calibration."""
    import lightgbm as lgb

    low_card_cols = ["city", "city_type", "weather", "traffic_density", "vehicle_type"]

    def _build_matrix(frame: pd.DataFrame) -> NDArray[np.float32]:
        x_dense = pipeline.transform_dense(frame)
        cats = pipeline.encode_categoricals(frame)
        return np.hstack(
            [x_dense, *[cats[c][:, None].astype(np.float32) for c in low_card_cols]]
        ).astype(np.float32)

    x_tr = _build_matrix(train_df)
    x_te = _build_matrix(test_df)
    x_va = _build_matrix(val_df) if val_df is not None else None

    y_tr_reg = train_df["delay_min"].to_numpy(dtype=np.float32)
    y_te_reg = test_df["delay_min"].to_numpy(dtype=np.float32)
    y_tr_cls = train_df["sla_breach"].to_numpy(dtype=np.int32)
    y_te_cls = test_df["sla_breach"].to_numpy(dtype=np.int32)
    y_va_cls = val_df["sla_breach"].to_numpy(dtype=np.float32) if val_df is not None else None

    sf_mask = (
        stormy_fest_mask
        if stormy_fest_mask is not None
        else (
            test_df["weather"].astype(str).isin(["Stormy", "Fog"])
            | test_df["is_festival"].astype(bool)
        ).to_numpy()
    )
    has_sf = bool(sf_mask.any())

    def _summarize_baseline(
        name: str,
        pred_reg: NDArray[np.floating],
        raw_te_prob: NDArray[np.floating],
        raw_va_prob: NDArray[np.floating] | None,
    ) -> dict[str, object]:
        ece_raw = ece(raw_te_prob, y_te_cls)
        if raw_va_prob is not None and y_va_cls is not None and len(np.unique(y_va_cls)) > 1:
            scaler = TemperatureScaler()
            temp = scaler.fit(_prob_to_logits(raw_va_prob), y_va_cls)
            bias = scaler.bias_value
            va_cal = calibrate_logits(_prob_to_logits(raw_va_prob), temp, bias)
            te_cal = calibrate_logits(_prob_to_logits(raw_te_prob), temp, bias)
            tau_star = cost_optimal_threshold(va_cal, y_va_cls).optimal_threshold
        else:
            te_cal = np.asarray(raw_te_prob, dtype=np.float32)
            tau_star = 0.5
        preds_bin = (te_cal >= tau_star).astype(np.int32)
        pr_auc = (
            float(average_precision_score(y_te_cls, te_cal))
            if len(np.unique(y_te_cls)) > 1
            else 0.0
        )
        sf_mae = float(
            mean_absolute_error(y_te_reg[sf_mask], pred_reg[sf_mask])
            if has_sf
            else mean_absolute_error(y_te_reg, pred_reg)
        )
        return {
            "run": name,
            "mae": round(float(mean_absolute_error(y_te_reg, pred_reg)), 4),
            "rmse": round(float(root_mean_squared_error(y_te_reg, pred_reg)), 4),
            "pr_auc": round(pr_auc, 4),
            "precision": round(float(precision_score(y_te_cls, preds_bin, zero_division=0)), 4),
            "recall": round(float(recall_score(y_te_cls, preds_bin, zero_division=0)), 4),
            "f1": round(float(f1_score(y_te_cls, preds_bin, zero_division=0)), 4),
            "ece": round(ece(te_cal, y_te_cls), 4),
            "ece_raw": round(ece_raw, 4),
            "tau_star": round(float(tau_star), 2),
            "stormy_festival_mae": round(sf_mae, 4),
        }

    # 1. Linear (Ridge) + Logistic baseline
    ridge = Ridge(alpha=1.0).fit(x_tr, y_tr_reg)
    lr_cls = LogisticRegression(max_iter=500, class_weight="balanced").fit(x_tr, y_tr_cls)
    lin_pred_reg = ridge.predict(x_te)
    lin_prob = lr_cls.predict_proba(x_te)[:, 1]
    lin_va_prob = lr_cls.predict_proba(x_va)[:, 1] if x_va is not None else None

    # 2. LightGBM baseline (n_jobs=1 prevents OpenMP thread-pool collision with PyTorch on macOS)
    lgb_reg = lgb.LGBMRegressor(
        n_estimators=220,
        learning_rate=0.05,
        num_leaves=31,
        n_jobs=1,
        random_state=42,
        verbose=-1,
    ).fit(x_tr, y_tr_reg)
    lgb_cls = lgb.LGBMClassifier(
        n_estimators=220,
        learning_rate=0.05,
        num_leaves=31,
        class_weight="balanced",
        n_jobs=1,
        random_state=42,
        verbose=-1,
    ).fit(x_tr, y_tr_cls)
    lgb_pred_reg = np.asarray(lgb_reg.predict(x_te), dtype=np.float64)
    lgb_prob = np.asarray(lgb_cls.predict_proba(x_te), dtype=np.float64)[:, 1]
    lgb_va_prob = (
        np.asarray(lgb_cls.predict_proba(x_va), dtype=np.float64)[:, 1]
        if x_va is not None
        else None
    )

    return [
        _summarize_baseline("baseline_linear_logistic", lin_pred_reg, lin_prob, lin_va_prob),
        _summarize_baseline("baseline_lightgbm", lgb_pred_reg, lgb_prob, lgb_va_prob),
    ]


def run_training_pipeline(settings: Settings | None = None) -> dict[str, object]:
    """Run Week 2 baselines, 10+ experiment sweeps/ablations, calibration, and ModelRegistry promotion.

    Args:
        settings: Optional application settings.

    Returns:
        Summary dictionary of promoted test metrics and experiment table path.
    """
    cfg = settings or get_settings()
    configure_logging(cfg.log_level)
    seed_everything(cfg.random_seed)

    processed_dir = cfg.resolve_path(cfg.processed_dir)
    models_dir = cfg.resolve_path(cfg.models_dir)
    reports_dir = cfg.resolve_path(cfg.reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)

    features = pd.read_parquet(processed_dir / "features.parquet")
    with (processed_dir / "feature_pipeline.pkl").open("rb") as fh:
        pipeline: FeaturePipeline = pickle.load(fh)

    train_mask = (features["split"] == "train").to_numpy()
    val_mask = (features["split"] == "val").to_numpy()
    test_mask = (features["split"] == "test").to_numpy()

    train_df = features.loc[train_mask].reset_index(drop=True)
    val_df = features.loc[val_mask].reset_index(drop=True)
    test_df = features.loc[test_mask].reset_index(drop=True)
    if len(train_df) < 2:
        raise ValueError("Training split requires at least 2 rows for BatchNorm.")
    if val_df.empty:
        raise ValueError("Validation split must not be empty.")
    if test_df.empty:
        raise ValueError("Test split must not be empty.")

    text_embs = precompute_kitchen_note_embeddings(
        features,
        cache_path=processed_dir / "kitchen_note_embeddings.parquet",
        model_name=cfg.embedding_model_name,
    )

    train_ds = OrderDataset(train_df, pipeline, text_embs[train_mask])
    val_ds = OrderDataset(val_df, pipeline, text_embs[val_mask])
    test_ds = OrderDataset(test_df, pipeline, text_embs[test_mask])

    train_batch_size = min(512, len(train_ds))
    drop_singleton = (len(train_ds) > train_batch_size) and (len(train_ds) % train_batch_size == 1)
    train_loader: DataLoader[OrderBatch] = DataLoader(
        train_ds,
        batch_size=train_batch_size,
        shuffle=True,
        drop_last=drop_singleton,
        num_workers=0,
        collate_fn=order_collate_fn,
    )
    val_loader: DataLoader[OrderBatch] = DataLoader(
        val_ds,
        batch_size=1024,
        shuffle=False,
        num_workers=0,
        collate_fn=order_collate_fn,
    )
    test_loader: DataLoader[OrderBatch] = DataLoader(
        test_ds,
        batch_size=1024,
        shuffle=False,
        num_workers=0,
        collate_fn=order_collate_fn,
    )

    vocab_sizes = {col: len(pipeline.cat_vocabs[col]) for col in CATEGORICAL_FEATURE_COLS}
    base_arch = ModelArchConfig(vocab_sizes=vocab_sizes)

    n_pos = max(int(train_df["sla_breach"].sum()), 1)
    n_neg = max(len(train_df) - n_pos, 1)
    natural_pos_weight = n_neg / n_pos

    stormy_fest_mask = (
        test_df["weather"].astype(str).isin(["Stormy", "Fog"]) | test_df["is_festival"].astype(bool)
    ).to_numpy()

    # 1. Baselines (threshold + temperature calibration fit strictly on val_df)
    experiments = _train_tabular_baselines(
        train_df, test_df, pipeline, stormy_fest_mask, val_df=val_df
    )
    best_baseline = min(experiments, key=lambda r: float(str(r["mae"])))
    best_baseline_mae = float(str(best_baseline["mae"]))
    best_baseline_name = str(best_baseline["run"])

    # 2. Sweep runs (Huber delta vs MSE, pos_weight, lambda_cls, ablations)
    sweep_specs: list[tuple[str, ModelArchConfig, TrainConfig]] = [
        (
            "mse_loss",
            base_arch,
            TrainConfig(epochs=10, huber_delta=None, pos_weight=natural_pos_weight),
        ),
        (
            "huber_d2",
            base_arch,
            TrainConfig(epochs=10, huber_delta=2.0, pos_weight=natural_pos_weight),
        ),
        (
            "huber_d5",
            base_arch,
            TrainConfig(epochs=10, huber_delta=5.0, pos_weight=natural_pos_weight),
        ),
        (
            "huber_d8",
            base_arch,
            TrainConfig(epochs=10, huber_delta=8.0, pos_weight=natural_pos_weight),
        ),
        (
            "huber_d12",
            base_arch,
            TrainConfig(epochs=10, huber_delta=12.0, pos_weight=natural_pos_weight),
        ),
        ("pw_1.0", base_arch, TrainConfig(epochs=10, huber_delta=5.0, pos_weight=1.0)),
        (
            "pw_half",
            base_arch,
            TrainConfig(epochs=10, huber_delta=5.0, pos_weight=natural_pos_weight * 0.5),
        ),
        (
            "lcls_2.0",
            base_arch,
            TrainConfig(epochs=10, huber_delta=5.0, lambda_cls=2.0, pos_weight=natural_pos_weight),
        ),
        (
            "lcls_8.0",
            base_arch,
            TrainConfig(epochs=10, huber_delta=5.0, lambda_cls=8.0, pos_weight=natural_pos_weight),
        ),
        (
            "ablation_no_text",
            ModelArchConfig(vocab_sizes=vocab_sizes, use_text=False),
            TrainConfig(epochs=10, huber_delta=5.0, pos_weight=natural_pos_weight),
        ),
        (
            "ablation_onehot_entities",
            ModelArchConfig(vocab_sizes=vocab_sizes, use_entity_embeddings=False),
            TrainConfig(epochs=10, huber_delta=5.0, pos_weight=natural_pos_weight),
        ),
    ]

    for run_name, arch_cfg, tr_cfg in sweep_specs:
        seed_everything(cfg.random_seed)
        model = OrderPulseNet(arch_cfg)
        Trainer(model, tr_cfg).fit(train_loader, val_loader)
        _, val_logits, _, val_y_cls = predict_dataset(model, val_loader)
        te_reg, te_logits, te_y_reg, te_y_cls = predict_dataset(model, test_loader)
        res = _evaluate_predictions(
            val_logits, val_y_cls, te_reg, te_logits, te_y_reg, te_y_cls, stormy_fest_mask
        )
        experiments.append(
            {
                "run": run_name,
                "mae": round(res.mae, 4),
                "rmse": round(res.rmse, 4),
                "pr_auc": round(res.pr_auc, 4),
                "precision": round(res.precision, 4),
                "recall": round(res.recall, 4),
                "f1": round(res.f1, 4),
                "ece": round(res.ece_calibrated, 4),
                "ece_raw": round(res.ece_raw, 4),
                "tau_star": round(res.val_tau_star, 2),
                "stormy_festival_mae": round(res.stormy_festival_mae, 4),
            }
        )

    # 2b. Checkout-only ablation (masks live-order features & post-acceptance kitchen_note)
    seed_everything(cfg.random_seed)
    co_train_ds = _mask_live_order_dataset(train_ds)
    co_val_ds = _mask_live_order_dataset(val_ds)
    co_test_ds = _mask_live_order_dataset(test_ds)
    co_train_loader: DataLoader[OrderBatch] = DataLoader(
        co_train_ds,
        batch_size=train_batch_size,
        shuffle=True,
        drop_last=drop_singleton,
        num_workers=0,
        collate_fn=order_collate_fn,
    )
    co_val_loader: DataLoader[OrderBatch] = DataLoader(
        co_val_ds, batch_size=1024, shuffle=False, num_workers=0, collate_fn=order_collate_fn
    )
    co_test_loader: DataLoader[OrderBatch] = DataLoader(
        co_test_ds, batch_size=1024, shuffle=False, num_workers=0, collate_fn=order_collate_fn
    )
    co_model = OrderPulseNet(ModelArchConfig(vocab_sizes=vocab_sizes, use_text=False))
    Trainer(
        co_model,
        TrainConfig(epochs=10, huber_delta=5.0, pos_weight=natural_pos_weight),
    ).fit(co_train_loader, co_val_loader)
    _, co_val_logits, _, co_val_y_cls = predict_dataset(co_model, co_val_loader)
    co_te_reg, co_te_logits, co_te_y_reg, co_te_y_cls = predict_dataset(co_model, co_test_loader)
    co_res = _evaluate_predictions(
        co_val_logits,
        co_val_y_cls,
        co_te_reg,
        co_te_logits,
        co_te_y_reg,
        co_te_y_cls,
        stormy_fest_mask,
    )
    experiments.append(
        {
            "run": "ablation_checkout_only",
            "mae": round(co_res.mae, 4),
            "rmse": round(co_res.rmse, 4),
            "pr_auc": round(co_res.pr_auc, 4),
            "precision": round(co_res.precision, 4),
            "recall": round(co_res.recall, 4),
            "f1": round(co_res.f1, 4),
            "ece": round(co_res.ece_calibrated, 4),
            "ece_raw": round(co_res.ece_raw, 4),
            "tau_star": round(co_res.val_tau_star, 2),
            "stormy_festival_mae": round(co_res.stormy_festival_mae, 4),
        }
    )

    # 3. Train final promoted OrderPulseNet (20 epochs, EarlyStopping patience=5, TensorBoard logs)
    seed_everything(cfg.random_seed)
    final_cfg = TrainConfig(
        epochs=20,
        huber_delta=5.0,
        lambda_reg=1.0,
        lambda_cls=5.0,
        pos_weight=natural_pos_weight,
        patience=5,
    )
    final_model = OrderPulseNet(base_arch)
    target_version = cfg.model_version.strip() or "v1"
    tb_dir = cfg.resolve_path(Path("runs")) / target_version
    trainer = Trainer(final_model, final_cfg, log_dir=tb_dir)
    trainer.fit(train_loader, val_loader)

    val_reg, val_logits, val_y_reg, val_y_cls = predict_dataset(final_model, val_loader)
    te_reg, te_logits, te_y_reg, te_y_cls = predict_dataset(final_model, test_loader)
    final_eval = _evaluate_predictions(
        val_logits, val_y_cls, te_reg, te_logits, te_y_reg, te_y_cls, stormy_fest_mask
    )

    conformal_q90 = fit_conformal_quantile(val_reg, val_y_reg, alpha=0.10)
    conformal_test_cov = conformal_interval_coverage(te_reg, te_y_reg, conformal_q90)

    val_cal_probs = calibrate_logits(val_logits, final_eval.temperature, final_eval.bias)
    cost_analysis = cost_optimal_threshold(val_cal_probs, val_y_cls)
    test_cal_probs = calibrate_logits(te_logits, final_eval.temperature, final_eval.bias)
    _, test_baseline_cost_1k, test_savings_1k = evaluate_cost_at_threshold(
        test_cal_probs, te_y_cls, threshold=cost_analysis.optimal_threshold
    )

    mae_improvement_pct = (1.0 - final_eval.mae / max(best_baseline_mae, 1e-6)) * 100.0
    prov_path = processed_dir / "dataset_provenance.json"
    dataset_sha256 = "unknown"
    split_summary: dict[str, object] = {}
    if prov_path.exists():
        prov_data = json.loads(prov_path.read_text(encoding="utf-8"))
        if isinstance(prov_data.get("raw_profile"), dict):
            dataset_sha256 = str(prov_data["raw_profile"].get("sha256", "unknown"))
        if isinstance(prov_data.get("splits"), dict):
            split_summary = prov_data["splits"]

    promoted_metrics: dict[str, object] = {
        "model_version": target_version,
        "dataset_sha256": dataset_sha256,
        "mae": round(final_eval.mae, 4),
        "rmse": round(final_eval.rmse, 4),
        "pr_auc": round(final_eval.pr_auc, 4),
        "precision": round(final_eval.precision, 4),
        "recall": round(final_eval.recall, 4),
        "f1": round(final_eval.f1, 4),
        "ece_raw": round(final_eval.ece_raw, 4),
        "ece_calibrated": round(final_eval.ece_calibrated, 4),
        "stormy_festival_mae": round(final_eval.stormy_festival_mae, 4),
        "best_baseline_name": best_baseline_name,
        "best_baseline_mae": round(best_baseline_mae, 4),
        "mae_improvement_vs_baseline_pct": round(mae_improvement_pct, 2),
        "tau_star": round(cost_analysis.optimal_threshold, 2),
        "test_savings_per_1k_inr": round(test_savings_1k, 2),
        "test_baseline_cost_1k_inr": round(test_baseline_cost_1k, 2),
        "conformal_q90_min": round(conformal_q90, 4),
        "conformal_test_coverage_90": round(conformal_test_cov, 4),
        "splits": split_summary,
    }
    calibration_payload = {
        "temperature": round(final_eval.temperature, 6),
        "bias": round(final_eval.bias, 6),
        "ece_before": round(final_eval.ece_raw, 6),
        "ece_after": round(final_eval.ece_calibrated, 6),
        "tau_star": round(cost_analysis.optimal_threshold, 4),
        "conformal_q90": round(conformal_q90, 4),
        "conformal_coverage": 0.90,
    }

    registry = ModelRegistry(models_dir)
    registry.save(
        version=target_version,
        model=final_model,
        arch=base_arch,
        metrics=promoted_metrics,
        calibration=calibration_payload,
        pipeline=pipeline,
    )
    registry.promote(target_version)

    exp_df = pd.DataFrame(experiments)
    exp_df.to_csv(reports_dir / "week2_experiments.csv", index=False)
    (reports_dir / "week2_history.json").write_text(
        json.dumps(trainer.history, indent=2), encoding="utf-8"
    )
    _logger.info("training_pipeline_complete", **promoted_metrics)
    return promoted_metrics


if __name__ == "__main__":
    from orderpulse.models.trainer import run_training_pipeline as _cli_train

    _cli_train()

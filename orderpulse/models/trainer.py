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
    root_mean_squared_error,
)
from torch import nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from orderpulse.config import Settings, get_settings
from orderpulse.core.logging import configure_logging, get_logger
from orderpulse.features.pipeline import CATEGORICAL_FEATURE_COLS, FeaturePipeline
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
    ece_raw: float
    ece_calibrated: float
    stormy_festival_mae: float
    temperature: float
    bias: float = 0.0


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

    return EvalResult(
        mae=float(mean_absolute_error(test_y_reg, test_delay_pred)),
        rmse=float(root_mean_squared_error(test_y_reg, test_delay_pred)),
        pr_auc=float(average_precision_score(test_y_cls, cal_probs)),
        f1=float(f1_score(test_y_cls, preds_bin, zero_division=0)),
        ece_raw=ece(raw_probs, test_y_cls),
        ece_calibrated=ece(cal_probs, test_y_cls),
        stormy_festival_mae=sf_mae,
        temperature=temp,
        bias=bias,
    )


def _train_tabular_baselines(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    pipeline: FeaturePipeline,
    stormy_fest_mask: NDArray[np.bool_] | None = None,
) -> list[dict[str, object]]:
    """Train Linear+Logistic and LightGBM baselines on dense + categorical features."""
    import lightgbm as lgb

    x_tr_dense = pipeline.transform_dense(train_df)
    x_te_dense = pipeline.transform_dense(test_df)
    cats_tr = pipeline.encode_categoricals(train_df)
    cats_te = pipeline.encode_categoricals(test_df)

    # Combine dense + integer-encoded low-card features for tabular baselines
    low_card_cols = ["city", "city_type", "weather", "traffic_density", "vehicle_type"]
    x_tr = np.hstack([x_tr_dense, *[cats_tr[c][:, None].astype(np.float32) for c in low_card_cols]])
    x_te = np.hstack([x_te_dense, *[cats_te[c][:, None].astype(np.float32) for c in low_card_cols]])

    y_tr_reg = train_df["delay_min"].to_numpy(dtype=np.float32)
    y_te_reg = test_df["delay_min"].to_numpy(dtype=np.float32)
    y_tr_cls = train_df["sla_breach"].to_numpy(dtype=np.int32)
    y_te_cls = test_df["sla_breach"].to_numpy(dtype=np.int32)

    # 1. Linear (Ridge) + Logistic baseline
    ridge = Ridge(alpha=1.0).fit(x_tr, y_tr_reg)
    lr_cls = LogisticRegression(max_iter=500, class_weight="balanced").fit(x_tr, y_tr_cls)
    lin_pred_reg = ridge.predict(x_te)
    lin_prob = lr_cls.predict_proba(x_te)[:, 1]
    lin_f1 = float(f1_score(y_te_cls, (lin_prob >= 0.5).astype(int), zero_division=0))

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
    lgb_f1 = float(f1_score(y_te_cls, (lgb_prob >= 0.5).astype(int), zero_division=0))

    sf_mask = (
        stormy_fest_mask
        if stormy_fest_mask is not None
        else (
            test_df["weather"].astype(str).isin(["Stormy", "Fog"])
            | test_df["is_festival"].astype(bool)
        ).to_numpy()
    )
    has_sf = bool(sf_mask.any())
    lin_sf_mae = float(
        mean_absolute_error(y_te_reg[sf_mask], lin_pred_reg[sf_mask])
        if has_sf
        else mean_absolute_error(y_te_reg, lin_pred_reg)
    )
    lgb_sf_mae = float(
        mean_absolute_error(y_te_reg[sf_mask], lgb_pred_reg[sf_mask])
        if has_sf
        else mean_absolute_error(y_te_reg, lgb_pred_reg)
    )

    return [
        {
            "run": "baseline_linear_logistic",
            "mae": round(float(mean_absolute_error(y_te_reg, lin_pred_reg)), 4),
            "rmse": round(float(root_mean_squared_error(y_te_reg, lin_pred_reg)), 4),
            "pr_auc": round(float(average_precision_score(y_te_cls, lin_prob)), 4),
            "f1": round(lin_f1, 4),
            "ece": round(ece(lin_prob, y_te_cls), 4),
            "stormy_festival_mae": round(lin_sf_mae, 4),
        },
        {
            "run": "baseline_lightgbm",
            "mae": round(float(mean_absolute_error(y_te_reg, lgb_pred_reg)), 4),
            "rmse": round(float(root_mean_squared_error(y_te_reg, lgb_pred_reg)), 4),
            "pr_auc": round(float(average_precision_score(y_te_cls, lgb_prob)), 4),
            "f1": round(lgb_f1, 4),
            "ece": round(ece(lgb_prob, y_te_cls), 4),
            "stormy_festival_mae": round(lgb_sf_mae, 4),
        },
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

    # 1. Baselines
    experiments = _train_tabular_baselines(train_df, test_df, pipeline, stormy_fest_mask)
    best_baseline_mae = min(float(str(r["mae"])) for r in experiments)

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
                "f1": round(res.f1, 4),
                "ece": round(res.ece_calibrated, 4),
                "stormy_festival_mae": round(res.stormy_festival_mae, 4),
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
    promoted_metrics: dict[str, object] = {
        "mae": round(final_eval.mae, 4),
        "rmse": round(final_eval.rmse, 4),
        "pr_auc": round(final_eval.pr_auc, 4),
        "f1": round(final_eval.f1, 4),
        "ece_raw": round(final_eval.ece_raw, 4),
        "ece_calibrated": round(final_eval.ece_calibrated, 4),
        "stormy_festival_mae": round(final_eval.stormy_festival_mae, 4),
        "best_baseline_mae": round(best_baseline_mae, 4),
        "mae_improvement_vs_baseline_pct": round(mae_improvement_pct, 2),
        "tau_star": round(cost_analysis.optimal_threshold, 2),
        "test_savings_per_1k_inr": round(test_savings_1k, 2),
        "test_baseline_cost_1k_inr": round(test_baseline_cost_1k, 2),
        "conformal_q90_min": round(conformal_q90, 4),
        "conformal_test_coverage_90": round(conformal_test_cov, 4),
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

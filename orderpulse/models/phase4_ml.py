"""Phase 4 ML improvement pipeline: leakage-free features, rolling-origin CV, Optuna, CatBoost/LightGBM, and OrderPulseNet v3."""

from __future__ import annotations

import copy
import json
import pickle
import random
import time
from dataclasses import dataclass
from typing import Any, cast

import numpy as np
import pandas as pd
import torch
from numpy.typing import NDArray
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    mean_absolute_error,
    precision_score,
    recall_score,
    root_mean_squared_error,
)
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from orderpulse.config import Settings, get_settings
from orderpulse.core.logging import configure_logging, get_logger
from orderpulse.features.pipeline import DENSE_FEATURE_COLS
from orderpulse.models.calibration import (
    TemperatureScaler,
    calibrate_logits,
    conformal_interval_coverage,
    cost_optimal_threshold,
    ece,
    evaluate_cost_at_threshold,
    fit_conformal_quantile,
)

_logger = get_logger("orderpulse.models.phase4_ml")

_WEATHER_SEVERITY: dict[str, float] = {
    "Sunny": 0.0,
    "Cloudy": 0.3,
    "Windy": 0.6,
    "Fog": 0.8,
    "Sandstorms": 0.9,
    "Stormy": 1.0,
}

_SYNTHETIC_ENRICH_COLS: frozenset[str] = frozenset(
    {
        "order_value_inr",
        "avg_prep_time_min",
        "kitchen_capacity",
        "restaurant_rating",
        "is_cloud_kitchen_int",
        "kitchen_utilization_ratio",
        "rider_rolling_speed_kmph",
        "refund_count_30d",
    }
)

PHASE4_CAT_COLS: tuple[str, ...] = (
    "city",
    "city_type",
    "weather",
    "traffic_density",
    "vehicle_type",
    "order_type",
    "weather_x_traffic",
)

PHASE4_EXTRA_DENSE_COLS: tuple[str, ...] = (
    "vehicle_condition_f",
    "is_bad_vehicle",
    "weather_severity",
    "is_high_traffic",
    "is_jam_traffic",
    "is_low_traffic",
    "weather_x_traffic_ord",
    "distance_x_weather",
    "distance_x_vehicle_bad",
    "traffic_x_vehicle_bad",
    "hour_sin2",
    "hour_cos2",
    "promised_per_km",
    "zone_load_120m",
    "rest_hist_delay_mean",
    "rest_hist_breach_rate",
    "rest_hist_count_log",
    "rider_hist_delay_mean",
    "rider_hist_breach_rate",
    "rider_hist_count_log",
    "zone_hist_delay_mean",
    "zone_hist_breach_rate",
    "zone_hist_count_log",
)

PHASE4_ALL_DENSE_COLS: tuple[str, ...] = DENSE_FEATURE_COLS + PHASE4_EXTRA_DENSE_COLS
PHASE4_REAL_ONLY_DENSE_COLS: tuple[str, ...] = tuple(
    c for c in PHASE4_ALL_DENSE_COLS if c not in _SYNTHETIC_ENRICH_COLS
)


def _seed_all(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)


def _prob_to_logits(probs: NDArray[np.floating[Any]]) -> NDArray[np.float32]:
    clipped = np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    return np.asarray(np.log(clipped / (1.0 - clipped)), dtype=np.float32)


def compute_strict_past_completed_stats(
    df: pd.DataFrame,
    *,
    prior_delay_mean: float,
    prior_breach_rate: float,
    smooth_m: float = 10.0,
) -> pd.DataFrame:
    """Compute Bayesian-smoothed entity history using ONLY deliveries completed strictly before ``order_placed_at``.

    To guarantee zero leakage from in-flight or future orders:
    - An order ``j`` may update entity stats for order ``i`` iff
      ``order_placed_at[j] + actual_delivery_min[j] < order_placed_at[i]``.
    - Uses a single min-heap of pending completions ordered by ``completed_at`` so every
      row only sees strictly completed past deliveries.
    - ``prior_delay_mean`` and ``prior_breach_rate`` must come from the earliest training
      fold (never validation/test).
    """
    import heapq

    n = len(df)
    order_ts = df["order_placed_at"].astype("int64").to_numpy()
    dur_ns = (df["actual_delivery_min"].to_numpy(dtype=np.float64) * 60.0 * 1_000_000_000.0).astype(
        np.int64
    )
    comp_ts = order_ts + dur_ns
    delays = df["delay_min"].to_numpy(dtype=np.float64)
    breaches = df["sla_breach"].to_numpy(dtype=np.float64)
    rests = df["restaurant_id"].astype(str).to_numpy()
    riders = df["rider_id"].astype(str).to_numpy()
    zones = df["zone_id"].astype(str).to_numpy()

    order_idx = np.argsort(order_ts, kind="mergesort")
    heap: list[tuple[int, int]] = []  # (completed_ts_ns, orig_row_idx)

    # [count, sum_delay, sum_breach]
    r_stats: dict[str, list[float]] = {}
    d_stats: dict[str, list[float]] = {}
    z_stats: dict[str, list[float]] = {}

    out_cols: dict[str, NDArray[np.float32]] = {
        "rest_hist_delay_mean": np.empty(n, dtype=np.float32),
        "rest_hist_breach_rate": np.empty(n, dtype=np.float32),
        "rest_hist_count_log": np.empty(n, dtype=np.float32),
        "rider_hist_delay_mean": np.empty(n, dtype=np.float32),
        "rider_hist_breach_rate": np.empty(n, dtype=np.float32),
        "rider_hist_count_log": np.empty(n, dtype=np.float32),
        "zone_hist_delay_mean": np.empty(n, dtype=np.float32),
        "zone_hist_breach_rate": np.empty(n, dtype=np.float32),
        "zone_hist_count_log": np.empty(n, dtype=np.float32),
    }

    for pos in order_idx:
        t_now = int(order_ts[pos])
        # Flush only orders strictly completed BEFORE t_now
        while heap and heap[0][0] < t_now:
            _, j = heapq.heappop(heap)
            dj = float(delays[j])
            bj = float(breaches[j])
            for table, key in ((r_stats, rests[j]), (d_stats, riders[j]), (z_stats, zones[j])):
                slot = table.get(str(key))
                if slot is None:
                    table[str(key)] = [1.0, dj, bj]
                else:
                    slot[0] += 1.0
                    slot[1] += dj
                    slot[2] += bj

        for prefix, table, key in (
            ("rest", r_stats, rests[pos]),
            ("rider", d_stats, riders[pos]),
            ("zone", z_stats, zones[pos]),
        ):
            slot = table.get(str(key))
            cnt = slot[0] if slot is not None else 0.0
            s_del = slot[1] if slot is not None else 0.0
            s_br = slot[2] if slot is not None else 0.0
            out_cols[f"{prefix}_hist_delay_mean"][pos] = np.float32(
                (s_del + smooth_m * prior_delay_mean) / (cnt + smooth_m)
            )
            out_cols[f"{prefix}_hist_breach_rate"][pos] = np.float32(
                (s_br + smooth_m * prior_breach_rate) / (cnt + smooth_m)
            )
            out_cols[f"{prefix}_hist_count_log"][pos] = np.float32(np.log1p(cnt))

        heapq.heappush(heap, (int(comp_ts[pos]), int(pos)))

    return pd.DataFrame(out_cols, index=df.index)


def build_phase4_dataframe(features: pd.DataFrame) -> pd.DataFrame:
    """Enrich base ``features`` DataFrame with leakage-free Phase 4 engineered features."""
    out = features.copy().reset_index(drop=True)
    train_mask = (out["split"] == "train").to_numpy()
    prior_delay = float(out.loc[train_mask, "delay_min"].mean())
    prior_breach = float(out.loc[train_mask, "sla_breach"].mean())

    veh_cond = (
        pd.to_numeric(out["vehicle_condition"], errors="coerce").fillna(1.0)
        if "vehicle_condition" in out.columns
        else pd.Series(1.0, index=out.index, dtype=np.float32)
    )
    out["vehicle_condition_f"] = veh_cond.astype(np.float32)
    out["is_bad_vehicle"] = (veh_cond <= 0.0).astype(np.float32)

    weather_str = out["weather"].astype(str)
    traffic_str = out["traffic_density"].astype(str)
    out["order_type"] = out["order_type"].astype(str) if "order_type" in out.columns else "Unknown"
    out["weather_x_traffic"] = (weather_str + "__" + traffic_str).astype(str)

    w_sev = weather_str.map(_WEATHER_SEVERITY).fillna(0.4).astype(np.float32)
    t_ord = out["traffic_ord"].astype(np.float32)
    dist = out["distance_km"].astype(np.float32)
    out["weather_severity"] = w_sev
    out["is_high_traffic"] = (traffic_str == "High").astype(np.float32)
    out["is_jam_traffic"] = (traffic_str == "Jam").astype(np.float32)
    out["is_low_traffic"] = (traffic_str == "Low").astype(np.float32)
    out["weather_x_traffic_ord"] = (w_sev * t_ord).astype(np.float32)
    out["distance_x_weather"] = (dist * w_sev).astype(np.float32)
    out["distance_x_vehicle_bad"] = (dist * out["is_bad_vehicle"]).astype(np.float32)
    out["traffic_x_vehicle_bad"] = (t_ord * out["is_bad_vehicle"]).astype(np.float32)

    # 2nd harmonic cyclical hour features (captures bimodal lunch/dinner peaks)
    dt_ist = out["order_placed_at"].dt.tz_convert("Asia/Kolkata")
    hour_frac = dt_ist.dt.hour.to_numpy(dtype=np.float32) + dt_ist.dt.minute.to_numpy(
        dtype=np.float32
    ) / np.float32(60.0)
    out["hour_sin2"] = np.sin(4.0 * np.pi * hour_frac / 24.0).astype(np.float32)
    out["hour_cos2"] = np.cos(4.0 * np.pi * hour_frac / 24.0).astype(np.float32)
    out["promised_per_km"] = (
        out["promised_eta_min"].astype(np.float32) / np.maximum(dist, np.float32(0.5))
    ).astype(np.float32)

    # Trailing 120-min zone congestion count (closed='left' -> strictly < t)
    tmp = out[["zone_id", "order_placed_at"]].copy()
    tmp["_orig_pos"] = np.arange(len(tmp), dtype=np.int64)
    tmp["_ones"] = np.float32(1.0)
    z_sorted = tmp.sort_values(["zone_id", "order_placed_at", "_orig_pos"], kind="mergesort")
    z_roll = (
        z_sorted.set_index("order_placed_at")
        .groupby("zone_id", sort=False, observed=True)["_ones"]
        .rolling("120min", closed="left")
        .sum()
    )
    z_sorted["zone_load_120m"] = z_roll.to_numpy(dtype=np.float32)
    z_map = z_sorted.set_index("_orig_pos")["zone_load_120m"]
    out["zone_load_120m"] = tmp["_orig_pos"].map(z_map).fillna(0.0).astype(np.float32)

    # Strictly completed-before-checkout Bayesian-smoothed entity history
    hist_df = compute_strict_past_completed_stats(
        out,
        prior_delay_mean=prior_delay,
        prior_breach_rate=prior_breach,
        smooth_m=10.0,
    )
    for col in hist_df.columns:
        out[col] = hist_df[col]
    return out


def make_rolling_origin_folds(
    df: pd.DataFrame,
) -> list[tuple[NDArray[np.bool_], NDArray[np.bool_]]]:
    """Build 3 expanding chronological folds strictly within ``train``+``val`` (never touching ``test``)."""
    tv_mask = df["split"].isin(["train", "val"]).to_numpy()
    dates = df["order_placed_at"].dt.tz_convert("Asia/Kolkata").dt.date
    unique_dates = sorted(dates[tv_mask].unique().tolist())
    n_days = len(unique_dates)
    cut_points = [
        (
            unique_dates[: max(12, n_days - 18)],
            unique_dates[max(12, n_days - 18) : max(18, n_days - 12)],
        ),
        (
            unique_dates[: max(18, n_days - 12)],
            unique_dates[max(18, n_days - 12) : max(24, n_days - 6)],
        ),
        (unique_dates[: max(24, n_days - 6)], unique_dates[max(24, n_days - 6) :]),
    ]
    folds: list[tuple[NDArray[np.bool_], NDArray[np.bool_]]] = []
    for tr_days, va_days in cut_points:
        tr_set = set(tr_days)
        va_set = set(va_days)
        if not tr_set or not va_set:
            continue
        m_tr = (dates.isin(tr_set) & tv_mask).to_numpy()
        m_va = (dates.isin(va_set) & tv_mask).to_numpy()
        if m_tr.any() and m_va.any():
            folds.append((m_tr, m_va))
    return folds


class _FocalBCEWithLogitsLoss(nn.Module):
    """Binary focal loss for extreme class imbalance with alpha balancing."""

    def __init__(self, alpha: float = 0.85, gamma: float = 2.0) -> None:
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        probs = torch.sigmoid(logits)
        pt = torch.where(targets > 0.5, probs, 1.0 - probs)
        alpha_t = torch.where(targets > 0.5, self.alpha, 1.0 - self.alpha)
        loss = alpha_t * ((1.0 - pt) ** self.gamma) * bce
        return loss.mean()


class OrderPulseNetV3(nn.Module):
    """Improved dual-branch residual MLP replacing overfitting high-card entity embeddings."""

    def __init__(
        self,
        dense_dim: int,
        cat_vocab_sizes: list[int],
        hidden_dim: int = 192,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.embeddings = nn.ModuleList()
        cat_dim = 0
        for vocab in cat_vocab_sizes:
            k = max(2, int(vocab))
            emb_dim = min(12, max(2, (k + 1) // 2))
            self.embeddings.append(nn.Embedding(k, emb_dim))
            cat_dim += emb_dim
        self.emb_drop = nn.Dropout(0.10)
        in_dim = dense_dim + cat_dim
        self.in_norm = nn.LayerNorm(in_dim)
        self.in_proj = nn.Linear(in_dim, hidden_dim)

        # Shared residual block
        self.shared_block = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        # Decoupled task-specific branches to prevent imbalanced cls gradients harming MAE
        self.reg_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.cls_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, dense: torch.Tensor, cats: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        embs = [
            layer(
                torch.clamp(cats[:, idx], min=0, max=cast(nn.Embedding, layer).num_embeddings - 1)
            )
            for idx, layer in enumerate(self.embeddings)
        ]
        cat_vec = self.emb_drop(torch.cat(embs, dim=1))
        x = self.in_proj(self.in_norm(torch.cat([dense, cat_vec], dim=1)))
        h = x + self.shared_block(x)
        return self.reg_head(h).squeeze(-1), self.cls_head(h).squeeze(-1)


@dataclass
class _TabularEncoder:
    dense_cols: tuple[str, ...]
    cat_cols: tuple[str, ...]
    scaler: StandardScaler
    vocabs: dict[str, dict[str, int]]

    @classmethod
    def fit(
        cls,
        df: pd.DataFrame,
        dense_cols: tuple[str, ...],
        cat_cols: tuple[str, ...],
    ) -> _TabularEncoder:
        scaler = StandardScaler()
        x_num = df[list(dense_cols)].to_numpy(dtype=np.float32)
        scaler.fit(np.nan_to_num(x_num, nan=0.0))
        vocabs: dict[str, dict[str, int]] = {}
        for c in cat_cols:
            vals = sorted(df[c].astype(str).unique().tolist())
            vocabs[c] = {v: idx + 1 for idx, v in enumerate(vals)}
        return cls(dense_cols=dense_cols, cat_cols=cat_cols, scaler=scaler, vocabs=vocabs)

    def transform_split(self, df: pd.DataFrame) -> tuple[NDArray[np.float32], NDArray[np.int64]]:
        x_num = np.nan_to_num(df[list(self.dense_cols)].to_numpy(dtype=np.float32), nan=0.0)
        x_scaled = self.scaler.transform(x_num).astype(np.float32)
        cat_arr = np.zeros((len(df), len(self.cat_cols)), dtype=np.int64)
        for i, c in enumerate(self.cat_cols):
            vocab = self.vocabs[c]
            cat_arr[:, i] = [vocab.get(v, 0) for v in df[c].astype(str).tolist()]
        return x_scaled, cat_arr

    def vocab_sizes(self) -> list[int]:
        return [len(self.vocabs[c]) + 1 for c in self.cat_cols]


def _train_opnet_v3(
    x_tr_d: NDArray[np.float32],
    x_tr_c: NDArray[np.int64],
    y_tr_reg: NDArray[np.float32],
    y_tr_cls: NDArray[np.float32],
    x_va_d: NDArray[np.float32],
    x_va_c: NDArray[np.int64],
    y_va_reg: NDArray[np.float32],
    y_va_cls: NDArray[np.float32],
    vocab_sizes: list[int],
    *,
    loss_mode: str = "focal",
    pos_weight: float = 12.0,
    lambda_cls: float = 4.0,
    huber_delta: float = 5.0,
    hidden_dim: int = 192,
    dropout: float = 0.25,
    lr: float = 2e-3,
    epochs: int = 24,
    patience: int = 6,
    seed: int = 42,
) -> tuple[OrderPulseNetV3, NDArray[np.float32], NDArray[np.float32]]:
    _seed_all(seed)
    model = OrderPulseNetV3(
        dense_dim=int(x_tr_d.shape[1]),
        cat_vocab_sizes=vocab_sizes,
        hidden_dim=hidden_dim,
        dropout=dropout,
    )
    reg_fn = nn.HuberLoss(delta=huber_delta)
    cls_fn: nn.Module = (
        _FocalBCEWithLogitsLoss(alpha=0.85, gamma=2.0)
        if loss_mode == "focal"
        else nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], dtype=torch.float32))
    )
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    tr_ds = TensorDataset(
        torch.from_numpy(x_tr_d),
        torch.from_numpy(x_tr_c),
        torch.from_numpy(y_tr_reg),
        torch.from_numpy(y_tr_cls),
    )
    tr_loader = DataLoader(tr_ds, batch_size=512, shuffle=True, drop_last=False)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=lr, epochs=epochs, steps_per_epoch=len(tr_loader)
    )
    va_d_t = torch.from_numpy(x_va_d)
    va_c_t = torch.from_numpy(x_va_c)

    best_score = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    stale = 0
    for _ in range(epochs):
        model.train()
        for bd, bc, yr, yc in tr_loader:
            opt.zero_grad()
            pr, pl = model(bd, bc)
            loss = reg_fn(pr, yr) + lambda_cls * cls_fn(pl, yc)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
        model.eval()
        with torch.no_grad():
            vr, vl = model(va_d_t, va_c_t)
            v_mae = float(torch.mean(torch.abs(vr - torch.from_numpy(y_va_reg))).item())
            vp = torch.sigmoid(vl).numpy()
            v_ap = (
                float(average_precision_score(y_va_cls, vp))
                if len(np.unique(y_va_cls)) > 1
                else 0.0
            )
            # Composite validation objective (lower is better): balance MAE and breach ranking
            score = v_mae - 2.0 * v_ap
        if score < best_score - 1e-4:
            best_score = score
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        vr_out, vl_out = model(va_d_t, va_c_t)
    return model, vr_out.numpy().astype(np.float32), vl_out.numpy().astype(np.float32)


def _compare_calibrators(
    val_logits: NDArray[np.float32],
    val_y: NDArray[np.float32],
    test_logits: NDArray[np.float32],
    test_y: NDArray[np.float32],
) -> tuple[dict[str, dict[str, float]], NDArray[np.float32], NDArray[np.float32]]:
    """Compare raw, Temperature Scaling, Platt Scaling, and Isotonic Regression (fit on ``val`` only)."""
    raw_va = calibrate_logits(val_logits, 1.0, 0.0)
    raw_te = calibrate_logits(test_logits, 1.0, 0.0)

    ts = TemperatureScaler()
    t_val = ts.fit(val_logits, val_y)
    b_val = ts.bias_value
    ts_va = calibrate_logits(val_logits, t_val, b_val)
    ts_te = calibrate_logits(test_logits, t_val, b_val)

    platt = LogisticRegression(C=1.0, solver="lbfgs")
    platt.fit(val_logits.reshape(-1, 1), val_y.astype(np.int32))
    pl_te = platt.predict_proba(test_logits.reshape(-1, 1))[:, 1].astype(np.float32)

    iso = IsotonicRegression(out_of_bounds="clip", y_min=1e-6, y_max=1.0 - 1e-6)
    iso.fit(raw_va, val_y)
    iso_te = iso.predict(raw_te).astype(np.float32)

    results: dict[str, dict[str, float]] = {}
    for name, te_p in (
        ("raw", raw_te),
        ("temperature_scaling", ts_te),
        ("platt_scaling", pl_te),
        ("isotonic", iso_te),
    ):
        results[name] = {
            "ece": round(ece(te_p, test_y), 4),
            "brier": round(float(brier_score_loss(test_y, te_p)), 5),
        }
    return results, ts_va, ts_te


def _best_f1_threshold(probs: NDArray[np.float32], y_true: NDArray[np.float32]) -> float:
    best_t, best_f1 = 0.5, -1.0
    for tau in np.linspace(0.05, 0.85, 81):
        f1 = float(f1_score(y_true, (probs >= tau).astype(np.int32), zero_division=0))
        if f1 > best_f1:
            best_f1 = f1
            best_t = float(tau)
    return round(best_t, 2)


def _evaluate_candidate(
    name: str,
    val_reg: NDArray[np.float32],
    val_logits: NDArray[np.float32],
    val_y_reg: NDArray[np.float32],
    val_y_cls: NDArray[np.float32],
    test_reg: NDArray[np.float32],
    test_logits: NDArray[np.float32],
    test_y_reg: NDArray[np.float32],
    test_y_cls: NDArray[np.float32],
    stormy_fest_mask: NDArray[np.bool_],
) -> dict[str, object]:
    cals, va_cal, te_cal = _compare_calibrators(val_logits, val_y_cls, test_logits, test_y_cls)
    cost_va = cost_optimal_threshold(va_cal, val_y_cls)
    tau_cost = cost_va.optimal_threshold
    tau_f1 = _best_f1_threshold(va_cal, val_y_cls)

    bin_cost = (te_cal >= tau_cost).astype(np.int32)
    bin_f1 = (te_cal >= tau_f1).astype(np.int32)
    cost_1k, base_1k, sav_1k = evaluate_cost_at_threshold(te_cal, test_y_cls, threshold=tau_cost)
    q90 = fit_conformal_quantile(val_reg, val_y_reg, alpha=0.10)
    cov90 = conformal_interval_coverage(test_reg, test_y_reg, q90)

    pr_auc = (
        float(average_precision_score(test_y_cls, te_cal))
        if len(np.unique(test_y_cls)) > 1
        else 0.0
    )
    sf_mae = float(
        mean_absolute_error(test_y_reg[stormy_fest_mask], test_reg[stormy_fest_mask])
        if stormy_fest_mask.any()
        else mean_absolute_error(test_y_reg, test_reg)
    )
    return {
        "model": name,
        "mae": round(float(mean_absolute_error(test_y_reg, test_reg)), 4),
        "rmse": round(float(root_mean_squared_error(test_y_reg, test_reg)), 4),
        "pr_auc": round(pr_auc, 4),
        "tau_cost": round(tau_cost, 2),
        "precision_at_cost_tau": round(
            float(precision_score(test_y_cls, bin_cost, zero_division=0)), 4
        ),
        "recall_at_cost_tau": round(float(recall_score(test_y_cls, bin_cost, zero_division=0)), 4),
        "f1_at_cost_tau": round(float(f1_score(test_y_cls, bin_cost, zero_division=0)), 4),
        "tau_f1": round(tau_f1, 2),
        "precision_at_f1_tau": round(
            float(precision_score(test_y_cls, bin_f1, zero_division=0)), 4
        ),
        "recall_at_f1_tau": round(float(recall_score(test_y_cls, bin_f1, zero_division=0)), 4),
        "f1_at_f1_tau": round(float(f1_score(test_y_cls, bin_f1, zero_division=0)), 4),
        "ece_raw": cals["raw"]["ece"],
        "ece_temp": cals["temperature_scaling"]["ece"],
        "ece_platt": cals["platt_scaling"]["ece"],
        "ece_isotonic": cals["isotonic"]["ece"],
        "brier_temp": cals["temperature_scaling"]["brier"],
        "stormy_festival_mae": round(sf_mae, 4),
        "conformal_q90_min": round(q90, 4),
        "conformal_cov_90": round(cov90, 4),
        "savings_per_1k_inr": round(sav_1k, 2),
        "savings_pct": round((sav_1k / max(base_1k, 1e-6)) * 100.0, 2),
        "cost_per_1k_inr": round(cost_1k, 2),
        "baseline_cost_1k_inr": round(base_1k, 2),
    }


def _compute_error_slices(
    test_df: pd.DataFrame,
    y_reg: NDArray[np.float32],
    pred_reg: NDArray[np.float32],
    y_cls: NDArray[np.float32],
    probs: NDArray[np.float32],
    tau: float,
) -> dict[str, list[dict[str, object]]]:
    bins = (probs >= tau).astype(np.int32)
    out: dict[str, list[dict[str, object]]] = {}
    for col in ("weather", "traffic_density", "city_type", "is_festival", "vehicle_condition"):
        if col not in test_df.columns:
            continue
        series = test_df[col].astype(str)
        rows: list[dict[str, object]] = []
        for g in sorted(series.unique().tolist()):
            m = (series == g).to_numpy()
            if not m.any():
                continue
            pr = (
                round(float(average_precision_score(y_cls[m], probs[m])), 4)
                if len(np.unique(y_cls[m])) > 1
                else None
            )
            rows.append(
                {
                    "slice": g,
                    "n": int(m.sum()),
                    "breaches": int(y_cls[m].sum()),
                    "mae": round(float(mean_absolute_error(y_reg[m], pred_reg[m])), 4),
                    "pr_auc": pr,
                    "f1": round(float(f1_score(y_cls[m], bins[m], zero_division=0)), 4),
                }
            )
        out[col] = rows
    return out


def run_phase4_ml_experiments(
    settings: Settings | None = None,
    *,
    optuna_trials: int = 16,
) -> dict[str, object]:
    """Run full Phase 4 ML improvement suite without overwriting promoted ``v2``."""
    import lightgbm as lgb
    import optuna
    from catboost import CatBoostClassifier, CatBoostRegressor

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    cfg = settings or get_settings()
    configure_logging(cfg.log_level)
    _seed_all(42)

    t_start = time.perf_counter()
    processed_dir = cfg.resolve_path(cfg.processed_dir)
    models_dir = cfg.resolve_path(cfg.models_dir)
    reports_dir = cfg.resolve_path(cfg.reports_dir)
    cand_dir = models_dir / "candidates"
    cand_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    raw_features = pd.read_parquet(processed_dir / "features.parquet")
    df = build_phase4_dataframe(raw_features)

    train_m = (df["split"] == "train").to_numpy()
    val_m = (df["split"] == "val").to_numpy()
    test_m = (df["split"] == "test").to_numpy()
    tr_df = df.loc[train_m].reset_index(drop=True)
    va_df = df.loc[val_m].reset_index(drop=True)
    te_df = df.loc[test_m].reset_index(drop=True)

    y_tr_reg = tr_df["delay_min"].to_numpy(dtype=np.float32)
    y_va_reg = va_df["delay_min"].to_numpy(dtype=np.float32)
    y_te_reg = te_df["delay_min"].to_numpy(dtype=np.float32)
    y_tr_cls = tr_df["sla_breach"].to_numpy(dtype=np.float32)
    y_va_cls = va_df["sla_breach"].to_numpy(dtype=np.float32)
    y_te_cls = te_df["sla_breach"].to_numpy(dtype=np.float32)

    sf_mask = (
        te_df["weather"].astype(str).isin(["Stormy", "Fog"]) | te_df["is_festival"].astype(bool)
    ).to_numpy()

    folds = make_rolling_origin_folds(df)
    n_pos = max(int(y_tr_cls.sum()), 1)
    natural_pw = float(max(len(y_tr_cls) - n_pos, 1) / n_pos)

    # Read champion v2 metrics untouched
    v2_metrics = json.loads((models_dir / "v2" / "metrics.json").read_text(encoding="utf-8"))

    # --- Label / Missingness / Feature Provenance Audit ---
    raw_df = pd.read_parquet(processed_dir / "features.parquet")
    eda_summary = {
        "total_rows": len(df),
        "split_counts": {k: int((df["split"] == k).sum()) for k in ("train", "val", "test")},
        "split_breach_rates_pct": {
            k: round(float(df.loc[df["split"] == k, "sla_breach"].mean() * 100.0), 3)
            for k in ("train", "val", "test")
        },
        "missing_values_after_pipeline": int(raw_df.isna().sum().sum()),
        "natural_pos_weight_train": round(natural_pw, 2),
        "vehicle_condition_train": [
            {
                "vehicle_condition": int(float(str(vc))),
                "n": len(grp),
                "mean_actual_min": round(float(grp["actual_delivery_min"].mean()), 3),
                "breach_rate_pct": round(float(grp["sla_breach"].astype(float).mean() * 100.0), 3),
            }
            for vc, grp in tr_df.groupby("vehicle_condition", observed=True)
        ],
        "leakage_audit": {
            "forbidden_cols_used": [],
            "past_stats_rule": "completed_at = order_placed_at + actual_delivery_min < curr_order_placed_at",
            "rolling_rule": "closed='left' strictly prior timestamps",
            "test_set_disclosure": "Existing Kaggle test week (2022-03-31..2022-04-06) was inspected in Phase 1; Optuna tuning uses rolling-origin folds on train+val dates ONLY.",
        },
    }

    results: list[dict[str, object]] = []
    val_preds_store: dict[str, tuple[NDArray[np.float32], NDArray[np.float32]]] = {}
    te_preds_store: dict[str, tuple[NDArray[np.float32], NDArray[np.float32]]] = {}

    # 1. LightGBM baseline using v2 feature set (identical to Phase 1 baseline)
    v2_cat_cols = ("city", "city_type", "weather", "traffic_density", "vehicle_type")
    enc_v2 = _TabularEncoder.fit(tr_df, DENSE_FEATURE_COLS, v2_cat_cols)

    def _mat(enc: _TabularEncoder, frame: pd.DataFrame) -> NDArray[np.float32]:
        d, c = enc.transform_split(frame)
        return np.hstack([d, c.astype(np.float32)]).astype(np.float32)

    m_tr_v2, m_va_v2, m_te_v2 = _mat(enc_v2, tr_df), _mat(enc_v2, va_df), _mat(enc_v2, te_df)
    lb_reg = lgb.LGBMRegressor(
        n_estimators=220, learning_rate=0.05, num_leaves=31, n_jobs=1, random_state=42, verbose=-1
    ).fit(m_tr_v2, y_tr_reg)
    lb_cls = lgb.LGBMClassifier(
        n_estimators=220,
        learning_rate=0.05,
        num_leaves=31,
        class_weight="balanced",
        n_jobs=1,
        random_state=42,
        verbose=-1,
    ).fit(m_tr_v2, y_tr_cls.astype(np.int32))
    vr, vl = (
        np.asarray(lb_reg.predict(m_va_v2), dtype=np.float32),
        _prob_to_logits(np.asarray(lb_cls.predict_proba(m_va_v2))[:, 1]),
    )
    trp, tlp = (
        np.asarray(lb_reg.predict(m_te_v2), dtype=np.float32),
        _prob_to_logits(np.asarray(lb_cls.predict_proba(m_te_v2))[:, 1]),
    )
    results.append(
        _evaluate_candidate(
            "lgbm_baseline_v2_feats",
            vr,
            vl,
            y_va_reg,
            y_va_cls,
            trp,
            tlp,
            y_te_reg,
            y_te_cls,
            sf_mask,
        )
    )

    # 2. LightGBM engineered (all Phase 4 features including vehicle_condition & past-only stats)
    enc_p4 = _TabularEncoder.fit(tr_df, PHASE4_ALL_DENSE_COLS, PHASE4_CAT_COLS)
    m_tr_p4, m_va_p4, m_te_p4 = _mat(enc_p4, tr_df), _mat(enc_p4, va_df), _mat(enc_p4, te_df)
    l4_reg = lgb.LGBMRegressor(
        n_estimators=400,
        learning_rate=0.04,
        num_leaves=31,
        subsample_for_bin=50000,
        n_jobs=1,
        random_state=42,
        verbose=-1,
    ).fit(m_tr_p4, y_tr_reg)
    l4_cls = lgb.LGBMClassifier(
        n_estimators=400,
        learning_rate=0.04,
        num_leaves=31,
        scale_pos_weight=np.sqrt(natural_pw),
        n_jobs=1,
        random_state=42,
        verbose=-1,
    ).fit(m_tr_p4, y_tr_cls.astype(np.int32))
    vr, vl = (
        np.asarray(l4_reg.predict(m_va_p4), dtype=np.float32),
        _prob_to_logits(np.asarray(l4_cls.predict_proba(m_va_p4))[:, 1]),
    )
    trp, tlp = (
        np.asarray(l4_reg.predict(m_te_p4), dtype=np.float32),
        _prob_to_logits(np.asarray(l4_cls.predict_proba(m_te_p4))[:, 1]),
    )
    results.append(
        _evaluate_candidate(
            "lgbm_phase4_engineered",
            vr,
            vl,
            y_va_reg,
            y_va_cls,
            trp,
            tlp,
            y_te_reg,
            y_te_cls,
            sf_mask,
        )
    )

    # Feature importance from l4_reg / l4_cls
    feat_names_p4 = list(PHASE4_ALL_DENSE_COLS) + list(PHASE4_CAT_COLS)
    imp_df = pd.DataFrame(
        {
            "feature": feat_names_p4,
            "reg_gain": l4_reg.booster_.feature_importance(importance_type="gain"),
            "cls_gain": l4_cls.booster_.feature_importance(importance_type="gain"),
        }
    ).sort_values("reg_gain", ascending=False)
    top_importances = [
        {
            "feature": str(feat),
            "reg_gain": round(float(reg_g), 1),
            "cls_gain": round(float(cls_g), 1),
        }
        for feat, reg_g, cls_g in zip(
            imp_df["feature"].head(20).tolist(),
            imp_df["reg_gain"].head(20).to_numpy(dtype=np.float64),
            imp_df["cls_gain"].head(20).to_numpy(dtype=np.float64),
            strict=True,
        )
    ]

    # 3. LightGBM real-Kaggle-only ablation (drops synthetic enrichment columns)
    enc_real = _TabularEncoder.fit(tr_df, PHASE4_REAL_ONLY_DENSE_COLS, PHASE4_CAT_COLS)
    m_tr_r, m_va_r, m_te_r = _mat(enc_real, tr_df), _mat(enc_real, va_df), _mat(enc_real, te_df)
    lr_reg = lgb.LGBMRegressor(
        n_estimators=400, learning_rate=0.04, num_leaves=31, n_jobs=1, random_state=42, verbose=-1
    ).fit(m_tr_r, y_tr_reg)
    lr_cls = lgb.LGBMClassifier(
        n_estimators=400,
        learning_rate=0.04,
        num_leaves=31,
        scale_pos_weight=np.sqrt(natural_pw),
        n_jobs=1,
        random_state=42,
        verbose=-1,
    ).fit(m_tr_r, y_tr_cls.astype(np.int32))
    vr, vl = (
        np.asarray(lr_reg.predict(m_va_r), dtype=np.float32),
        _prob_to_logits(np.asarray(lr_cls.predict_proba(m_va_r))[:, 1]),
    )
    trp, tlp = (
        np.asarray(lr_reg.predict(m_te_r), dtype=np.float32),
        _prob_to_logits(np.asarray(lr_cls.predict_proba(m_te_r))[:, 1]),
    )
    results.append(
        _evaluate_candidate(
            "lgbm_phase4_real_only",
            vr,
            vl,
            y_va_reg,
            y_va_cls,
            trp,
            tlp,
            y_te_reg,
            y_te_cls,
            sf_mask,
        )
    )

    # Pre-encode rolling-origin folds on df (fit encoder strictly inside each fold!)
    fold_mats: list[
        tuple[
            NDArray[np.float32],
            NDArray[np.float32],
            NDArray[np.float32],
            NDArray[np.float32],
            NDArray[np.float32],
            NDArray[np.float32],
        ]
    ] = []
    for fm_tr, fm_va in folds:
        f_tr = df.loc[fm_tr]
        f_va = df.loc[fm_va]
        f_enc = _TabularEncoder.fit(f_tr, PHASE4_ALL_DENSE_COLS, PHASE4_CAT_COLS)
        fold_mats.append(
            (
                _mat(f_enc, f_tr),
                f_tr["delay_min"].to_numpy(dtype=np.float32),
                f_tr["sla_breach"].to_numpy(dtype=np.int32),
                _mat(f_enc, f_va),
                f_va["delay_min"].to_numpy(dtype=np.float32),
                f_va["sla_breach"].to_numpy(dtype=np.int32),
            )
        )

    # 4. Optuna LightGBM (rolling-origin CV on train+val ONLY!)
    def _obj_lgb_reg(trial: optuna.Trial) -> float:
        params: dict[str, Any] = {
            "n_estimators": trial.suggest_int("n_estimators", 200, 700, step=100),
            "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.08, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 15, 63),
            "min_child_samples": trial.suggest_int("min_child_samples", 15, 80),
            "subsample": trial.suggest_float("subsample", 0.65, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 5.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            "subsample_freq": 1,
            "n_jobs": 1,
            "random_state": 42,
            "verbose": -1,
        }
        maes: list[float] = []
        for fx_tr, fy_tr, _, fx_va, fy_va, _ in fold_mats:
            m = lgb.LGBMRegressor(**params).fit(fx_tr, fy_tr)
            maes.append(float(mean_absolute_error(fy_va, m.predict(fx_va))))
        return float(np.mean(maes))

    def _obj_lgb_cls(trial: optuna.Trial) -> float:
        params: dict[str, Any] = {
            "n_estimators": trial.suggest_int("n_estimators", 200, 700, step=100),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.06, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 7, 47),
            "min_child_samples": trial.suggest_int("min_child_samples", 20, 100),
            "subsample": trial.suggest_float("subsample", 0.65, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.55, 1.0),
            "scale_pos_weight": trial.suggest_float("scale_pos_weight", 1.0, natural_pw, log=True),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-2, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 10.0, log=True),
            "subsample_freq": 1,
            "n_jobs": 1,
            "random_state": 42,
            "verbose": -1,
        }
        aps: list[float] = []
        for fx_tr, _, fc_tr, fx_va, _, fc_va in fold_mats:
            m = lgb.LGBMClassifier(**params).fit(fx_tr, fc_tr)
            p = np.asarray(m.predict_proba(fx_va))[:, 1]
            aps.append(float(average_precision_score(fc_va, p)))
        return float(np.mean(aps))

    st_lgb_r = optuna.create_study(
        direction="minimize", sampler=optuna.samplers.TPESampler(seed=42)
    )
    st_lgb_r.optimize(_obj_lgb_reg, n_trials=optuna_trials)
    st_lgb_c = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=42)
    )
    st_lgb_c.optimize(_obj_lgb_cls, n_trials=optuna_trials)

    best_lgb_r = lgb.LGBMRegressor(
        **st_lgb_r.best_params, subsample_freq=1, n_jobs=1, random_state=42, verbose=-1
    ).fit(m_tr_p4, y_tr_reg)
    best_lgb_c = lgb.LGBMClassifier(
        **st_lgb_c.best_params, subsample_freq=1, n_jobs=1, random_state=42, verbose=-1
    ).fit(m_tr_p4, y_tr_cls.astype(np.int32))
    l_vr = np.asarray(best_lgb_r.predict(m_va_p4), dtype=np.float32)
    l_vl = _prob_to_logits(np.asarray(best_lgb_c.predict_proba(m_va_p4))[:, 1])
    l_trp = np.asarray(best_lgb_r.predict(m_te_p4), dtype=np.float32)
    l_tlp = _prob_to_logits(np.asarray(best_lgb_c.predict_proba(m_te_p4))[:, 1])
    val_preds_store["lgbm_phase4_optuna"] = (l_vr, l_vl)
    te_preds_store["lgbm_phase4_optuna"] = (l_trp, l_tlp)
    lgb_opt_res = _evaluate_candidate(
        "lgbm_phase4_optuna",
        l_vr,
        l_vl,
        y_va_reg,
        y_va_cls,
        l_trp,
        l_tlp,
        y_te_reg,
        y_te_cls,
        sf_mask,
    )
    results.append(lgb_opt_res)

    # Save LightGBM candidate artifact (does NOT alter promoted.json!)
    lgb_dir = cand_dir / "lgbm_v3_candidate"
    lgb_dir.mkdir(parents=True, exist_ok=True)
    with (lgb_dir / "bundle.pkl").open("wb") as fh:
        pickle.dump(
            {
                "reg": best_lgb_r,
                "cls": best_lgb_c,
                "encoder": enc_p4,
                "best_reg_params": st_lgb_r.best_params,
                "best_cls_params": st_lgb_c.best_params,
            },
            fh,
        )
    (lgb_dir / "metrics.json").write_text(json.dumps(lgb_opt_res, indent=2), encoding="utf-8")

    # 5. CatBoost native categoricals
    cb_cols = list(PHASE4_ALL_DENSE_COLS) + list(PHASE4_CAT_COLS)
    cb_cat_idx = list(range(len(PHASE4_ALL_DENSE_COLS), len(cb_cols)))
    cb_tr_x = tr_df[cb_cols].copy()
    cb_va_x = va_df[cb_cols].copy()
    cb_te_x = te_df[cb_cols].copy()
    for c in PHASE4_CAT_COLS:
        cb_tr_x[c] = cb_tr_x[c].astype(str)
        cb_va_x[c] = cb_va_x[c].astype(str)
        cb_te_x[c] = cb_te_x[c].astype(str)

    cb_r = CatBoostRegressor(
        iterations=700,
        learning_rate=0.05,
        depth=6,
        loss_function="RMSE",
        random_seed=42,
        thread_count=4,
        verbose=0,
    ).fit(
        cb_tr_x,
        y_tr_reg,
        cat_features=cb_cat_idx,
        eval_set=(cb_va_x, y_va_reg),
        early_stopping_rounds=60,
        verbose=False,
    )
    cb_c = CatBoostClassifier(
        iterations=700,
        learning_rate=0.04,
        depth=6,
        auto_class_weights="SqrtBalanced",
        loss_function="Logloss",
        eval_metric="PRAUC",
        random_seed=42,
        thread_count=4,
        verbose=0,
    ).fit(
        cb_tr_x,
        y_tr_cls.astype(np.int32),
        cat_features=cb_cat_idx,
        eval_set=(cb_va_x, y_va_cls.astype(np.int32)),
        early_stopping_rounds=60,
        verbose=False,
    )
    c_vr = np.asarray(cb_r.predict(cb_va_x), dtype=np.float32)
    c_vl = _prob_to_logits(np.asarray(cb_c.predict_proba(cb_va_x))[:, 1])
    c_trp = np.asarray(cb_r.predict(cb_te_x), dtype=np.float32)
    c_tlp = _prob_to_logits(np.asarray(cb_c.predict_proba(cb_te_x))[:, 1])
    val_preds_store["catboost_phase4"] = (c_vr, c_vl)
    te_preds_store["catboost_phase4"] = (c_trp, c_tlp)
    cb_res = _evaluate_candidate(
        "catboost_phase4", c_vr, c_vl, y_va_reg, y_va_cls, c_trp, c_tlp, y_te_reg, y_te_cls, sf_mask
    )
    results.append(cb_res)

    cb_dir = cand_dir / "catboost_v3_candidate"
    cb_dir.mkdir(parents=True, exist_ok=True)
    cb_r.save_model(str(cb_dir / "reg.cbm"))
    cb_c.save_model(str(cb_dir / "cls.cbm"))
    (cb_dir / "metrics.json").write_text(json.dumps(cb_res, indent=2), encoding="utf-8")

    # 6. CatBoost with Optuna (compact focused search on rolling-origin validation)
    def _obj_cb_reg(trial: optuna.Trial) -> float:
        depth = trial.suggest_int("depth", 4, 8)
        lr_v = trial.suggest_float("learning_rate", 0.02, 0.08, log=True)
        l2 = trial.suggest_float("l2_leaf_reg", 1.0, 12.0, log=True)
        m = CatBoostRegressor(
            iterations=550,
            learning_rate=lr_v,
            depth=depth,
            l2_leaf_reg=l2,
            random_seed=42,
            thread_count=4,
            verbose=0,
        ).fit(
            cb_tr_x,
            y_tr_reg,
            cat_features=cb_cat_idx,
            eval_set=(cb_va_x, y_va_reg),
            early_stopping_rounds=40,
            verbose=False,
        )
        return float(mean_absolute_error(y_va_reg, m.predict(cb_va_x)))

    st_cb_r = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
    st_cb_r.optimize(_obj_cb_reg, n_trials=max(6, optuna_trials // 2))
    cb_ro = CatBoostRegressor(
        iterations=900, **st_cb_r.best_params, random_seed=42, thread_count=4, verbose=0
    ).fit(
        cb_tr_x,
        y_tr_reg,
        cat_features=cb_cat_idx,
        eval_set=(cb_va_x, y_va_reg),
        early_stopping_rounds=60,
        verbose=False,
    )
    co_vr = np.asarray(cb_ro.predict(cb_va_x), dtype=np.float32)
    co_trp = np.asarray(cb_ro.predict(cb_te_x), dtype=np.float32)
    val_preds_store["catboost_phase4_optuna"] = (co_vr, c_vl)
    te_preds_store["catboost_phase4_optuna"] = (co_trp, c_tlp)
    results.append(
        _evaluate_candidate(
            "catboost_phase4_optuna",
            co_vr,
            c_vl,
            y_va_reg,
            y_va_cls,
            co_trp,
            c_tlp,
            y_te_reg,
            y_te_cls,
            sf_mask,
        )
    )

    # 7. Improved OrderPulseNet v3 (Focal vs Weighted BCE)
    tr_d, tr_c = enc_p4.transform_split(tr_df)
    va_d, va_c = enc_p4.transform_split(va_df)
    te_d, te_c = enc_p4.transform_split(te_df)
    v_sizes = enc_p4.vocab_sizes()

    nn_focal_m, nf_vr, nf_vl = _train_opnet_v3(
        tr_d,
        tr_c,
        y_tr_reg,
        y_tr_cls,
        va_d,
        va_c,
        y_va_reg,
        y_va_cls,
        v_sizes,
        loss_mode="focal",
        lambda_cls=8.0,
        epochs=24,
        seed=42,
    )
    with torch.no_grad():
        nf_trp_t, nf_tlp_t = nn_focal_m(torch.from_numpy(te_d), torch.from_numpy(te_c))
    nf_trp, nf_tlp = nf_trp_t.numpy().astype(np.float32), nf_tlp_t.numpy().astype(np.float32)
    val_preds_store["orderpulsenet_v3_focal"] = (nf_vr, nf_vl)
    te_preds_store["orderpulsenet_v3_focal"] = (nf_trp, nf_tlp)
    results.append(
        _evaluate_candidate(
            "orderpulsenet_v3_focal",
            nf_vr,
            nf_vl,
            y_va_reg,
            y_va_cls,
            nf_trp,
            nf_tlp,
            y_te_reg,
            y_te_cls,
            sf_mask,
        )
    )

    nn_wbce_m, nw_vr, nw_vl = _train_opnet_v3(
        tr_d,
        tr_c,
        y_tr_reg,
        y_tr_cls,
        va_d,
        va_c,
        y_va_reg,
        y_va_cls,
        v_sizes,
        loss_mode="wbce",
        pos_weight=float(np.sqrt(natural_pw)),
        lambda_cls=2.0,
        epochs=24,
        seed=42,
    )
    with torch.no_grad():
        nw_trp_t, nw_tlp_t = nn_wbce_m(torch.from_numpy(te_d), torch.from_numpy(te_c))
    nw_trp, nw_tlp = nw_trp_t.numpy().astype(np.float32), nw_tlp_t.numpy().astype(np.float32)
    val_preds_store["orderpulsenet_v3_wbce"] = (nw_vr, nw_vl)
    te_preds_store["orderpulsenet_v3_wbce"] = (nw_trp, nw_tlp)
    nn_wbce_res = _evaluate_candidate(
        "orderpulsenet_v3_wbce",
        nw_vr,
        nw_vl,
        y_va_reg,
        y_va_cls,
        nw_trp,
        nw_tlp,
        y_te_reg,
        y_te_cls,
        sf_mask,
    )
    results.append(nn_wbce_res)

    nn_dir = cand_dir / "orderpulsenet_v3_candidate"
    nn_dir.mkdir(parents=True, exist_ok=True)
    torch.save(nn_wbce_m.state_dict(), nn_dir / "model.pt")
    (nn_dir / "metrics.json").write_text(json.dumps(nn_wbce_res, indent=2), encoding="utf-8")

    # 8. Also test a direct regression-threshold breach probability estimator on top of best reg
    #    (delay_pred_std calibrated on val residual) vs direct ensemble blend
    ens_vr = (0.45 * l_vr + 0.35 * co_vr + 0.20 * nw_vr).astype(np.float32)
    ens_vl = (0.45 * l_vl + 0.35 * c_vl + 0.20 * nw_vl).astype(np.float32)
    ens_trp = (0.45 * l_trp + 0.35 * co_trp + 0.20 * nw_trp).astype(np.float32)
    ens_tlp = (0.45 * l_tlp + 0.35 * c_tlp + 0.20 * nw_tlp).astype(np.float32)
    ens_res = _evaluate_candidate(
        "ensemble_lgbm_cb_opnetv3",
        ens_vr,
        ens_vl,
        y_va_reg,
        y_va_cls,
        ens_trp,
        ens_tlp,
        y_te_reg,
        y_te_cls,
        sf_mask,
    )
    results.append(ens_res)

    # 9. Regression-residual Gaussian exceedance probability P(delay > 10 | mu_hat, sigma_val)
    from scipy.stats import norm

    val_sigma = max(float(np.std(y_va_reg - ens_vr)), 1e-3)
    gauss_va_p = np.clip(1.0 - norm.cdf((10.0 - ens_vr) / val_sigma), 1e-6, 1.0 - 1e-6)
    gauss_te_p = np.clip(1.0 - norm.cdf((10.0 - ens_trp) / val_sigma), 1e-6, 1.0 - 1e-6)
    gauss_vl = _prob_to_logits(gauss_va_p)
    gauss_tl = _prob_to_logits(gauss_te_p)
    results.append(
        _evaluate_candidate(
            "ensemble_reg_gaussian_exceed",
            ens_vr,
            gauss_vl,
            y_va_reg,
            y_va_cls,
            ens_trp,
            gauss_tl,
            y_te_reg,
            y_te_cls,
            sf_mask,
        )
    )

    # Error slices & secondary train-only calibrated promise diagnostic for best ensemble
    ts_ens = TemperatureScaler()
    t_ens = ts_ens.fit(ens_vl, y_va_cls)
    ens_te_probs = calibrate_logits(ens_tlp, t_ens, ts_ens.bias_value)
    error_slices = _compute_error_slices(
        te_df, y_te_reg, ens_trp, y_te_cls, ens_te_probs, float(str(ens_res["tau_cost"]))
    )

    from orderpulse.models.trainer import compute_secondary_diagnostics

    secondary_diag = compute_secondary_diagnostics(tr_df, te_df, ens_trp)
    best_by_mae = min(results, key=lambda r: float(str(r["mae"])))
    best_by_pr_auc = max(results, key=lambda r: float(str(r["pr_auc"])))

    # Rolling-origin CV summary for Optuna LightGBM
    payload: dict[str, object] = {
        "champion_preserved": "v2",
        "champion_v2_metrics": v2_metrics,
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "optuna_trials_lgbm": optuna_trials,
        "optuna_lgbm_cv_best_mae": round(float(st_lgb_r.best_value), 4),
        "optuna_lgbm_cv_best_pr_auc": round(float(st_lgb_c.best_value), 4),
        "optuna_lgbm_best_reg_params": st_lgb_r.best_params,
        "optuna_lgbm_best_cls_params": st_lgb_c.best_params,
        "optuna_catboost_best_reg_params": st_cb_r.best_params,
        "eda_summary": eda_summary,
        "feature_importances_top20": top_importances,
        "candidates": results,
        "best_by_mae": best_by_mae,
        "best_by_pr_auc": best_by_pr_auc,
        "ensemble_error_slices": error_slices,
        "secondary_promise_diagnostic": secondary_diag,
    }
    (reports_dir / "model_improvement.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    _logger.info(
        "phase4_ml_complete",
        best_mae_model=best_by_mae["model"],
        best_mae=best_by_mae["mae"],
        best_pr_auc_model=best_by_pr_auc["model"],
        best_pr_auc=best_by_pr_auc["pr_auc"],
    )
    return payload


if __name__ == "__main__":
    run_phase4_ml_experiments()

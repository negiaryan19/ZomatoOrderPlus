"""Probability calibration (Temperature Scaling), ECE metric, and cost-optimal thresholding."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from numpy.typing import NDArray
from torch import nn

_MIN_TEMPERATURE = 0.05
_MAX_TEMPERATURE = 20.0


def clamp_temperature(temperature: float) -> float:
    """Restrict scalar calibration temperature to the supported positive bounds."""
    return min(max(float(temperature), _MIN_TEMPERATURE), _MAX_TEMPERATURE)


class TemperatureScaler(nn.Module):
    """Post-hoc binary logit calibration via scalar temperature ``T > 0`` and intercept ``b``."""

    def __init__(self, initial_temperature: float = 1.0, initial_bias: float = 0.0) -> None:
        """Initialize learnable log-temperature and intercept parameters.

        Args:
            initial_temperature: Starting temperature value.
            initial_bias: Starting logit bias intercept value.
        """
        super().__init__()
        clamped_init = clamp_temperature(initial_temperature)
        self.log_temp = nn.Parameter(
            torch.tensor([float(np.log(clamped_init))], dtype=torch.float32)
        )
        self.bias = nn.Parameter(torch.tensor([float(initial_bias)], dtype=torch.float32))

    def _effective_temp_tensor(self) -> torch.Tensor:
        return torch.clamp(torch.exp(self.log_temp), min=_MIN_TEMPERATURE, max=_MAX_TEMPERATURE)

    @property
    def temperature(self) -> float:
        """Return effective clamped scalar temperature ``T`` matching ``forward``."""
        return float(self._effective_temp_tensor().item())

    @property
    def bias_value(self) -> float:
        """Return fitted scalar calibration logit bias ``b``."""
        return float(self.bias.item())

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        """Scale raw logits by ``T`` and shift by ``b``."""
        return logits / self._effective_temp_tensor() + self.bias

    def fit(self, val_logits: NDArray[np.floating], val_labels: NDArray[np.floating]) -> float:
        """Learn optimal ``(T, b)`` minimizing validation negative log-likelihood (BCE).

        Args:
            val_logits: Validation raw logits array ``[N]``.
            val_labels: Validation binary labels ``{0, 1}`` array ``[N]``.

        Returns:
            Fitted scalar temperature ``T``.
        """
        logits_arr = np.asarray(val_logits, dtype=np.float32).reshape(-1)
        labels_arr = np.asarray(val_labels, dtype=np.float32).reshape(-1)
        if logits_arr.size == 0:
            raise ValueError("val_logits and val_labels must be non-empty")
        if logits_arr.size != labels_arr.size:
            raise ValueError("val_logits and val_labels must have equal length")
        if not (np.all(np.isfinite(logits_arr)) and np.all(np.isfinite(labels_arr))):
            raise ValueError("val_logits and val_labels must contain only finite values")
        if np.any((labels_arr < 0.0) | (labels_arr > 1.0)):
            raise ValueError("val_labels must lie in [0, 1]")

        logits_t = torch.from_numpy(logits_arr.copy())
        labels_t = torch.from_numpy(labels_arr.copy())
        criterion = nn.BCEWithLogitsLoss()
        optimizer = torch.optim.LBFGS(
            [self.log_temp, self.bias],
            lr=0.05,
            max_iter=100,
            line_search_fn="strong_wolfe",
        )

        best_loss = float("inf")
        best_log_temp = float(
            np.clip(
                float(self.log_temp.detach().item()),
                float(np.log(_MIN_TEMPERATURE)),
                float(np.log(_MAX_TEMPERATURE)),
            )
        )
        best_bias = float(self.bias.detach().item())

        def _closure() -> torch.Tensor:
            nonlocal best_loss, best_log_temp, best_bias
            optimizer.zero_grad()
            loss: torch.Tensor = criterion(self.forward(logits_t), labels_t)
            if torch.isfinite(loss):
                loss_val = float(loss.detach().item())
                log_temp_val = float(self.log_temp.detach().item())
                bias_val = float(self.bias.detach().item())
                if np.isfinite(log_temp_val) and np.isfinite(bias_val) and loss_val < best_loss:
                    best_loss = loss_val
                    best_log_temp = log_temp_val
                    best_bias = bias_val
            loss.backward()  # type: ignore[no-untyped-call]
            return loss

        optimizer.step(_closure)  # type: ignore[no-untyped-call]
        with torch.no_grad():
            final_loss_val = float(criterion(self.forward(logits_t), labels_t).detach().item())
            params_finite = bool(
                torch.isfinite(self.log_temp).all() and torch.isfinite(self.bias).all()
            )
            if (
                (not params_finite)
                or (not np.isfinite(final_loss_val))
                or final_loss_val > best_loss
            ):
                self.log_temp.fill_(best_log_temp)
                self.bias.fill_(best_bias)
            self.log_temp.clamp_(float(np.log(_MIN_TEMPERATURE)), float(np.log(_MAX_TEMPERATURE)))
        return self.temperature


def calibrate_logits(
    logits: NDArray[np.floating], temperature: float, bias: float = 0.0
) -> NDArray[np.float32]:
    """Apply affine calibration ``sigmoid(z / T + b)`` to raw logits.

    Args:
        logits: Raw logit predictions.
        temperature: Positive temperature parameter ``T``.
        bias: Scalar logit intercept ``b`` (default ``0.0``).

    Returns:
        Calibrated probabilities in ``(0, 1)``.
    """
    scaled = np.asarray(logits, dtype=np.float64) / clamp_temperature(temperature) + float(bias)
    probs = 1.0 / (1.0 + np.exp(-np.clip(scaled, -50.0, 50.0)))
    return np.asarray(probs, dtype=np.float32)


def ece(
    probs: NDArray[np.floating],
    labels: NDArray[np.floating],
    n_bins: int = 10,
) -> float:
    """Compute Expected Calibration Error across ``n_bins`` equal-width confidence bins.

    Args:
        probs: Predicted probabilities in ``[0, 1]``.
        labels: Binary ground-truth labels ``{0, 1}``.
        n_bins: Number of equal-width bins (default 10).

    Returns:
        Scalar Expected Calibration Error (ECE).
    """
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    n = len(p)
    if n == 0:
        return 0.0

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece_val = 0.0
    for b in range(n_bins):
        low, high = bin_edges[b], bin_edges[b + 1]
        in_bin = (p >= low) & (p <= high) if b == 0 else (p > low) & (p <= high)
        count = int(in_bin.sum())
        if count > 0:
            acc = float(y[in_bin].mean())
            conf = float(p[in_bin].mean())
            ece_val += (count / n) * abs(acc - conf)
    return float(ece_val)


def evaluate_cost_at_threshold(
    probs: NDArray[np.floating],
    labels: NDArray[np.floating],
    threshold: float,
    c_reactive: float = 95.0,
    c_proactive: float = 35.0,
    c_false_alarm: float = 12.0,
) -> tuple[float, float, float]:
    """Evaluate ``(cost_per_1k, baseline_cost_per_1k, savings_per_1k)`` at a fixed ``threshold``.

    Args:
        probs: Calibrated breach probabilities.
        labels: Ground-truth binary ``sla_breach`` labels.
        threshold: Fixed decision threshold selected on the validation set.
        c_reactive: Cost of an unmitigated breach (INR).
        c_proactive: Cost of proactive resolution (INR).
        c_false_alarm: Cost of false alarm (INR).

    Returns:
        Tuple ``(cost_per_1k, baseline_cost_per_1k, savings_per_1k)``.
    """
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    n = max(len(y), 1)
    scale = 1000.0 / n
    preds = (p >= threshold).astype(np.float64)
    tp = float(((preds == 1) & (y == 1)).sum())
    fp = float(((preds == 1) & (y == 0)).sum())
    fn = float(((preds == 0) & (y == 1)).sum())
    baseline_cost_1k = float(y.sum() * c_reactive * scale)
    cost_1k = float((fn * c_reactive + fp * c_false_alarm + tp * c_proactive) * scale)
    return cost_1k, baseline_cost_1k, baseline_cost_1k - cost_1k


@dataclass(frozen=True)
class ThresholdCostAnalysis:
    """Result of cost-based threshold optimization and reactive-cost sensitivity sweep."""

    optimal_threshold: float
    min_cost_per_1k: float
    baseline_cost_per_1k: float
    savings_per_1k: float
    savings_low_c_reactive: float
    savings_high_c_reactive: float
    curve: pd.DataFrame


def cost_optimal_threshold(
    probs: NDArray[np.floating],
    labels: NDArray[np.floating],
    c_reactive: float = 95.0,
    c_proactive: float = 35.0,
    c_false_alarm: float = 12.0,
) -> ThresholdCostAnalysis:
    """Find threshold ``tau*`` minimizing expected breach intervention cost per 1,000 orders.

    Args:
        probs: Calibrated breach probabilities.
        labels: True binary ``sla_breach`` labels.
        c_reactive: Cost of an unmitigated breach discovered by the customer (INR).
        c_proactive: Cost of early proactive resolution on a true breach (INR).
        c_false_alarm: Cost of alerting/compensating an order that arrives on time (INR).

    Returns:
        ``ThresholdCostAnalysis`` with optimal threshold, savings per 1,000 orders,
        ``+/- 30%`` reactive-cost sensitivity, and cost curve DataFrame.
    """
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    n = max(len(y), 1)
    scale = 1000.0 / n

    # Pure reactive baseline: every breach costs C_reactive
    baseline_cost_1k = float(y.sum() * c_reactive * scale)

    taus = np.round(np.linspace(0.05, 0.95, 91), 2)
    rows: list[dict[str, float]] = []
    for tau in taus:
        preds = (p >= tau).astype(np.float64)
        tp = float(((preds == 1) & (y == 1)).sum())
        fp = float(((preds == 1) & (y == 0)).sum())
        fn = float(((preds == 0) & (y == 1)).sum())
        total_cost = fn * c_reactive + fp * c_false_alarm + tp * c_proactive
        rows.append(
            {
                "tau": float(tau),
                "cost_per_1k": total_cost * scale,
                "tp": tp,
                "fp": fp,
                "fn": fn,
            }
        )

    curve = pd.DataFrame(rows)
    best_idx = int(curve["cost_per_1k"].to_numpy().argmin())
    best_row = curve.iloc[best_idx]
    tau_star = float(best_row["tau"])
    min_cost_1k = float(best_row["cost_per_1k"])

    def _savings_for(c_react: float) -> float:
        preds = (p >= tau_star).astype(np.float64)
        tp = float(((preds == 1) & (y == 1)).sum())
        fp = float(((preds == 1) & (y == 0)).sum())
        fn = float(((preds == 0) & (y == 1)).sum())
        base = float(y.sum() * c_react * scale)
        opt = (fn * c_react + fp * c_false_alarm + tp * c_proactive) * scale
        return base - opt

    return ThresholdCostAnalysis(
        optimal_threshold=tau_star,
        min_cost_per_1k=min_cost_1k,
        baseline_cost_per_1k=baseline_cost_1k,
        savings_per_1k=baseline_cost_1k - min_cost_1k,
        savings_low_c_reactive=_savings_for(c_reactive * 0.7),
        savings_high_c_reactive=_savings_for(c_reactive * 1.3),
        curve=curve,
    )


def fit_conformal_quantile(
    val_preds: NDArray[np.floating],
    val_targets: NDArray[np.floating],
    alpha: float = 0.10,
) -> float:
    """Compute finite-sample split conformal residual quantile ``q_hat`` for ``(1 - alpha)`` coverage."""
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must lie strictly in (0, 1)")
    preds = np.asarray(val_preds, dtype=np.float64)
    targets = np.asarray(val_targets, dtype=np.float64)
    n = len(preds)
    if n == 0 or n != len(targets):
        raise ValueError("Validation predictions and targets must be non-empty and equal length")
    residuals = np.abs(targets - preds)
    level = min(1.0, float(np.ceil((n + 1) * (1.0 - alpha)) / n))
    return float(np.quantile(residuals, level, method="higher"))


def conformal_interval_coverage(
    preds: NDArray[np.floating],
    targets: NDArray[np.floating],
    q_hat: float,
) -> float:
    """Compute empirical fraction of ``targets`` falling inside ``[preds - q_hat, preds + q_hat]``."""
    p = np.asarray(preds, dtype=np.float64)
    y = np.asarray(targets, dtype=np.float64)
    if len(p) == 0 or len(p) != len(y):
        return 0.0
    covered = np.abs(y - p) <= max(float(q_hat), 0.0)
    return float(np.mean(covered))

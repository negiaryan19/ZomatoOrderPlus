"""Unit tests for held-out business KPI simulation and Phase 1 model diagnostics."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from orderpulse.evaluation.business_eval import (
    _render_business_markdown,
    compute_business_cost_metrics,
)
from orderpulse.models.trainer import compute_secondary_diagnostics, compute_slice_metrics


def test_compute_business_cost_metrics_and_sensitivity() -> None:
    """Verify PRD cost formula, rates, and +/-30% reactive-cost sensitivity math."""
    probs = np.array([0.85, 0.90, 0.70, 0.10, 0.05, 0.20, 0.08, 0.65, 0.02, 0.01])
    labels = np.array([1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0])

    res = compute_business_cost_metrics(probs, labels, threshold=0.50)
    # TP=3, FP=1, FN=1, TN=5 -> base=4*95=380 -> 38000/1k; opt=1*95+1*12+3*35=212 -> 21200/1k
    assert res["tp"] == 3
    assert res["fp"] == 1
    assert res["fn"] == 1
    assert res["tn"] == 5
    assert res["reactive_baseline_cost_per_1k_inr"] == pytest.approx(38000.0)
    assert res["orderpulse_cost_per_1k_inr"] == pytest.approx(21200.0)
    assert res["savings_per_1k_inr"] == pytest.approx(16800.0)
    assert res["proactive_notification_rate"] == pytest.approx(0.75)
    assert res["false_notification_rate"] == pytest.approx(1.0 / 6.0, rel=1e-3)

    sens = res["sensitivity"]
    assert isinstance(sens, list) and len(sens) == 3
    assert sens[0]["c_reactive_inr"] == pytest.approx(66.5)
    assert sens[2]["c_reactive_inr"] == pytest.approx(123.5)

    with pytest.raises(ValueError, match="non-empty"):
        compute_business_cost_metrics(np.array([]), np.array([]), threshold=0.5)


def test_slice_metrics_and_secondary_diagnostics() -> None:
    """Verify weather/traffic/city_type/festival slicing and train-only diagnostic sensitivity."""
    train_df = pd.DataFrame(
        {
            "distance_km": [2.0, 4.0, 6.0, 8.0],
            "promised_eta_min": [30.0, 35.0, 40.0, 45.0],
            "actual_delivery_min": [20.0, 24.0, 29.0, 33.0],
        }
    )
    test_df = pd.DataFrame(
        {
            "weather": ["Stormy", "Stormy", "Sunny", "Sunny"],
            "traffic_density": ["Jam", "High", "Low", "Medium"],
            "city_type": ["Metropolitan", "Urban", "Metropolitan", "Semi-Urban"],
            "is_festival": [True, False, False, True],
            "distance_km": [3.0, 5.0, 7.0, 9.0],
            "promised_eta_min": [32.0, 38.0, 42.0, 48.0],
            "actual_delivery_min": [45.0, 26.0, 28.0, 34.0],
        }
    )
    y_reg = (test_df["actual_delivery_min"] - test_df["promised_eta_min"]).to_numpy(np.float32)
    pred_reg = y_reg + np.array([1.0, -2.0, 0.5, -0.5], dtype=np.float32)
    y_cls = (y_reg > 10.0).astype(np.float32)
    probs = np.array([0.8, 0.2, 0.1, 0.05], dtype=np.float32)

    slices = compute_slice_metrics(test_df, y_reg, pred_reg, y_cls, probs, threshold=0.5)
    assert set(slices.keys()) == {"weather", "traffic_density", "city_type", "is_festival"}
    assert len(slices["weather"]) == 2

    diag = compute_secondary_diagnostics(train_df, test_df, pred_reg)
    assert diag["test_prd_breach_gt_10_rate_pct"] == pytest.approx(25.0)
    assert "train_linear_promise_sensitivity" in diag


def test_render_business_markdown_contains_disclaimer() -> None:
    """Business report Markdown must explicitly disclose simulated cost/ticket assumptions."""
    cost = compute_business_cost_metrics(
        np.array([0.8, 0.1, 0.2, 0.7]),
        np.array([1.0, 0.0, 0.0, 1.0]),
        threshold=0.5,
    )
    md = _render_business_markdown(
        {
            "model_version": "v2",
            "provenance": {
                "sha256": "abc123",
                "test_date_min": "2022-03-31",
                "test_date_max": "2022-04-06",
                "test_tickets": 350,
            },
            "cost_simulation": cost,
            "agent_audit": {
                "n_orders_checked": 4,
                "policy_compliance": 1.0,
                "refund_leakage_inr": 0,
                "correct_escalation_rate": 1.0,
                "duplicate_credit_prevented": True,
            },
        }
    )
    assert "NOT observed Zomato production savings" in md
    assert "Reactive Cost Sensitivity" in md

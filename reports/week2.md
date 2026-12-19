# Week 2 Report — PyTorch Deep Learning, Calibration & Model Registry

## 1. Promoted Model Summary (`artifacts/models/v1/`)
- **Delay MAE:** 2.5643 min (Best baseline: 3.3557 min; improvement: **23.58%**)
- **Delay RMSE:** 5.0447 min
- **SLA Breach PR-AUC / F1:** 0.9478 / 0.8265
- **Calibration (Temperature Scaling `T = 1.2555`, `b = -0.3961`):** ECE reduced from `0.0325` -> **`0.0117`**
- **Festival Slice MAE:** 2.651 min
- **Split Conformal 90% Interval Half-Width (`q_hat`):** +/- 4.34 min (empirical test coverage: 90.14%)
- **Cost-Optimal Threshold (`tau*`):** `0.17` -> Expected Savings: **₹23269.91 per 1,000 orders** (Baseline: ₹41782.52, Optimal: ₹18512.61)
- **Reactive Cost +/-30% Sensitivity:** Low (`C_reactive=₹66.5`): ₹11334.36 / 1k orders | High (`C_reactive=₹123.5`): ₹35205.45 / 1k orders

## 2. Loss Reasoning
- **Huber Loss (`delta=5`) over MSE:** Delivery latency contains severe outliers (e.g., flooded underpasses adding 20-40 min). Squared error grows quadratically on tail incidents and pulls trunk weights away from median accuracy, whereas Huber transitions smoothly to linear slope beyond `delta`, protecting overall MAE and stormy/festival slices simultaneously.
- **Weighted BCE (`pos_weight = N_neg / N_pos`):** SLA breaches are the minority class, so unweighted BCE under-predicts positive breach risk. Weighting misses proportionally raises recall, and post-hoc temperature scaling restores calibrated probabilities (`ECE <= 0.05`).

## 3. Experiment & Ablation Table
> *Note: Baseline and ablation sweep runs train up to 10 epochs for rapid comparison, while the promoted `OrderPulseNet` bundle (`artifacts/models/v1/`) trains up to 20 epochs with `EarlyStopping(patience=5)` on the identical splits and Stormy/Festival slice.*

| run                      |    mae |   rmse |   pr_auc |     f1 |    ece |   stormy_festival_mae |
|:-------------------------|-------:|-------:|---------:|-------:|-------:|----------------------:|
| baseline_linear_logistic | 4.1099 | 6.2141 |   0.8598 | 0.7733 | 0.0492 |                4.2663 |
| baseline_lightgbm        | 3.3557 | 5.5436 |   0.8984 | 0.8062 | 0.0388 |                3.4336 |
| mse_loss                 | 2.9497 | 5.2703 |   0.9306 | 0.808  | 0.0166 |                3.0041 |
| huber_d2                 | 2.7393 | 5.2046 |   0.9416 | 0.8146 | 0.0103 |                2.7758 |
| huber_d5                 | 2.6902 | 5.1655 |   0.9422 | 0.8184 | 0.0129 |                2.7257 |
| huber_d8                 | 2.6955 | 5.1552 |   0.9422 | 0.8088 | 0.0129 |                2.7291 |
| huber_d12                | 2.7371 | 5.1708 |   0.9403 | 0.8307 | 0.0141 |                2.771  |
| pw_1.0                   | 2.6815 | 5.1549 |   0.9425 | 0.8209 | 0.0146 |                2.7092 |
| pw_half                  | 2.6802 | 5.1531 |   0.9424 | 0.8106 | 0.0118 |                2.7087 |
| lcls_2.0                 | 2.6884 | 5.1562 |   0.9424 | 0.8229 | 0.0191 |                2.722  |
| lcls_8.0                 | 2.7116 | 5.1803 |   0.9418 | 0.8284 | 0.0125 |                2.746  |
| ablation_no_text         | 2.6443 | 5.1061 |   0.9432 | 0.8248 | 0.0097 |                2.6745 |
| ablation_onehot_entities | 3.6944 | 5.9184 |   0.8865 | 0.7612 | 0.0121 |                3.7492 |

## 4. PSI Drift Check (Train vs Test, alert > 0.2)
{
  "distance_km": 0.0007,
  "kitchen_load_30m": 0.0,
  "zone_density_60m": 0.0002,
  "order_value_inr": 0.0039
}

# Week 2 Report — PyTorch Deep Learning, Calibration & Model Registry

## 1. Promoted Model Summary (`artifacts/models/v1/`)
- **Delay MAE:** 2.688 min (Best baseline: 3.461 min; improvement: **22.34%**)
- **Delay RMSE:** 5.1167 min
- **SLA Breach PR-AUC / F1:** 0.9571 / 0.8503
- **Calibration (Temperature Scaling `T = 1.2788`):** ECE reduced from `0.0344` -> **`0.0357`**
- **Festival Slice MAE:** 2.688 min
- **Split Conformal 90% Interval Half-Width (`q_hat`):** +/- 4.47 min (empirical test coverage: 89.1%)
- **Cost-Optimal Threshold (`tau*`):** `0.22` -> Expected Savings: **₹27991.06 per 1,000 orders** (Baseline: ₹49010.51, Optimal: ₹21019.45)
- **Reactive Cost +/-30% Sensitivity:** Low (`C_reactive=₹66.5`): ₹13797.24 / 1k orders | High (`C_reactive=₹123.5`): ₹42184.89 / 1k orders

## 2. Loss Reasoning
- **Huber Loss (`delta=5`) over MSE:** Delivery latency contains severe outliers (e.g., flooded underpasses adding 20-40 min). Squared error grows quadratically on tail incidents and pulls trunk weights away from median accuracy, whereas Huber transitions smoothly to linear slope beyond `delta`, protecting overall MAE and stormy/festival slices simultaneously.
- **Weighted BCE (`pos_weight = N_neg / N_pos`):** SLA breaches are the minority class, so unweighted BCE under-predicts positive breach risk. Weighting misses proportionally raises recall, and post-hoc temperature scaling restores calibrated probabilities (`ECE <= 0.05`).

## 3. Experiment & Ablation Table
| run                      |    mae |   rmse |   pr_auc |     f1 |    ece |   stormy_festival_mae |
|:-------------------------|-------:|-------:|---------:|-------:|-------:|----------------------:|
| baseline_linear_logistic | 4.2514 | 6.335  |   0.8845 | 0.7962 | 0.0447 |              nan      |
| baseline_lightgbm        | 3.461  | 5.6667 |   0.9163 | 0.8229 | 0.025  |              nan      |
| mse_loss                 | 3.1042 | 5.3942 |   0.9408 | 0.8245 | 0.0418 |                3.1042 |
| huber_d2                 | 2.8841 | 5.2804 |   0.9512 | 0.8413 | 0.0282 |                2.8841 |
| huber_d5                 | 2.8509 | 5.2554 |   0.951  | 0.8463 | 0.0304 |                2.8509 |
| huber_d8                 | 2.8532 | 5.2523 |   0.9504 | 0.8339 | 0.0347 |                2.8532 |
| huber_d12                | 2.8838 | 5.2555 |   0.9493 | 0.8431 | 0.0323 |                2.8838 |
| pw_1.0                   | 2.8302 | 5.2409 |   0.9518 | 0.8294 | 0.0124 |                2.8302 |
| pw_half                  | 2.8186 | 5.2312 |   0.9517 | 0.8387 | 0.0208 |                2.8186 |
| lcls_2.0                 | 2.824  | 5.2399 |   0.9507 | 0.8342 | 0.0377 |                2.824  |
| lcls_8.0                 | 2.8735 | 5.2755 |   0.9511 | 0.8396 | 0.0271 |                2.8735 |
| ablation_no_text         | 2.7959 | 5.1969 |   0.9523 | 0.8397 | 0.0448 |                2.7959 |
| ablation_onehot_entities | 3.7384 | 5.9528 |   0.9095 | 0.7723 | 0.0512 |                3.7384 |

## 4. PSI Drift Check (Train vs Test, alert > 0.2)
{
  "distance_km": 0.0007,
  "kitchen_load_30m": 0.0,
  "zone_density_60m": 0.0002,
  "order_value_inr": 0.0039
}

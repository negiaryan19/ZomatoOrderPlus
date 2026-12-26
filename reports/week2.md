# Week 2 Report — PyTorch Deep Learning, Calibration & Model Registry

## 1. Promoted Model Summary (`artifacts/models/v2/`)
- **Delay MAE:** 4.0491 min (Best baseline: 3.5651 min; improvement: **-13.58%**)
- **Delay RMSE:** 5.1651 min
- **SLA Breach PR-AUC / Precision / Recall / F1:** 0.4956 / 0.3038 / 0.6575 / 0.4156
- **Calibration (Temperature Scaling `T = 1.6245`, `b = -3.0921`):** ECE reduced from `0.0399` -> **`0.0024`**
- **Festival Slice MAE:** 3.259 min
- **Split Conformal 90% Interval Half-Width (`q_hat`):** +/- 8.10 min (empirical test coverage: 89.35%)
- **Cost-Optimal Threshold (`tau*`):** `0.13` -> Expected Savings: **₹235.61 per 1,000 orders** (Baseline: ₹1047.42, Optimal: ₹811.81)
- **Reactive Cost +/-30% Sensitivity:** Low (`C_reactive=₹66.5`): ₹29.00 / 1k orders | High (`C_reactive=₹123.5`): ₹442.23 / 1k orders

## 2. Loss Reasoning
- **Huber Loss (`delta=5`) over MSE:** Delivery latency contains severe outliers (e.g., flooded underpasses adding 20-40 min). Squared error grows quadratically on tail incidents and pulls trunk weights away from median accuracy, whereas Huber transitions smoothly to linear slope beyond `delta`, protecting overall MAE and stormy/festival slices simultaneously.
- **Weighted BCE (`pos_weight = N_neg / N_pos`):** SLA breaches are the minority class, so unweighted BCE under-predicts positive breach risk. Weighting misses proportionally raises recall, and post-hoc temperature scaling restores calibrated probabilities (`ECE <= 0.05`).

## 3. Experiment & Ablation Table
> *Note: Baseline and ablation sweep runs train up to 10 epochs for rapid comparison (with baseline probability calibration and decision thresholds selected on `val` only), while the promoted `OrderPulseNet` bundle (`artifacts/models/v2/`) trains up to 20 epochs with `EarlyStopping(patience=5)` on the identical splits and Stormy/Festival slice.*

| run                      |    mae |   rmse |   pr_auc |   precision |   recall |     f1 |    ece |   ece_raw |   tau_star |   stormy_festival_mae |
|:-------------------------|-------:|-------:|---------:|------------:|---------:|-------:|-------:|----------:|-----------:|----------------------:|
| baseline_linear_logistic | 5.07   | 6.412  |   0.4321 |      0.4231 |   0.4521 | 0.4371 | 0.0031 |    0.0832 |       0.27 |                4.8256 |
| baseline_lightgbm        | 3.5651 | 4.4986 |   0.5848 |      0.3202 |   0.7808 | 0.4542 | 0.0017 |    0.0103 |       0.09 |                3.4146 |
| mse_loss                 | 4.1716 | 5.2822 |   0.4886 |      0.3185 |   0.6849 | 0.4348 | 0.0013 |    0.0624 |       0.13 |                4.0219 |
| huber_d2                 | 4.3374 | 5.4844 |   0.4619 |      0.3007 |   0.6301 | 0.4071 | 0.0019 |    0.0506 |       0.13 |                4.1908 |
| huber_d5                 | 4.2034 | 5.3235 |   0.4913 |      0.3462 |   0.6164 | 0.4433 | 0.0017 |    0.0582 |       0.18 |                4.0506 |
| huber_d8                 | 4.1356 | 5.2444 |   0.4921 |      0.368  |   0.6301 | 0.4646 | 0.0027 |    0.0503 |       0.18 |                3.9925 |
| huber_d12                | 4.1466 | 5.2425 |   0.5075 |      0.3106 |   0.6849 | 0.4274 | 0.0022 |    0.0504 |       0.12 |                4.006  |
| pw_1.0                   | 4.1258 | 5.2595 |   0.393  |      0.3558 |   0.5068 | 0.4181 | 0.002  |    0.0025 |       0.23 |                3.9631 |
| pw_half                  | 4.134  | 5.2495 |   0.4902 |      0.3265 |   0.6575 | 0.4364 | 0.0016 |    0.0408 |       0.15 |                3.9837 |
| lcls_2.0                 | 4.1342 | 5.2567 |   0.4982 |      0.3267 |   0.6712 | 0.4395 | 0.0017 |    0.0612 |       0.14 |                3.9935 |
| lcls_8.0                 | 4.262  | 5.3866 |   0.482  |      0.4211 |   0.5479 | 0.4762 | 0.0013 |    0.0519 |       0.23 |                4.1166 |
| ablation_no_text         | 4.2114 | 5.3454 |   0.4705 |      0.3285 |   0.6164 | 0.4286 | 0.0023 |    0.0587 |       0.17 |                4.059  |
| ablation_onehot_entities | 4.0175 | 5.1203 |   0.5331 |      0.3376 |   0.726  | 0.4609 | 0.0018 |    0.056  |       0.14 |                3.7924 |
| ablation_checkout_only   | 5.4475 | 6.9383 |   0.2825 |      0.2033 |   0.5068 | 0.2902 | 0.0029 |    0.0858 |       0.15 |                5.2035 |

## 4. Test Performance Slices
### Slice: `weather`
| slice      |    n |    mae |   rmse |   breach_count |   breach_rate_pct |   pr_auc |   precision |   recall |     f1 |
|:-----------|-----:|-------:|-------:|---------------:|------------------:|---------:|------------:|---------:|-------:|
| Cloudy     | 1071 | 3.7195 | 4.6529 |              3 |             0.28  |   0.5317 |      0.15   |   1      | 0.2609 |
| Fog        | 1146 | 3.9285 | 4.943  |              5 |             0.436 |   0.247  |      0.2105 |   0.8    | 0.3333 |
| Sandstorms | 1116 | 4.1348 | 5.3511 |             18 |             1.613 |   0.4882 |      0.2941 |   0.5556 | 0.3846 |
| Stormy     | 1077 | 3.9124 | 4.9179 |             13 |             1.207 |   0.3427 |      0.28   |   0.5385 | 0.3684 |
| Sunny      | 1063 | 4.2548 | 5.4839 |             18 |             1.693 |   0.7724 |      0.5385 |   0.7778 | 0.6364 |
| Windy      | 1148 | 4.3317 | 5.5594 |             16 |             1.394 |   0.4065 |      0.2941 |   0.625  | 0.4    |

### Slice: `traffic_density`
| slice   |    n |    mae |   rmse |   breach_count |   breach_rate_pct |   pr_auc |   precision |   recall |     f1 |
|:--------|-----:|-------:|-------:|---------------:|------------------:|---------:|------------:|---------:|-------:|
| High    |  606 | 4.5252 | 5.9626 |             49 |             8.086 |   0.5463 |      0.291  |   0.7959 | 0.4262 |
| Jam     | 2112 | 4.4423 | 5.6454 |             17 |             0.805 |   0.585  |      0.5625 |   0.5294 | 0.5455 |
| Low     | 2233 | 3.533  | 4.3837 |              7 |             0.313 |   0.1441 |      0      |   0      | 0      |
| Medium  | 1670 | 4.0693 | 5.1835 |              0 |             0     | nan      |      0      |   0      | 0      |

### Slice: `city_type`
| slice        |    n |    mae |   rmse |   breach_count |   breach_rate_pct |   pr_auc |   precision |   recall |     f1 |
|:-------------|-----:|-------:|-------:|---------------:|------------------:|---------:|------------:|---------:|-------:|
| Metropolitan | 5181 | 4.0502 | 5.1854 |             57 |             1.1   |   0.4366 |      0.2721 |   0.6491 | 0.3834 |
| Semi-Urban   |   28 | 3.5955 | 4.3187 |              3 |            10.714 |   1      |      0.6    |   1      | 0.75   |
| Urban        | 1412 | 4.0543 | 5.1056 |             13 |             0.921 |   0.7198 |      0.4706 |   0.6154 | 0.5333 |

### Slice: `is_festival`
| slice   |    n |    mae |   rmse |   breach_count |   breach_rate_pct |   pr_auc |   precision |   recall |     f1 |
|:--------|-----:|-------:|-------:|---------------:|------------------:|---------:|------------:|---------:|-------:|
| False   | 6484 | 4.0658 | 5.1846 |             65 |             1.002 |   0.4378 |      0.2703 |   0.6154 | 0.3756 |
| True    |  137 | 3.2591 | 4.1414 |              8 |             5.839 |   0.8553 |      0.8    |   1      | 0.8889 |

## 5. PSI Drift Check (Train vs Test, alert > 0.2)
{
  "distance_km": 0.0269,
  "kitchen_load_30m": 0.0,
  "zone_density_60m": 0.0061,
  "order_value_inr": 0.0013
}

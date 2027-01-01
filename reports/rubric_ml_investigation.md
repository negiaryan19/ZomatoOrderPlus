# Training-only ML gap investigation

This study uses **train + validation only**. It does not re-evaluate the already
inspected March 31–April 6 test week, save a serving candidate, or change
`artifacts/models/promoted.json` (v2). The historical test results remain unchanged.

## Method

`orderpulse/evaluation/rubric_ml.py` filters Parquet rows to `train`/`val` at read
time and rejects dates on or after March 31. Three expanding chronological outer
blocks cover March 12–17, March 18–24, and March 25–30. Their sizes are 5,784,
5,768, and 5,737, with 75, 69, and 91 positive breach labels respectively.

Each outer training block reserves its last four available dates for calibration.
Completed-delivery timestamps are purged across boundaries. Encoders fit on the
earlier fit block only. Thresholds, isotonic calibration, blend weights, and neural
early stopping use the inner block, never the outer evaluation labels. Four
available dates can span five calendar days where the dataset has missing dates.

All models receive the same 15 static numerical and six categorical inputs;
categorical values use fit-only integer vocabularies, not CatBoost's native
categorical mode. Full-training target priors and entity target histories are
excluded to prevent future-label contamination within early folds. LightGBM and
CatBoost use fixed 350-tree configurations. OrderPulseNetV3 uses weighted BCE,
seed 42, at most 16 epochs, and patience 5. This is a bounded comparison, not an
exhaustive architecture or hyperparameter search.

The label still depends on the project's **simulated promised ETA**, even though
delivery times come from the Kaggle dataset. No new commercial savings are measured.
Historical ₹95/₹35/₹12 unit costs and all reported savings remain simulated.

## Results: unweighted mean of three outer folds

| Model | Raw PR-AUC (average precision) | F1, inner-selected threshold | F1 at 0.5 | Delay MAE (min) |
| --- | ---: | ---: | ---: | ---: |
| LightGBM | 0.6384 | 0.5687 | 0.5370 | 3.1205 |
| CatBoost | **0.6711** | **0.6346** | 0.5602 | 3.1276 |
| OrderPulseNetV3 | 0.6561 | 0.6213 | 0.4925 | 3.5955 |
| Inner-selected probability blend | **0.6725** | 0.6075 | 0.6210 | 3.1677 |

Threshold selection helps CatBoost F1 by **0.0745** versus 0.5 within this study,
but does not change probability ranking or PR-AUC. The selected blend adds only
0.0014 PR-AUC over CatBoost and loses F1. Isotonic calibration lowers PR-AUC to
0.5697 / 0.6069 / 0.6096 / 0.5977 for LightGBM / CatBoost / V3 / blend: its
piecewise-constant mapping introduces tied rankings on these small inner blocks.
It does not close the target gaps.

V3 beats this LightGBM configuration on classification but does **not** beat
CatBoost; both trees beat V3 on delay MAE. The data are small, structured, and
dominated by tabular thresholds/interactions, where boosted trees are a strong
inductive fit. Rare positives and only a few chronological blocks make calibration
and neural learning unstable. These are plausible explanations, not a causal
proof or a claim that neural models cannot improve.

CatBoost fold PR-AUC is 0.6748, 0.5867, 0.7518; F1 is 0.6575, 0.5512, 0.6952.
Do not select the best fold or call the whole study a pass: mean PR-AUC and F1
remain below **0.70 / 0.65**. These CV values are not directly comparable to the
historical ensemble test PR-AUC 0.6891 / F1 0.6080 because the dates, features,
training sizes, and evaluation protocol differ.

## Reproduction and evidence

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m orderpulse.evaluation.rubric_ml \
  --features data/processed/features.parquet --output reports/rubric_ml_cv.json
```

On this Mac, explicitly setting PyTorch's thread pool before LightGBM triggered
an OpenMP mutex crash. The successful run uses environment thread limits and
single-thread LightGBM, without that conflicting runtime initialization.

- [Raw fold results and settings](rubric_ml_cv.json)
- [Outer-fold predictions](rubric_ml_cv.predictions.csv.gz)
- No test-week evaluation or promotion was performed. Closing the quality gate
  needs further training-only development and genuinely unseen, permissioned data.

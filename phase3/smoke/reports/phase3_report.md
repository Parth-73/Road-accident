# Phase 3 LightGBM hyperparameter optimization

Smoke run with 4 complete trials and 2 stratified folds per trial.

## Protocol

The model and Strong random oversampling come from the Phase 2 validation selection. The original training rows supply every Optuna objective fold. Each fold fits its own Phase 1 preprocessor on real training rows and oversamples only those rows. All trials share these seeded fold assignments, transforms and resampling inputs. Trial zero measures the Phase 2 parameters on the same folds. Results use mean per-fold macro F1 with trial order breaking ties. The chosen trial is written before either holdout is scored. The final refit uses the original training partition and the same augmentation policy. The smoke run draws all partitions from the original training split and uses shorter LightGBM fits.

## Frozen configuration

Trial 1 achieved mean CV macro F1 **0.3560** with fold standard deviation **0.0030**. The Phase 2 parameter anchor achieved **0.3405**.

| Parameter         | Value              |
|:------------------|:-------------------|
| n_estimators      | 8                  |
| learning_rate     | 0.0682339528443407 |
| num_leaves        | 15                 |
| objective         | multiclass         |
| min_child_samples | 30                 |
| subsample         | 0.7981417167433419 |
| colsample_bytree  | 0.9506981218320092 |
| reg_lambda        | 3.9965412785881544 |
| subsample_freq    | 1                  |

## Measured performance

| model                     | split      |   Macro F1 |   Balanced accuracy |   Accuracy |   Macro AUROC |   Macro AUPRC |   Macro average precision |    MCC |   Fatal precision |   Fatal recall |   Fatal F1 |
|:--------------------------|:-----------|-----------:|--------------------:|-----------:|--------------:|--------------:|--------------------------:|-------:|------------------:|---------------:|-----------:|
| Phase 3 selected LightGBM | validation |     0.3630 |              0.3675 |     0.7556 |        0.6703 |        0.3702 |                    0.3792 | 0.0982 |            0.0000 |         0.0000 |     0.0000 |
| Phase 3 selected LightGBM | test       |     0.3740 |              0.3775 |     0.7778 |        0.5744 |        0.3646 |                    0.3766 | 0.1300 |            0.0000 |         0.0000 |     0.0000 |

| split      | severity       |   precision |   recall |     f1 |   support |   predicted_count | undefined_metrics   |
|:-----------|:---------------|------------:|---------:|-------:|----------:|------------------:|:--------------------|
| validation | Slight Injury  |      0.8617 |   0.8526 | 0.8571 |       190 |               188 |                     |
| validation | Serious Injury |      0.2162 |   0.2500 | 0.2319 |        32 |                37 |                     |
| validation | Fatal Injury   |      0.0000 |   0.0000 | 0.0000 |         3 |                 0 | precision           |
| test       | Slight Injury  |      0.8698 |   0.8743 | 0.8721 |       191 |               192 |                     |
| test       | Serious Injury |      0.2424 |   0.2581 | 0.2500 |        31 |                33 |                     |
| test       | Fatal Injury   |      0.0000 |   0.0000 | 0.0000 |         3 |                 0 | precision           |

Test macro F1 was **0.3740**, following validation macro F1 of **0.3630**. The model detected 0 of 3 fatal cases, with zero fatal predictions and undefined fatal precision.

## Interpretation

The optimized CV mean is a selection score. The held-out comparisons reuse the existing Phase 1 test set and contain few fatal cases. Geographic or temporal generalization needs separate data. Probability thresholds and resampling ratios were fixed during this optimization.

[Trials](../metrics/trials.csv) | [Fold metrics](../metrics/trial_folds.json) | [Frozen selection](../metrics/frozen_selection.json) | [Figures](../figures/)

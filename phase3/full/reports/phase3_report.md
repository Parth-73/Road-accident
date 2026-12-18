# Phase 3 LightGBM hyperparameter optimization

Full run with 30 complete trials and 5 stratified folds per trial.

## Protocol

The model and Strong random oversampling come from the Phase 2 validation selection. The original training rows supply every Optuna objective fold. Each fold fits its own Phase 1 preprocessor on real training rows and oversamples only those rows. All trials share these seeded fold assignments, transforms and resampling inputs. Trial zero measures the Phase 2 parameters on the same folds. Results use mean per-fold macro F1 with trial order breaking ties. The chosen trial is written before either holdout is scored. The final refit uses the original training partition and the same augmentation policy. The smoke run draws all partitions from the original training split and uses shorter LightGBM fits.

## Frozen configuration

Trial 5 achieved mean CV macro F1 **0.4469** with fold standard deviation **0.0429**. The Phase 2 parameter anchor achieved **0.4138**.

| Parameter         | Value               |
|:------------------|:--------------------|
| n_estimators      | 100                 |
| learning_rate     | 0.14248278765131608 |
| num_leaves        | 55                  |
| objective         | multiclass          |
| min_child_samples | 35                  |
| subsample         | 0.9122815414777243  |
| colsample_bytree  | 0.9298616105810189  |
| reg_lambda        | 3.8733711270497553  |
| subsample_freq    | 1                   |

## Measured performance

| model                                     | split      |   Macro F1 |   Balanced accuracy |   Accuracy |   Macro AUROC |   Macro AUPRC |   Macro average precision |    MCC |   Fatal precision |   Fatal recall |   Fatal F1 |
|:------------------------------------------|:-----------|-----------:|--------------------:|-----------:|--------------:|--------------:|--------------------------:|-------:|------------------:|---------------:|-----------:|
| Phase 1 weighted XGBoost                  | validation |     0.4723 |              0.5133 |     0.7493 |        0.7105 |      nan      |                    0.4604 | 0.2032 |            0.1905 |         0.3333 |     0.2424 |
| Phase 1 weighted XGBoost                  | test       |     0.4642 |              0.5148 |     0.7570 |        0.7265 |      nan      |                    0.4333 | 0.2309 |            0.1296 |         0.3043 |     0.1818 |
| Phase 2 LightGBM with Strong oversampling | validation |     0.4974 |              0.4630 |     0.8073 |        0.7083 |        0.4704 |                    0.4738 | 0.1767 |            0.5455 |         0.2500 |     0.3429 |
| Phase 2 LightGBM with Strong oversampling | test       |     0.4587 |              0.4356 |     0.8111 |        0.7181 |        0.4348 |                    0.4422 | 0.2025 |            0.3333 |         0.1304 |     0.1875 |
| Phase 3 selected LightGBM                 | validation |     0.4733 |              0.4393 |     0.8110 |        0.7185 |        0.4742 |                    0.4791 | 0.1859 |            0.5714 |         0.1667 |     0.2581 |
| Phase 3 selected LightGBM                 | test       |     0.4428 |              0.4251 |     0.8182 |        0.7058 |        0.4340 |                    0.4393 | 0.2164 |            0.2000 |         0.0870 |     0.1212 |

| split      | severity       |   precision |   recall |     f1 |   support |   predicted_count | undefined_metrics   |
|:-----------|:---------------|------------:|---------:|-------:|----------:|------------------:|:--------------------|
| validation | Slight Injury  |      0.8701 |   0.9174 | 0.8931 |      1562 |              1647 |                     |
| validation | Serious Injury |      0.3161 |   0.2337 | 0.2687 |       261 |               193 |                     |
| validation | Fatal Injury   |      0.5714 |   0.1667 | 0.2581 |        24 |                 7 |                     |
| test       | Slight Injury  |      0.8733 |   0.9213 | 0.8966 |      1563 |              1649 |                     |
| test       | Serious Injury |      0.3704 |   0.2672 | 0.3104 |       262 |               189 |                     |
| test       | Fatal Injury   |      0.2000 |   0.0870 | 0.1212 |        23 |                10 |                     |

Test macro F1 was **0.4428**, following validation macro F1 of **0.4733**. The model detected 2 of 23 fatal cases, with 20.00% fatal precision. Compared with Phase 1 weighted XGBoost, test macro F1 changed by -0.0214 and fatal recall changed by -21.74 percentage points.

## Benchmark decision

Relative to the Phase 2 LightGBM on the same test rows, tuning changed macro F1 by -0.0159 and fatal recall by -4.35 percentage points. Keep **Phase 1 weighted XGBoost** as the benchmark based on held-out macro F1. Assess any later threshold changes on development data or a new holdout.

## Interpretation

The optimized CV mean is a selection score. The held-out comparisons reuse the existing Phase 1 test set and contain few fatal cases. Geographic or temporal generalization needs separate data. Probability thresholds and resampling ratios were fixed during this optimization.

[Trials](../metrics/trials.csv) | [Fold metrics](../metrics/trial_folds.json) | [Frozen selection](../metrics/frozen_selection.json) | [Figures](../figures/)

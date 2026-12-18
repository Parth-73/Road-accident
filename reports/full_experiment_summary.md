# Full experiment summary

Phases 1 through 3 are complete. The same 1,848 held-out records were used for each phase's final evaluation.

## Dataset and splits

The SHA-256-verified Ethiopian road accident dataset contains 12,316 records. Preprocessing and augmentation followed the saved leakage audit. Augmentation was confined to training partitions.

| Split      |   Rows |   Slight Injury |   Serious Injury |   Fatal Injury |
|:-----------|-------:|----------------:|-----------------:|---------------:|
| Train      |   8621 |            7290 |             1220 |            111 |
| Validation |   1847 |            1562 |              261 |             24 |
| Test       |   1848 |            1563 |              262 |             23 |

## Completed experiments

- **Phase 1** ran nine baseline models in 17 standard or class-weighted fits, with 15 five-fold CV schedules.

- **Phase 2** ran 30 ratio and strategy screening fits, evaluated 10 finalists and recorded 50 CV fold scores. LightGBM with Strong random oversampling led on validation, using Serious Injury and Fatal Injury counts of 75% and 35% of the majority count.

- **Phase 3** completed 30 Optuna trials and 150 training-only fold evaluations. Trial 5 raised same-fold mean macro F1 to 0.4469 from 0.4138 for the unchanged Phase 2 parameters.

## Selected configurations on validation and test

| Configuration                             |   Validation macro F1 |   Test macro F1 | Test balanced accuracy   | Test accuracy   | Fatal cases detected   | Fatal precision   |   Fatal F1 |   Test macro AUROC |
|:------------------------------------------|----------------------:|----------------:|:-------------------------|:----------------|:-----------------------|:------------------|-----------:|-------------------:|
| Phase 1 weighted XGBoost                  |                0.4723 |          0.4642 | 51.48%                   | 75.70%          | 7/23                   | 12.96%            |     0.1818 |             0.7265 |
| Phase 2 LightGBM with Strong oversampling |                0.4974 |          0.4587 | 43.56%                   | 81.11%          | 3/23                   | 33.33%            |     0.1875 |             0.7181 |
| Phase 3 tuned LightGBM                    |                0.4733 |          0.4428 | 42.51%                   | 81.82%          | 2/23                   | 20.00%            |     0.1212 |             0.7058 |

## Conclusion

Phase 1 class-weighted XGBoost remains the benchmark among the three validation-selected configurations. It had the highest held-out macro F1 and detected 7 of 23 fatal cases. Phase 2 LightGBM achieved the highest fatal precision. Phase 3 improved the training-CV selection score, and its held-out macro F1 fell by 0.0159 relative to Phase 2. These comparisons reuse a single held-out sample with 23 fatal cases.

## Saved artifacts

- [Consolidated results (82 validation and test rows)](../results/full_experiment_results.csv)

- [Phase 1 baseline report](baseline_report.md) and [metrics](../results/metrics/all_experiments.json)

- [Phase 2 augmentation report](../phase2/full/reports/phase2_report.md) and [CV results](../phase2/full/metrics/cv_folds.csv)

- [Phase 3 tuning report](../phase3/full/reports/phase3_report.md), [Optuna trials](../phase3/full/metrics/trials.csv), and [frozen parameters](../phase3/full/metrics/frozen_selection.json)

- [Dataset metadata and checksum](dataset_metadata.json) and [saved indices](../data/splits/indices.json)


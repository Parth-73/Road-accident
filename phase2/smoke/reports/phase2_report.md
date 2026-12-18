# Phase 2 minority-class augmentation

Smoke run · 12 screened fits · 5 finalist fits · 2 folds per finalist.

## Methodology

Phase 2 reuses the Phase 1 split and leakage audit. Phase 1 model hyperparameters are retained in the full run. Random oversampling samples minority training rows with replacement. SMOTENC uses the audited raw predictors, canonicalizes categorical inputs, interpolates cyclic hour coordinates and the vehicle count, and restores observed count support, missingness and integer hours. Synthetic minutes and seconds are zero. Phase 1 recomputes daypart, cyclical time, weekday/weekend and ordered-category status from the reconstructed inputs. The Phase 1 imputer, encoder and scaler are fit on real training rows before transforming the augmented data.

Requested counts are rounded up and clipped to at least the original count. Slight Injury stays unchanged. Class-weighted SMOTENC uses balanced weights computed after augmentation within each training partition. At full balance those weights are all one, so the combined strategy is equivalent to SMOTENC.

XGBoost and CatBoost screen every configured pair using validation macro F1. The top distinct augmentation configurations are expanded to all five models, and test predictions are generated after validation rank is frozen. Every finalist runs independent training-only augmentation and preprocessing within each CV fold. The MLP uses an inner stratified 15% early-stopping partition inside the fold. Screening fits use one validation holdout. Macro AUPRC uses trapezoidal one-vs-rest integration. Macro average precision is also reported.

## Synthetic data quality

Diagnostics use real training records and added rows within each minority class. Jensen–Shannon divergence uses base 2. Wasserstein distances are in hours or vehicles and exclude missing values. Associations use bias-corrected Cramér’s V, with hour and vehicle count treated as discrete for this comparison. PCA and UMAP use a fixed sample and are fit on real training only. Duplicate profiles use audited, canonical categories and clock hour, so collisions can include distinct exact timestamps. A novel checked pair is a review flag that calls for domain interpretation. SMOTENC and its weighted variant share the same added rows.

Across the screened ratios, SMOTENC added 1,719 rows. 0 matched a real training profile at hour resolution, 0 violated the observed domains, and 385 had at least one previously unobserved pairing among the checked features.

|                                           |   added_rows |   matches_real_profile |   duplicate_added_profile |   invalid_domain |   novel_joint_rows |   mean_js_bits |   max_js_bits |
|:------------------------------------------|-------------:|-----------------------:|--------------------------:|-----------------:|-------------------:|---------------:|--------------:|
| ('random_oversampling', 'conservative')   |     105.0000 |               105.0000 |                   40.0000 |           0.0000 |             0.0000 |         0.0262 |        0.1203 |
| ('random_oversampling', 'fully_balanced') |    1614.0000 |              1614.0000 |                 1454.0000 |           0.0000 |             0.0000 |         0.0009 |        0.0034 |
| ('smotenc', 'conservative')               |     105.0000 |                 0.0000 |                    2.0000 |           0.0000 |            13.0000 |         0.0852 |        0.2658 |
| ('smotenc', 'fully_balanced')             |    1614.0000 |                 0.0000 |                  458.0000 |           0.0000 |           372.0000 |         0.0642 |        0.1882 |

[Detailed feature distances](../quality/feature_distances.csv) · [Joint associations](../quality/associations.csv) · [Quality figures](../figures/quality/)

The smoke split is drawn solely from the Phase 1 training partition. Phase 1 holdout metrics are comparable for the full run.

## Validation screening

| key                                           |   macro_f1 |   balanced_accuracy |   accuracy |   auroc |   macro_auprc |   macro_average_precision |     mcc |   serious_precision |   serious_recall |   serious_f1 |   fatal_precision |   fatal_recall |   fatal_f1 |
|:----------------------------------------------|-----------:|--------------------:|-----------:|--------:|--------------:|--------------------------:|--------:|--------------------:|-----------------:|-------------:|------------------:|---------------:|-----------:|
| xgboost__smotenc__fully_balanced              |     0.4586 |              0.4629 |     0.7200 |  0.5939 |        0.4631 |                    0.4682 |  0.0702 |              0.1860 |           0.2500 |       0.2133 |            0.3333 |         0.3333 |     0.3333 |
| xgboost__smotenc_weighted__fully_balanced     |     0.4586 |              0.4629 |     0.7200 |  0.5939 |        0.4631 |                    0.4682 |  0.0702 |              0.1860 |           0.2500 |       0.2133 |            0.3333 |         0.3333 |     0.3333 |
| xgboost__smotenc_weighted__conservative       |     0.3771 |              0.3883 |     0.7422 |  0.6263 |        0.3953 |                    0.4309 |  0.1420 |              0.2444 |           0.3438 |       0.2857 |            0.0000 |         0.0000 |     0.0000 |
| xgboost__random_oversampling__fully_balanced  |     0.3635 |              0.5059 |     0.6178 |  0.6175 |        0.3484 |                    0.3644 | -0.0152 |              0.0962 |           0.1562 |       0.1190 |            0.1250 |         0.6667 |     0.2105 |
| xgboost__random_oversampling__conservative    |     0.3411 |              0.3435 |     0.8044 |  0.6030 |        0.3634 |                    0.3826 |  0.0435 |              0.2308 |           0.0938 |       0.1333 |            0.0000 |         0.0000 |     0.0000 |
| catboost__smotenc__fully_balanced             |     0.3222 |              0.3406 |     0.5556 |  0.5989 |        0.3447 |                    0.3509 |  0.0886 |              0.1892 |           0.4375 |       0.2642 |            0.0000 |         0.0000 |     0.0000 |
| catboost__smotenc_weighted__fully_balanced    |     0.3222 |              0.3406 |     0.5556 |  0.5989 |        0.3447 |                    0.3509 |  0.0886 |              0.1892 |           0.4375 |       0.2642 |            0.0000 |         0.0000 |     0.0000 |
| xgboost__smotenc__conservative                |     0.3191 |              0.3350 |     0.8267 |  0.6445 |        0.3964 |                    0.4301 |  0.0081 |              0.1667 |           0.0312 |       0.0526 |            0.0000 |         0.0000 |     0.0000 |
| catboost__random_oversampling__fully_balanced |     0.3173 |              0.3996 |     0.5378 |  0.5729 |        0.3493 |                    0.3603 |  0.0290 |              0.1765 |           0.2812 |       0.2169 |            0.0233 |         0.3333 |     0.0435 |
| catboost__random_oversampling__conservative   |     0.3052 |              0.3333 |     0.8444 |  0.6263 |        0.4955 |                    0.4879 |  0.0000 |              0.0000 |           0.0000 |       0.0000 |            0.0000 |         0.0000 |     0.0000 |
| catboost__smotenc__conservative               |     0.3052 |              0.3333 |     0.8444 |  0.6859 |        0.4024 |                    0.4088 |  0.0000 |              0.0000 |           0.0000 |       0.0000 |            0.0000 |         0.0000 |     0.0000 |
| catboost__smotenc_weighted__conservative      |     0.3030 |              0.3805 |     0.5333 |  0.4435 |        0.3327 |                    0.3396 | -0.0734 |              0.1061 |           0.2188 |       0.1429 |            0.0476 |         0.3333 |     0.0833 |

## Finalist validation results in selection order

| key                                    |   macro_f1 |   balanced_accuracy |   accuracy |   auroc |   macro_auprc |   macro_average_precision |     mcc |   serious_precision |   serious_recall |   serious_f1 |   fatal_precision |   fatal_recall |   fatal_f1 |
|:---------------------------------------|-----------:|--------------------:|-----------:|--------:|--------------:|--------------------------:|--------:|--------------------:|-----------------:|-------------:|------------------:|---------------:|-----------:|
| xgboost__smotenc__fully_balanced       |     0.4586 |              0.4629 |     0.7200 |  0.5939 |        0.4631 |                    0.4682 |  0.0702 |              0.1860 |           0.2500 |       0.2133 |            0.3333 |         0.3333 |     0.3333 |
| random_forest__smotenc__fully_balanced |     0.3448 |              0.3932 |     0.6533 |  0.5586 |        0.3573 |                    0.3707 | -0.0753 |              0.0698 |           0.0938 |       0.0800 |            0.1111 |         0.3333 |     0.1667 |
| lightgbm__smotenc__fully_balanced      |     0.3368 |              0.3362 |     0.7200 |  0.6132 |        0.3614 |                    0.3757 |  0.0330 |              0.1622 |           0.1875 |       0.1739 |            0.0000 |         0.0000 |     0.0000 |
| catboost__smotenc__fully_balanced      |     0.3222 |              0.3406 |     0.5556 |  0.5989 |        0.3447 |                    0.3509 |  0.0886 |              0.1892 |           0.4375 |       0.2642 |            0.0000 |         0.0000 |     0.0000 |
| mlp__smotenc__fully_balanced           |     0.3156 |              0.3253 |     0.6267 |  0.5699 |        0.3406 |                    0.3498 | -0.0021 |              0.1364 |           0.2812 |       0.1837 |            0.0000 |         0.0000 |     0.0000 |

## Finalist held-out results in validation order

| key                                    |   macro_f1 |   balanced_accuracy |   accuracy |   auroc |   macro_auprc |   macro_average_precision |     mcc |   serious_precision |   serious_recall |   serious_f1 |   fatal_precision |   fatal_recall |   fatal_f1 |
|:---------------------------------------|-----------:|--------------------:|-----------:|--------:|--------------:|--------------------------:|--------:|--------------------:|-----------------:|-------------:|------------------:|---------------:|-----------:|
| xgboost__smotenc__fully_balanced       |     0.3627 |              0.3766 |     0.7067 |  0.5562 |        0.3598 |                    0.3670 |  0.1079 |              0.2157 |           0.3548 |       0.2683 |            0.0000 |         0.0000 |     0.0000 |
| random_forest__smotenc__fully_balanced |     0.3881 |              0.4301 |     0.7022 |  0.5754 |        0.3535 |                    0.3692 | -0.0020 |              0.1316 |           0.1613 |       0.1449 |            0.1429 |         0.3333 |     0.2000 |
| lightgbm__smotenc__fully_balanced      |     0.3558 |              0.3623 |     0.6933 |  0.5851 |        0.3546 |                    0.3623 |  0.0828 |              0.2128 |           0.3226 |       0.2564 |            0.0000 |         0.0000 |     0.0000 |
| catboost__smotenc__fully_balanced      |     0.3206 |              0.3405 |     0.5689 |  0.5648 |        0.3528 |                    0.3593 |  0.0747 |              0.1757 |           0.4194 |       0.2476 |            0.0000 |         0.0000 |     0.0000 |
| mlp__smotenc__fully_balanced           |     0.3645 |              0.3876 |     0.6889 |  0.5384 |        0.3601 |                    0.3698 |  0.1261 |              0.2203 |           0.4194 |       0.2889 |            0.0000 |         0.0000 |     0.0000 |

## Cross-validation

| key                                    |   macro_f1_mean |   macro_f1_std |   balanced_accuracy_mean |   balanced_accuracy_std |   fatal_f1_mean |   fatal_f1_std |
|:---------------------------------------|----------------:|---------------:|-------------------------:|------------------------:|----------------:|---------------:|
| xgboost__smotenc__fully_balanced       |          0.3341 |         0.0232 |                   0.3304 |                  0.0243 |          0.0000 |         0.0000 |
| random_forest__smotenc__fully_balanced |          0.3361 |         0.0137 |                   0.3342 |                  0.0126 |          0.0000 |         0.0000 |
| lightgbm__smotenc__fully_balanced      |          0.3305 |         0.0149 |                   0.3281 |                  0.0170 |          0.0000 |         0.0000 |
| catboost__smotenc__fully_balanced      |          0.3241 |         0.0182 |                   0.3253 |                  0.0060 |          0.0000 |         0.0000 |
| mlp__smotenc__fully_balanced           |          0.2800 |         0.0042 |                   0.3248 |                  0.0756 |          0.0175 |         0.0248 |

## Findings and Phase 3 recommendation

Validation selected **xgboost__smotenc__fully_balanced** with macro F1 **0.4586**. Its CV macro F1 was 0.3341 ± 0.0232. Held-out macro F1 was **0.3627**, with 0 of 3 fatal cases detected and 0.00% fatal precision.

Use **xgboost with smotenc at the fully_balanced ratio** as the Phase 3 Optuna starting configuration. Optimize macro F1 using training-only stratified CV, retain the Phase 1 reference, and track fatal precision and recall together.

## Limitations

The fatal class is small, the source comes from one city, and the Phase 1 test benchmark was already known. The frozen test results are descriptive comparisons on those same records. Synthetic rows can recreate observed profiles or alter dependencies between categories. Hour-level quality diagnostics miss minute-level effects and Wasserstein distance for hour uses a linear clock. UMAP and PCA support inspection of distribution overlap and require domain review for operational interpretation.

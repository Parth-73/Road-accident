# Phase 2 minority-class augmentation

Full run · 30 screened fits · 10 finalist fits · 5 folds per finalist.

## Methodology

Phase 2 reuses the Phase 1 split and leakage audit. Phase 1 model hyperparameters are retained in the full run. Random oversampling samples minority training rows with replacement. SMOTENC uses the audited raw predictors, canonicalizes categorical inputs, interpolates cyclic hour coordinates and the vehicle count, and restores observed count support, missingness and integer hours. Synthetic minutes and seconds are zero. Phase 1 recomputes daypart, cyclical time, weekday/weekend and ordered-category status from the reconstructed inputs. The Phase 1 imputer, encoder and scaler are fit on real training rows before transforming the augmented data.

Requested counts are rounded up and clipped to at least the original count. Slight Injury stays unchanged. Class-weighted SMOTENC uses balanced weights computed after augmentation within each training partition. At full balance those weights are all one, so the combined strategy is equivalent to SMOTENC.

XGBoost and CatBoost screen every configured pair using validation macro F1. The top distinct augmentation configurations are expanded to all five models, and test predictions are generated after validation rank is frozen. Every finalist runs independent training-only augmentation and preprocessing within each CV fold. The MLP uses an inner stratified 15% early-stopping partition inside the fold. Screening fits use one validation holdout. Macro AUPRC uses trapezoidal one-vs-rest integration. Macro average precision is also reported.

## Synthetic data quality

Diagnostics use real training records and added rows within each minority class. Jensen–Shannon divergence uses base 2. Wasserstein distances are in hours or vehicles and exclude missing values. Associations use bias-corrected Cramér’s V, with hour and vehicle count treated as discrete for this comparison. PCA and UMAP use a fixed sample and are fit on real training only. Duplicate profiles use audited, canonical categories and clock hour, so collisions can include distinct exact timestamps. A novel checked pair is a review flag that calls for domain interpretation. SMOTENC and its weighted variant share the same added rows.

Across the screened ratios, SMOTENC added 26,517 rows. 262 matched a real training profile at hour resolution, 0 violated the observed domains, and 488 had at least one previously unobserved pairing among the checked features.

|                                           |   added_rows |   matches_real_profile |   duplicate_added_profile |   invalid_domain |   novel_joint_rows |   mean_js_bits |   max_js_bits |
|:------------------------------------------|-------------:|-----------------------:|--------------------------:|-----------------:|-------------------:|---------------:|--------------:|
| ('random_oversampling', 'conservative')   |     857.0000 |               857.0000 |                  275.0000 |           0.0000 |             0.0000 |         0.0030 |        0.0139 |
| ('random_oversampling', 'moderate')       |    1950.0000 |              1950.0000 |                 1027.0000 |           0.0000 |             0.0000 |         0.0013 |        0.0053 |
| ('random_oversampling', 'aggressive')     |    3772.0000 |              3772.0000 |                 2629.0000 |           0.0000 |             0.0000 |         0.0008 |        0.0040 |
| ('random_oversampling', 'strong')         |    6689.0000 |              6689.0000 |                 5401.0000 |           0.0000 |             0.0000 |         0.0003 |        0.0013 |
| ('random_oversampling', 'fully_balanced') |   13249.0000 |             13249.0000 |                11926.0000 |           0.0000 |             0.0000 |         0.0002 |        0.0005 |
| ('smotenc', 'conservative')               |     857.0000 |                12.0000 |                   81.0000 |           0.0000 |             2.0000 |         0.0314 |        0.0991 |
| ('smotenc', 'moderate')                   |    1950.0000 |                24.0000 |                  272.0000 |           0.0000 |            24.0000 |         0.0295 |        0.1028 |
| ('smotenc', 'aggressive')                 |    3772.0000 |                29.0000 |                  863.0000 |           0.0000 |            56.0000 |         0.0291 |        0.0998 |
| ('smotenc', 'strong')                     |    6689.0000 |                61.0000 |                 2075.0000 |           0.0000 |            95.0000 |         0.0287 |        0.0969 |
| ('smotenc', 'fully_balanced')             |   13249.0000 |               136.0000 |                 6305.0000 |           0.0000 |           311.0000 |         0.0286 |        0.0881 |

[Detailed feature distances](../quality/feature_distances.csv) · [Joint associations](../quality/associations.csv) · [Quality figures](../figures/quality/)

## Phase 1 comparison on the same rows

| split      |   macro_f1 |   balanced_accuracy |   accuracy |   auroc |   macro_average_precision |    mcc |   fatal_recall |   fatal_precision |
|:-----------|-----------:|--------------------:|-----------:|--------:|--------------------------:|-------:|---------------:|------------------:|
| validation |     0.4723 |              0.5133 |     0.7493 |  0.7105 |                    0.4604 | 0.2032 |         0.3333 |            0.1905 |
| test       |     0.4642 |              0.5148 |     0.7570 |  0.7265 |                    0.4333 | 0.2309 |         0.3043 |            0.1296 |

### Same-model comparisons

The headline benchmark is class-weighted XGBoost. These same-family rows compare each finalist with both Phase 1 fits for its model to help separate the effects of model family and resampling.

| split      | phase2_fit                                         |   phase2_macro_f1 |   phase1_same_model_standard |   phase1_same_model_weighted |
|:-----------|:---------------------------------------------------|------------------:|-----------------------------:|-----------------------------:|
| validation | lightgbm__random_oversampling__strong              |            0.4974 |                       0.4060 |                       0.4575 |
| validation | random_forest__random_oversampling__fully_balanced |            0.4911 |                       0.3081 |                       0.4133 |
| validation | random_forest__random_oversampling__strong         |            0.4709 |                       0.3081 |                       0.4133 |
| validation | xgboost__random_oversampling__strong               |            0.4701 |                       0.3386 |                       0.4723 |
| validation | xgboost__random_oversampling__fully_balanced       |            0.4423 |                       0.3386 |                       0.4723 |
| validation | lightgbm__random_oversampling__fully_balanced      |            0.4418 |                       0.4060 |                       0.4575 |
| validation | mlp__random_oversampling__strong                   |            0.4281 |                       0.3736 |                       0.4291 |
| validation | mlp__random_oversampling__fully_balanced           |            0.4159 |                       0.3736 |                       0.4291 |
| validation | catboost__random_oversampling__fully_balanced      |            0.4022 |                       0.3128 |                       0.4160 |
| validation | catboost__random_oversampling__strong              |            0.3828 |                       0.3128 |                       0.4160 |
| test       | lightgbm__random_oversampling__strong              |            0.4587 |                       0.3455 |                       0.4541 |
| test       | random_forest__random_oversampling__fully_balanced |            0.4522 |                       0.3107 |                       0.3812 |
| test       | random_forest__random_oversampling__strong         |            0.4041 |                       0.3107 |                       0.3812 |
| test       | xgboost__random_oversampling__strong               |            0.4493 |                       0.3367 |                       0.4642 |
| test       | xgboost__random_oversampling__fully_balanced       |            0.4400 |                       0.3367 |                       0.4642 |
| test       | lightgbm__random_oversampling__fully_balanced      |            0.4322 |                       0.3455 |                       0.4541 |
| test       | mlp__random_oversampling__strong                   |            0.4148 |                       0.3771 |                       0.3932 |
| test       | mlp__random_oversampling__fully_balanced           |            0.4054 |                       0.3771 |                       0.3932 |
| test       | catboost__random_oversampling__fully_balanced      |            0.3568 |                       0.3157 |                       0.4180 |
| test       | catboost__random_oversampling__strong              |            0.3876 |                       0.3157 |                       0.4180 |

## Validation screening

| key                                           |   macro_f1 |   balanced_accuracy |   accuracy |   auroc |   macro_auprc |   macro_average_precision |    mcc |   serious_precision |   serious_recall |   serious_f1 |   fatal_precision |   fatal_recall |   fatal_f1 |
|:----------------------------------------------|-----------:|--------------------:|-----------:|--------:|--------------:|--------------------------:|-------:|--------------------:|-----------------:|-------------:|------------------:|---------------:|-----------:|
| xgboost__random_oversampling__strong          |     0.4701 |              0.4617 |     0.7932 |  0.7001 |        0.4559 |                    0.4603 | 0.1645 |              0.2877 |           0.2414 |       0.2625 |            0.2857 |         0.2500 |     0.2667 |
| xgboost__random_oversampling__fully_balanced  |     0.4423 |              0.5082 |     0.7369 |  0.6928 |        0.4364 |                    0.4407 | 0.1703 |              0.2633 |           0.3410 |       0.2972 |            0.1250 |         0.3750 |     0.1875 |
| xgboost__random_oversampling__aggressive      |     0.4327 |              0.4105 |     0.8267 |  0.7000 |        0.4532 |                    0.4578 | 0.1590 |              0.3596 |           0.1571 |       0.2187 |            0.3000 |         0.1250 |     0.1765 |
| xgboost__smotenc__aggressive                  |     0.4250 |              0.4058 |     0.7986 |  0.6587 |        0.3968 |                    0.4000 | 0.1175 |              0.2611 |           0.1801 |       0.2132 |            0.3000 |         0.1250 |     0.1765 |
| xgboost__smotenc_weighted__conservative       |     0.4162 |              0.4637 |     0.7120 |  0.6761 |        0.4148 |                    0.4183 | 0.1449 |              0.2393 |           0.3640 |       0.2888 |            0.0938 |         0.2500 |     0.1364 |
| catboost__random_oversampling__fully_balanced |     0.4022 |              0.3989 |     0.7780 |  0.6611 |        0.3850 |                    0.3881 | 0.1229 |              0.2607 |           0.2337 |       0.2465 |            0.0952 |         0.0833 |     0.0889 |
| catboost__smotenc_weighted__conservative      |     0.4021 |              0.4609 |     0.6616 |  0.6615 |        0.4027 |                    0.4056 | 0.1293 |              0.2102 |           0.4253 |       0.2814 |            0.0984 |         0.2500 |     0.1412 |
| xgboost__random_oversampling__moderate        |     0.4006 |              0.3840 |     0.8506 |  0.7107 |        0.4693 |                    0.4738 | 0.2161 |              0.5690 |           0.1264 |       0.2069 |            0.5000 |         0.0417 |     0.0769 |
| catboost__smotenc_weighted__moderate          |     0.3988 |              0.4445 |     0.6659 |  0.6531 |        0.4020 |                    0.4056 | 0.0928 |              0.1911 |           0.3602 |       0.2497 |            0.1154 |         0.2500 |     0.1579 |
| xgboost__smotenc__strong                      |     0.3962 |              0.4006 |     0.7504 |  0.6439 |        0.3892 |                    0.3922 | 0.0897 |              0.2143 |           0.2299 |       0.2218 |            0.1034 |         0.1250 |     0.1132 |
| xgboost__smotenc_weighted__moderate           |     0.3942 |              0.4255 |     0.7006 |  0.6677 |        0.4075 |                    0.4110 | 0.1111 |              0.2176 |           0.3410 |       0.2657 |            0.0727 |         0.1667 |     0.1013 |
| catboost__smotenc__aggressive                 |     0.3925 |              0.3815 |     0.8013 |  0.6405 |        0.3859 |                    0.3886 | 0.0863 |              0.2400 |           0.1379 |       0.1752 |            0.1818 |         0.0833 |     0.1143 |
| catboost__smotenc__strong                     |     0.3897 |              0.3825 |     0.7499 |  0.6253 |        0.3810 |                    0.3834 | 0.0694 |              0.1958 |           0.2146 |       0.2048 |            0.1667 |         0.0833 |     0.1111 |
| xgboost__smotenc__moderate                    |     0.3878 |              0.3766 |     0.8289 |  0.6807 |        0.4103 |                    0.4133 | 0.1366 |              0.3469 |           0.1303 |       0.1894 |            0.2000 |         0.0417 |     0.0690 |
| catboost__smotenc_weighted__strong            |     0.3863 |              0.3976 |     0.7103 |  0.6376 |        0.3812 |                    0.3838 | 0.0770 |              0.1895 |           0.2759 |       0.2246 |            0.0968 |         0.1250 |     0.1091 |
| catboost__random_oversampling__moderate       |     0.3853 |              0.3771 |     0.8360 |  0.7053 |        0.4153 |                    0.4229 | 0.1080 |              0.3585 |           0.0728 |       0.1210 |            0.2500 |         0.0833 |     0.1250 |
| xgboost__smotenc_weighted__aggressive         |     0.3840 |              0.4140 |     0.7011 |  0.6565 |        0.3993 |                    0.4024 | 0.0924 |              0.2058 |           0.2989 |       0.2437 |            0.0615 |         0.1667 |     0.0899 |
| catboost__random_oversampling__strong         |     0.3828 |              0.3746 |     0.7943 |  0.6795 |        0.3866 |                    0.3914 | 0.0974 |              0.2473 |           0.1724 |       0.2032 |            0.1250 |         0.0417 |     0.0625 |
| catboost__smotenc_weighted__aggressive        |     0.3812 |              0.3993 |     0.7066 |  0.6386 |        0.3874 |                    0.3897 | 0.0805 |              0.1989 |           0.2874 |       0.2351 |            0.0667 |         0.1250 |     0.0870 |
| catboost__smotenc__fully_balanced             |     0.3803 |              0.3854 |     0.7304 |  0.6249 |        0.3768 |                    0.3789 | 0.0821 |              0.1982 |           0.2529 |       0.2222 |            0.0741 |         0.0833 |     0.0784 |
| catboost__smotenc_weighted__fully_balanced    |     0.3803 |              0.3854 |     0.7304 |  0.6249 |        0.3768 |                    0.3789 | 0.0821 |              0.1982 |           0.2529 |       0.2222 |            0.0741 |         0.0833 |     0.0784 |
| catboost__smotenc__moderate                   |     0.3798 |              0.3712 |     0.8262 |  0.6482 |        0.3943 |                    0.3973 | 0.1156 |              0.3191 |           0.1149 |       0.1690 |            0.1667 |         0.0417 |     0.0667 |
| xgboost__smotenc_weighted__strong             |     0.3762 |              0.4032 |     0.7006 |  0.6443 |        0.3884 |                    0.3913 | 0.0687 |              0.1884 |           0.2605 |       0.2186 |            0.0625 |         0.1667 |     0.0909 |
| catboost__random_oversampling__aggressive     |     0.3723 |              0.3657 |     0.8202 |  0.6835 |        0.3897 |                    0.3957 | 0.0871 |              0.2755 |           0.1034 |       0.1504 |            0.1667 |         0.0417 |     0.0667 |
| xgboost__smotenc__conservative                |     0.3723 |              0.3657 |     0.8419 |  0.6863 |        0.4244 |                    0.4278 | 0.1260 |              0.4043 |           0.0728 |       0.1234 |            1.0000 |         0.0417 |     0.0800 |
| xgboost__smotenc__fully_balanced              |     0.3715 |              0.3923 |     0.7022 |  0.6305 |        0.3894 |                    0.3924 | 0.0690 |              0.1955 |           0.2682 |       0.2262 |            0.0476 |         0.1250 |     0.0690 |
| xgboost__smotenc_weighted__fully_balanced     |     0.3715 |              0.3923 |     0.7022 |  0.6305 |        0.3894 |                    0.3924 | 0.0690 |              0.1955 |           0.2682 |       0.2262 |            0.0476 |         0.1250 |     0.0690 |
| xgboost__random_oversampling__conservative    |     0.3586 |              0.3606 |     0.8527 |  0.7254 |        0.4857 |                    0.4906 | 0.2036 |              0.6970 |           0.0881 |       0.1565 |            0.0000 |         0.0000 |     0.0000 |
| catboost__smotenc__conservative               |     0.3555 |              0.3572 |     0.8419 |  0.6718 |        0.4050 |                    0.4073 | 0.0927 |              0.3548 |           0.0421 |       0.0753 |            0.5000 |         0.0417 |     0.0769 |
| catboost__random_oversampling__conservative   |     0.3351 |              0.3465 |     0.8441 |  0.7253 |        0.4244 |                    0.4296 | 0.1113 |              0.4643 |           0.0498 |       0.0900 |            0.0000 |         0.0000 |     0.0000 |

## Finalist validation results in selection order

| key                                                |   macro_f1 |   balanced_accuracy |   accuracy |   auroc |   macro_auprc |   macro_average_precision |    mcc |   serious_precision |   serious_recall |   serious_f1 |   fatal_precision |   fatal_recall |   fatal_f1 |
|:---------------------------------------------------|-----------:|--------------------:|-----------:|--------:|--------------:|--------------------------:|-------:|--------------------:|-----------------:|-------------:|------------------:|---------------:|-----------:|
| lightgbm__random_oversampling__strong              |     0.4974 |              0.4630 |     0.8073 |  0.7083 |        0.4704 |                    0.4738 | 0.1767 |              0.3041 |           0.2261 |       0.2593 |            0.5455 |         0.2500 |     0.3429 |
| random_forest__random_oversampling__fully_balanced |     0.4911 |              0.4727 |     0.8403 |  0.7226 |        0.5135 |                    0.5165 | 0.2205 |              0.4725 |           0.1648 |       0.2443 |            0.3500 |         0.2917 |     0.3182 |
| random_forest__random_oversampling__strong         |     0.4709 |              0.4272 |     0.8457 |  0.7353 |        0.5242 |                    0.5269 | 0.1768 |              0.4528 |           0.0920 |       0.1529 |            1.0000 |         0.2083 |     0.3448 |
| xgboost__random_oversampling__strong               |     0.4701 |              0.4617 |     0.7932 |  0.7001 |        0.4559 |                    0.4603 | 0.1645 |              0.2877 |           0.2414 |       0.2625 |            0.2857 |         0.2500 |     0.2667 |
| xgboost__random_oversampling__fully_balanced       |     0.4423 |              0.5082 |     0.7369 |  0.6928 |        0.4364 |                    0.4407 | 0.1703 |              0.2633 |           0.3410 |       0.2972 |            0.1250 |         0.3750 |     0.1875 |
| lightgbm__random_oversampling__fully_balanced      |     0.4418 |              0.4402 |     0.7699 |  0.7201 |        0.4517 |                    0.4549 | 0.1861 |              0.2839 |           0.3448 |       0.3114 |            0.1875 |         0.1250 |     0.1500 |
| mlp__random_oversampling__strong                   |     0.4281 |              0.4294 |     0.7158 |  0.6315 |        0.3840 |                    0.3891 | 0.1126 |              0.2107 |           0.3333 |       0.2582 |            0.2500 |         0.1667 |     0.2000 |
| mlp__random_oversampling__fully_balanced           |     0.4159 |              0.4054 |     0.7407 |  0.6397 |        0.3832 |                    0.3893 | 0.1175 |              0.2250 |           0.3103 |       0.2609 |            0.5000 |         0.0833 |     0.1429 |
| catboost__random_oversampling__fully_balanced      |     0.4022 |              0.3989 |     0.7780 |  0.6611 |        0.3850 |                    0.3881 | 0.1229 |              0.2607 |           0.2337 |       0.2465 |            0.0952 |         0.0833 |     0.0889 |
| catboost__random_oversampling__strong              |     0.3828 |              0.3746 |     0.7943 |  0.6795 |        0.3866 |                    0.3914 | 0.0974 |              0.2473 |           0.1724 |       0.2032 |            0.1250 |         0.0417 |     0.0625 |

## Finalist held-out results in validation order

| key                                                |   macro_f1 |   balanced_accuracy |   accuracy |   auroc |   macro_auprc |   macro_average_precision |    mcc |   serious_precision |   serious_recall |   serious_f1 |   fatal_precision |   fatal_recall |   fatal_f1 |
|:---------------------------------------------------|-----------:|--------------------:|-----------:|--------:|--------------:|--------------------------:|-------:|--------------------:|-----------------:|-------------:|------------------:|---------------:|-----------:|
| lightgbm__random_oversampling__strong              |     0.4587 |              0.4356 |     0.8111 |  0.7181 |        0.4348 |                    0.4422 | 0.2025 |              0.3382 |           0.2634 |       0.2961 |            0.3333 |         0.1304 |     0.1875 |
| random_forest__random_oversampling__fully_balanced |     0.4522 |              0.4389 |     0.8398 |  0.7268 |        0.4538 |                    0.4609 | 0.2281 |              0.4948 |           0.1832 |       0.2674 |            0.1818 |         0.1739 |     0.1778 |
| random_forest__random_oversampling__strong         |     0.4041 |              0.3871 |     0.8452 |  0.7509 |        0.4621 |                    0.4685 | 0.1662 |              0.4898 |           0.0916 |       0.1543 |            0.4000 |         0.0870 |     0.1429 |
| xgboost__random_oversampling__strong               |     0.4493 |              0.4503 |     0.8014 |  0.7063 |        0.4248 |                    0.4299 | 0.1992 |              0.3460 |           0.2786 |       0.3087 |            0.1379 |         0.1739 |     0.1538 |
| xgboost__random_oversampling__fully_balanced       |     0.4400 |              0.4946 |     0.7419 |  0.7075 |        0.4247 |                    0.4295 | 0.2136 |              0.3039 |           0.4198 |       0.3526 |            0.0811 |         0.2609 |     0.1237 |
| lightgbm__random_oversampling__fully_balanced      |     0.4322 |              0.4291 |     0.7597 |  0.7116 |        0.4220 |                    0.4281 | 0.1550 |              0.2539 |           0.3130 |       0.2803 |            0.2000 |         0.1304 |     0.1579 |
| mlp__random_oversampling__strong                   |     0.4148 |              0.4209 |     0.7376 |  0.6696 |        0.3967 |                    0.4014 | 0.1511 |              0.2481 |           0.3664 |       0.2958 |            0.1429 |         0.0870 |     0.1081 |
| mlp__random_oversampling__fully_balanced           |     0.4054 |              0.4079 |     0.7516 |  0.6656 |        0.4196 |                    0.4209 | 0.1562 |              0.2563 |           0.3511 |       0.2963 |            0.1667 |         0.0435 |     0.0690 |
| catboost__random_oversampling__fully_balanced      |     0.3568 |              0.3575 |     0.7673 |  0.6327 |        0.3649 |                    0.3672 | 0.0754 |              0.2122 |           0.1985 |       0.2051 |            0.0000 |         0.0000 |     0.0000 |
| catboost__random_oversampling__strong              |     0.3876 |              0.3776 |     0.7982 |  0.6587 |        0.3821 |                    0.3854 | 0.1065 |              0.2570 |           0.1756 |       0.2086 |            0.1667 |         0.0435 |     0.0690 |

## Cross-validation

| key                                                |   macro_f1_mean |   macro_f1_std |   balanced_accuracy_mean |   balanced_accuracy_std |   fatal_f1_mean |   fatal_f1_std |
|:---------------------------------------------------|----------------:|---------------:|-------------------------:|------------------------:|----------------:|---------------:|
| lightgbm__random_oversampling__strong              |          0.4138 |         0.0230 |                   0.3984 |                  0.0167 |          0.1099 |         0.0723 |
| random_forest__random_oversampling__fully_balanced |          0.4210 |         0.0368 |                   0.4032 |                  0.0263 |          0.1721 |         0.1030 |
| random_forest__random_oversampling__strong         |          0.3696 |         0.0124 |                   0.3645 |                  0.0068 |          0.0674 |         0.0378 |
| xgboost__random_oversampling__strong               |          0.4371 |         0.0392 |                   0.4265 |                  0.0360 |          0.1654 |         0.0754 |
| xgboost__random_oversampling__fully_balanced       |          0.4249 |         0.0291 |                   0.4595 |                  0.0532 |          0.1368 |         0.0857 |
| lightgbm__random_oversampling__fully_balanced      |          0.4349 |         0.0257 |                   0.4248 |                  0.0188 |          0.1634 |         0.0997 |
| mlp__random_oversampling__strong                   |          0.3763 |         0.0220 |                   0.3805 |                  0.0251 |          0.0448 |         0.0681 |
| mlp__random_oversampling__fully_balanced           |          0.3694 |         0.0176 |                   0.3819 |                  0.0223 |          0.0125 |         0.0280 |
| catboost__random_oversampling__fully_balanced      |          0.3622 |         0.0133 |                   0.3593 |                  0.0097 |          0.0254 |         0.0348 |
| catboost__random_oversampling__strong              |          0.3641 |         0.0148 |                   0.3613 |                  0.0102 |          0.0148 |         0.0331 |

## Findings and Phase 3 recommendation

Validation selected **lightgbm__random_oversampling__strong** with macro F1 **0.4974** (+0.0252 versus Phase 1). Its CV macro F1 was 0.4138 ± 0.0230. Held-out macro F1 was **0.4587** (-0.0055 versus Phase 1), with 3 of 23 fatal cases detected and 33.33% fatal precision.

Use **lightgbm with random_oversampling at the strong ratio** as the Phase 3 Optuna starting configuration. Optimize macro F1 using training-only stratified CV, retain the Phase 1 reference, and track fatal precision and recall together.

## Limitations

The fatal class is small, the source comes from one city, and the Phase 1 test benchmark was already known. The frozen test results are descriptive comparisons on those same records. Synthetic rows can recreate observed profiles or alter dependencies between categories. Hour-level quality diagnostics miss minute-level effects and Wasserstein distance for hour uses a linear clock. UMAP and PCA support inspection of distribution overlap and require domain review for operational interpretation.

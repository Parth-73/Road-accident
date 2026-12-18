# Phase 4

Cost matrix uses true rows and predicted columns: [[0.0, 1.0, 2.0], [3.0, 0.0, 2.0], [10.0, 5.0, 0.0]]. Thresholds were fit on training OOF predictions with a fatal precision floor of 13%; validation scores are held out from policy fitting. Policy CV scores are omitted because the policy was estimated using the same OOF records. Focal gradients use PyTorch autograd. Manual weight and beta grids use XGBoost for inexpensive screening; other tree families receive balanced weights and a representative manual setting.

Measured validation results (35 completed, 0 recorded failures). Full Phase 1 benchmark validation macro F1: 0.4723.

| key                               |   macro_f1 |   cv_mean |   cv_std |   balanced_accuracy |   fatal_precision |   fatal_recall |   fatal_support |
|:----------------------------------|-----------:|----------:|---------:|--------------------:|------------------:|---------------:|----------------:|
| xgboost_reference__s123           |     0.4792 |    0.4336 |   0.0092 |              0.5214 |            0.2093 |         0.3750 |              24 |
| xgboost_reference__s717           |     0.4768 |    0.4306 |   0.0167 |              0.5233 |            0.2000 |         0.3750 |              24 |
| xgboost_reference__s42            |     0.4723 |    0.4345 |   0.0235 |              0.5133 |            0.1905 |         0.3333 |              24 |
| xgboost_reference__s42__threshold |     0.4713 |  nan      | nan      |              0.4998 |            0.2059 |         0.2917 |              24 |
| xgb_weight_4__s42                 |     0.4633 |    0.4284 |   0.0256 |              0.4527 |            0.2941 |         0.2083 |              24 |
| lightgbm_manual__s42              |     0.4616 |    0.4428 |   0.0384 |              0.4518 |            0.3333 |         0.2083 |              24 |
| lightgbm_manual__s42__threshold   |     0.4616 |  nan      | nan      |              0.4518 |            0.3333 |         0.2083 |              24 |
| xgb_weight_4__s42__threshold      |     0.4564 |  nan      | nan      |              0.4397 |            0.3333 |         0.1667 |              24 |
| xgb_weight_3__s42                 |     0.4546 |    0.4071 |   0.0215 |              0.4294 |            0.7500 |         0.1250 |              24 |
| random_forest_balanced__s42       |     0.4463 |    0.3402 |   0.0057 |              0.4112 |            1.0000 |         0.1667 |              24 |
| lightgbm_balanced__s42            |     0.4444 |    0.4094 |   0.0181 |              0.5684 |            0.1300 |         0.5417 |              24 |
| xgboost_balanced__s42             |     0.4270 |    0.4074 |   0.0190 |              0.5346 |            0.1009 |         0.4583 |              24 |
| xgb_effective_0.9999__s42         |     0.4245 |    0.4136 |   0.0174 |              0.4754 |            0.1081 |         0.3333 |              24 |
| xgb_weight_2__s42                 |     0.4215 |    0.3798 |   0.0247 |              0.3949 |            1.0000 |         0.0833 |              24 |
| catboost_manual__s42              |     0.3826 |    0.3795 |   0.0077 |              0.3869 |            0.0000 |         0.0000 |              24 |
| random_forest_manual__s42         |     0.3713 |    0.3379 |   0.0088 |              0.3649 |            1.0000 |         0.0417 |              24 |
| xgb_effective_0.999__s42          |     0.3566 |    0.3555 |   0.0260 |              0.3587 |            1.0000 |         0.0417 |              24 |
| mlp_balanced__s42                 |     0.3558 |    0.3357 |   0.0182 |              0.4262 |            0.0432 |         0.3333 |              24 |
| xgb_weight_1__s42                 |     0.3531 |    0.3407 |   0.0113 |              0.3572 |            0.0000 |         0.0000 |              24 |
| xgb_weight_5__s42                 |     0.3524 |    0.3361 |   0.0099 |              0.4873 |            0.2059 |         0.2917 |              24 |
| mlp_effective_focal_3.0__s42      |     0.3382 |    0.3286 |   0.0109 |              0.3692 |            0.0909 |         0.1250 |              24 |
| catboost_balanced__s42            |     0.3380 |    0.3430 |   0.0124 |              0.4941 |            0.0339 |         0.6250 |              24 |
| xgb_effective_0.99__s42           |     0.3227 |    0.3171 |   0.0086 |              0.3412 |            0.0000 |         0.0000 |              24 |
| xgb_effective_0.9__s42            |     0.3200 |    0.3182 |   0.0090 |              0.3397 |            0.0000 |         0.0000 |              24 |
| mlp_effective__s42                |     0.3055 |    0.3361 |   0.0169 |              0.3333 |            0.0000 |         0.0000 |              24 |
| mlp_effective_focal_0.5__s42      |     0.3055 |    0.3333 |   0.0184 |              0.3333 |            0.0000 |         0.0000 |              24 |
| mlp_effective_focal_1.0__s42      |     0.3055 |    0.3323 |   0.0172 |              0.3333 |            0.0000 |         0.0000 |              24 |
| mlp_effective_focal_2.0__s42      |     0.3055 |    0.3330 |   0.0049 |              0.3333 |            0.0000 |         0.0000 |              24 |
| mlp_focal_0.5__s42                |     0.3055 |    0.3054 |   0.0000 |              0.3333 |            0.0000 |         0.0000 |              24 |
| mlp_focal_1.0__s42                |     0.3055 |    0.3054 |   0.0000 |              0.3333 |            0.0000 |         0.0000 |              24 |
| mlp_focal_2.0__s42                |     0.3055 |    0.3054 |   0.0000 |              0.3333 |            0.0000 |         0.0000 |              24 |
| mlp_focal_3.0__s42                |     0.3055 |    0.3054 |   0.0000 |              0.3333 |            0.0000 |         0.0000 |              24 |
| xgboost_reference__s42__cost      |     0.2425 |  nan      | nan      |              0.5129 |            0.0764 |         0.5000 |              24 |
| lightgbm_manual__s42__cost        |     0.2323 |  nan      | nan      |              0.4740 |            0.1525 |         0.3750 |              24 |
| xgb_weight_4__s42__cost           |     0.1547 |  nan      | nan      |              0.4644 |            0.0820 |         0.4167 |              24 |

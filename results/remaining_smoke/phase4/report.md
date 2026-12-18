# Phase 4

Cost matrix uses true rows and predicted columns: [[0.0, 1.0, 2.0], [3.0, 0.0, 2.0], [10.0, 5.0, 0.0]]. Thresholds were fit on training OOF predictions with a fatal precision floor of 13%; validation scores are held out from policy fitting. Policy CV scores are omitted because the policy was estimated using the same OOF records. Focal gradients use PyTorch autograd. Manual weight and beta grids use XGBoost for inexpensive screening; other tree families receive balanced weights and a representative manual setting.

Measured validation results (9 completed, 0 recorded failures). Full Phase 1 benchmark validation macro F1: 0.4723.

| key                                |   macro_f1 |   cv_mean |   cv_std |   balanced_accuracy |   fatal_precision |   fatal_recall |   fatal_support |
|:-----------------------------------|-----------:|----------:|---------:|--------------------:|------------------:|---------------:|----------------:|
| xgboost_reference__s42             |     0.3952 |    0.3309 |   0.0255 |              0.4369 |            0.1429 |         0.3333 |               3 |
| mlp_effective_focal_1.0__s42       |     0.3939 |    0.3283 |   0.0105 |              0.4455 |            0.1111 |         0.3333 |               3 |
| lightgbm_balanced__s42             |     0.3860 |    0.3426 |   0.0003 |              0.4642 |            0.0909 |         0.3333 |               3 |
| xgb_weight_1__s42                  |     0.3684 |    0.3368 |   0.0212 |              0.3644 |            0.0000 |         0.0000 |               3 |
| mlp_focal_1.0__s42                 |     0.3052 |    0.3055 |   0.0000 |              0.3333 |            0.0000 |         0.0000 |               3 |
| xgb_effective_0.9__s42             |     0.3051 |    0.3121 |   0.0011 |              0.3316 |            0.0000 |         0.0000 |               3 |
| lightgbm_balanced__s42__cost       |     0.0862 |  nan      | nan      |              0.3472 |            0.0130 |         0.6667 |               3 |
| xgboost_reference__s42__cost       |     0.0290 |  nan      | nan      |              0.3438 |            0.0134 |         1.0000 |               3 |
| mlp_effective_focal_1.0__s42__cost |     0.0247 |  nan      | nan      |              0.3438 |            0.0140 |         1.0000 |               3 |

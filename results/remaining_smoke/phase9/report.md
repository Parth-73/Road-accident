# Phase 9

Masks are generated without target access. Native CatBoost uses numeric NaNs and dedicated missing category tokens. R4-R6 append masked training copies within folds. Robustness score is normalized area under macro F1 for 0 to 50% random masking. Best eligible robustness model (clean loss cap 0.03): R5__s42.

Measured validation results (6 completed, 0 recorded failures). Full Phase 1 benchmark validation macro F1: 0.4723.

| key     |   macro_f1 |   cv_mean |   cv_std |   balanced_accuracy |   fatal_precision |   fatal_recall |   fatal_support |
|:--------|-----------:|----------:|---------:|--------------------:|------------------:|---------------:|----------------:|
| R1__s42 |     0.3952 |    0.3309 |   0.0255 |              0.4369 |            0.1429 |         0.3333 |               3 |
| R2__s42 |     0.3788 |    0.3438 |   0.0052 |              0.3831 |            0.0000 |         0.0000 |               3 |
| R5__s42 |     0.3695 |    0.3673 |   0.0068 |              0.4334 |            0.0714 |         0.3333 |               3 |
| R4__s42 |     0.3625 |    0.3324 |   0.0185 |              0.4417 |            0.0455 |         0.3333 |               3 |
| R6__s42 |     0.3313 |    0.2953 |   0.0094 |              0.3932 |            0.0196 |         0.3333 |               3 |
| R3__s42 |     0.2839 |    0.2540 |   0.0020 |              0.4618 |            0.0392 |         0.6667 |               3 |

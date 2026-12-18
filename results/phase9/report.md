# Phase 9

Masks are generated without target access. Native CatBoost uses numeric NaNs and dedicated missing category tokens. R4-R6 append masked training copies within folds. Robustness score is normalized area under macro F1 for 0 to 50% random masking. Best eligible robustness model (clean loss cap 0.03): R1__s42.

Measured validation results (8 completed, 0 recorded failures). Full Phase 1 benchmark validation macro F1: 0.4723.

| key      |   macro_f1 |   cv_mean |   cv_std |   balanced_accuracy |   fatal_precision |   fatal_recall |   fatal_support |
|:---------|-----------:|----------:|---------:|--------------------:|------------------:|---------------:|----------------:|
| R1__s123 |     0.4247 |    0.4066 |   0.0169 |              0.5441 |            0.1008 |         0.5000 |              24 |
| R1__s42  |     0.4225 |    0.4084 |   0.0206 |              0.5280 |            0.1000 |         0.4583 |              24 |
| R2__s42  |     0.4141 |    0.4072 |   0.0148 |              0.5219 |            0.0887 |         0.4583 |              24 |
| R1__s717 |     0.4123 |    0.4100 |   0.0166 |              0.5080 |            0.0855 |         0.4167 |              24 |
| R4__s42  |     0.4032 |    0.3969 |   0.0171 |              0.5317 |            0.0719 |         0.5000 |              24 |
| R5__s42  |     0.4000 |    0.3960 |   0.0191 |              0.5118 |            0.0552 |         0.4167 |              24 |
| R6__s42  |     0.3379 |    0.3386 |   0.0254 |              0.4190 |            0.0280 |         0.3333 |              24 |
| R3__s42  |     0.3323 |    0.3433 |   0.0123 |              0.4625 |            0.0300 |         0.5417 |              24 |

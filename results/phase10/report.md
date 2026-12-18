# Phase 10

The final calibrators fit the Phase 4 training OOF scores and use its frozen XGBoost configuration. Outer CV uses a dedicated calibration partition inside each training fold. OvR sigmoid and isotonic outputs are renormalized. Isotonic is skipped or fails explicitly when training calibration support is below the configured minimum. Split conformal reserves a separate calibration sample before fitting its own base model. Coverage is marginal under exchangeability. MC Dropout varies dropout masks; deep ensemble members vary seed. Fatal calibration remains imprecise given the small number of positives.

Measured validation results (4 completed, 0 recorded failures). Full Phase 1 benchmark validation macro F1: 0.4723.

| key              |   macro_f1 |   cv_mean |   cv_std |   balanced_accuracy |   fatal_precision |   fatal_recall |   fatal_support |
|:-----------------|-----------:|----------:|---------:|--------------------:|------------------:|---------------:|----------------:|
| raw__s42         |     0.4723 |    0.4070 |   0.0326 |              0.5133 |            0.1905 |         0.3333 |              24 |
| temperature__s42 |     0.4723 |    0.4070 |   0.0326 |              0.5133 |            0.1905 |         0.3333 |              24 |
| isotonic__s42    |     0.3155 |    0.3155 |   0.0143 |              0.3378 |            0.0000 |         0.0000 |              24 |
| sigmoid__s42     |     0.3079 |    0.3054 |   0.0001 |              0.3342 |            0.0000 |         0.0000 |              24 |

# Phase 10

The final calibrators fit the Phase 4 training OOF scores and use its frozen XGBoost configuration. Outer CV uses a dedicated calibration partition inside each training fold. OvR sigmoid and isotonic outputs are renormalized. Isotonic is skipped or fails explicitly when training calibration support is below the configured minimum. Split conformal reserves a separate calibration sample before fitting its own base model. Coverage is marginal under exchangeability. MC Dropout varies dropout masks; deep ensemble members vary seed. Fatal calibration remains imprecise given the small number of positives.

Measured validation results (3 completed, 0 recorded failures). Full Phase 1 benchmark validation macro F1: 0.4723.

| key              |   macro_f1 |   cv_mean |   cv_std |   balanced_accuracy |   fatal_precision |   fatal_recall |   fatal_support |
|:-----------------|-----------:|----------:|---------:|--------------------:|------------------:|---------------:|----------------:|
| raw__s42         |     0.3952 |    0.3413 |   0.0025 |              0.4369 |            0.1429 |         0.3333 |               3 |
| temperature__s42 |     0.3952 |    0.3413 |   0.0025 |              0.4369 |            0.1429 |         0.3333 |               3 |
| sigmoid__s42     |     0.3052 |    0.3055 |   0.0000 |              0.3333 |            0.0000 |         0.0000 |               3 |

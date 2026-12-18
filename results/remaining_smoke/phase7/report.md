# Phase 7

Each outer fold builds fresh inner OOF scores for meta-model fitting, weight optimization and temperature calibration. Base models then refit on the outer training records. Hard voting uses class vote fractions. Base training is shared across policies; later policy times are incremental. Selected neural architecture: wide_deep.

Measured validation results (6 completed, 0 recorded failures). Full Phase 1 benchmark validation macro F1: 0.4723.

| key                 |   macro_f1 |   cv_mean |   cv_std |   balanced_accuracy |   fatal_precision |   fatal_recall |   fatal_support |
|:--------------------|-----------:|----------:|---------:|--------------------:|------------------:|---------------:|----------------:|
| calibrated__s42     |     0.4251 |    0.3440 |   0.0141 |              0.4404 |            0.2500 |         0.3333 |               3 |
| soft__s42           |     0.3374 |    0.3359 |   0.0145 |              0.3418 |            0.0000 |         0.0000 |               3 |
| weighted__s42       |     0.3374 |    0.3135 |   0.0101 |              0.3418 |            0.0000 |         0.0000 |               3 |
| stack_gradient__s42 |     0.3186 |    0.3209 |   0.0316 |              0.3205 |            0.0000 |         0.0000 |               3 |
| hard__s42           |     0.3114 |    0.3359 |   0.0187 |              0.3156 |            0.0000 |         0.0000 |               3 |
| stack_logistic__s42 |     0.1407 |    0.2895 |   0.0626 |              0.2001 |            0.0000 |         0.0000 |               3 |

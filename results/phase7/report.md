# Phase 7

Each outer fold builds fresh inner OOF scores for meta-model fitting, weight optimization and temperature calibration. Base models then refit on the outer training records. Hard voting uses class vote fractions. Base training is shared across policies; later policy times are incremental. Selected neural architecture: wide_deep.

Measured validation results (6 completed, 0 recorded failures). Full Phase 1 benchmark validation macro F1: 0.4723.

| key                 |   macro_f1 |   cv_mean |   cv_std |   balanced_accuracy |   fatal_precision |   fatal_recall |   fatal_support |
|:--------------------|-----------:|----------:|---------:|--------------------:|------------------:|---------------:|----------------:|
| weighted__s42       |     0.4663 |    0.4408 |   0.0346 |              0.4950 |            0.1860 |         0.3333 |              24 |
| calibrated__s42     |     0.4484 |    0.4355 |   0.0203 |              0.4778 |            0.1778 |         0.3333 |              24 |
| hard__s42           |     0.4479 |    0.4139 |   0.0203 |              0.4735 |            0.1951 |         0.3333 |              24 |
| soft__s42           |     0.4390 |    0.4229 |   0.0227 |              0.4536 |            0.1818 |         0.2500 |              24 |
| stack_gradient__s42 |     0.4133 |    0.3786 |   0.0237 |              0.5014 |            0.1000 |         0.3333 |              24 |
| stack_logistic__s42 |     0.3207 |    0.3232 |   0.0080 |              0.5264 |            0.0316 |         0.6667 |              24 |

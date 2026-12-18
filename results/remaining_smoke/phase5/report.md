# Phase 5

Selection learned within each outer training fold. Permutation and sequential selection use a further inner split. Chi-square scores apply only to nonnegative one-hot categorical columns. Junction and lane layout are supported by the data; traffic volume is unavailable. PCA uses scaled encodings, while SVD operates on the sparse matrix.

Measured validation results (12 completed, 0 recorded failures). Full Phase 1 benchmark validation macro F1: 0.4723.

| key                         |   macro_f1 |   cv_mean |   cv_std |   balanced_accuracy |   fatal_precision |   fatal_recall |   fatal_support |
|:----------------------------|-----------:|----------:|---------:|--------------------:|------------------:|---------------:|----------------:|
| all__s42                    |     0.4180 |    0.3369 |   0.0047 |              0.5701 |            0.1429 |         0.6667 |               3 |
| interactions__s42           |     0.3734 |    0.3392 |   0.0175 |              0.4486 |            0.0769 |         0.3333 |               3 |
| permutation_0.5__s42        |     0.3706 |    0.3246 |   0.0162 |              0.4744 |            0.0588 |         0.3333 |               3 |
| rfe_0.5__s42                |     0.3644 |    0.3228 |   0.0094 |              0.4534 |            0.1000 |         0.3333 |               3 |
| sequential_0.5__s42         |     0.3644 |    0.3324 |   0.0229 |              0.4534 |            0.1000 |         0.3333 |               3 |
| pca__s42                    |     0.3632 |    0.3052 |   0.0010 |              0.3690 |            0.0000 |         0.0000 |               3 |
| chi_square_0.5__s42         |     0.3617 |    0.3341 |   0.0100 |              0.5300 |            0.0870 |         0.6667 |               3 |
| tree_0.5__s42               |     0.3607 |    0.3135 |   0.0038 |              0.4397 |            0.0833 |         0.3333 |               3 |
| shap_0.5__s42               |     0.3447 |    0.3256 |   0.0134 |              0.4223 |            0.0769 |         0.3333 |               3 |
| mutual_information_0.5__s42 |     0.3373 |    0.3325 |   0.0030 |              0.4103 |            0.0556 |         0.3333 |               3 |
| automatic_sfs__s42          |     0.3145 |    0.3078 |   0.0190 |              0.3508 |            0.0000 |         0.0000 |               3 |
| svd__s42                    |     0.2872 |    0.3143 |   0.0052 |              0.2804 |            0.0000 |         0.0000 |               3 |

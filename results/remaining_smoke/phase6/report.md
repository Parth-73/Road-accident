# Phase 6

Architectures were screened at a shorter epoch budget; shortlisted architectures received the five training settings. Each fit uses an internal stratified early-stopping split before encoding, weighting or augmentation. SAINT uses feature and row attention within fixed batches, without self-supervised pretraining. Checkpoints use CPU inference, with training on CUDA when available.

Measured validation results (11 completed, 0 recorded failures). Full Phase 1 benchmark validation macro F1: 0.4723.

| key                                |   macro_f1 |   cv_mean |   cv_std |   balanced_accuracy |   fatal_precision |   fatal_recall |   fatal_support |
|:-----------------------------------|-----------:|----------:|---------:|--------------------:|------------------:|---------------:|----------------:|
| wide_deep_focal__s42               |     0.3332 |    0.2694 |   0.0043 |              0.3294 |            0.0000 |         0.0000 |               3 |
| wide_deep_cross_entropy__s42       |     0.3291 |    0.2698 |   0.0048 |              0.3295 |            0.0000 |         0.0000 |               3 |
| wide_deep_screen__s42              |     0.3291 |    0.2698 |   0.0048 |              0.3295 |            0.0000 |         0.0000 |               3 |
| wide_deep_effective_focal__s42     |     0.3281 |    0.2279 |   0.0022 |              0.3302 |            0.0000 |         0.0000 |               3 |
| wide_deep_strong_oversampling__s42 |     0.3227 |    0.2643 |   0.0143 |              0.3284 |            0.0000 |         0.0000 |               3 |
| wide_deep_balanced__s42            |     0.3121 |    0.2223 |   0.0058 |              0.3144 |            0.0000 |         0.0000 |               3 |
| ft_transformer_screen__s42         |     0.3052 |    0.3055 |   0.0000 |              0.3333 |            0.0000 |         0.0000 |               3 |
| residual_mlp_screen__s42           |     0.3052 |    0.3055 |   0.0000 |              0.3333 |            0.0000 |         0.0000 |               3 |
| saint_screen__s42                  |     0.3052 |    0.3055 |   0.0000 |              0.3333 |            0.0000 |         0.0000 |               3 |
| tabtransformer_screen__s42         |     0.3052 |    0.3055 |   0.0000 |              0.3333 |            0.0000 |         0.0000 |               3 |
| tabnet_screen__s42                 |     0.2600 |    0.2196 |   0.0534 |              0.3285 |            0.0156 |         0.3333 |               3 |

# Phase 6

Architectures were screened at a shorter epoch budget; shortlisted architectures received the five training settings. Each fit uses an internal stratified early-stopping split before encoding, weighting or augmentation. SAINT uses feature and row attention within fixed batches, without self-supervised pretraining. Checkpoints use CPU inference, with training on CUDA when available.

Measured validation results (18 completed, 0 recorded failures). Full Phase 1 benchmark validation macro F1: 0.4723.

| key                                 |   macro_f1 |   cv_mean |   cv_std |   balanced_accuracy |   fatal_precision |   fatal_recall |   fatal_support |
|:------------------------------------|-----------:|----------:|---------:|--------------------:|------------------:|---------------:|----------------:|
| wide_deep_strong_oversampling__s717 |     0.4163 |    0.3650 |   0.0344 |              0.4126 |            0.2000 |         0.1667 |              24 |
| wide_deep_strong_oversampling__s42  |     0.4066 |    0.3533 |   0.0133 |              0.4026 |            0.2105 |         0.1667 |              24 |
| wide_deep_strong_oversampling__s123 |     0.3601 |    0.3631 |   0.0095 |              0.3686 |            0.0571 |         0.0833 |              24 |
| wide_deep_effective_focal__s42      |     0.3590 |    0.3403 |   0.0131 |              0.3847 |            0.0440 |         0.1667 |              24 |
| tabnet_focal__s42                   |     0.3433 |    0.3203 |   0.0076 |              0.3469 |            0.0000 |         0.0000 |              24 |
| wide_deep_screen__s42               |     0.3403 |    0.3341 |   0.0068 |              0.3465 |            0.0256 |         0.0417 |              24 |
| tabnet_strong_oversampling__s42     |     0.3348 |    0.3210 |   0.0122 |              0.3493 |            0.0455 |         0.0833 |              24 |
| tabnet_effective_focal__s42         |     0.3308 |    0.3244 |   0.0086 |              0.3311 |            0.0000 |         0.0000 |              24 |
| wide_deep_focal__s42                |     0.3294 |    0.3365 |   0.0088 |              0.3358 |            0.0000 |         0.0000 |              24 |
| wide_deep_cross_entropy__s42        |     0.3262 |    0.3375 |   0.0087 |              0.3388 |            0.0000 |         0.0000 |              24 |
| tabnet_cross_entropy__s42           |     0.3245 |    0.3216 |   0.0096 |              0.3350 |            0.0000 |         0.0000 |              24 |
| tabnet_screen__s42                  |     0.3245 |    0.3171 |   0.0067 |              0.3350 |            0.0000 |         0.0000 |              24 |
| wide_deep_balanced__s42             |     0.3163 |    0.3200 |   0.0189 |              0.3899 |            0.0306 |         0.2500 |              24 |
| ft_transformer_screen__s42          |     0.3055 |    0.3054 |   0.0000 |              0.3333 |            0.0000 |         0.0000 |              24 |
| residual_mlp_screen__s42            |     0.3055 |    0.3054 |   0.0000 |              0.3333 |            0.0000 |         0.0000 |              24 |
| saint_screen__s42                   |     0.3055 |    0.3054 |   0.0000 |              0.3333 |            0.0000 |         0.0000 |              24 |
| tabtransformer_screen__s42          |     0.3055 |    0.3054 |   0.0000 |              0.3333 |            0.0000 |         0.0000 |              24 |
| tabnet_balanced__s42                |     0.2652 |    0.2606 |   0.0327 |              0.3748 |            0.0201 |         0.2083 |              24 |

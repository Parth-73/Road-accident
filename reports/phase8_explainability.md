# Phase 8 explainability

Explanations use original validation records and train-only background. Tree SHAP explains raw tree outputs; neural permutation SHAP explains probabilities, so absolute magnitudes are model-specific. Waterfalls show cumulative contributions of displayed features relative to zero. PDP/ICE use controlled feature substitution. Local LIME perturbs encoded fields and can create implausible pairs. These are predictive associations. Correlation and intervention validity limit causal interpretation.

| model    | case                 |   row_id |   actual |   predicted |
|:---------|:---------------------|---------:|---------:|------------:|
| xgboost  | fatal_correct        |      453 |        2 |           2 |
| xgboost  | fatal_missed         |      653 |        2 |           0 |
| xgboost  | fatal_false_positive |      169 |        0 |           2 |
| lightgbm | fatal_correct        |      453 |        2 |           2 |
| lightgbm | fatal_missed         |      653 |        2 |           0 |
| lightgbm | fatal_false_positive |      169 |        0 |           2 |
| catboost | fatal_correct        |      453 |        2 |           2 |
| catboost | fatal_missed         |      653 |        2 |           0 |
| catboost | fatal_false_positive |        7 |        0 |           2 |
| neural   | fatal_correct        |      634 |        2 |           2 |
| neural   | fatal_missed         |      453 |        2 |           1 |
| neural   | fatal_false_positive |     5383 |        0 |           2 |

Recorded failures: {}.

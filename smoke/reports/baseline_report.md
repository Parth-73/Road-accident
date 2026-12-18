# Phase 1 baseline report

Smoke run with reduced fits and two-fold CV.

## Problem statement

Predict slight, serious or fatal injury severity using inputs reasonably available at an initial crash assessment.

## Dataset and exploratory analysis

The verified Addis Ababa RTA dataset has 12,316 records, 32 columns and a 65.92:1 majority/minority ratio. [Dataset summary with EDA, source and license](dataset_summary.md).

## Data quality

The source contained 0 exact duplicates. Missing entries, placeholders, case variants and reported unknowns are profiled in the [data dictionary](data_dictionary.csv).

## Feature availability and leakage

| feature              | reason                                                 |
|:---------------------|:-------------------------------------------------------|
| Defect_of_vehicle    | May require mechanical inspection                      |
| Number_of_casualties | Requires victim accounting and can change after triage |
| Vehicle_movement     | May require witness review or reconstruction           |
| Casualty_class       | Depends on identifying injured parties                 |
| Sex_of_casualty      | Depends on identifying injured parties                 |
| Age_band_of_casualty | Depends on identifying injured parties                 |
| Casualty_severity    | Directly indicates injury outcome                      |
| Work_of_casuality    | Casualty interview or later records                    |
| Fitness_of_casuality | Later casualty assessment                              |
| Pedestrian_movement  | May require witness review or reconstruction           |
| Cause_of_accident    | May require post-crash investigation                   |

## Preprocessing and feature engineering

Each fit and CV fold learns its own preprocessing from its training partition. Predictors include hour, daypart, weekend and cyclical clock features. [Preprocessing decisions and split statistics](preprocessing_report.md).

## Splits and class imbalance

|                |   train |   validation |   test |
|:---------------|--------:|-------------:|-------:|
| Slight Injury  |     888 |          190 |    191 |
| Serious Injury |     149 |           32 |     31 |
| Fatal Injury   |      13 |            3 |      3 |

Class-weighted fits recompute balanced weights on each training partition. B0 uses the most-frequent strategy as an unweighted reference. B8 uses weighted cross-entropy for its weighted setting and validation macro F1 for early stopping.

## Model configurations and experimental settings

| id   | model               | experiment     | parameters                                                                                                                           | weights                                                                     | device   |
|:-----|:--------------------|:---------------|:-------------------------------------------------------------------------------------------------------------------------------------|:----------------------------------------------------------------------------|:---------|
| B0   | dummy               | standard       | {'strategy': 'most_frequent'}                                                                                                        |                                                                             | cpu      |
| B1   | logistic_regression | standard       | {'max_iter': 2000, 'C': 1.0}                                                                                                         |                                                                             | cpu      |
| B1   | logistic_regression | class_weighted | {'max_iter': 2000, 'C': 1.0}                                                                                                         | {'0': 0.39414414414414417, '1': 2.348993288590604, '2': 26.923076923076923} | cpu      |
| B2   | decision_tree       | standard       | {'criterion': 'gini', 'max_depth': 10, 'min_samples_leaf': 5}                                                                        |                                                                             | cpu      |
| B2   | decision_tree       | class_weighted | {'criterion': 'gini', 'max_depth': 10, 'min_samples_leaf': 5}                                                                        | {'0': 0.39414414414414417, '1': 2.348993288590604, '2': 26.923076923076923} | cpu      |
| B3   | random_forest       | standard       | {'n_estimators': 8, 'max_depth': 15, 'min_samples_leaf': 2}                                                                          |                                                                             | cpu      |
| B3   | random_forest       | class_weighted | {'n_estimators': 8, 'max_depth': 15, 'min_samples_leaf': 2}                                                                          | {'0': 0.39414414414414417, '1': 2.348993288590604, '2': 26.923076923076923} | cpu      |
| B4   | svm                 | standard       | {'kernel': 'rbf', 'C': 1.0, 'gamma': 'scale', 'probability': True}                                                                   |                                                                             | cpu      |
| B4   | svm                 | class_weighted | {'kernel': 'rbf', 'C': 1.0, 'gamma': 'scale', 'probability': True}                                                                   | {'0': 0.39414414414414417, '1': 2.348993288590604, '2': 26.923076923076923} | cpu      |
| B5   | xgboost             | standard       | {'n_estimators': 8, 'max_depth': 6, 'learning_rate': 0.05, 'subsample': 0.8, 'colsample_bytree': 0.8, 'objective': 'multi:softprob'} |                                                                             | cpu      |
| B5   | xgboost             | class_weighted | {'n_estimators': 8, 'max_depth': 6, 'learning_rate': 0.05, 'subsample': 0.8, 'colsample_bytree': 0.8, 'objective': 'multi:softprob'} | {'0': 0.39414414414414417, '1': 2.348993288590604, '2': 26.923076923076923} | cpu      |
| B6   | lightgbm            | standard       | {'n_estimators': 8, 'learning_rate': 0.05, 'num_leaves': 31, 'objective': 'multiclass'}                                              |                                                                             | cpu      |
| B6   | lightgbm            | class_weighted | {'n_estimators': 8, 'learning_rate': 0.05, 'num_leaves': 31, 'objective': 'multiclass'}                                              | {'0': 0.39414414414414417, '1': 2.348993288590604, '2': 26.923076923076923} | cpu      |
| B7   | catboost            | standard       | {'iterations': 8, 'depth': 6, 'learning_rate': 0.05, 'loss_function': 'MultiClass'}                                                  |                                                                             | cpu      |
| B7   | catboost            | class_weighted | {'iterations': 8, 'depth': 6, 'learning_rate': 0.05, 'loss_function': 'MultiClass'}                                                  | {'0': 0.39414414414414417, '1': 2.348993288590604, '2': 26.923076923076923} | cpu      |
| B8   | mlp                 | standard       | {'learning_rate': 0.001, 'batch_size': 128, 'epochs': 3, 'patience': 2}                                                              |                                                                             | cpu      |
| B8   | mlp                 | class_weighted | {'learning_rate': 0.001, 'batch_size': 128, 'epochs': 3, 'patience': 2}                                                              | {'0': 0.39414414414414417, '1': 2.348993288590604, '2': 26.923076923076923} | cpu      |

CV uses shuffled stratification within training only. SVM CV uses its class decision function with probability calibration disabled since fold metrics use class predictions. Final SVM fits enable probability calibration. MLP uses fixed validation early stopping in place of CV.

| id   | model               | experiment     | status                                                              | folds   | mean_macro_f1       | std_macro_f1           | mean_balanced_accuracy   | std_balanced_accuracy   |
|:-----|:--------------------|:---------------|:--------------------------------------------------------------------|:--------|:--------------------|:-----------------------|:-------------------------|:------------------------|
| B0   | dummy               | standard       | completed                                                           | 2.0     | 0.30546955624355004 | 0.0                    | 0.3333333333333333       | 0.0                     |
| B1   | logistic_regression | standard       | completed                                                           | 2.0     | 0.32248807260243895 | 0.01731931311926456    | 0.3381831831831832       | 0.010128826865645195    |
| B1   | logistic_regression | class_weighted | completed                                                           | 2.0     | 0.3284600749792425  | 0.0017672663706171953  | 0.36965465465465464      | 0.015267560831024882    |
| B2   | decision_tree       | standard       | completed                                                           | 2.0     | 0.33693448941706916 | 0.012854287840269436   | 0.3390690690690691       | 0.012358442842359471    |
| B2   | decision_tree       | class_weighted | completed                                                           | 2.0     | 0.31097531938006284 | 0.02335526964702681    | 0.3515615615615616       | 0.003482447811249014    |
| B3   | random_forest       | standard       | completed                                                           | 2.0     | 0.3039688607870426  | 0.0015946077392267229  | 0.3303303303303303       | 0.003185165681020491    |
| B3   | random_forest       | class_weighted | completed                                                           | 2.0     | 0.3187070466490539  | 0.011394784139121391   | 0.3295195195195195       | 0.006455269113534914    |
| B4   | svm                 | standard       | completed                                                           | 2.0     | 0.30546955624355004 | 0.0                    | 0.3333333333333333       | 0.0                     |
| B4   | svm                 | class_weighted | completed                                                           | 2.0     | 0.3226646676517589  | 0.004445744364910461   | 0.3463813813813814       | 0.0049051551487715745   |
| B5   | xgboost             | standard       | completed                                                           | 2.0     | 0.308139731267692   | 0.003776197733051471   | 0.33258258258258255      | 0.00106172189367351     |
| B5   | xgboost             | class_weighted | completed                                                           | 2.0     | 0.3384250243570115  | 0.0021383019933651497  | 0.33929429429429425      | 0.00218714710096739     |
| B6   | lightgbm            | standard       | completed                                                           | 2.0     | 0.30546955624355004 | 0.0                    | 0.3333333333333333       | 0.0                     |
| B6   | lightgbm            | class_weighted | completed                                                           | 2.0     | 0.329745456134297   | 0.00021564300190287744 | 0.3471621621621621       | 0.005924408166698079    |
| B7   | catboost            | standard       | completed                                                           | 2.0     | 0.30546955624355004 | 0.0                    | 0.3333333333333333       | 0.0                     |
| B7   | catboost            | class_weighted | completed                                                           | 2.0     | 0.26655006738698517 | 0.005498131688680541   | 0.3326340626340626       | 0.051799894446767455    |
| B8   | mlp                 | standard       | omitted: MLP uses the fixed validation partition for early stopping |         |                     |                        |                          |                         |
| B8   | mlp                 | class_weighted | omitted: MLP uses the fixed validation partition for early stopping |         |                     |                        |                          |                         |

## Validation comparison and model selection

| id   | model               | experiment     |   accuracy |   balanced_accuracy |   macro_precision |   macro_recall |   macro_f1 |   weighted_f1 |     mcc |   auroc |   macro_average_precision |   log_loss |   fatal_precision |   fatal_recall |   fatal_f1 | undefined_metrics                                                        |   inference_seconds |   training_seconds |
|:-----|:--------------------|:---------------|-----------:|--------------------:|------------------:|---------------:|-----------:|--------------:|--------:|--------:|--------------------------:|-----------:|------------------:|---------------:|-----------:|:-------------------------------------------------------------------------|--------------------:|-------------------:|
| B4   | svm                 | class_weighted |     0.6533 |              0.4225 |            0.3777 |         0.4225 |     0.3681 |        0.6985 |  0.1938 |  0.5000 |                    0.3287 |     0.4781 |            0.0000 |         0.0000 |     0.0000 |                                                                          |              0.0600 |             0.4302 |
| B6   | lightgbm            | class_weighted |     0.6444 |              0.3930 |            0.3709 |         0.3930 |     0.3619 |        0.6920 |  0.1375 |  0.5721 |                    0.3793 |     0.9347 |            0.0000 |         0.0000 |     0.0000 |                                                                          |              0.0509 |             0.1003 |
| B1   | logistic_regression | class_weighted |     0.5867 |              0.3962 |            0.3782 |         0.3962 |     0.3462 |        0.6548 |  0.1801 |  0.6465 |                    0.3809 |     0.8276 |            0.0000 |         0.0000 |     0.0000 |                                                                          |              0.0486 |             0.2206 |
| B3   | random_forest       | class_weighted |     0.8000 |              0.3331 |            0.3288 |         0.3331 |     0.3249 |        0.7620 | -0.0043 |  0.5233 |                    0.3866 |     1.1438 |            0.0000 |         0.0000 |     0.0000 | Fatal Injury precision                                                   |              0.0719 |             0.0855 |
| B5   | xgboost             | class_weighted |     0.6489 |              0.3254 |            0.3325 |         0.3254 |     0.3234 |        0.6870 |  0.0093 |  0.5746 |                    0.3716 |     0.9734 |            0.0000 |         0.0000 |     0.0000 |                                                                          |              0.0394 |             0.0984 |
| B8   | mlp                 | standard       |     0.8089 |              0.3280 |            0.3140 |         0.3280 |     0.3138 |        0.7616 | -0.0289 |  0.4937 |                    0.3376 |     1.0103 |            0.0000 |         0.0000 |     0.0000 | Fatal Injury precision                                                   |              0.0442 |             4.0074 |
| B2   | decision_tree       | standard       |     0.8044 |              0.3262 |            0.3107 |         0.3262 |     0.3125 |        0.7591 | -0.0360 |  0.5722 |                    0.3329 |     2.1996 |            0.0000 |         0.0000 |     0.0000 | Fatal Injury precision                                                   |              0.0490 |             0.1003 |
| B0   | dummy               | standard       |     0.8444 |              0.3333 |            0.2815 |         0.3333 |     0.3052 |        0.7732 |  0.0000 |  0.5000 |                    0.3333 |     5.6068 |            0.0000 |         0.0000 |     0.0000 | Serious Injury precision, Fatal Injury precision, MCC (zero denominator) |              0.0308 |             0.0583 |
| B4   | svm                 | standard       |     0.8444 |              0.3333 |            0.2815 |         0.3333 |     0.3052 |        0.7732 |  0.0000 |  0.5979 |                    0.3568 |     0.4760 |            0.0000 |         0.0000 |     0.0000 | Serious Injury precision, Fatal Injury precision, MCC (zero denominator) |              0.0810 |             0.3594 |
| B6   | lightgbm            | standard       |     0.8444 |              0.3333 |            0.2815 |         0.3333 |     0.3052 |        0.7732 |  0.0000 |  0.5281 |                    0.3632 |     0.4762 |            0.0000 |         0.0000 |     0.0000 | Serious Injury precision, Fatal Injury precision, MCC (zero denominator) |              0.0415 |             0.1445 |
| B7   | catboost            | standard       |     0.8444 |              0.3333 |            0.2815 |         0.3333 |     0.3052 |        0.7732 |  0.0000 |  0.6296 |                    0.3843 |     0.7899 |            0.0000 |         0.0000 |     0.0000 | Serious Injury precision, Fatal Injury precision, MCC (zero denominator) |              0.0515 |             0.5877 |
| B3   | random_forest       | standard       |     0.8400 |              0.3316 |            0.2812 |         0.3316 |     0.3043 |        0.7710 | -0.0273 |  0.5414 |                    0.3623 |     0.9149 |            0.0000 |         0.0000 |     0.0000 | Fatal Injury precision                                                   |              0.0732 |             0.1143 |
| B1   | logistic_regression | standard       |     0.8356 |              0.3298 |            0.2810 |         0.3298 |     0.3035 |        0.7688 | -0.0386 |  0.6817 |                    0.3801 |     0.4819 |            0.0000 |         0.0000 |     0.0000 | Fatal Injury precision                                                   |              0.0393 |             0.1840 |
| B5   | xgboost             | standard       |     0.8356 |              0.3298 |            0.2810 |         0.3298 |     0.3035 |        0.7688 | -0.0386 |  0.6104 |                    0.3762 |     0.8304 |            0.0000 |         0.0000 |     0.0000 | Fatal Injury precision                                                   |              0.0451 |             0.1843 |
| B2   | decision_tree       | class_weighted |     0.5156 |              0.3075 |            0.3295 |         0.3075 |     0.2905 |        0.5906 | -0.0006 |  0.4842 |                    0.3334 |     3.7507 |            0.0000 |         0.0000 |     0.0000 |                                                                          |              0.0480 |             0.0869 |
| B7   | catboost            | class_weighted |     0.3689 |              0.4282 |            0.3663 |         0.4282 |     0.2660 |        0.4441 |  0.0886 |  0.5274 |                    0.3638 |     1.0699 |            0.0233 |         0.3333 |     0.0435 |                                                                          |              0.0400 |             0.4773 |
| B8   | mlp                 | class_weighted |     0.1778 |              0.3474 |            0.3825 |         0.3474 |     0.1126 |        0.1048 |  0.0783 |  0.5144 |                    0.3613 |     1.0353 |            0.0000 |         0.0000 |     0.0000 | Fatal Injury precision                                                   |              0.0296 |             0.1855 |

## Held-out comparison in validation rank order

| id   | experiment     | model               |   accuracy |   balanced_accuracy |   macro_precision |   macro_recall |   macro_f1 |   weighted_f1 |     mcc |   auroc |   macro_average_precision |   log_loss |   fatal_precision |   fatal_recall |   fatal_f1 | undefined_metrics                                                        |   inference_seconds |   training_seconds |
|:-----|:---------------|:--------------------|-----------:|--------------------:|------------------:|---------------:|-----------:|--------------:|--------:|--------:|--------------------------:|-----------:|------------------:|---------------:|-----------:|:-------------------------------------------------------------------------|--------------------:|-------------------:|
| B4   | class_weighted | svm                 |     0.6444 |              0.4332 |            0.3773 |         0.4332 |     0.3665 |        0.6902 |  0.1921 |  0.4568 |                    0.3092 |     0.4713 |            0.0000 |         0.0000 |     0.0000 | Fatal Injury precision                                                   |              0.0607 |             0.4302 |
| B6   | class_weighted | lightgbm            |     0.6578 |              0.4114 |            0.3810 |         0.4114 |     0.3710 |        0.7079 |  0.1881 |  0.6233 |                    0.3882 |     0.9264 |            0.0000 |         0.0000 |     0.0000 |                                                                          |              0.0508 |             0.1003 |
| B1   | class_weighted | logistic_regression |     0.5911 |              0.3852 |            0.3665 |         0.3852 |     0.3412 |        0.6550 |  0.1337 |  0.6358 |                    0.3858 |     0.7898 |            0.0000 |         0.0000 |     0.0000 |                                                                          |              0.0484 |             0.2206 |
| B3   | class_weighted | random_forest       |     0.8267 |              0.3606 |            0.3887 |         0.3606 |     0.3617 |        0.7918 |  0.1121 |  0.5962 |                    0.3785 |     0.7979 |            0.0000 |         0.0000 |     0.0000 | Fatal Injury precision                                                   |              0.0718 |             0.0855 |
| B5   | class_weighted | xgboost             |     0.7022 |              0.3838 |            0.3784 |         0.3838 |     0.3758 |        0.7353 |  0.1334 |  0.5975 |                    0.3954 |     0.9654 |            0.0000 |         0.0000 |     0.0000 |                                                                          |              0.0383 |             0.0984 |
| B8   | standard       | mlp                 |     0.8400 |              0.3479 |            0.3957 |         0.3479 |     0.3401 |        0.7892 |  0.0867 |  0.4795 |                    0.3496 |     1.0107 |            0.0000 |         0.0000 |     0.0000 | Fatal Injury precision                                                   |              0.0491 |             4.0074 |
| B2   | standard       | decision_tree       |     0.8356 |              0.3821 |            0.4222 |         0.3821 |     0.3895 |        0.8065 |  0.1893 |  0.4899 |                    0.3477 |     2.4334 |            0.0000 |         0.0000 |     0.0000 | Fatal Injury precision                                                   |              0.0462 |             0.1003 |
| B0   | standard       | dummy               |     0.8489 |              0.3333 |            0.2830 |         0.3333 |     0.3061 |        0.7795 |  0.0000 |  0.5000 |                    0.3333 |     5.4466 |            0.0000 |         0.0000 |     0.0000 | Serious Injury precision, Fatal Injury precision, MCC (zero denominator) |              0.0377 |             0.0583 |
| B4   | standard       | svm                 |     0.8489 |              0.3333 |            0.2830 |         0.3333 |     0.3061 |        0.7795 |  0.0000 |  0.5301 |                    0.3614 |     0.4684 |            0.0000 |         0.0000 |     0.0000 | Serious Injury precision, Fatal Injury precision, MCC (zero denominator) |              0.0538 |             0.3594 |
| B6   | standard       | lightgbm            |     0.8489 |              0.3333 |            0.2830 |         0.3333 |     0.3061 |        0.7795 |  0.0000 |  0.6081 |                    0.4317 |     0.4510 |            0.0000 |         0.0000 |     0.0000 | Serious Injury precision, Fatal Injury precision, MCC (zero denominator) |              0.0526 |             0.1445 |
| B7   | standard       | catboost            |     0.8489 |              0.3333 |            0.2830 |         0.3333 |     0.3061 |        0.7795 |  0.0000 |  0.6765 |                    0.4129 |     0.7837 |            0.0000 |         0.0000 |     0.0000 | Serious Injury precision, Fatal Injury precision, MCC (zero denominator) |              0.0466 |             0.5877 |
| B3   | standard       | random_forest       |     0.8444 |              0.3316 |            0.2827 |         0.3316 |     0.3052 |        0.7773 | -0.0268 |  0.5258 |                    0.3372 |     0.8032 |            0.0000 |         0.0000 |     0.0000 | Fatal Injury precision                                                   |              0.0549 |             0.1143 |
| B1   | standard       | logistic_regression |     0.8400 |              0.3298 |            0.2825 |         0.3298 |     0.3043 |        0.7751 | -0.0379 |  0.6870 |                    0.4096 |     0.4523 |            0.0000 |         0.0000 |     0.0000 | Fatal Injury precision                                                   |              0.0431 |             0.1840 |
| B5   | standard       | xgboost             |     0.8489 |              0.3333 |            0.2830 |         0.3333 |     0.3061 |        0.7795 |  0.0000 |  0.6706 |                    0.3899 |     0.8252 |            0.0000 |         0.0000 |     0.0000 | Serious Injury precision, Fatal Injury precision, MCC (zero denominator) |              0.0473 |             0.1843 |
| B2   | class_weighted | decision_tree       |     0.5378 |              0.3463 |            0.3619 |         0.3463 |     0.3205 |        0.6188 |  0.1022 |  0.5220 |                    0.3590 |     3.1987 |            0.0000 |         0.0000 |     0.0000 |                                                                          |              0.0467 |             0.0869 |
| B7   | class_weighted | catboost            |     0.3467 |              0.2622 |            0.3267 |         0.2622 |     0.2339 |        0.4363 | -0.0112 |  0.4893 |                    0.3628 |     1.0758 |            0.0000 |         0.0000 |     0.0000 |                                                                          |              0.0321 |             0.4773 |
| B8   | class_weighted | mlp                 |     0.1556 |              0.3313 |            0.3234 |         0.3313 |     0.0969 |        0.0762 | -0.0102 |  0.6254 |                    0.3600 |     1.0341 |            0.0000 |         0.0000 |     0.0000 | Fatal Injury precision                                                   |              0.0288 |             0.1855 |

## Test class-wise performance

| id   | model               | experiment     | severity       |   precision |   recall |     f1 |   support |   predicted_count | undefined_metrics   |
|:-----|:--------------------|:---------------|:---------------|------------:|---------:|-------:|----------:|------------------:|:--------------------|
| B0   | dummy               | standard       | Slight Injury  |      0.8489 |   1.0000 | 0.9183 |       191 |               225 |                     |
| B0   | dummy               | standard       | Serious Injury |      0.0000 |   0.0000 | 0.0000 |        31 |                 0 | precision           |
| B0   | dummy               | standard       | Fatal Injury   |      0.0000 |   0.0000 | 0.0000 |         3 |                 0 | precision           |
| B1   | logistic_regression | standard       | Slight Injury  |      0.8475 |   0.9895 | 0.9130 |       191 |               223 |                     |
| B1   | logistic_regression | standard       | Serious Injury |      0.0000 |   0.0000 | 0.0000 |        31 |                 2 |                     |
| B1   | logistic_regression | standard       | Fatal Injury   |      0.0000 |   0.0000 | 0.0000 |         3 |                 0 | precision           |
| B1   | logistic_regression | class_weighted | Slight Injury  |      0.8923 |   0.6073 | 0.7227 |       191 |               130 |                     |
| B1   | logistic_regression | class_weighted | Serious Injury |      0.2073 |   0.5484 | 0.3009 |        31 |                82 |                     |
| B1   | logistic_regression | class_weighted | Fatal Injury   |      0.0000 |   0.0000 | 0.0000 |         3 |                13 |                     |
| B2   | decision_tree       | standard       | Slight Injury  |      0.8667 |   0.9529 | 0.9077 |       191 |               210 |                     |
| B2   | decision_tree       | standard       | Serious Injury |      0.4000 |   0.1935 | 0.2609 |        31 |                15 |                     |
| B2   | decision_tree       | standard       | Fatal Injury   |      0.0000 |   0.0000 | 0.0000 |         3 |                 0 | precision           |
| B2   | decision_tree       | class_weighted | Slight Injury  |      0.8908 |   0.5550 | 0.6839 |       191 |               119 |                     |
| B2   | decision_tree       | class_weighted | Serious Injury |      0.1948 |   0.4839 | 0.2778 |        31 |                77 |                     |
| B2   | decision_tree       | class_weighted | Fatal Injury   |      0.0000 |   0.0000 | 0.0000 |         3 |                29 |                     |
| B3   | random_forest       | standard       | Slight Injury  |      0.8482 |   0.9948 | 0.9157 |       191 |               224 |                     |
| B3   | random_forest       | standard       | Serious Injury |      0.0000 |   0.0000 | 0.0000 |        31 |                 1 |                     |
| B3   | random_forest       | standard       | Fatal Injury   |      0.0000 |   0.0000 | 0.0000 |         3 |                 0 | precision           |
| B3   | random_forest       | class_weighted | Slight Injury  |      0.8585 |   0.9529 | 0.9032 |       191 |               212 |                     |
| B3   | random_forest       | class_weighted | Serious Injury |      0.3077 |   0.1290 | 0.1818 |        31 |                13 |                     |
| B3   | random_forest       | class_weighted | Fatal Injury   |      0.0000 |   0.0000 | 0.0000 |         3 |                 0 | precision           |
| B4   | svm                 | standard       | Slight Injury  |      0.8489 |   1.0000 | 0.9183 |       191 |               225 |                     |
| B4   | svm                 | standard       | Serious Injury |      0.0000 |   0.0000 | 0.0000 |        31 |                 0 | precision           |
| B4   | svm                 | standard       | Fatal Injury   |      0.0000 |   0.0000 | 0.0000 |         3 |                 0 | precision           |
| B4   | svm                 | class_weighted | Slight Injury  |      0.8993 |   0.6545 | 0.7576 |       191 |               139 |                     |
| B4   | svm                 | class_weighted | Serious Injury |      0.2326 |   0.6452 | 0.3419 |        31 |                86 |                     |
| B4   | svm                 | class_weighted | Fatal Injury   |      0.0000 |   0.0000 | 0.0000 |         3 |                 0 | precision           |
| B5   | xgboost             | standard       | Slight Injury  |      0.8489 |   1.0000 | 0.9183 |       191 |               225 |                     |
| B5   | xgboost             | standard       | Serious Injury |      0.0000 |   0.0000 | 0.0000 |        31 |                 0 | precision           |
| B5   | xgboost             | standard       | Fatal Injury   |      0.0000 |   0.0000 | 0.0000 |         3 |                 0 | precision           |
| B5   | xgboost             | class_weighted | Slight Injury  |      0.8743 |   0.7644 | 0.8156 |       191 |               167 |                     |
| B5   | xgboost             | class_weighted | Serious Injury |      0.2609 |   0.3871 | 0.3117 |        31 |                46 |                     |
| B5   | xgboost             | class_weighted | Fatal Injury   |      0.0000 |   0.0000 | 0.0000 |         3 |                12 |                     |
| B6   | lightgbm            | standard       | Slight Injury  |      0.8489 |   1.0000 | 0.9183 |       191 |               225 |                     |
| B6   | lightgbm            | standard       | Serious Injury |      0.0000 |   0.0000 | 0.0000 |        31 |                 0 | precision           |
| B6   | lightgbm            | standard       | Fatal Injury   |      0.0000 |   0.0000 | 0.0000 |         3 |                 0 | precision           |
| B6   | lightgbm            | class_weighted | Slight Injury  |      0.9034 |   0.6859 | 0.7798 |       191 |               145 |                     |
| B6   | lightgbm            | class_weighted | Serious Injury |      0.2394 |   0.5484 | 0.3333 |        31 |                71 |                     |
| B6   | lightgbm            | class_weighted | Fatal Injury   |      0.0000 |   0.0000 | 0.0000 |         3 |                 9 |                     |
| B7   | catboost            | standard       | Slight Injury  |      0.8489 |   1.0000 | 0.9183 |       191 |               225 |                     |
| B7   | catboost            | standard       | Serious Injury |      0.0000 |   0.0000 | 0.0000 |        31 |                 0 | precision           |
| B7   | catboost            | standard       | Fatal Injury   |      0.0000 |   0.0000 | 0.0000 |         3 |                 0 | precision           |
| B7   | catboost            | class_weighted | Slight Injury  |      0.8312 |   0.3351 | 0.4776 |       191 |                77 |                     |
| B7   | catboost            | class_weighted | Serious Injury |      0.1489 |   0.4516 | 0.2240 |        31 |                94 |                     |
| B7   | catboost            | class_weighted | Fatal Injury   |      0.0000 |   0.0000 | 0.0000 |         3 |                54 |                     |
| B8   | mlp                 | standard       | Slight Injury  |      0.8539 |   0.9791 | 0.9122 |       191 |               219 |                     |
| B8   | mlp                 | standard       | Serious Injury |      0.3333 |   0.0645 | 0.1081 |        31 |                 6 |                     |
| B8   | mlp                 | standard       | Fatal Injury   |      0.0000 |   0.0000 | 0.0000 |         3 |                 0 | precision           |
| B8   | mlp                 | class_weighted | Slight Injury  |      0.8333 |   0.0262 | 0.0508 |       191 |                 6 |                     |
| B8   | mlp                 | class_weighted | Serious Injury |      0.1370 |   0.9677 | 0.2400 |        31 |               219 |                     |
| B8   | mlp                 | class_weighted | Fatal Injury   |      0.0000 |   0.0000 | 0.0000 |         3 |                 0 | precision           |

Undefined class precision, recall and F1 use zero for aggregation and carry explicit flags. MCC with zero denominator is recorded as zero and flagged. Probability ranking metrics with absent classes are undefined. Balanced accuracy and macro recall coincide when all classes are observed.

## Key findings

Validation selected B4 svm (class_weighted) with macro F1 0.3681. Its held-out macro F1 was 0.3665, balanced accuracy 0.4332, and fatal injury recall 0.0000. Ties are resolved by balanced accuracy, then fatal recall, then stable model/experiment order.

Paired validation changes from standard to weighted:

| id   |   macro_f1 |   balanced_accuracy |   fatal_recall |
|:-----|-----------:|--------------------:|---------------:|
| B4   |    +0.0629 |             +0.0891 |        +0.0000 |
| B6   |    +0.0566 |             +0.0596 |        +0.0000 |
| B1   |    +0.0428 |             +0.0663 |        +0.0000 |
| B3   |    +0.0206 |             +0.0015 |        +0.0000 |
| B5   |    +0.0199 |             -0.0044 |        +0.0000 |
| B2   |    -0.0221 |             -0.0187 |        +0.0000 |
| B7   |    -0.0392 |             +0.0949 |        +0.3333 |
| B8   |    -0.2012 |             +0.0194 |        +0.0000 |

## Limitations and future evaluation

A single-city retrospective dataset and limited fatal examples constrain transferability and precision. Availability of driver interview and collision details is assumed at first assessment when obtainable. Calendar dates and unique incident identifiers are absent, limiting temporal and incident-level validation. Future work can test geographic and temporal generalization and evaluate probability calibration.

Runtime is hardware-dependent. CUDA training uses seeded PyTorch and requests deterministic algorithms with warnings for unsupported operations. Saved MLP inference runs on CPU. GPU and CPU results can vary.

## Software

python 3.11.18, platform Windows-10-10.0.26300-SP0, scikit-learn 1.6.1, numpy 2.2.6, pandas 2.2.3, torch 2.7.1+cpu, xgboost 3.0.2, lightgbm 4.6.0, catboost 1.2.8

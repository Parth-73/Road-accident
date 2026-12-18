# Phase 1 baseline report

Full run with five-fold conventional-model CV.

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
| Slight Injury  |    7290 |         1562 |   1563 |
| Serious Injury |    1220 |          261 |    262 |
| Fatal Injury   |     111 |           24 |     23 |

Class-weighted fits recompute balanced weights on each training partition. B0 uses the most-frequent strategy as an unweighted reference. B8 uses weighted cross-entropy for its weighted setting and validation macro F1 for early stopping.

## Model configurations and experimental settings

| id   | model               | experiment     | parameters                                                                                                                             | weights                                                                    | device   |
|:-----|:--------------------|:---------------|:---------------------------------------------------------------------------------------------------------------------------------------|:---------------------------------------------------------------------------|:---------|
| B0   | dummy               | standard       | {'strategy': 'most_frequent'}                                                                                                          |                                                                            | cpu      |
| B1   | logistic_regression | standard       | {'max_iter': 2000, 'C': 1.0}                                                                                                           |                                                                            | cpu      |
| B1   | logistic_regression | class_weighted | {'max_iter': 2000, 'C': 1.0}                                                                                                           | {'0': 0.39419295839048923, '1': 2.355464480874317, '2': 25.88888888888889} | cpu      |
| B2   | decision_tree       | standard       | {'criterion': 'gini', 'max_depth': 10, 'min_samples_leaf': 5}                                                                          |                                                                            | cpu      |
| B2   | decision_tree       | class_weighted | {'criterion': 'gini', 'max_depth': 10, 'min_samples_leaf': 5}                                                                          | {'0': 0.39419295839048923, '1': 2.355464480874317, '2': 25.88888888888889} | cpu      |
| B3   | random_forest       | standard       | {'n_estimators': 300, 'max_depth': 15, 'min_samples_leaf': 2}                                                                          |                                                                            | cpu      |
| B3   | random_forest       | class_weighted | {'n_estimators': 300, 'max_depth': 15, 'min_samples_leaf': 2}                                                                          | {'0': 0.39419295839048923, '1': 2.355464480874317, '2': 25.88888888888889} | cpu      |
| B4   | svm                 | standard       | {'kernel': 'rbf', 'C': 1.0, 'gamma': 'scale', 'probability': True}                                                                     |                                                                            | cpu      |
| B4   | svm                 | class_weighted | {'kernel': 'rbf', 'C': 1.0, 'gamma': 'scale', 'probability': True}                                                                     | {'0': 0.39419295839048923, '1': 2.355464480874317, '2': 25.88888888888889} | cpu      |
| B5   | xgboost             | standard       | {'n_estimators': 300, 'max_depth': 6, 'learning_rate': 0.05, 'subsample': 0.8, 'colsample_bytree': 0.8, 'objective': 'multi:softprob'} |                                                                            | cpu      |
| B5   | xgboost             | class_weighted | {'n_estimators': 300, 'max_depth': 6, 'learning_rate': 0.05, 'subsample': 0.8, 'colsample_bytree': 0.8, 'objective': 'multi:softprob'} | {'0': 0.39419295839048923, '1': 2.355464480874317, '2': 25.88888888888889} | cpu      |
| B6   | lightgbm            | standard       | {'n_estimators': 300, 'learning_rate': 0.05, 'num_leaves': 31, 'objective': 'multiclass'}                                              |                                                                            | cpu      |
| B6   | lightgbm            | class_weighted | {'n_estimators': 300, 'learning_rate': 0.05, 'num_leaves': 31, 'objective': 'multiclass'}                                              | {'0': 0.39419295839048923, '1': 2.355464480874317, '2': 25.88888888888889} | cpu      |
| B7   | catboost            | standard       | {'iterations': 500, 'depth': 6, 'learning_rate': 0.05, 'loss_function': 'MultiClass'}                                                  |                                                                            | cpu      |
| B7   | catboost            | class_weighted | {'iterations': 500, 'depth': 6, 'learning_rate': 0.05, 'loss_function': 'MultiClass'}                                                  | {'0': 0.39419295839048923, '1': 2.355464480874317, '2': 25.88888888888889} | cpu      |
| B8   | mlp                 | standard       | {'learning_rate': 0.001, 'batch_size': 128, 'epochs': 100, 'patience': 15}                                                             |                                                                            | cpu      |
| B8   | mlp                 | class_weighted | {'learning_rate': 0.001, 'batch_size': 128, 'epochs': 100, 'patience': 15}                                                             | {'0': 0.39419295839048923, '1': 2.355464480874317, '2': 25.88888888888889} | cpu      |

CV uses shuffled stratification within training only. SVM CV uses its class decision function with probability calibration disabled since fold metrics use class predictions. Final SVM fits enable probability calibration. MLP uses fixed validation early stopping in place of CV.

| id   | model               | experiment     | status                                                              | folds   | mean_macro_f1       | std_macro_f1           | mean_balanced_accuracy   | std_balanced_accuracy   |
|:-----|:--------------------|:---------------|:--------------------------------------------------------------------|:--------|:--------------------|:-----------------------|:-------------------------|:------------------------|
| B0   | dummy               | standard       | completed                                                           | 5.0     | 0.3054490652237403  | 4.2918491485725034e-05 | 0.3333333333333333       | 0.0                     |
| B1   | logistic_regression | standard       | completed                                                           | 5.0     | 0.3071257297767486  | 0.0015592179636737841  | 0.33406155599031534      | 0.000671293525000045    |
| B1   | logistic_regression | class_weighted | completed                                                           | 5.0     | 0.2991586744972701  | 0.008586248549178483   | 0.4333610576401597       | 0.039128154694437534    |
| B2   | decision_tree       | standard       | completed                                                           | 5.0     | 0.35708423020710395 | 0.024102341284630697   | 0.35701932636763645      | 0.014305388482614229    |
| B2   | decision_tree       | class_weighted | completed                                                           | 5.0     | 0.3159612113089739  | 0.03533296608112423    | 0.45369199327648146      | 0.031932562471147355    |
| B3   | random_forest       | standard       | completed                                                           | 5.0     | 0.3077027471068084  | 0.0012498087647401718  | 0.33442622950819667      | 0.0006109475348360088   |
| B3   | random_forest       | class_weighted | completed                                                           | 5.0     | 0.3377356264861279  | 0.007494023186294187   | 0.3482413738148803       | 0.0036190841484917496   |
| B4   | svm                 | standard       | completed                                                           | 5.0     | 0.3054490652237403  | 4.2918491485725034e-05 | 0.3333333333333333       | 0.0                     |
| B4   | svm                 | class_weighted | completed                                                           | 5.0     | 0.37454231511116653 | 0.012271800442611074   | 0.43300381035525304      | 0.03184069993824934     |
| B5   | xgboost             | standard       | completed                                                           | 5.0     | 0.3286735517900145  | 0.009221222943238506   | 0.34388975091262075      | 0.004982614612410214    |
| B5   | xgboost             | class_weighted | completed                                                           | 5.0     | 0.4345461774833293  | 0.023523796707578273   | 0.450000742178879        | 0.02906416166627633     |
| B6   | lightgbm            | standard       | completed                                                           | 5.0     | 0.35483998586090626 | 0.015102603805441346   | 0.3574643803764823       | 0.008029475155787235    |
| B6   | lightgbm            | class_weighted | completed                                                           | 5.0     | 0.4438762188187228  | 0.04637062799003603    | 0.43566282988332733      | 0.03517270368770759     |
| B7   | catboost            | standard       | completed                                                           | 5.0     | 0.3146518340152397  | 0.006389199706934055   | 0.3375666194427579       | 0.003266959733442601    |
| B7   | catboost            | class_weighted | completed                                                           | 5.0     | 0.4228648206935609  | 0.019476624551548208   | 0.4666119735644475       | 0.025684266176889077    |
| B8   | mlp                 | standard       | omitted: MLP uses the fixed validation partition for early stopping |         |                     |                        |                          |                         |
| B8   | mlp                 | class_weighted | omitted: MLP uses the fixed validation partition for early stopping |         |                     |                        |                          |                         |

## Validation comparison and model selection

| id   | model               | experiment     |   accuracy |   balanced_accuracy |   macro_precision |   macro_recall |   macro_f1 |   weighted_f1 |     mcc |   auroc |   macro_average_precision |   log_loss |   fatal_precision |   fatal_recall |   fatal_f1 | undefined_metrics                                                        |   inference_seconds |   training_seconds |
|:-----|:--------------------|:---------------|-----------:|--------------------:|------------------:|---------------:|-----------:|--------------:|--------:|--------:|--------------------------:|-----------:|------------------:|---------------:|-----------:|:-------------------------------------------------------------------------|--------------------:|-------------------:|
| B5   | xgboost             | class_weighted |     0.7493 |              0.5133 |            0.4515 |         0.5133 |     0.4723 |        0.7672 |  0.2032 |  0.7105 |                    0.4604 |     0.6221 |            0.1905 |         0.3333 |     0.2424 |                                                                          |              0.0761 |             1.2861 |
| B6   | lightgbm            | class_weighted |     0.7553 |              0.4650 |            0.4546 |         0.4650 |     0.4575 |        0.7677 |  0.1771 |  0.7108 |                    0.4586 |     0.5605 |            0.2174 |         0.2083 |     0.2128 |                                                                          |              0.1027 |             0.9547 |
| B8   | mlp                 | class_weighted |     0.6979 |              0.4477 |            0.4279 |         0.4477 |     0.4291 |        0.7269 |  0.1193 |  0.6231 |                    0.3960 |     0.7016 |            0.2000 |         0.2083 |     0.2041 |                                                                          |              0.0579 |            28.1948 |
| B7   | catboost            | class_weighted |     0.6816 |              0.4919 |            0.4034 |         0.4919 |     0.4160 |        0.7199 |  0.1490 |  0.6902 |                    0.4369 |     0.7419 |            0.1013 |         0.3333 |     0.1553 |                                                                          |              0.0775 |            31.7353 |
| B3   | random_forest       | class_weighted |     0.8457 |              0.3903 |            0.7690 |         0.3903 |     0.4133 |        0.7915 |  0.1385 |  0.7088 |                    0.5017 |     0.5942 |            1.0000 |         0.1250 |     0.2222 |                                                                          |              0.1463 |             0.8468 |
| B6   | lightgbm            | standard       |     0.8533 |              0.3860 |            0.8519 |         0.3860 |     0.4060 |        0.8002 |  0.2098 |  0.7088 |                    0.4911 |     0.4478 |            1.0000 |         0.0833 |     0.1538 |                                                                          |              0.1028 |             1.0239 |
| B4   | svm                 | class_weighted |     0.6416 |              0.5015 |            0.3993 |         0.5015 |     0.4047 |        0.6921 |  0.1443 |  0.6750 |                    0.3982 |     0.4545 |            0.1023 |         0.3750 |     0.1607 |                                                                          |              2.2585 |            31.7032 |
| B8   | mlp                 | standard       |     0.8387 |              0.3666 |            0.5783 |         0.3666 |     0.3736 |        0.7903 |  0.1179 |  0.6413 |                    0.3869 |     0.5879 |            0.5000 |         0.0417 |     0.0769 |                                                                          |              0.0624 |            27.3651 |
| B2   | decision_tree       | class_weighted |     0.5398 |              0.5054 |            0.3698 |         0.5054 |     0.3437 |        0.6151 |  0.0880 |  0.6145 |                    0.3694 |     2.1836 |            0.0542 |         0.5417 |     0.0985 |                                                                          |              0.0575 |             0.2982 |
| B5   | xgboost             | standard       |     0.8484 |              0.3493 |            0.4867 |         0.3493 |     0.3386 |        0.7897 |  0.1423 |  0.7181 |                    0.4675 |     0.4346 |            0.0000 |         0.0000 |     0.0000 | Fatal Injury precision                                                   |              0.0782 |             1.4287 |
| B2   | decision_tree       | standard       |     0.8305 |              0.3401 |            0.3630 |         0.3401 |     0.3282 |        0.7782 |  0.0466 |  0.6120 |                    0.3685 |     0.7721 |            0.0000 |         0.0000 |     0.0000 |                                                                          |              0.0549 |             1.3570 |
| B7   | catboost            | standard       |     0.8452 |              0.3363 |            0.4251 |         0.3363 |     0.3128 |        0.7778 |  0.0476 |  0.6874 |                    0.4004 |     0.4502 |            0.0000 |         0.0000 |     0.0000 | Fatal Injury precision                                                   |              0.0792 |            52.0497 |
| B3   | random_forest       | standard       |     0.8462 |              0.3346 |            0.6154 |         0.3346 |     0.3081 |        0.7763 |  0.0545 |  0.7280 |                    0.4779 |     0.4413 |            0.0000 |         0.0000 |     0.0000 | Fatal Injury precision                                                   |              0.1770 |             2.1942 |
| B0   | dummy               | standard       |     0.8457 |              0.3333 |            0.2819 |         0.3333 |     0.3055 |        0.7750 |  0.0000 |  0.5000 |                    0.3333 |     5.5617 |            0.0000 |         0.0000 |     0.0000 | Serious Injury precision, Fatal Injury precision, MCC (zero denominator) |              0.0562 |             0.2521 |
| B4   | svm                 | standard       |     0.8457 |              0.3333 |            0.2819 |         0.3333 |     0.3055 |        0.7750 |  0.0000 |  0.6431 |                    0.4037 |     0.4563 |            0.0000 |         0.0000 |     0.0000 | Serious Injury precision, Fatal Injury precision, MCC (zero denominator) |              1.2282 |            20.4024 |
| B1   | logistic_regression | standard       |     0.8452 |              0.3331 |            0.2819 |         0.3331 |     0.3054 |        0.7747 | -0.0095 |  0.6191 |                    0.3818 |     0.4725 |            0.0000 |         0.0000 |     0.0000 | Fatal Injury precision                                                   |              0.0709 |             0.7244 |
| B1   | logistic_regression | class_weighted |     0.4494 |              0.4370 |            0.3537 |         0.4370 |     0.2926 |        0.5457 |  0.0527 |  0.5931 |                    0.3820 |     0.9936 |            0.0263 |         0.5000 |     0.0499 |                                                                          |              0.0817 |             1.0724 |

## Held-out comparison in validation rank order

| id   | experiment     | model               |   accuracy |   balanced_accuracy |   macro_precision |   macro_recall |   macro_f1 |   weighted_f1 |    mcc |   auroc |   macro_average_precision |   log_loss |   fatal_precision |   fatal_recall |   fatal_f1 | undefined_metrics                                                        |   inference_seconds |   training_seconds |
|:-----|:---------------|:--------------------|-----------:|--------------------:|------------------:|---------------:|-----------:|--------------:|-------:|--------:|--------------------------:|-----------:|------------------:|---------------:|-----------:|:-------------------------------------------------------------------------|--------------------:|-------------------:|
| B5   | class_weighted | xgboost             |     0.7570 |              0.5148 |            0.4435 |         0.5148 |     0.4642 |        0.7752 | 0.2309 |  0.7265 |                    0.4333 |     0.6120 |            0.1296 |         0.3043 |     0.1818 |                                                                          |              0.0767 |             1.2861 |
| B6   | class_weighted | lightgbm            |     0.7630 |              0.4669 |            0.4465 |         0.4669 |     0.4541 |        0.7753 | 0.2065 |  0.7195 |                    0.4420 |     0.5533 |            0.1600 |         0.1739 |     0.1667 |                                                                          |              0.1083 |             0.9547 |
| B8   | class_weighted | mlp                 |     0.6899 |              0.4170 |            0.3938 |         0.4170 |     0.3932 |        0.7232 | 0.1364 |  0.6605 |                    0.4015 |     0.6612 |            0.0833 |         0.0870 |     0.0851 |                                                                          |              0.0584 |            28.1948 |
| B7   | class_weighted | catboost            |     0.6867 |              0.4834 |            0.4071 |         0.4834 |     0.4180 |        0.7249 | 0.1723 |  0.7078 |                    0.4067 |     0.7412 |            0.0909 |         0.2609 |     0.1348 |                                                                          |              0.0768 |            31.7353 |
| B3   | class_weighted | random_forest       |     0.8528 |              0.3726 |            0.6852 |         0.3726 |     0.3812 |        0.7993 | 0.2040 |  0.7126 |                    0.4587 |     0.5925 |            0.5000 |         0.0435 |     0.0800 |                                                                          |              0.1438 |             0.8468 |
| B6   | standard       | lightgbm            |     0.8501 |              0.3530 |            0.4946 |         0.3530 |     0.3455 |        0.7939 | 0.1716 |  0.7051 |                    0.4250 |     0.4545 |            0.0000 |         0.0000 |     0.0000 |                                                                          |              0.1093 |             1.0239 |
| B4   | class_weighted | svm                 |     0.6542 |              0.4960 |            0.3978 |         0.4960 |     0.4049 |        0.7008 | 0.1448 |  0.6749 |                    0.4016 |     0.4529 |            0.0899 |         0.3478 |     0.1429 |                                                                          |              2.1725 |            31.7032 |
| B8   | standard       | mlp                 |     0.8404 |              0.3698 |            0.5053 |         0.3698 |     0.3771 |        0.7933 | 0.1374 |  0.6746 |                    0.4048 |     0.5480 |            0.2500 |         0.0435 |     0.0741 |                                                                          |              0.0569 |            27.3651 |
| B2   | class_weighted | decision_tree       |     0.5189 |              0.4675 |            0.3572 |         0.4675 |     0.3248 |        0.5975 | 0.0551 |  0.5987 |                    0.3617 |     2.1360 |            0.0420 |         0.4783 |     0.0772 |                                                                          |              0.0536 |             0.2982 |
| B5   | standard       | xgboost             |     0.8490 |              0.3484 |            0.4904 |         0.3484 |     0.3367 |        0.7897 | 0.1483 |  0.7249 |                    0.4345 |     0.4345 |            0.0000 |         0.0000 |     0.0000 |                                                                          |              0.0745 |             1.4287 |
| B2   | standard       | decision_tree       |     0.8377 |              0.3545 |            0.4108 |         0.3545 |     0.3513 |        0.7911 | 0.1262 |  0.6168 |                    0.3760 |     0.8814 |            0.0000 |         0.0000 |     0.0000 |                                                                          |              0.0555 |             1.3570 |
| B7   | standard       | catboost            |     0.8474 |              0.3382 |            0.5492 |         0.3382 |     0.3157 |        0.7800 | 0.0934 |  0.6988 |                    0.4068 |     0.4440 |            0.0000 |         0.0000 |     0.0000 | Fatal Injury precision                                                   |              0.0772 |            52.0497 |
| B3   | standard       | random_forest       |     0.8469 |              0.3359 |            0.6156 |         0.3359 |     0.3107 |        0.7777 | 0.0771 |  0.7117 |                    0.4295 |     0.4413 |            0.0000 |         0.0000 |     0.0000 | Fatal Injury precision                                                   |              0.1461 |             2.1942 |
| B0   | standard       | dummy               |     0.8458 |              0.3333 |            0.2819 |         0.3333 |     0.3055 |        0.7751 | 0.0000 |  0.5000 |                    0.3333 |     5.5587 |            0.0000 |         0.0000 |     0.0000 | Serious Injury precision, Fatal Injury precision, MCC (zero denominator) |              0.0503 |             0.2521 |
| B4   | standard       | svm                 |     0.8458 |              0.3333 |            0.2819 |         0.3333 |     0.3055 |        0.7751 | 0.0000 |  0.6574 |                    0.3946 |     0.4530 |            0.0000 |         0.0000 |     0.0000 | Serious Injury precision, Fatal Injury precision, MCC (zero denominator) |              1.1895 |            20.4024 |
| B1   | standard       | logistic_regression |     0.8463 |              0.3346 |            0.6154 |         0.3346 |     0.3081 |        0.7764 | 0.0545 |  0.6271 |                    0.3718 |     0.4680 |            0.0000 |         0.0000 |     0.0000 | Fatal Injury precision                                                   |              0.0529 |             0.7244 |
| B1   | class_weighted | logistic_regression |     0.4665 |              0.4341 |            0.3580 |         0.4341 |     0.3006 |        0.5633 | 0.0628 |  0.6001 |                    0.3563 |     0.9908 |            0.0231 |         0.4783 |     0.0441 |                                                                          |              0.0902 |             1.0724 |

## Test class-wise performance

| id   | model               | experiment     | severity       |   precision |   recall |     f1 |   support |   predicted_count | undefined_metrics   |
|:-----|:--------------------|:---------------|:---------------|------------:|---------:|-------:|----------:|------------------:|:--------------------|
| B0   | dummy               | standard       | Slight Injury  |      0.8458 |   1.0000 | 0.9164 |      1563 |              1848 |                     |
| B0   | dummy               | standard       | Serious Injury |      0.0000 |   0.0000 | 0.0000 |       262 |                 0 | precision           |
| B0   | dummy               | standard       | Fatal Injury   |      0.0000 |   0.0000 | 0.0000 |        23 |                 0 | precision           |
| B1   | logistic_regression | standard       | Slight Injury  |      0.8462 |   1.0000 | 0.9167 |      1563 |              1847 |                     |
| B1   | logistic_regression | standard       | Serious Injury |      1.0000 |   0.0038 | 0.0076 |       262 |                 1 |                     |
| B1   | logistic_regression | standard       | Fatal Injury   |      0.0000 |   0.0000 | 0.0000 |        23 |                 0 | precision           |
| B1   | logistic_regression | class_weighted | Slight Injury  |      0.8750 |   0.4882 | 0.6267 |      1563 |               872 |                     |
| B1   | logistic_regression | class_weighted | Serious Injury |      0.1760 |   0.3359 | 0.2310 |       262 |               500 |                     |
| B1   | logistic_regression | class_weighted | Fatal Injury   |      0.0231 |   0.4783 | 0.0441 |        23 |               476 |                     |
| B2   | decision_tree       | standard       | Slight Injury  |      0.8553 |   0.9757 | 0.9115 |      1563 |              1783 |                     |
| B2   | decision_tree       | standard       | Serious Injury |      0.3770 |   0.0878 | 0.1424 |       262 |                61 |                     |
| B2   | decision_tree       | standard       | Fatal Injury   |      0.0000 |   0.0000 | 0.0000 |        23 |                 4 |                     |
| B2   | decision_tree       | class_weighted | Slight Injury  |      0.8644 |   0.5425 | 0.6667 |      1563 |               981 |                     |
| B2   | decision_tree       | class_weighted | Serious Injury |      0.1653 |   0.3817 | 0.2307 |       262 |               605 |                     |
| B2   | decision_tree       | class_weighted | Fatal Injury   |      0.0420 |   0.4783 | 0.0772 |        23 |               262 |                     |
| B3   | random_forest       | standard       | Slight Injury  |      0.8467 |   1.0000 | 0.9170 |      1563 |              1846 |                     |
| B3   | random_forest       | standard       | Serious Injury |      1.0000 |   0.0076 | 0.0152 |       262 |                 2 |                     |
| B3   | random_forest       | standard       | Fatal Injury   |      0.0000 |   0.0000 | 0.0000 |        23 |                 0 | precision           |
| B3   | random_forest       | class_weighted | Slight Injury  |      0.8557 |   0.9942 | 0.9198 |      1563 |              1816 |                     |
| B3   | random_forest       | class_weighted | Serious Injury |      0.7000 |   0.0802 | 0.1438 |       262 |                30 |                     |
| B3   | random_forest       | class_weighted | Fatal Injury   |      0.5000 |   0.0435 | 0.0800 |        23 |                 2 |                     |
| B4   | svm                 | standard       | Slight Injury  |      0.8458 |   1.0000 | 0.9164 |      1563 |              1848 |                     |
| B4   | svm                 | standard       | Serious Injury |      0.0000 |   0.0000 | 0.0000 |       262 |                 0 | precision           |
| B4   | svm                 | standard       | Fatal Injury   |      0.0000 |   0.0000 | 0.0000 |        23 |                 0 | precision           |
| B4   | svm                 | class_weighted | Slight Injury  |      0.8835 |   0.6935 | 0.7771 |      1563 |              1227 |                     |
| B4   | svm                 | class_weighted | Serious Injury |      0.2199 |   0.4466 | 0.2947 |       262 |               532 |                     |
| B4   | svm                 | class_weighted | Fatal Injury   |      0.0899 |   0.3478 | 0.1429 |        23 |                89 |                     |
| B5   | xgboost             | standard       | Slight Injury  |      0.8521 |   0.9955 | 0.9183 |      1563 |              1826 |                     |
| B5   | xgboost             | standard       | Serious Injury |      0.6190 |   0.0496 | 0.0919 |       262 |                21 |                     |
| B5   | xgboost             | standard       | Fatal Injury   |      0.0000 |   0.0000 | 0.0000 |        23 |                 1 |                     |
| B5   | xgboost             | class_weighted | Slight Injury  |      0.8909 |   0.8202 | 0.8541 |      1563 |              1439 |                     |
| B5   | xgboost             | class_weighted | Serious Injury |      0.3099 |   0.4198 | 0.3566 |       262 |               355 |                     |
| B5   | xgboost             | class_weighted | Fatal Injury   |      0.1296 |   0.3043 | 0.1818 |        23 |                54 |                     |
| B6   | lightgbm            | standard       | Slight Injury  |      0.8543 |   0.9942 | 0.9190 |      1563 |              1819 |                     |
| B6   | lightgbm            | standard       | Serious Injury |      0.6296 |   0.0649 | 0.1176 |       262 |                27 |                     |
| B6   | lightgbm            | standard       | Fatal Injury   |      0.0000 |   0.0000 | 0.0000 |        23 |                 2 |                     |
| B6   | lightgbm            | class_weighted | Slight Injury  |      0.8828 |   0.8337 | 0.8575 |      1563 |              1476 |                     |
| B6   | lightgbm            | class_weighted | Serious Injury |      0.2968 |   0.3931 | 0.3383 |       262 |               347 |                     |
| B6   | lightgbm            | class_weighted | Fatal Injury   |      0.1600 |   0.1739 | 0.1667 |        23 |                25 |                     |
| B7   | catboost            | standard       | Slight Injury  |      0.8475 |   0.9994 | 0.9172 |      1563 |              1843 |                     |
| B7   | catboost            | standard       | Serious Injury |      0.8000 |   0.0153 | 0.0300 |       262 |                 5 |                     |
| B7   | catboost            | standard       | Fatal Injury   |      0.0000 |   0.0000 | 0.0000 |        23 |                 0 | precision           |
| B7   | catboost            | class_weighted | Slight Injury  |      0.8874 |   0.7313 | 0.8018 |      1563 |              1288 |                     |
| B7   | catboost            | class_weighted | Serious Injury |      0.2429 |   0.4580 | 0.3175 |       262 |               494 |                     |
| B7   | catboost            | class_weighted | Fatal Injury   |      0.0909 |   0.2609 | 0.1348 |        23 |                66 |                     |
| B8   | mlp                 | standard       | Slight Injury  |      0.8551 |   0.9782 | 0.9126 |      1563 |              1788 |                     |
| B8   | mlp                 | standard       | Serious Injury |      0.4107 |   0.0878 | 0.1447 |       262 |                56 |                     |
| B8   | mlp                 | standard       | Fatal Injury   |      0.2500 |   0.0435 | 0.0741 |        23 |                 4 |                     |
| B8   | mlp                 | class_weighted | Slight Injury  |      0.8777 |   0.7441 | 0.8054 |      1563 |              1325 |                     |
| B8   | mlp                 | class_weighted | Serious Injury |      0.2204 |   0.4198 | 0.2891 |       262 |               499 |                     |
| B8   | mlp                 | class_weighted | Fatal Injury   |      0.0833 |   0.0870 | 0.0851 |        23 |                24 |                     |

Undefined class precision, recall and F1 use zero for aggregation and carry explicit flags. MCC with zero denominator is recorded as zero and flagged. Probability ranking metrics with absent classes are undefined. Balanced accuracy and macro recall coincide when all classes are observed.

## Key findings

Validation selected B5 xgboost (class_weighted) with macro F1 0.4723. Its held-out macro F1 was 0.4642, balanced accuracy 0.5148, and fatal injury recall 0.3043. Ties are resolved by balanced accuracy, then fatal recall, then stable model/experiment order.

Paired validation changes from standard to weighted:

| id   |   macro_f1 |   balanced_accuracy |   fatal_recall |
|:-----|-----------:|--------------------:|---------------:|
| B5   |    +0.1336 |             +0.1640 |        +0.3333 |
| B6   |    +0.0515 |             +0.0790 |        +0.1250 |
| B8   |    +0.0554 |             +0.0811 |        +0.1667 |
| B7   |    +0.1033 |             +0.1556 |        +0.3333 |
| B3   |    +0.1052 |             +0.0557 |        +0.1250 |
| B4   |    +0.0992 |             +0.1681 |        +0.3750 |
| B2   |    +0.0156 |             +0.1653 |        +0.5417 |
| B1   |    -0.0127 |             +0.1038 |        +0.5000 |

## Limitations and future evaluation

A single-city retrospective dataset and limited fatal examples constrain transferability and precision. Availability of driver interview and collision details is assumed at first assessment when obtainable. Calendar dates and unique incident identifiers are absent, limiting temporal and incident-level validation. Future work can test geographic and temporal generalization and evaluate probability calibration.

Runtime is hardware-dependent. CUDA training uses seeded PyTorch and requests deterministic algorithms with warnings for unsupported operations. Saved MLP inference runs on CPU. GPU and CPU results can vary.

## Software

python 3.11.18, platform Windows-10-10.0.26300-SP0, scikit-learn 1.6.1, numpy 2.2.6, pandas 2.2.3, torch 2.7.1+cpu, xgboost 3.0.2, lightgbm 4.6.0, catboost 1.2.8

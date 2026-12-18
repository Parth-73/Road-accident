# Addis Ababa road accident dataset

12,316 records and 32 columns from manually recorded 2017–2020 Addis Ababa sub-city police data. 0 exact duplicate rows.

Distribution: Slight Injury 10,415, Serious Injury 1,743, Fatal Injury 158. Majority/minority ratio: 65.92:1. The raw label ‘Fatal injury’ is standardized to ‘Fatal Injury’.

SHA-256: `975716a9e7014e5f49eaca3cf7ba282f3fa7a36db3a30fca79d7cb42e06df053`. CC BY 4.0 as listed by the original publication; GitHub mirror has no separate license file. [GitHub source](https://github.com/Picklerick9899/Road-Traffic-Severity-Prediction) · [Original publication by Tarikwa Tesfa Bedane](https://doi.org/10.17632/xytv86278f.2).

## Quality and column inventory

| feature                     | dtype   |   unique_count |   missing |   missing_pct |   placeholder_count |   explicit_unknown_count |
|:----------------------------|:--------|---------------:|----------:|--------------:|--------------------:|-------------------------:|
| Time                        | object  |           1074 |         0 |       0       |                   0 |                        0 |
| Day_of_week                 | object  |              7 |         0 |       0       |                   0 |                        0 |
| Age_band_of_driver          | object  |              5 |         0 |       0       |                   0 |                     1548 |
| Sex_of_driver               | object  |              3 |         0 |       0       |                   0 |                      178 |
| Educational_level           | object  |              7 |       741 |       6.01656 |                   0 |                      100 |
| Vehicle_driver_relation     | object  |              4 |       579 |       4.7012  |                   0 |                       14 |
| Driving_experience          | object  |              7 |       829 |       6.73108 |                   0 |                       33 |
| Type_of_vehicle             | object  |             17 |       950 |       7.71354 |                   0 |                        0 |
| Owner_of_vehicle            | object  |              4 |       482 |       3.91361 |                   0 |                        0 |
| Service_year_of_vehicle     | object  |              6 |      3928 |      31.8935  |                   0 |                     2883 |
| Defect_of_vehicle           | object  |              3 |      4427 |      35.9451  |                   0 |                        0 |
| Area_accident_occured       | object  |             14 |       239 |       1.94057 |                   0 |                       22 |
| Lanes_or_Medians            | object  |              7 |       385 |       3.12601 |                   0 |                       57 |
| Road_allignment             | object  |              9 |       142 |       1.15297 |                   0 |                        0 |
| Types_of_Junction           | object  |              8 |       887 |       7.20201 |                   0 |                      191 |
| Road_surface_type           | object  |              5 |       172 |       1.39656 |                   0 |                        0 |
| Road_surface_conditions     | object  |              4 |         0 |       0       |                   0 |                        0 |
| Light_conditions            | object  |              4 |         0 |       0       |                   0 |                        0 |
| Weather_conditions          | object  |              9 |         0 |       0       |                   0 |                      292 |
| Type_of_collision           | object  |             10 |       155 |       1.25853 |                   0 |                       14 |
| Number_of_vehicles_involved | int64   |              6 |         0 |       0       |                   0 |                        0 |
| Number_of_casualties        | int64   |              8 |         0 |       0       |                   0 |                        0 |
| Vehicle_movement            | object  |             13 |       308 |       2.50081 |                   0 |                       88 |
| Casualty_class              | object  |              4 |         0 |       0       |                4443 |                        0 |
| Sex_of_casualty             | object  |              3 |         0 |       0       |                4443 |                        0 |
| Age_band_of_casualty        | object  |              6 |         0 |       0       |                4443 |                        0 |
| Casualty_severity           | object  |              4 |         0 |       0       |                4443 |                        0 |
| Work_of_casuality           | object  |              7 |      3198 |      25.9662  |                   0 |                       19 |
| Fitness_of_casuality        | object  |              5 |      2635 |      21.3949  |                   0 |                        0 |
| Pedestrian_movement         | object  |              9 |         0 |       0       |                   0 |                        0 |
| Cause_of_accident           | object  |             20 |         0 |       0       |                   0 |                       25 |
| Accident_severity           | object  |              3 |         0 |       0       |                   0 |                        0 |

## Descriptive associations

Highest full-source mutual information features (nats): Number_of_vehicles_involved 0.0116, Number_of_casualties 0.0070, hour 0.0066, Types_of_Junction 0.0026, Age_band_of_driver 0.0025. This analysis includes fields later excluded by the leakage audit. Chi-square output includes the fraction of expected cells below five because sparse cells limit asymptotic interpretation. Pearson uses recorded counts and clock hour; Spearman additionally includes ordered bands and omits unranked categories pairwise. Source-wide statistics are descriptive and never used for model selection.

[Data dictionary](data_dictionary.csv) · [EDA tables](../results/metrics/eda/) · [EDA plots](../results/figures/eda/)

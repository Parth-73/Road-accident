# Preprocessing and splits

Removed 0 exact duplicates before splitting. Used seed 42 and a stratified 70/15/15 protocol.

Invalid observed timestamps treated as missing (full raw dataset): 0. Missing or invalid vehicle counts in this run: 0.

Normalized case and whitespace and converted configured placeholders to missing. Explicit unknowns and No Licence are preserved as nominal categories or status flags. Vehicle service bands use a common year suffix. CatBoost receives the cleaned categories as native strings with a dedicated missing token.

Numeric medians, scaling and nominal vocabularies are fitted on the training partition or CV fold only. Hour is expressed as an integer and sine/cosine coordinates. Dayparts are morning 06–11, afternoon 12–16, evening 17–20 and night 21–05. Saturday and Sunday are weekends.

| feature                        | treatment                                                       | missing_after_cleaning   |
|:-------------------------------|:----------------------------------------------------------------|:-------------------------|
| Defect_of_vehicle              | Excluded from model input                                       |                          |
| Number_of_casualties           | Excluded from model input                                       |                          |
| Vehicle_movement               | Excluded from model input                                       |                          |
| Casualty_class                 | Excluded from model input                                       |                          |
| Sex_of_casualty                | Excluded from model input                                       |                          |
| Age_band_of_casualty           | Excluded from model input                                       |                          |
| Casualty_severity              | Excluded from model input                                       |                          |
| Work_of_casuality              | Excluded from model input                                       |                          |
| Fitness_of_casuality           | Excluded from model input                                       |                          |
| Pedestrian_movement            | Excluded from model input                                       |                          |
| Cause_of_accident              | Excluded from model input                                       |                          |
| Accident_severity              | Excluded from model input                                       |                          |
| Day_of_week                    | Dedicated missing token, one-hot with unseen categories ignored | 0.0                      |
| Age_band_of_driver             | Ordered bands, missing -2, other/unseen -1                      | 0.0                      |
| Sex_of_driver                  | Dedicated missing token, one-hot with unseen categories ignored | 0.0                      |
| Educational_level              | Ordered bands, missing -2, other/unseen -1                      | 741.0                    |
| Vehicle_driver_relation        | Dedicated missing token, one-hot with unseen categories ignored | 579.0                    |
| Driving_experience             | Ordered bands, missing -2, other/unseen -1                      | 829.0                    |
| Type_of_vehicle                | Dedicated missing token, one-hot with unseen categories ignored | 950.0                    |
| Owner_of_vehicle               | Dedicated missing token, one-hot with unseen categories ignored | 482.0                    |
| Service_year_of_vehicle        | Ordered bands, missing -2, other/unseen -1                      | 3928.0                   |
| Area_accident_occured          | Dedicated missing token, one-hot with unseen categories ignored | 239.0                    |
| Lanes_or_Medians               | Dedicated missing token, one-hot with unseen categories ignored | 385.0                    |
| Road_allignment                | Dedicated missing token, one-hot with unseen categories ignored | 142.0                    |
| Types_of_Junction              | Dedicated missing token, one-hot with unseen categories ignored | 887.0                    |
| Road_surface_type              | Dedicated missing token, one-hot with unseen categories ignored | 172.0                    |
| Road_surface_conditions        | Dedicated missing token, one-hot with unseen categories ignored | 0.0                      |
| Light_conditions               | Dedicated missing token, one-hot with unseen categories ignored | 0.0                      |
| Weather_conditions             | Dedicated missing token, one-hot with unseen categories ignored | 0.0                      |
| Type_of_collision              | Dedicated missing token, one-hot with unseen categories ignored | 155.0                    |
| Number_of_vehicles_involved    | Median, then standard scaling for B1/B4/B8                      | 0.0                      |
| Age_band_of_driver_status      | Dedicated missing token, one-hot with unseen categories ignored | 0.0                      |
| Driving_experience_status      | Dedicated missing token, one-hot with unseen categories ignored | 0.0                      |
| Service_year_of_vehicle_status | Dedicated missing token, one-hot with unseen categories ignored | 0.0                      |
| Educational_level_status       | Dedicated missing token, one-hot with unseen categories ignored | 0.0                      |
| hour                           | Median, then standard scaling for B1/B4/B8                      | 0.0                      |
| daypart                        | Dedicated missing token, one-hot with unseen categories ignored | 0.0                      |
| hour_sin                       | Median, then standard scaling for B1/B4/B8                      | 0.0                      |
| hour_cos                       | Median, then standard scaling for B1/B4/B8                      | 0.0                      |
| weekend                        | Median, then standard scaling for B1/B4/B8                      | 0.0                      |
| Time                           | Parsed then replaced by temporal features                       |                          |

|                |   train |   validation |   test |
|:---------------|--------:|-------------:|-------:|
| Slight Injury  |    7290 |         1562 |   1563 |
| Serious Injury |    1220 |          261 |    262 |
| Fatal Injury   |     111 |           24 |     23 |

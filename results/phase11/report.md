# Phase 11 external validation

Great Britain STATS19 2024 collision-level open data from the UK Department for Transport under the Open Government Licence. [Dataset, coding guide and notes](https://www.gov.uk/government/statistical-data-sets/road-safety-open-data). [Licence listing](https://findtransportdata.dft.gov.uk/dataset/road-safety-data).

Harmonized collision-level slight/serious/fatal labels (STATS19 codes 3/2/1). This is a label alignment, with unresolved differences in reporting thresholds, injury-based coding and crash ascertainment. Adjusted severity, casualties, injury fields and jurisdiction identifiers were excluded. Shared inputs are weekday, cyclic clock hour, involved vehicle count, coarse weather, light and road surface. Unknown codes become missing. Wind and cloud are collapsed where precipitation is absent, lit/unlit darkness is coarsened and ice has no reliable RTA match. Driver, vehicle-type, area, traffic and road geometry labels were excluded because their definitions or granularity differ. G6 upweights limited British training records. G1/G4/G5-RTA use original RTA validation; British comparisons use a fixed STATS19 holdout. These are separately fitted shared-feature models, not external evaluations of the full-schema final model.

Source SHA-256: `32a78f4662e309160f37b1ea2b82017e85e07b62a022d680da7140e88706a17c`. Split class counts (slight/serious/fatal): {'rta_train': [7290, 1220, 111], 'rta_validation': [1562, 261, 24], 'uk_train': [13529, 4203, 268], 'uk_holdout': [15172, 4714, 300]}.

| key                          | destination    |   train_size |   test_size |   macro_f1 |   balanced_accuracy |   fatal_precision |   fatal_recall |   fatal_support |
|:-----------------------------|:---------------|-------------:|------------:|-----------:|--------------------:|------------------:|---------------:|----------------:|
| G1_rta_within                | RTA validation |         8621 |        1847 |     0.4346 |              0.6727 |            0.1098 |         0.7917 |              24 |
| G2_uk_within                 | STATS19 test   |        18000 |       20186 |     0.3293 |              0.3613 |            0.0171 |         0.1733 |             300 |
| G3_rta_to_uk                 | STATS19 test   |         8621 |       20186 |     0.3237 |              0.3415 |            0.0128 |         0.0700 |             300 |
| G4_uk_to_rta                 | RTA validation |        18000 |        1847 |     0.3144 |              0.3316 |            0.0073 |         0.0833 |              24 |
| G5_pooled_uk                 | STATS19 test   |        26621 |       20186 |     0.3219 |              0.3602 |            0.0176 |         0.2033 |             300 |
| G5_pooled_rta                | RTA validation |        26621 |        1847 |     0.3914 |              0.6007 |            0.0662 |         0.7500 |              24 |
| G6_limited_target_adaptation | STATS19 test   |        10121 |       20186 |     0.3114 |              0.3335 |            0.0108 |         0.0733 |             300 |

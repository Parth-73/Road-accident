# Phase 11 external validation

Great Britain STATS19 2024 collision-level open data from the UK Department for Transport under the Open Government Licence. [Dataset, coding guide and notes](https://www.gov.uk/government/statistical-data-sets/road-safety-open-data). [Licence listing](https://findtransportdata.dft.gov.uk/dataset/road-safety-data).

Harmonized collision-level slight/serious/fatal labels (STATS19 codes 3/2/1). This is a label alignment, with unresolved differences in reporting thresholds, injury-based coding and crash ascertainment. Adjusted severity, casualties, injury fields and jurisdiction identifiers were excluded. Shared inputs are weekday, cyclic clock hour, involved vehicle count, coarse weather, light and road surface. Unknown codes become missing. Wind and cloud are collapsed where precipitation is absent, lit/unlit darkness is coarsened and ice has no reliable RTA match. Driver, vehicle-type, area, traffic and road geometry labels were excluded because their definitions or granularity differ. G6 upweights limited British training records. G1/G4/G5-RTA use original RTA validation; British comparisons use a fixed STATS19 holdout. These are separately fitted shared-feature models, not external evaluations of the full-schema final model.

Source SHA-256: `32a78f4662e309160f37b1ea2b82017e85e07b62a022d680da7140e88706a17c`. Split class counts (slight/serious/fatal): {'rta_train': [888, 149, 13], 'rta_validation': [190, 32, 3], 'uk_train': [902, 280, 18], 'uk_holdout': [902, 280, 18]}.

| key                          | destination    |   train_size |   test_size |   macro_f1 |   balanced_accuracy |   fatal_precision |   fatal_recall |   fatal_support |
|:-----------------------------|:---------------|-------------:|------------:|-----------:|--------------------:|------------------:|---------------:|----------------:|
| G1_rta_within                | RTA validation |         1050 |         225 |     0.3227 |              0.4221 |            0.0357 |         0.3333 |               3 |
| G2_uk_within                 | STATS19 test   |         1200 |        1200 |     0.3065 |              0.3199 |            0.0066 |         0.0556 |              18 |
| G3_rta_to_uk                 | STATS19 test   |         1050 |        1200 |     0.3194 |              0.3572 |            0.0190 |         0.1111 |              18 |
| G4_uk_to_rta                 | RTA validation |         1200 |         225 |     0.2668 |              0.2569 |            0.0000 |         0.0000 |               3 |
| G5_pooled_uk                 | STATS19 test   |         2250 |        1200 |     0.3093 |              0.3259 |            0.0061 |         0.0556 |              18 |
| G5_pooled_rta                | RTA validation |         2250 |         225 |     0.3560 |              0.5523 |            0.0417 |         0.6667 |               3 |
| G6_limited_target_adaptation | STATS19 test   |         1350 |        1200 |     0.3073 |              0.3447 |            0.0167 |         0.1111 |              18 |

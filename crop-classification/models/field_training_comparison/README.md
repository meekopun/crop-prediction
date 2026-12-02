# Improving field-level crop decisions

## Lethbridge training coverage

The original 423 AAFC-labeled fields met a 70% dominance threshold. The expanded sample adds 144 distinct field IDs from the older training table, using the same polygon satellite export. Among the 319 IDs in both label tables, all crop labels agree. The added table lacks a whole-parcel purity measurement.

The comparison predicts every one of the 567 fields once in five outer folds grouped by township (47 townships). Both training populations share the same test fields. The original training arm uses only the original fields outside the test townships. The expanded arm also uses the additional fields outside those townships. Both use the previous model families, with binary LightGBM for peas and the shared ensemble for the other crops. Within each training fold four township folds select the score cutoffs. The model families were previously selected using the original 2024 dataset, so this is a retrospective comparison.

| Training fields and decision rule | Correct binary decisions / 3,402 | True crop detected / 567 | False positives |
|---|---:|---:|---:|
| Original fields, accuracy cutoffs | 3,187 | 431 | 79 |
| Expanded fields, accuracy cutoffs | 3,223 | 457 | 69 |
| Expanded fields, positive-class F1 cutoffs | 3,213 | 475 | 97 |

The accuracy rule tests cutoffs from 0.35 to 0.65 in steps of 0.05 and keeps the existing 0.5 rule for peas. The F1 comparison also tests 0.25 and 0.30 and tunes peas. Each crop has its own cutoff. The saved candidate uses accuracy cutoffs from out-of-fold scores and fits the estimators on all 567 fields. Its 144 additional fields now contribute to development.

## Transfer to Beaverlodge

The independent comparison uses four binary targets (barley, wheat, canola and field peas), whole-parcel satellite measurements, and harvest records from 2020 through 2025. Records qualify if the reported harvested area covers 70% through 100% of the mapped acreage and the parcels are unambiguous within that season. This gives 69 field-years on 19 distinct field footprints. Unmasked measurements use the same monthly optical and radar signals as the Lethbridge inputs. Crop-specific masks would use the answer to select pixels. Other harvested crops, including oats and fescue, supply negative examples.

| Model | Correct binary decisions / 276 | Barley detected / 13 | Wheat false positives | Canola detected / 18 | Peas detected / 7 |
|---|---:|---:|---:|---:|---:|
| Original | 237 | 0 | 22 | 16 | 7 |
| Expanded | 227 | 0 | 28 | 18 | 5 |

## Earlier local harvest labels

An exploratory local model uses June through September whole-parcel NDVI, NDRE, NDYI, SWIR ratio and VV minus VH. For each crop it fits median imputation, standardization and balanced logistic regression (C = 0.1, cutoff 0.5). For each test field-year, training uses earlier years only and excludes every parcel intersecting the test field's parcel ID set. The 2022–2025 test contains 50 field-years. The 2025 subset contains 14. This experiment followed inspection of the farm transfer errors and needs prospective confirmation.

Across 2022–2025 the local model detected 7 of 10 barley field-years and produced 15 barley false positives. The original model detected zero with zero barley false positives. Across all four crops the original scored 170/200 and the local model 164/200. In 2025 alone the local model detected 6/6 barley field-years with one barley false positive. Small samples and repeated farm footprints limit extrapolation.

For Lethbridge the expanded model merits an independent season test. For Beaverlodge the next training priority is harvest-confirmed barley, wheat and oats with boundaries matching the harvested crop. Set the acceptable false-positive rate for each crop before choosing its cutoff. Keep a later season outside model selection.

## Outputs

- `metrics.csv` and `held_out_comparison.csv` contain the paired township results.
- `expanded_model.joblib` is the candidate for use with `scripts/06_predict.py`.
- `harvest_metrics.csv` and `harvest_decisions.csv` contain the independent farm comparison.
- `local_forward_decisions.csv` contains the earlier-year local model predictions.

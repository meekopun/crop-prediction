# Frozen classifier tests

Both experiments score bundles from the `crop-binary-baseline-2026-12-02` tag.
They use the saved model weights, monthly feature schema and decision cutoffs.

## Lethbridge 2025

We evaluated the same 567 parcels used in 2024 development. Earth Engine
supplied April–October 2025 Sentinel-2 and Sentinel-1 polygon means and a
separate 30 m AAFC inventory histogram. The reference crop is the most
frequent nonzero inventory code, using the training code-to-crop mapping.
Oats and other inventory classes count as negatives for the six model
outputs. Two parcels had no valid inventory label. This measures transfer
across seasons at known locations and agreement with the inventory map.

| 2025 result across 565 labeled parcels | Original | Expanded |
|---|---:|---:|
| Correct binary decisions / 3,390 | 3,085 (91.0%) | 3,032 (89.4%) |
| True crops detected / 481 supported positives | 311 | 336 |
| False positives | 135 | 213 |
| Barley detected / 132 | 35 | 62 |
| False barley calls | 24 | 62 |
| False wheat calls | 90 | 134 |
| Accuracy on 402 parcels with at least 70% dominance | 92.0% | 90.9% |

The expanded model's accuracy was 1.56 percentage points lower. Resampling
the 47 townships in pairs across models gave a 95% bootstrap interval of
−2.98 to −0.33 points (10,000 resamples, seed 42). This interval describes
spatial variation within 2025. AAFC's pasture/forages code supplies the alfalfa proxy.
The published [2025 Annual Crop Inventory](https://agriculture.canada.ca/imagery-images/rest/services/annual_crop_inventory/2025/ImageServer)
describes its satellite and ground-reference sources.

From `crop-classification/`, reproduce with the two local training label
tables, `data/training_sample.geojson`, and an authenticated Earth Engine project:

```bash
.venv/bin/python scripts/evaluate_inventory_season.py --year 2025 --out data/season_check_2025
```

## Beaverlodge footprint test

The harvest registry supplies crop, season, acreage and legal parcels. The
public field layer supplies polygons delineated from imagery in 2023. It
does not certify the planted boundary or crop in any individual farm record.
[AAFC / OneSoil dataset](https://open.canada.ca/data/en/dataset/b3dba669-6611-4cb1-b4be-6c317b9908ad)

The comparison starts with harvest records covering 70–100% of their legal
parcel area and excludes parcel-years shared by multiple records. For each
eligible record, intersect the detected fields with its legal footprint in
an equal-area projection. Keep a pair only if exactly one intersection is
within 20% of the harvested acreage. Crop names, inventory classes and
model scores play no part in selecting the geometry.

Re-extract the same monthly optical and radar features for the whole
footprint and the candidate intersection. Compare the expanded model on both
geometries against the recorded barley, wheat, canola and pea labels. The
2023-only result uses a boundary map from the same year. Applying the 2023
outlines to other seasons is an exploratory sensitivity test.

Of 69 eligible field-years, 46 had one matching outline and 23 had none.
The 46 matches cover 12 distinct legal field footprints. Across the four
crop questions the expanded model answered 153/184 correctly using legal
parcels and 154/184 using the candidate outlines. In the nine same-year
matches the counts were 30/36 and 31/36. A faba-bean record accounted for
the net decrease of one false wheat call. All seven matched barley records
and all seven matched oat records still triggered wheat calls on both shapes.
The automatic outlines remain provisional pending dated farm verification.

Download the [Alberta GeoPackage](https://agriculture.canada.ca/atlas/data_donnees/fieldBoundaries/data_donnees/gpkg/ab_oneSoil_field_boundaries_2023.gpkg)
and run from `crop-classification/` using the geospatial environment for
matching and the classifier environment for scoring:

```bash
../crop-yield/.venv/bin/python scripts/match_detected_boundaries.py \
  --gpkg /path/to/ab_oneSoil_field_boundaries_2023.gpkg --out data/outline_check
.venv/bin/python scripts/evaluate_outline_pairs.py --input-dir data/outline_check
```

The local `outlines_for_farm_review.geojson` records each candidate, season,
reported crop and acreage for comparison with dated farm maps or machinery tracks.

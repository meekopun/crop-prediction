# Crop Classification

This project predicts crop type from satellite features. Run commands from
`crop-classification/`; scripts, dependencies, data, and models live directly here.

## What this project does

The repository predicts crop type for Alberta quarter sections from
Sentinel-derived features. The main target classes are:

- alfalfa
- barley
- canola
- corn
- oats
- peas
- wheat

The current study area is Lethbridge County, Alberta. That region is defined
in `scripts/common.py`.

## Main workflows

There are two practical workflows in this repo:

1. Full polygon pipeline
   Uses sampled quarter sections, polygon-aggregated remote sensing features,
   AAFC labels, then trains and applies models.
2. Pixel-level preprocessing and training
   Exports one row per pixel with Sentinel-2, Sentinel-1, precipitation, and
   optional AAFC labels for higher-resolution training.

A third, incomplete batch workflow in [batch_pipeline/](batch_pipeline/README.md)
plans province-wide batches and discovers Sentinel-2 scenes from Copernicus Data
Space, but cannot yet extract training features. It moved here from the yield
project on 2026-10-22.

Use [the pipeline map](docs/PIPELINE_GUIDE.md) for stage/folder roles and
[the runbook](docs/RUNBOOK.md) for the exact commands.

## Is this field a particular crop?

Use one row of polygon-averaged monthly satellite measurements per quarter
section and season. From `crop-classification/`, run:

```bash
.venv/bin/python scripts/06_predict.py --model models/field_binary/model.joblib \
  --features data/sentinel2_features.csv --crop wheat --output data/wheat_decisions.csv
```

`is_wheat` answers whether wheat is the dominant crop. `score_wheat` is the
model score used to make that decision. Omit `--crop` to get separate decisions
for every supported crop. The 2024 model uses April through October imagery.
Its `alfalfa` output uses the AAFC pasture/forages label. The training table
has no oat fields.

To reproduce the model and its field-level comparison with the existing
one-vs-rest LightGBM classifier, choose a new output directory:

```bash
.venv/bin/python scripts/train_field_binary.py \
  --input data/training_table_2024_with_missing.csv --output-dir models/field_binary_rerun
```

Five outer folds hold out whole townships. Within each training fold, four
township folds select a cutoff for each ensemble crop score by counting correct
yes/no decisions. The trainer keeps the baseline for any crop where it matches
or beats the ensemble across the five outer folds. Each field counts once per
crop. The trainer writes the paired comparison to `held_out_decisions.csv` and
`metrics.csv` and refits the deployment models on every labeled field. Step 4
in the runbook explains how to build the local 2024 training table.

The 2024 run used 423 fields from 44 Lethbridge County townships, each with
at least 70% AAFC label purity. The ensemble won for five crops and the
baseline won for peas. After model selection, a separate check used the 144
field IDs found in `data/training_table.csv` but absent from those 423. Their
labels were joined to `data/sentinel2_features.csv` by field ID. This second
table has no label-purity measurements. Both samples cover the same season.

Across the six yes/no decisions per additional field, the selected models
answered 761 of 864 correctly (88.1%), compared with 747 (86.5%) for the
baseline. They identified 33 of 65 wheat fields, 25 of 52 barley fields,
8 of 15 canola fields, 2 of 5 corn fields and 1 of 7 pea fields. The
additional fields included no positive pasture/forages examples. Performance
against other land uses, growing seasons and regions remains unmeasured.

For development planning, read [next steps](docs/NEXT_STEPS.md) and the
[detailed script guide](docs/SCRIPT_GUIDE.md). The [harvest-data assessment](../harvest-data/README.md)
explains how the supplied farm crop records can provide additional reference labels.

## Environment requirements

- Python 3.10+ recommended
- Internet access for:
  - Google Earth Engine authentication and exports
  - AAFC label download endpoint
- A Google Earth Engine enabled Google Cloud project for steps that call GEE

Install dependencies from this project directory:

```bash
pip install -r requirements.txt
```

Use this one dependency file for both the polygon and pixel workflows.

## External setup

### Google Earth Engine

Required for:

- `scripts/02_gee_sentinel_features.py`
- `scripts/02_gee_pixel_samples.py`
- `preprocessing/02_gee_pixel_samples.py`

One-time setup:

```bash
earthengine authenticate
earthengine set_project cropclassification-502620
```

The export scripts use the saved project by default. To override it for one
run, pass `--project ANOTHER_PROJECT_ID`.

### AAFC label download

Required for:

- `scripts/03_download_aafc_labels.py`

This uses a public AAFC endpoint and does not require an account, but it does
require normal outbound network access.

## Directory guide

- [scripts/](scripts/): numbered polygon pipeline, training, prediction, and feature comparison
- [preprocessing/](preprocessing/): pixel sampling/export with resumable progress tracking
- [batch_pipeline/](batch_pipeline/README.md): incomplete province-wide batch workflow with its own config and trainer
- [raw_data/](raw_data/): local province-wide quarter-section source
- [data/](data/): prepared tables and generated features
- [models/](models/): generated model bundles and evaluation outputs
- [docs/RUNBOOK.md](docs/RUNBOOK.md): commands for both workflows
- [docs/FILE_MANIFEST.md](docs/FILE_MANIFEST.md): files needed to transfer the project
- [requirements.txt](requirements.txt): shared dependencies for this project

The similarly named scripts in `scripts/` and `preprocessing/` are distinct
implementations. The pixel workflow adds progress tracking and resolves default
paths relative to this project. Keep the directories together; use the
[preprocessing tutorial](preprocessing/TUTORIAL.md) for that workflow.

`data/training_table.csv` is included in Git. Large raw inputs, pixel exports,
and trained models stay local and must be generated or supplied separately.

## Expanding beyond Lethbridge County

The default study area is the Lethbridge County bounding box configured in
`scripts/common.py` as `STUDY_BBOX`.

To use a different county or a larger region:

1. Update `STUDY_BBOX` in `scripts/common.py`
2. Clear prior outputs in `data/` and `models/` for the old region
3. Re-run the pipeline starting at step 0

If the new area is substantially larger, expect longer extraction and Earth
Engine export times, plus a need to increase the training sample size in step
1.

## December 2 field classifier checkpoint

The [2025 season and farm boundary test](docs/FIELD_SEASON_AND_BOUNDARY_TEST.md)
reports the subsequent comparison of both frozen models.

The tag `crop-binary-baseline-2026-12-02` contains the original and expanded
Lethbridge models and aggregate metrics for the 2024 township and Beaverlodge
comparisons. To open the checkpoint
in a separate directory, run these commands from the repository root:

```bash
git fetch origin tag crop-binary-baseline-2026-12-02
git worktree add --detach ../crop-prediction-baseline crop-binary-baseline-2026-12-02
```

The original bundle is `crop-classification/models/field_binary/model.joblib`.
The expanded bundle is `crop-classification/models/field_training_comparison/expanded_model.joblib`.
Both were saved under Python 3.12 with scikit-learn 1.9.1, LightGBM 4.7.0,
joblib 1.6.0, pandas 3.0.5 and NumPy 2.5.3.

A local archive at `crop-classification/models/private-field-results-2026-12-02.tar.gz`
contains the original per-field predictions and both complete comparison directories. Its SHA-256 is
`2f54dfb7ad9ab526df5880440f39e0d41a8bc6275311135577302260fb31e46e`.

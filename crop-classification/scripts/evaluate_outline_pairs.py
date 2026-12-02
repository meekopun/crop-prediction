"""Evaluate paired farm footprints with the frozen expanded model and harvest labels."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path

import joblib
import pandas as pd

from common import GROWING_SEASON_MONTHS, MONTH_NAMES
from evaluate_inventory_season import initialize, cache_chunk
from train_field_binary import predict_fields


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--project", default="cropclassification-502620")
    args = parser.parse_args()
    directory = args.input_dir
    shapes = json.loads((directory / "candidate_pairs.geojson").read_text())["features"]
    records = pd.read_csv(directory / "candidate_records.csv", dtype={"key": str})
    if records.empty:
        parser.error("No harvest records have a unique candidate outline in this match.")
    bundle = joblib.load("models/field_training_comparison/expanded_model.joblib")
    schema = bundle["monthly_columns"]
    signature = hashlib.sha256(json.dumps([shapes, schema], sort_keys=True).encode()).hexdigest()
    cache = directory / signature[:16]
    cache.mkdir(exist_ok=True)
    results = {}
    with ProcessPoolExecutor(4, initializer=initialize, initargs=(args.project,)) as pool:
        pending = []
        for year in sorted(records.year.unique()):
            polygons = [f for f in shapes if f["properties"]["year"] == year]
            results[year] = []
            for month in GROWING_SEASON_MONTHS:
                path = cache / f"{year}_{month}.csv"
                results[year].append(path)
                if not path.exists():
                    signals = [
                        c.rsplit("_", 1)[0] for c in schema if c.endswith("_" + MONTH_NAMES[month])
                    ]
                    pending.append(
                        pool.submit(cache_chunk, polygons, int(year), month, signals, path)
                    )
        for f in as_completed(pending):
            print("Saved", f.result(), flush=True)
    frames = []
    for year, paths in results.items():
        frames_by_month = [pd.read_csv(p, dtype={"pid": str}).set_index("pid") for p in paths]
        features = pd.concat(frames_by_month, axis=1).copy().reset_index()
        predictions = predict_fields(bundle, features)
        predictions[["key", "geometry"]] = predictions.pid.str.split("_", n=1, expand=True)
        frames.append(
            records.loc[records.year == year].merge(predictions, on="key", validate="one_to_many")
        )
    data = pd.concat(frames, ignore_index=True)
    paired = data.groupby("key").geometry.agg(lambda s: sorted(s) == ["candidate", "quarter"])
    if set(paired.index) != set(records.key) or not paired.all():
        raise ValueError("Expected a candidate and a quarter prediction per record")
    data.to_csv(directory / "paired_predictions.csv", index=False)
    rows = []
    for name, cohort in [("all_years", data), ("boundary_year_2023", data[data.year == 2023])]:
        for geometry, group in cohort.groupby("geometry"):
            for crop in ["barley", "wheat", "canola", "peas"]:
                truth = group.crop.replace({"field_peas": "peas"}).eq(crop)
                decision = group["is_" + crop]
                rows.append(
                    dict(
                        cohort=name,
                        geometry=geometry,
                        crop=crop,
                        fields=len(group),
                        correct=truth.eq(decision).sum(),
                        positives=truth.sum(),
                        detected=(truth & decision).sum(),
                        false_alarms=(~truth & decision).sum(),
                    )
                )
    metrics = pd.DataFrame(rows)
    metrics.to_csv(directory / "metrics.csv", index=False)
    print(metrics.to_string(index=False))


if __name__ == "__main__":
    main()

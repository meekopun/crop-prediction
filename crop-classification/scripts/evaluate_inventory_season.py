"""Compare two frozen field classifiers on AAFC labels and same-season satellite data."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import importlib
import json
from pathlib import Path

import ee
import joblib
import pandas as pd

from common import AAFC_CODE_TO_CROP, GROWING_SEASON_MONTHS, MONTH_NAMES
from train_field_binary import predict_fields

seasonal = importlib.import_module("02_gee_sentinel_features")


def measure(polygons, year, month, signals):
    """Return whole-polygon satellite means, or an inventory histogram when month is zero."""
    features = ee.FeatureCollection(
        [ee.Feature(f["geometry"], {"pid": str(f["properties"]["pid"])}) for f in polygons]
    )
    if month:
        aoi = features.geometry().bounds()
        image = (
            seasonal.monthly_s2_composite(aoi, year, month)
            .addBands(seasonal.monthly_s1_composite(aoi, year, month))
            .select(signals)
        )
        reduced = image.reduceRegions(collection=features, reducer=ee.Reducer.mean(), scale=10)
        cols = ["pid", *signals]
    else:
        image = (
            ee.ImageCollection("AAFC/ACI").filterDate(f"{year}-01-01", f"{year+1}-01-01").first()
        )
        image = ee.Image(image).select("landcover")
        reduced = image.updateMask(image.neq(0)).reduceRegions(
            collection=features,
            reducer=ee.Reducer.frequencyHistogram().unweighted(),
            crs=image.projection(),
            scale=30,
        )
        cols = ["pid", "histogram"]
    rows = reduced.select(cols, retainGeometry=False).getInfo()["features"]
    df = pd.DataFrame([r["properties"] for r in rows]).reindex(columns=cols)
    if month:
        return df.rename(columns={s: f"{s}_{MONTH_NAMES[month]}" for s in signals})

    labels = []
    for value in df.pop("histogram"):
        counts = (
            {int(float(k)): v for k, v in value.items() if v > 0} if isinstance(value, dict) else {}
        )
        if not counts:
            labels.append((None, None, None))
            continue
        code = max(sorted(counts), key=counts.get)
        labels.append(
            (code, AAFC_CODE_TO_CROP.get(code, "other"), counts[code] / sum(counts.values()))
        )
    df[["inventory_code", "crop_label", "label_purity"]] = labels
    return df


def cache_chunk(polygons, year, month, signals, path):
    df = measure(polygons, year, month, signals)
    if sorted(df.pid) != sorted(str(f["properties"]["pid"]) for f in polygons):
        raise ValueError(f"Earth Engine returned different field IDs for {path.name}")
    temp = path.with_suffix(".tmp")
    df.to_csv(temp, index=False)
    temp.replace(path)
    return path.name


def initialize(project):
    ee.Initialize(project=project)


def export_table(polygons, year, schema, directory, project, workers):
    fingerprint = hashlib.sha256(
        json.dumps([polygons, year, schema], sort_keys=True).encode()
    ).hexdigest()
    cache = directory / fingerprint[:16]
    cache.mkdir(parents=True, exist_ok=True)
    month_paths = {}
    futures = []
    with ProcessPoolExecutor(workers, initializer=initialize, initargs=(project,)) as pool:
        for month in [0, *GROWING_SEASON_MONTHS]:
            paths = []
            for start in range(0, len(polygons), 100):
                path = cache / f"{month:02d}_{start:04d}.csv"
                paths.append(path)
                if not path.exists():
                    signals = [
                        c.rsplit("_", 1)[0]
                        for c in schema
                        if month and c.endswith("_" + MONTH_NAMES[month])
                    ]
                    futures.append(
                        pool.submit(
                            cache_chunk, polygons[start : start + 100], year, month, signals, path
                        )
                    )
            month_paths[month] = paths
        for future in as_completed(futures):
            print("Saved", future.result(), flush=True)
    monthly = [
        pd.concat([pd.read_csv(p, dtype={"pid": str}) for p in paths])
        for paths in month_paths.values()
    ]
    table = monthly[0]
    for frame in monthly[1:]:
        table = table.merge(frame, on="pid", validate="one_to_one")
    return table


def evaluate(table, models):
    decisions = []
    metrics = []
    for name, bundle in models.items():
        labeled = table.loc[table.crop_label.notna()].copy()
        scored = predict_fields(bundle, labeled)
        for crop in bundle["field_rules"]:
            d = labeled[["pid", "crop_label", "label_purity"]].copy()
            d["crop"], d["model"] = crop, name
            d["true"], d["decision"], d["score"] = (
                d.crop_label.eq(crop),
                scored["is_" + crop],
                scored["score_" + crop],
            )
            decisions.append(d)
            for cohort, rows in [("all", d), ("purity_ge_70pct", d[d.label_purity >= 0.7])]:
                metrics.append(
                    dict(
                        model=name,
                        crop=crop,
                        cohort=cohort,
                        fields=len(rows),
                        correct=rows.true.eq(rows.decision).sum(),
                        positives=rows.true.sum(),
                        detected=(rows.true & rows.decision).sum(),
                        false_alarms=(~rows.true & rows.decision).sum(),
                    )
                )
    return pd.concat(decisions, ignore_index=True), pd.DataFrame(metrics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--year", type=int, required=True)
    parser.add_argument("--project", default="cropclassification-502620")
    parser.add_argument("--geometry", type=Path, default=Path("data/training_sample.geojson"))
    parser.add_argument(
        "--field-tables",
        nargs="+",
        default=["data/training_table.csv", "data/training_table_2024_with_missing.csv"],
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    models = {
        "original": joblib.load("models/field_binary/model.joblib"),
        "expanded": joblib.load("models/field_training_comparison/expanded_model.joblib"),
    }
    schema = models["original"]["monthly_columns"]
    if schema != models["expanded"]["monthly_columns"]:
        raise ValueError("The two classifiers require different monthly schemas.")
    ids = set(
        pd.concat([pd.read_csv(t, usecols=["pid"], dtype=str) for t in args.field_tables]).pid
    )
    polygons = sorted(
        (
            f
            for f in json.loads(args.geometry.read_text())["features"]
            if str(f["properties"]["pid"]) in ids
        ),
        key=lambda f: str(f["properties"]["pid"]),
    )
    if len(polygons) != len(ids) or len({str(f["properties"]["pid"]) for f in polygons}) != len(
        ids
    ):
        raise ValueError("Expected one polygon for every selected field.")
    table = export_table(polygons, args.year, schema, args.out, args.project, args.workers)
    table.to_csv(args.out / "inventory_and_features.csv", index=False)
    decisions, metrics = evaluate(table, models)
    decisions.to_csv(args.out / "decisions.csv", index=False)
    metrics.to_csv(args.out / "metrics.csv", index=False)
    print(
        metrics.groupby(["cohort", "model"])[
            ["fields", "correct", "positives", "detected", "false_alarms"]
        ].sum()
    )


if __name__ == "__main__":
    main()

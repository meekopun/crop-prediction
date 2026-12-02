"""Match public detected outlines to harvest acreage locally; output candidates for verification."""

import argparse
import json
from pathlib import Path

import geopandas as gpd
import pandas as pd
import pyogrio
from shapely.geometry import mapping
from shapely.ops import unary_union


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpkg", type=Path, required=True)
    parser.add_argument(
        "--harvest-dir", type=Path, default=Path("../crop-yield/data/processed/harvest")
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    table = pd.read_csv(
        args.harvest_dir / "field_yield_table.csv", dtype={"pids": str, "field_key": str}
    )
    quarters = gpd.read_file(args.harvest_dir / "field_boundaries.geojson").set_index("pid")
    quarters.index = quarters.index.astype(str)
    info = pyogrio.read_info(args.gpkg)
    bounds = tuple(quarters.to_crs(info["crs"]).total_bounds)
    fields = gpd.read_file(args.gpkg, bbox=bounds, columns=[]).to_crs(6933)
    quarters = quarters.to_crs(6933)
    shared = (
        table[["pids", "year"]]
        .assign(parcel=table.pids.str.split("|", regex=False))
        .explode("parcel")
    )
    conflicts = shared.index[shared.duplicated(["parcel", "year"], keep=False)]
    eligible = table.loc[table.harvested_share.between(0.7, 1.0) & ~table.index.isin(conflicts)]
    candidates, features, audit, review = [], [], [], []
    for rec in eligible.itertuples():
        parcel = unary_union(quarters.loc[rec.pids.split("|")].geometry)
        target_area = rec.area_ac * 4046.8564224
        matches = []
        for i in fields.sindex.query(parcel, predicate="intersects"):
            clipped = fields.geometry.iloc[i].intersection(parcel)
            if 0.8 <= clipped.area / target_area <= 1.2 and clipped.geom_type in (
                "Polygon",
                "MultiPolygon",
            ):
                matches.append(clipped)
        info_row = {
            "field_key": rec.field_key,
            "year": rec.year,
            "crop": rec.crop,
            "candidate_count": len(matches),
        }
        audit.append(info_row)
        if len(matches) != 1:
            continue
        key = str(len(candidates))
        candidate = matches[0]
        candidates.append({**info_row, "key": key, "area_ratio": candidate.area / target_area})
        for kind, shape in [("quarter", parcel), ("candidate", candidate)]:
            geographic = gpd.GeoSeries([shape], crs=6933).to_crs(4326).iloc[0]
            features.append(
                {
                    "type": "Feature",
                    "geometry": mapping(geographic),
                    "properties": {"pid": key + "_" + kind, "year": rec.year},
                }
            )
            if kind == "candidate":
                review.append(
                    {
                        "type": "Feature",
                        "geometry": mapping(geographic),
                        "properties": {
                            **info_row,
                            "reported_acres": rec.area_ac,
                            "candidate_acres": candidate.area / 4046.8564224,
                            "source_year": 2023,
                            "verified": False,
                        },
                    }
                )
    args.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(audit).to_csv(args.out / "match_audit.csv", index=False)
    pd.DataFrame(
        candidates, columns=["field_key", "year", "crop", "candidate_count", "key", "area_ratio"]
    ).to_csv(args.out / "candidate_records.csv", index=False)
    (args.out / "candidate_pairs.geojson").write_text(
        json.dumps({"type": "FeatureCollection", "features": features})
    )
    (args.out / "outlines_for_farm_review.geojson").write_text(
        json.dumps({"type": "FeatureCollection", "features": review})
    )
    print(f"{len(candidates)} unique acreage matches among {len(eligible)} eligible field-years.")
    if candidates:
        print(pd.crosstab(pd.DataFrame(candidates).year, pd.DataFrame(candidates).crop))


if __name__ == "__main__":
    main()

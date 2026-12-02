"""Train independent yes/no decisions for dominant crops in single-season polygon tables."""
import argparse
from pathlib import Path

import joblib
from lightgbm import LGBMClassifier
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier, VotingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import TARGET_CROPS
from ml_features import MONTH_ORDER, S1_PREFIXES, S2_PREFIXES, add_temporal_features


def field_features(frame, monthly_columns=None):
    if "pid" not in frame or frame["pid"].isna().any() or frame["pid"].duplicated().any():
        raise ValueError("Supply one polygon row per field with a unique, non-missing pid.")
    if monthly_columns is None:
        monthly_columns = [
            f"{signal}_{month}"
            for signal in sorted(S1_PREFIXES | S2_PREFIXES)
            for month in MONTH_ORDER
            if f"{signal}_{month}" in frame
        ]
    missing = sorted(set(monthly_columns) - set(frame))
    if missing:
        raise ValueError(f"Missing required monthly measurements: {missing}")
    monthly = frame[monthly_columns].apply(pd.to_numeric, errors="raise")
    if monthly.isna().all(axis=1).any() or np.isinf(monthly.to_numpy(dtype=float)).any():
        raise ValueError("Each field needs a satellite observation, and values must be finite or NaN.")
    return add_temporal_features(monthly), monthly_columns


def field_models(seed):
    # Match the existing one-vs-rest LightGBM settings for the paired benchmark.
    baseline = LGBMClassifier(
        n_estimators=300, learning_rate=0.05, num_leaves=31, subsample=0.8,
        colsample_bytree=0.8, class_weight="balanced", random_state=seed,
        verbosity=-1, n_jobs=2,
    )
    ensemble = VotingClassifier(
        estimators=[
            ("linear", make_pipeline(
                SimpleImputer(strategy="median", keep_empty_features=True),
                StandardScaler(), LogisticRegression(C=0.1, max_iter=1500),
            )),
            ("trees", make_pipeline(
                SimpleImputer(strategy="median", keep_empty_features=True),
                ExtraTreesClassifier(n_estimators=300, random_state=seed, n_jobs=2),
            )),
            ("boosting", LGBMClassifier(
                n_estimators=180, learning_rate=0.05, num_leaves=15, min_child_samples=10,
                colsample_bytree=0.8, random_state=seed, verbosity=-1, n_jobs=2,
            )),
        ],
        voting="soft",
    )
    return baseline, ensemble


def grouped_folds(y, groups, n_splits, seed):
    if groups.nunique() < n_splits:
        raise ValueError(f"Need at least {n_splits} townships for grouped validation.")
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for train, test in splitter.split(np.zeros(len(y)), y, groups):
        if y.iloc[train].nunique() < 2:
            raise ValueError("Too few spatially distributed crop labels to fit this fold.")
        yield train, test


def crop_scores(model, X, crops):
    scores = pd.DataFrame(model.predict_proba(X), columns=model.classes_, index=X.index)
    return scores.reindex(columns=crops, fill_value=0.0)


def fit_models(estimators, X, y, crops):
    baseline, ensemble = estimators
    binaries = {}
    for crop in crops:
        binary = y == crop
        estimator = baseline if binary.nunique() == 2 else DummyClassifier()
        binaries[crop] = clone(estimator).fit(X, binary)
    return {"ensemble": clone(ensemble).fit(X, y), "binary_models": binaries}


def model_scores(models, X, crops):
    joint = crop_scores(models["ensemble"], X, crops)
    binary = pd.DataFrame(index=X.index)
    for crop in crops:
        classifier = models["binary_models"][crop]
        binary[crop] = crop_scores(classifier, X, [True])[True]
    return joint, binary


def select_thresholds(scores, y):
    # A coarse grid limits tuning noise. Accuracy ties favor the standard cutoff.
    cutoffs = np.array([0.5, 0.45, 0.55, 0.4, 0.6, 0.35, 0.65])
    thresholds = {}
    for crop in scores:
        truth = (y == crop).to_numpy()[:, None]
        decisions = scores[crop].to_numpy()[:, None] >= cutoffs
        correct_counts = (decisions == truth).sum(axis=0)
        thresholds[crop] = float(cutoffs[correct_counts.argmax()])
    return thresholds


def train_and_evaluate(frame, n_splits, seed, min_fields):
    X, monthly_columns = field_features(frame)
    y = frame["crop_label"]
    if y.isna().any() or y.astype(str).str.strip().eq("").any():
        raise ValueError("Every training field needs a crop label.")
    groups = frame["pid"].astype(str).str[:6]
    counts = y.value_counts()
    crops = [
        crop for crop in TARGET_CROPS
        if min_fields <= counts.get(crop, 0) <= len(y) - min_fields
    ]
    if not crops:
        raise ValueError("No target crop has enough positive and negative fields.")
    estimators = field_models(seed)
    joint_oof = pd.DataFrame(index=X.index, columns=crops, dtype=float)
    predictions = []
    for fold, (train, test) in enumerate(grouped_folds(y, groups, n_splits, seed), start=1):
        # Tune the ensemble cutoff exclusively within the outer training townships.
        train_y, train_X = y.iloc[train], X.iloc[train]
        inner_joint = pd.DataFrame(index=train_y.index, columns=crops, dtype=float)
        for fit, val in grouped_folds(train_y, groups.iloc[train], n_splits - 1, seed):
            model = clone(estimators[1]).fit(train_X.iloc[fit], train_y.iloc[fit])
            inner_joint.iloc[val] = crop_scores(model, train_X.iloc[val], crops)
        thresholds = select_thresholds(inner_joint, train_y)
        models = fit_models(estimators, train_X, train_y, crops)
        joint, binary = model_scores(models, X.iloc[test], crops)
        joint_oof.iloc[test] = joint
        for crop in crops:
            predictions.append(pd.DataFrame({
                "pid": frame["pid"].iloc[test], "fold": fold, "crop": crop,
                "is_crop": y.iloc[test] == crop, "baseline": binary[crop] > 0.5,
                "score": joint[crop], "threshold": thresholds[crop],
                "ensemble": joint[crop] >= thresholds[crop],
            }))
        print(f"Validated township fold {fold}/{n_splits} ({len(test)} fields).", flush=True)

    # Select the deployment method per crop using the paired outer-fold comparison.
    # Performance of that selection itself must be measured on additional fields.
    predictions = pd.concat(predictions, ignore_index=True)
    thresholds = select_thresholds(joint_oof, y)
    rules = {}
    for crop, held_out in predictions.groupby("crop"):
        ensemble_correct = (held_out.ensemble == held_out.is_crop).sum()
        baseline_correct = (held_out.baseline == held_out.is_crop).sum()
        if ensemble_correct > baseline_correct:
            rules[crop] = {"method": "ensemble", "threshold": thresholds[crop]}
        else:
            rules[crop] = {"method": "baseline", "threshold": 0.5}
    bundle = {
        "field_rules": rules,
        "monthly_columns": monthly_columns,
        **fit_models(estimators, X, y, crops),
    }
    return bundle, predictions


def summarize(predictions):
    rows = []
    for crop, data in predictions.groupby("crop"):
        for method in ["baseline", "ensemble"]:
            tn, fp, fn, tp = confusion_matrix(data.is_crop, data[method], labels=[False, True]).ravel()
            rows.append(dict(
                crop=crop, model=method, positives=tp + fn, fields=len(data),
                accuracy=(tp + tn) / len(data), precision=tp / max(tp + fp, 1),
                recall=tp / max(tp + fn, 1), f1=2 * tp / max(2 * tp + fp + fn, 1),
                false_positives=fp, false_negatives=fn,
            ))
    return pd.DataFrame(rows)


def predict_fields(bundle, frame, crop=None):
    rules = bundle["field_rules"]
    if crop is not None and crop not in rules:
        raise ValueError(f"Unsupported crop {crop!r}. Available crops: {', '.join(rules)}.")
    crops = [crop] if crop else list(rules)
    X, _ = field_features(frame, bundle["monthly_columns"])
    joint_crops = [name for name in crops if rules[name]["method"] == "ensemble"]
    if joint_crops:
        joint = crop_scores(bundle["ensemble"], X, joint_crops)
    out = frame[["pid"]].copy()
    for name in crops:
        if rules[name]["method"] == "ensemble":
            score = joint[name]
            decision = score >= rules[name]["threshold"]
        else:
            score = crop_scores(bundle["binary_models"][name], X, [True])[True]
            # LightGBM breaks exact ties in favor of the negative class.
            decision = score > rules[name]["threshold"]
        out[f"score_{name}"] = score
        out[f"is_{name}"] = decision
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="data/training_table.csv")
    parser.add_argument("--output-dir", type=Path, default=Path("models/field_binary"))
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--min-class-fields", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.cv_folds < 3 or args.min_class_fields < 1:
        parser.error("Use at least three folds and a positive minimum class field count.")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error(f"{args.output_dir} is not empty. Select a new output directory.")
    frame = pd.read_csv(args.input, dtype={"pid": str})
    bundle, predictions = train_and_evaluate(frame, args.cv_folds, args.seed, args.min_class_fields)
    metrics = summarize(predictions)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, args.output_dir / "model.joblib", compress=3)
    metrics.to_csv(args.output_dir / "metrics.csv", index=False)
    predictions.to_csv(args.output_dir / "held_out_decisions.csv", index=False)
    print(metrics.to_string(index=False))


if __name__ == "__main__":
    main()

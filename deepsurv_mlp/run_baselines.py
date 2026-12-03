"""Train and evaluate Tier A classifiers for Alzheimer conversion within 24 months."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score, roc_curve
from sklearn.model_selection import ParameterGrid
from sklearn.pipeline import Pipeline

from build_cohort import FEATURES
from preprocessing import SPLIT_NAMES, fixed_patient_split, make_preprocessor


def validation_threshold(y_val, probability):
    """Maximize Youden's J on validation, preferring the higher threshold for ties."""
    false_positive, true_positive, thresholds = roc_curve(y_val, probability, drop_intermediate=False)
    finite = np.isfinite(thresholds)
    return float(thresholds[finite][np.argmax((true_positive - false_positive)[finite])])


def evaluate_classifier(estimator, train, validation, test, *, grid, scale):
    X_train, y_train = train
    X_val, y_val = validation
    X_test, y_test = test
    best_score = -np.inf
    for params in ParameterGrid(grid):
        model = Pipeline([
            ("preprocess", make_preprocessor(scale=scale)),
            ("classifier", clone(estimator).set_params(**params)),
        ])
        model.fit(X_train, y_train)
        probability = model.predict_proba(X_val)[:, 1]
        score = average_precision_score(y_val, probability)
        if score > best_score:
            best_score = score
            best_model, best_params, best_val_prob = model, params, probability

    threshold = validation_threshold(y_val, best_val_prob)
    test_prob = best_model.predict_proba(X_test)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y_test, test_prob >= threshold, labels=[0, 1]).ravel()
    return {
        "parameters": json.dumps(best_params, sort_keys=True),
        "threshold": threshold,
        "validation_average_precision": best_score,
        "test_roc_auc": roc_auc_score(y_test, test_prob),
        "test_average_precision": average_precision_score(y_test, test_prob),
        "test_sensitivity": tp / (tp + fn),
        "test_specificity": tn / (tn + fp),
        "test_tn": int(tn),
        "test_fp": int(fp),
        "test_fn": int(fn),
        "test_tp": int(tp),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=Path("results/cohort/adni_24m.csv"))
    parser.add_argument("--split-csv", type=Path, default=Path("results/splits/patient_splits.csv"))
    parser.add_argument("--out", type=Path, default=Path("results/baselines/classification_24m"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    df = pd.read_csv(args.csv, dtype={"RID": "string"})
    features = list(FEATURES)
    missing = set(["RID", "event_24m", *features]) - set(df)
    if missing:
        parser.error(f"Missing cohort columns: {', '.join(sorted(missing))}")
    parts = fixed_patient_split(df, args.split_csv, "RID")
    inputs = []
    for split_name, part in zip(SPLIT_NAMES, parts):
        labels = part["event_24m"]
        if set(labels) != {0, 1}:
            parser.error(f"{split_name} must have both labels 0 and 1 and no missing labels.")
        inputs.append((part[features], labels.astype(int)))
        print(f"{split_name}: n={len(part)}, positive={int(labels.sum())}")

    models = (
        ("Logistic Regression", LogisticRegression(max_iter=1000),
         {"C": [0.1, 1.0, 10.0]}, True),
        ("Random Forest", RandomForestClassifier(n_estimators=300, random_state=args.seed),
         {"min_samples_leaf": [2, 5, 10]}, False),
    )
    rows = []
    for name, estimator, grid, scale in models:
        metrics = evaluate_classifier(estimator, *inputs, grid=grid, scale=scale)
        rows.append({"model": name, **metrics})
    output = pd.DataFrame(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.out / "metrics.csv", index=False)
    (args.out / "args.json").write_text(json.dumps(vars(args), default=str, indent=2) + "\n",
                                       encoding="utf-8")
    print(output.to_string(index=False, float_format=lambda value: f"{value:.4f}"))


if __name__ == "__main__":
    main()

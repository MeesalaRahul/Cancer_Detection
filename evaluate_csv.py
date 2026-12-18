"""Local, aggregate-only regression benchmark for the original CSV schema.

Use only with permitted, de-identified educational data. No records, fitted models
or predictions are written to disk or exposed through the web application.
"""

import argparse
import csv
import json
import math
from pathlib import Path

from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_extraction import DictVectorizer
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

# Keep the original input schema explicit. Neither outcome is a predictor.
NUMERIC = ("Age", "Incidence_Rate", "Mortality_Rate")
CATEGORIES = (
    "Gender",
    "Smoking_Status",
    "Rural_or_Urban",
    "Alcohol_Consumption",
    "Obesity",
    "Seafood_Consumption",
    "Healthcare_Access",
    "Preventive_Care",
    "Hepatitis_B_Status",
    "Hepatitis_C_Status",
    "Diabetes",
    "Herbal_Medicine_Use",
)
OUTCOMES = ("Survival_Rate", "Cost_of_Treatment")
REQUIRED = ("Prediction",) + NUMERIC + CATEGORIES + OUTCOMES


def read_cases(stream):
    reader = csv.DictReader(stream)
    columns = reader.fieldnames or []
    missing = set(REQUIRED) - set(columns)
    if missing:
        raise ValueError("Missing columns " + ", ".join(sorted(missing)))
    if len(set(columns)) != len(columns):
        raise ValueError("CSV column names must be unique.")
    features, targets = [], []
    for i, row in enumerate(reader, start=2):
        category = (row["Prediction"] or "").strip().casefold()
        if category == "no":
            continue
        if category != "yes":
            raise ValueError(f"Expected Yes or No in Prediction on row {i}.")
        if any(not (row[key] or "").strip() for key in REQUIRED):
            raise ValueError(f"Incomplete data on row {i}.")
        numbers = {}
        for key in NUMERIC + OUTCOMES:
            try:
                value = float(row[key])
            except ValueError:
                raise ValueError(f"Invalid number in {key} on row {i}.") from None
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"Invalid number in {key} on row {i}.")
            numbers[key] = value
        features.append(
            {
                **{key: numbers[key] for key in NUMERIC},
                **{key: row[key].strip() for key in CATEGORIES},
            }
        )
        targets.append({key: numbers[key] for key in OUTCOMES})
    if len(features) < 40:
        raise ValueError(
            "Provide at least 40 complete rows marked Yes for this benchmark."
        )
    return features, targets


def evaluate(stream):
    x, y = read_cases(stream)
    # Hold out identical rows in both tasks and fit the vocabulary only on training rows.
    train, test = train_test_split(range(len(x)), test_size=0.25, random_state=42)
    x_train = [x[i] for i in train]
    x_test = [x[i] for i in test]
    result = {"train_rows": len(train), "test_rows": len(test), "outcomes": {}}
    for key in OUTCOMES:
        truth = [y[i][key] for i in test]
        target = [y[i][key] for i in train]
        forest = make_pipeline(
            DictVectorizer(sparse=True),
            RandomForestRegressor(
                n_estimators=64, min_samples_leaf=3, max_depth=8, random_state=42
            ),
        )
        pred = forest.fit(x_train, target).predict(x_test)
        baseline = (
            DummyRegressor(strategy="median").fit(x_train, target).predict(x_test)
        )
        result["outcomes"][key] = {
            "mae": round(float(mean_absolute_error(truth, pred)), 4),
            "median_baseline_mae": round(
                float(mean_absolute_error(truth, baseline)), 4
            ),
            "r2": (
                round(float(r2_score(truth, pred)), 4) if len(set(truth)) > 1 else None
            ),
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    args = parser.parse_args()
    try:
        with args.dataset.open(encoding="utf-8-sig", newline="") as stream:
            print(json.dumps(evaluate(stream), indent=2, allow_nan=False))
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))

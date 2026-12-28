"""Reproduce the matched churn model, transformer, schema and holdout metrics."""
import argparse
import json
from pathlib import Path
import joblib
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder

from app.utils import FEATURES, NUMERIC, CATEGORIES, THRESHOLD

ROOT = Path(__file__).resolve().parent
RANDOM_STATE = 42


def make_transformer():
    return ColumnTransformer([
        ("num", SimpleImputer(strategy="mean"), list(NUMERIC)),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), list(CATEGORIES)),
    ])


def make_model():
    return RandomForestClassifier(n_estimators=200, max_depth=8, random_state=RANDOM_STATE, n_jobs=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "gold_churn_data.csv")
    args = parser.parse_args()
    data = pd.read_csv(args.data)
    X = data.loc[:, list(FEATURES)].copy()  # explicitly exclude identifier, target and export index
    for name in NUMERIC:
        X[name] = pd.to_numeric(X[name], errors="coerce")
    y = data["Churn"].map({"Yes": 1, "No": 0})
    if y.isna().any():
        raise ValueError("Training target must contain only Yes and No.")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
    transformer = make_transformer()
    model = make_model()
    model.fit(transformer.fit_transform(X_train), y_train)
    probs = model.predict_proba(transformer.transform(X_test))[:, 1]
    labels = (probs >= THRESHOLD).astype(int)
    metrics = {
        "model": "Random Forest", "version": "1.0.0",
        "training_rows": len(data), "holdout_rows": len(X_test),
        "training_split_rows": len(X_train), "threshold": THRESHOLD,
        "seed": RANDOM_STATE, "features": len(FEATURES), "trees": 200, "max_depth": 8,
        "accuracy": accuracy_score(y_test, labels),
        "precision": precision_score(y_test, labels, zero_division=0),
        "recall": recall_score(y_test, labels, zero_division=0),
        "f1": f1_score(y_test, labels, zero_division=0),
        "roc_auc": roc_auc_score(y_test, probs),
        "confusion_matrix": confusion_matrix(y_test, labels, labels=[0, 1]).tolist(),
        "sklearn_version": sklearn.__version__,
        "dataset_churn_rate": float(y.mean()),
        "baseline": {"mean_tenure": float(X["tenure"].mean()),
                     "mean_monthly_charges": float(X["MonthlyCharges"].mean()),
                     "contract_mix": X["Contract"].value_counts(normalize=True).to_dict()},
    }
    # Holdout metrics above use only the 80% training split; ship a new fit on all data.
    transformer = make_transformer()
    model = make_model()
    model.fit(transformer.fit_transform(X), y)
    dest = ROOT / "app"
    joblib.dump(model, dest / "model.pkl", compress=3)
    joblib.dump(transformer, dest / "transformer.pkl", compress=3)
    joblib.dump({"all_cols": list(FEATURES), "numerical_cols": list(NUMERIC),
                 "categorical_cols": list(CATEGORIES)}, dest / "feature_schema.pkl")
    (dest / "model_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()

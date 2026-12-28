"""Shared feature contract and inference helpers."""
from pathlib import Path
import math
import joblib
import pandas as pd

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "model.pkl"
TRANSFORMER_PATH = APP_DIR / "transformer.pkl"
SCHEMA_PATH = APP_DIR / "feature_schema.pkl"

YES_NO = ("Yes", "No")
INTERNET_ADDON = (*YES_NO, "No internet service")
CATEGORIES = {
    "gender": ("Female", "Male"),
    "Partner": YES_NO, "Dependents": YES_NO, "PhoneService": YES_NO,
    "MultipleLines": (*YES_NO, "No phone service"),
    "InternetService": ("DSL", "Fiber optic", "No"),
    **{name: INTERNET_ADDON for name in (
        "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
        "StreamingTV", "StreamingMovies")},
    "Contract": ("Month-to-month", "One year", "Two year"),
    "PaperlessBilling": YES_NO,
    "PaymentMethod": ("Electronic check", "Mailed check",
                      "Bank transfer (automatic)", "Credit card (automatic)"),
}
NUMERIC = ("SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges",
           "tenure_years", "spend_per_month")
DERIVED = ("tenure_years", "spend_per_month")
FEATURES = ("gender", "SeniorCitizen", "Partner", "Dependents", "tenure",
            "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
            "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
            "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
            "MonthlyCharges", "TotalCharges", *DERIVED)
REQUIRED = tuple(k for k in FEATURES if k not in DERIVED)
THRESHOLD = 0.5


class InvalidCustomerPayload(ValueError):
    """Invalid customer data; safe to expose to the client."""


def load_artifacts():
    """Load the three matched, locally trained artifacts once at startup."""
    if not all(p.exists() for p in (MODEL_PATH, TRANSFORMER_PATH, SCHEMA_PATH)):
        raise FileNotFoundError("Missing model artifacts. Run python train_model.py.")
    model, transformer, schema = (joblib.load(p) for p in
                                  (MODEL_PATH, TRANSFORMER_PATH, SCHEMA_PATH))
    if tuple(schema["all_cols"]) != FEATURES:
        raise RuntimeError("Feature schema mismatch. Retrain all artifacts together.")
    return model, transformer, schema


def normalize_customer(customer):
    if not isinstance(customer, dict):
        raise InvalidCustomerPayload("'customer' must be a JSON object.")
    if any(isinstance(v, (dict, list)) for v in customer.values()):
        raise InvalidCustomerPayload("Customer values must be scalar.")
    missing = [key for key in REQUIRED if key not in customer]
    if missing:
        raise InvalidCustomerPayload("Missing fields: " + ", ".join(missing))
    row = {}
    for key in FEATURES:
        if key in DERIVED and (customer.get(key) is None or customer.get(key) == ""):
            continue
        value = customer.get(key)
        if key in CATEGORIES:
            if not isinstance(value, str) or value.strip() not in CATEGORIES[key]:
                raise InvalidCustomerPayload(f"{key}: expected one of {', '.join(CATEGORIES[key])}.")
            row[key] = value.strip()
        elif key == "TotalCharges" and (value is None or str(value).strip() == ""):
            row[key] = float("nan")  # training imputer handles missing total charges
        else:
            try:
                if isinstance(value, bool):
                    raise ValueError
                number = float(value)
                if not math.isfinite(number) or number < 0:
                    raise ValueError
            except (ValueError, TypeError, OverflowError):
                raise InvalidCustomerPayload(f"{key}: enter a finite non-negative number.") from None
            if key == "SeniorCitizen" and number not in (0, 1):
                raise InvalidCustomerPayload("SeniorCitizen must be 0 or 1.")
            if key == "tenure" and not number.is_integer():
                raise InvalidCustomerPayload("tenure must be a whole number of months.")
            row[key] = number
    row.setdefault("tenure_years", row["tenure"] / 12)
    row.setdefault("spend_per_month",
                   row["TotalCharges"] / row["tenure"] if row["tenure"] else row["MonthlyCharges"])
    return row


def customer_json_to_dataframe(customer_dict, schema):
    return pd.DataFrame([normalize_customer(customer_dict)], columns=schema["all_cols"])


def score_rows(rows, model, transformer, schema):
    frame = pd.DataFrame(rows, columns=schema["all_cols"])
    probabilities = model.predict_proba(transformer.transform(frame))[:, list(model.classes_).index(1)]
    return [{"churn_probability": round(float(p), 4),
             "churn_prediction": "Yes" if p >= THRESHOLD else "No"} for p in probabilities]


def predict_churn(customer_dict, model, transformer, schema):
    return score_rows([normalize_customer(customer_dict)], model, transformer, schema)[0]

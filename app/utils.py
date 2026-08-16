"""
utils.py

Helper functions used by app/main.py (the real-time inference API) and
by batch.py indirectly (through the HTTP API it calls). Keeping this
logic separate from main.py makes it independently testable and keeps
main.py focused on routing.
"""

import os
import joblib
import pandas as pd

# Paths are resolved relative to this file so `python -m app.main` works
# regardless of the directory the process is launched from.
_APP_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(_APP_DIR, "model.pkl")
TRANSFORMER_PATH = os.path.join(_APP_DIR, "transformer.pkl")
SCHEMA_PATH = os.path.join(_APP_DIR, "feature_schema.pkl")


def load_artifacts():
    """Load the trained model, fitted preprocessing pipeline, and the
    expected feature schema from disk.

    Returns:
        (model, transformer, schema) tuple.

    Raises:
        FileNotFoundError: if any artifact is missing, with a clear message
            pointing at train_model.py rather than a raw pickle traceback.
    """
    missing = [p for p in (MODEL_PATH, TRANSFORMER_PATH, SCHEMA_PATH) if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(
            "Missing model artifact(s): "
            f"{missing}. Run `python train_model.py` from the project root first."
        )

    model = joblib.load(MODEL_PATH)
    transformer = joblib.load(TRANSFORMER_PATH)
    schema = joblib.load(SCHEMA_PATH)
    return model, transformer, schema


class InvalidCustomerPayload(ValueError):
    """Raised when the incoming JSON is missing required customer fields."""
    pass


def customer_json_to_dataframe(customer_dict: dict, schema: dict) -> pd.DataFrame:
    """Convert a single customer's JSON payload into a single-row DataFrame
    with the exact column set and order the transformer was fit on.

    Args:
        customer_dict: the inner "customer" object from the request body,
            e.g. {"gender": "Female", "SeniorCitizen": 0, ...}
        schema: the dict produced by train_model.py (feature_schema.pkl),
            containing "all_cols", "numerical_cols", "categorical_cols".

    Raises:
        InvalidCustomerPayload: if required fields are missing.
    """
    required_cols = schema["all_cols"]
    missing_fields = [c for c in required_cols if c not in customer_dict]
    if missing_fields:
        raise InvalidCustomerPayload(
            f"Missing required customer field(s): {missing_fields}"
        )

    # Build the row in the exact column order the transformer expects
    row = {col: customer_dict[col] for col in required_cols}
    df = pd.DataFrame([row], columns=required_cols)

    # Match the dtype handling used at training time: TotalCharges (and any
    # other numeric field) should tolerate stray strings/blanks gracefully
    # rather than throwing, since a single bad field shouldn't crash the API.
    for col in schema["numerical_cols"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def predict_churn(customer_dict: dict, model, transformer, schema: dict) -> dict:
    """Run the full inference path for one customer: JSON -> DataFrame ->
    transform -> predict. Returns the response payload as a plain dict.
    """
    df = customer_json_to_dataframe(customer_dict, schema)
    X_transformed = transformer.transform(df)

    probability = float(model.predict_proba(X_transformed)[0, 1])
    prediction = "Yes" if probability >= 0.5 else "No"

    return {
        "churn_probability": round(probability, 4),
        "churn_prediction": prediction,
    }

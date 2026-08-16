"""
train_model.py

Trains the churn prediction model and preprocessing pipeline used by the
Flask API (app/main.py) and the batch scoring script (batch.py).

This is not part of the required submission structure, but is included so
model.pkl and transformer.pkl are reproducible from source rather than
being opaque binary artifacts.

Run once from the project root:
    python train_model.py
"""

import pandas as pd
import numpy as np
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

RANDOM_STATE = 42

def main():
    df = pd.read_csv("gold_churn_data.csv")

    # Creating X and y
    X = df.drop("Churn", axis=1)
    y = df["Churn"]

    # Drop the row-index artifact left over from how the CSV was exported,
    # plus the customer identifier -- neither is a real predictive feature,
    # and neither appears in test_data/sample_input.json, which is what the
    # deployed API will actually receive.
    drop_cols = [c for c in ["Unnamed: 0", "customerID"] if c in X.columns]
    X = X.drop(columns=drop_cols)

    # Step 2: Convert 'TotalCharges' to numeric (handles spaces or non-numeric values)
    X["TotalCharges"] = pd.to_numeric(X["TotalCharges"], errors="coerce")

    # Step 3: Convert target column 'y' to binary values
    y = y.map({"Yes": 1, "No": 0})

    # Step 4: Identify column types
    categorical_cols = X.select_dtypes(include=["object"]).columns.tolist()
    numerical_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()

    print(f"Categorical columns ({len(categorical_cols)}): {categorical_cols}")
    print(f"Numerical columns ({len(numerical_cols)}): {numerical_cols}")

    # Step 5: Define preprocessing pipeline
    # Note: newer scikit-learn (>=1.2) renamed OneHotEncoder's `sparse` argument
    # to `sparse_output`. Using `sparse_output=False` here for compatibility
    # with the scikit-learn version pinned in requirements.txt.
    preprocessor = ColumnTransformer(transformers=[
        ("num", SimpleImputer(strategy="mean"), numerical_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_cols),
    ])

    # Train/test split so we can sanity-check the trained model before saving it
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    # Step 6: Fit the preprocessor on the training data only (avoids leakage),
    # then transform both splits
    X_train_transformed = preprocessor.fit_transform(X_train)
    X_test_transformed = preprocessor.transform(X_test)

    # Train the model
    model = RandomForestClassifier(n_estimators=200, max_depth=8, random_state=RANDOM_STATE)
    model.fit(X_train_transformed, y_train)

    # Quick sanity check before saving
    preds = model.predict(X_test_transformed)
    print(f"Test accuracy:  {accuracy_score(y_test, preds):.4f}")
    print(f"Test precision: {precision_score(y_test, preds):.4f}")
    print(f"Test recall:    {recall_score(y_test, preds):.4f}")
    print(f"Test F1:        {f1_score(y_test, preds):.4f}")

    # Refit the preprocessor on the FULL dataset before shipping it, so the
    # deployed pipeline has seen the widest possible range of category values
    # (e.g. every PaymentMethod / InternetService option that exists in the data)
    preprocessor_final = ColumnTransformer(transformers=[
        ("num", SimpleImputer(strategy="mean"), numerical_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_cols),
    ])
    X_full_transformed = preprocessor_final.fit_transform(X)
    model_final = RandomForestClassifier(n_estimators=200, max_depth=8, random_state=RANDOM_STATE)
    model_final.fit(X_full_transformed, y)

    joblib.dump(model_final, "app/model.pkl")
    joblib.dump(preprocessor_final, "app/transformer.pkl")
    print("\nSaved app/model.pkl and app/transformer.pkl")

    # Save the exact column order/types the API must reconstruct from incoming JSON
    joblib.dump(
        {"numerical_cols": numerical_cols, "categorical_cols": categorical_cols,
         "all_cols": list(X.columns)},
        "app/feature_schema.pkl"
    )
    print("Saved app/feature_schema.pkl")


if __name__ == "__main__":
    main()

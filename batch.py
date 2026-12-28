"""
batch.py

Nightly batch scoring pipeline. Reads a CSV of customers, calls the
real-time /predict API once per customer, and writes:
    - scored_customers.csv  (original rows + churn_probability/churn_prediction)
    - logs/batch_log.txt    (total requests, failures, average probability)

Usage:
    python batch.py --input test_data/all_customers.csv

Assumes the API from app/main.py is already running on localhost:8000
(start it separately with `python -m app.main`).
"""

import argparse
import logging
import math
import os
import sys
import time

import pandas as pd
import requests

API_URL = "http://localhost:8000/predict"


# Columns that exist in the raw customer CSV but are not model features --
# these get stripped out before building each request payload. This list is
# intentionally hardcoded (rather than re-deriving it from feature_schema.pkl)
# so batch.py has no import-time dependency on the app package or its
# pickled artifacts; it only ever talks to the API over HTTP.
NON_FEATURE_COLUMNS = ["Unnamed: 0", "customerID", "Churn"]


def setup_logging(logs_dir: str) -> logging.Logger:
    os.makedirs(logs_dir, exist_ok=True)
    log_path = os.path.join(logs_dir, "batch_log.txt")

    logger = logging.getLogger("batch")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()  # avoid duplicate handlers if run repeatedly in one process

    file_handler = logging.FileHandler(log_path, mode="a")
    file_handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
    logger.addHandler(file_handler)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
    logger.addHandler(console_handler)

    return logger


def row_to_customer_payload(row: pd.Series) -> dict:
    """Convert one CSV row into the {"customer": {...}} JSON body the API expects,
    dropping columns that aren't real model features (id, index, ground-truth label).
    NaN values are converted to None so they serialize as JSON null rather than
    the invalid literal `NaN`.
    """
    customer = row.drop(labels=[c for c in NON_FEATURE_COLUMNS if c in row.index]).to_dict()
    for key, value in customer.items():
        if isinstance(value, float) and math.isnan(value):
            customer[key] = None
    return {"customer": customer}


def wait_for_api(logger: logging.Logger, api_url: str, timeout_seconds: int = 15) -> bool:
    """Poll the health endpoint briefly before sending real traffic, so a
    cold-started API doesn't cause the first several requests to fail."""
    start = time.time()
    while time.time() - start < timeout_seconds:
        try:
            resp = requests.get(api_url.rsplit("/", 1)[0] + "/health", timeout=2)
            if resp.status_code == 200:
                return True
        except requests.exceptions.RequestException:
            pass
        time.sleep(1)
    logger.warning("API health check did not succeed within timeout; proceeding anyway.")
    return False


def run_batch(input_path: str, output_path: str, logger: logging.Logger, api_url: str = API_URL):
    df = pd.read_csv(input_path)
    logger.info(f"Loaded {len(df)} customers from {input_path}")

    wait_for_api(logger, api_url)

    total_requests = 0
    failures = 0
    probabilities = []

    predicted_probabilities = []
    predicted_labels = []
    request_errors = []

    for idx, row in df.iterrows():
        total_requests += 1
        payload = row_to_customer_payload(row)

        try:
            response = requests.post(api_url, json=payload, timeout=10)
            if response.status_code == 200:
                result = response.json()
                probability = result.get("churn_probability")
                prediction = result.get("churn_prediction")
                if not isinstance(probability, (int, float)) or not 0 <= probability <= 1 or prediction not in ("Yes", "No"):
                    raise ValueError("Invalid prediction response from API")
                predicted_probabilities.append(probability)
                predicted_labels.append(prediction)
                request_errors.append(None)
                if probability is not None:
                    probabilities.append(probability)
            else:
                failures += 1
                error_msg = f"HTTP {response.status_code}: {response.text[:200]}"
                logger.error(f"Row {idx} (customerID={row.get('customerID', 'unknown')}) failed: {error_msg}")
                predicted_probabilities.append(None)
                predicted_labels.append(None)
                request_errors.append(error_msg)

        except (requests.exceptions.RequestException, ValueError, AttributeError) as e:
            failures += 1
            logger.error(f"Row {idx} (customerID={row.get('customerID', 'unknown')}) raised exception: {e}")
            predicted_probabilities.append(None)
            predicted_labels.append(None)
            request_errors.append(str(e))

    df["churn_probability"] = predicted_probabilities
    df["churn_prediction"] = predicted_labels
    df["request_error"] = request_errors

    from pathlib import Path
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    logger.info(f"Wrote scored output to {output_path}")

    avg_probability = sum(probabilities) / len(probabilities) if probabilities else float("nan")

    logger.info(f"Total requests: {total_requests}")
    logger.info(f"Failed requests: {failures}")
    logger.info(f"Successful requests: {total_requests - failures}")
    logger.info(f"Average churn probability (successful requests only): {avg_probability:.4f}"
                if probabilities else "Average churn probability: N/A (no successful requests)")

    return total_requests, failures, avg_probability


def main():
    parser = argparse.ArgumentParser(description="Batch-score customers through the churn prediction API.")
    parser.add_argument("--input", required=True, help="Path to input CSV, e.g. test_data/all_customers.csv")
    parser.add_argument("--output", default="scored_customers.csv", help="Path to write scored output CSV")
    parser.add_argument("--logs-dir", default="logs", help="Directory to write batch_log.txt into")
    parser.add_argument("--api-url", default=os.getenv("CHURN_API_URL", API_URL), help="Full URL of the /predict endpoint")
    args = parser.parse_args()

    logger = setup_logging(args.logs_dir)
    logger.info(f"Starting batch scoring run. input={args.input} output={args.output}")

    total, failures, _ = run_batch(args.input, args.output, logger, args.api_url)

    logger.info("Batch scoring run complete.")
    return 1 if failures or not total else 0


if __name__ == "__main__":
    raise SystemExit(main())

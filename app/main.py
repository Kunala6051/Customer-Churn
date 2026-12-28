"""ChurnSignal: real-time inference API and browser workspace."""
import csv
import io
import json
import logging
import os
from pathlib import Path
from flask import Flask, jsonify, render_template, request, send_from_directory
from werkzeug.exceptions import RequestEntityTooLarge
from app.utils import (CATEGORIES, REQUIRED, InvalidCustomerPayload, load_artifacts,
                       normalize_customer, predict_churn, score_rows)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("churnsignal")
ROOT = Path(__file__).resolve().parents[1]
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 * 1024
model, transformer, schema = load_artifacts()
metrics = json.loads((ROOT / "app/model_metrics.json").read_text())
sample = json.loads((ROOT / "test_data/sample_input.json").read_text())["customer"]
MAX_BATCH_ROWS = 500


@app.get("/")
def dashboard():
    return render_template("index.html", sample=sample, categories=CATEGORIES, metrics=metrics)


@app.get("/health")
def health():
    return jsonify(status="ok")


@app.get("/api/model")
def model_info():
    return jsonify(metrics)


@app.get("/sample.csv")
def sample_csv():
    return send_from_directory(ROOT / "test_data", "all_customers.csv", as_attachment=True)


@app.post("/predict")
def predict():
    body = request.get_json(silent=True)
    if not isinstance(body, dict) or "customer" not in body:
        return jsonify(error="Request body must be JSON with a top-level 'customer' object."), 400
    try:
        result = predict_churn(body["customer"], model, transformer, schema)
    except InvalidCustomerPayload as exc:
        return jsonify(error=str(exc)), 400
    except Exception:
        logger.exception("Prediction failed")
        return jsonify(error="Internal error while generating prediction."), 500
    logger.info("Prediction served: %s", result)
    return jsonify(result)


@app.post("/api/batch")
def batch_predict():
    uploaded = request.files.get("file")
    if not uploaded or not uploaded.filename.lower().endswith(".csv"):
        return jsonify(error="Upload a UTF-8 CSV file."), 400
    try:
        reader = csv.DictReader(io.StringIO(uploaded.read().decode("utf-8-sig")), strict=True)
        headers = reader.fieldnames or []
        if len(set(headers)) != len(headers):
            return jsonify(error="CSV has duplicate column names."), 400
        missing = [key for key in REQUIRED if key not in headers]
        if missing:
            return jsonify(error="Missing CSV columns: " + ", ".join(missing)), 400
        rows = []
        valid_rows, valid_indices = [], []
        for index, row in enumerate(reader):
            if index >= MAX_BATCH_ROWS:
                return jsonify(error=f"CSV is limited to {MAX_BATCH_ROWS} data rows."), 400
            item = {"customerID": row.get("customerID") or f"row-{index + 1}", "error": None,
                    "churn_probability": None, "churn_prediction": None}
            try:
                if None in row or any(value is None for value in row.values()):
                    raise InvalidCustomerPayload("CSV row has the wrong number of values.")
                valid_rows.append(normalize_customer(row))
                valid_indices.append(index)
            except InvalidCustomerPayload as exc:
                item["error"] = str(exc)
            rows.append(item)
        if not rows:
            return jsonify(error="CSV has no customer rows."), 400
        if valid_rows:
            for i, score in zip(valid_indices, score_rows(valid_rows, model, transformer, schema)):
                rows[i].update(score)
        scored = [item for item in rows if item["error"] is None]
        summary = {"total": len(rows), "successful": len(scored), "failed": len(rows)-len(scored),
                   "at_risk": sum(item["churn_prediction"] == "Yes" for item in scored),
                   "average_probability": (sum(item["churn_probability"] for item in scored)
                                           / len(scored) if scored else None)}
        return jsonify(summary=summary, rows=rows)
    except (UnicodeDecodeError, csv.Error):
        return jsonify(error="Invalid CSV encoding or formatting."), 400
    except Exception:
        logger.exception("Batch prediction failed")
        return jsonify(error="Internal error while scoring the CSV."), 500


@app.errorhandler(RequestEntityTooLarge)
def oversized(_error):
    return jsonify(error="File or request exceeds the 2 MB limit."), 413


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", "8000")), debug=False)

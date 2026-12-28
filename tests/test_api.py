"""Regression tests for the coursework API, batch upload and dashboard."""
import io
import json
import math
from pathlib import Path

import pytest

from app.main import app
from app.utils import normalize_customer, InvalidCustomerPayload

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = json.loads((ROOT / "test_data/sample_input.json").read_text())


@pytest.fixture
def client():
    return app.test_client()


def test_health_and_dashboard(client):
    assert client.get("/health").json == {"status": "ok"}
    assert b"ChurnSignal" in client.get("/").data
    assert client.get("/static/app.js").status_code == 200


def test_prediction_contract(client):
    response = client.post("/predict", json=SAMPLE)
    assert response.status_code == 200
    result = response.json
    assert set(result) == {"churn_probability", "churn_prediction"}
    assert 0 <= result["churn_probability"] <= 1
    assert result["churn_prediction"] in {"Yes", "No"}


@pytest.mark.parametrize("payload", [None, [], 4, {}, {"customer": None}, {"customer": []},
                                    {"customer": {}}, {"customer": {"tenure": [1]}}])
def test_invalid_payload(client, payload):
    assert client.post("/predict", json=payload).status_code == 400


@pytest.mark.parametrize("key,value", [("tenure", -1), ("tenure", 1.5), ("SeniorCitizen", 2),
                                      ("MonthlyCharges", "bad"), ("Contract", "invalid"),
                                      ("tenure", True), ("MonthlyCharges", "Infinity")])
def test_invalid_fields(client, key, value):
    customer = {**SAMPLE["customer"], key: value}
    assert client.post("/predict", json={"customer": customer}).status_code == 400


def test_derived_features(client):
    customer = {k: v for k,v in SAMPLE["customer"].items() if k not in ("tenure_years", "spend_per_month")}
    assert client.post("/predict", json={"customer": customer}).json == client.post("/predict", json=SAMPLE).json


def test_zero_tenure_and_blank_total(client):
    customer = {**SAMPLE["customer"], "tenure": 0, "TotalCharges": ""}
    assert client.post("/predict", json={"customer": customer}).status_code == 200


def test_batch_csv(client):
    raw = (ROOT / "test_data/all_customers.csv").read_bytes()
    res = client.post("/api/batch", data={"file": (io.BytesIO(raw), "customers.csv")})
    assert res.status_code == 200
    assert res.json["summary"]["total"] == 100
    assert res.json["summary"]["failed"] == 0
    assert len(res.json["rows"]) == 100


def test_malformed_csv(client):
    res = client.post("/api/batch", data={"file": (io.BytesIO(b"id,tenure\nA,1\n"), "bad.csv")})
    assert res.status_code == 400


def test_partial_batch_errors(client):
    import csv
    customer = SAMPLE["customer"]
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(customer))
    writer.writeheader()
    writer.writerow(customer)
    writer.writerow({**customer, "tenure": -5})
    response = client.post("/api/batch", data={"file": (io.BytesIO(stream.getvalue().encode()), "mixed.csv")})
    assert response.status_code == 200
    assert response.json["summary"]["failed"] == 1
    assert response.json["summary"]["successful"] == 1


def test_batch_size_limit(client):
    raw = b"header\n" + b"a" * (2*1024*1024)
    response = client.post("/api/batch", data={"file": (io.BytesIO(raw), "big.csv")})
    assert response.status_code == 413


def test_model_metrics(client):
    data = client.get("/api/model").json
    assert data["holdout_rows"] == sum(sum(r) for r in data["confusion_matrix"])
    assert 0 <= data["accuracy"] <= 1

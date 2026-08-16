# Customer Churn API

A deployed version of the customer churn prediction model built earlier in this
course: a Random Forest classifier served behind a real-time Flask API, plus a
batch scoring pipeline that scores a full customer file overnight through that
same API.

## Project Structure

```
customer-churn-api/
│
├── app/
│   ├── __init__.py        # empty file, makes 'app' a module
│   ├── main.py             # Flask application, run via `python -m app.main`
│   ├── model.pkl            # Trained churn model (RandomForestClassifier)
│   ├── transformer.pkl      # Preprocessing pipeline (ColumnTransformer)
│   └── utils.py              # Helper functions (loading artifacts, JSON -> prediction)
│
├── test_data/
│   ├── sample_input.json     # JSON input for /predict endpoint
│   └── all_customers.csv     # CSV input for batch scoring
│
├── batch.py                  # Batch scoring script
├── requirements.txt          # Python dependencies
├── train_model.py            # Reproduces model.pkl / transformer.pkl from gold_churn_data.csv
├── README.md                  # This file
└── .gitignore
```

`train_model.py` is included for reproducibility (so `model.pkl` and
`transformer.pkl` aren't opaque binary files with no source), but it is not
part of the required run path — `model.pkl` and `transformer.pkl` are already
trained and committed, so the API works out of the box.

## Setup

```bash
cd customer-churn-api
pip install -r requirements.txt
```

## 1. Running the Real-Time API

From the project root, run as a module (this matters — it's what makes the
relative imports in `app/main.py` work):

```bash
python -m app.main
```

The API listens on `localhost:8000`.

**Endpoint: `POST /predict`**

Request body:

```json
{
  "customer": {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 1,
    "PhoneService": "No",
    "MultipleLines": "No phone service",
    "InternetService": "DSL",
    "OnlineSecurity": "No",
    "OnlineBackup": "Yes",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 29.85,
    "TotalCharges": 29.85,
    "tenure_years": 0.0833,
    "spend_per_month": 29.85
  }
}
```

Response:

```json
{
  "churn_probability": 0.62,
  "churn_prediction": "Yes"
}
```

Quick manual test (in a second terminal, once the server is running):

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d @test_data/sample_input.json
```

There's also a `GET /health` endpoint (not required by the assignment spec,
but used by `batch.py` to wait for the API to be ready before sending traffic).

## 2. Running the Batch Scoring Pipeline

With the API already running in another terminal:

```bash
python batch.py --input test_data/all_customers.csv
```

This reads every row of the input CSV, sends each customer to
`http://localhost:8000/predict`, and writes:

- **`scored_customers.csv`** — the original input columns plus
  `churn_probability`, `churn_prediction`, and `request_error` (null unless
  that row's request failed).
- **`logs/batch_log.txt`** — timestamps, total requests, failed requests, and
  the average churn probability across successful requests, via Python's
  `logging` module.

## Maintenance Plan

### 🧠 Retraining

Retrain on a fixed monthly schedule rather than continuously, since churn
labels only become known weeks after the fact (a customer has to actually
stay or leave before the label is real) — retraining more often than the
label lag allows would just mean retraining on stale ground truth. Trigger an
**early** retrain outside that schedule if monitored performance (see Drift
Detection) drops past a set threshold, or after a major business change (a
new pricing tier, a new contract type, a merger) that could shift customer
behavior faster than the monthly cycle would catch. Retraining should reuse
`train_model.py` against the latest `gold_churn_data.csv` snapshot, and every
retrain should be evaluated on a held-out set with the same metrics used
during development (accuracy, precision, recall, F1) before being promoted
to replace the production `model.pkl`.

### 📉 Drift Detection

Monitor two different kinds of drift separately. **Data drift**: track the
distribution of key input features (tenure, MonthlyCharges, contract type
mix) batch-over-batch, and flag when they shift meaningfully from the
training distribution — this can be as simple as comparing monthly summary
statistics, or more formally with a population stability index. **Prediction
drift**: track the average predicted churn probability from `batch_log.txt`
over time; a sudden jump or drop with no corresponding business change is a
signal something upstream broke (a feature pipeline bug, a schema change)
rather than a genuine shift in customer behavior. Where true labels are
available with a lag, periodically recompute real accuracy/recall on scored
customers to catch silent performance decay that input-distribution
monitoring alone would miss.

### 🗃 Versioning

Version `model.pkl` and `transformer.pkl` together as a matched pair (never
deploy one without the other, since a mismatched transformer/model pair will
silently produce garbage predictions) — tag each pair with a version string
and the training date, e.g. `model_v1.2_2026-08-14.pkl`, and keep the last
few versions retrievable for rollback. Track `feature_schema.pkl` alongside
them, since a schema change (a renamed or added field) has to be versioned
in lockstep with the model that expects it. Document every retrain in a
simple changelog (date, data snapshot used, resulting metrics, and reason
for retraining) so it's always possible to answer "what changed and why" for
any model currently or previously in production.

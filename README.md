# ChurnSignal — Customer Retention Analytics

Live Demo: https://churnsignal.onrender.com/

ChurnSignal estimates the probability that a telecom customer will leave using a trained Random Forest. The project extends the original Customer-Churn coursework repository: it retains its Flask prediction contract and HTTP-based batch pipeline, and adds a responsive browser dashboard, reproducible model evaluation, deployment configuration and regression tests.

## Quick start (Python 3.12)

Run from the project root.

```bash
python -m venv .venv
# macOS / Linux:
source .venv/bin/activate
# Windows PowerShell (instead of the line above):
# .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m app.main
```

Open **http://localhost:8000/**. Model artifacts are bundled; training is not required to start the API. No API key, frontend build, database or third-party service is needed.

The user interface has three sections:
- **Risk assessment:** enter a customer profile or load the bundled example, then view the predicted probability and Yes/No outcome.
- **Batch scoring:** download the example CSV or upload your own (UTF-8, at most 500 customers, 2 MB per request); see scores, row validation failures and download a results CSV.
- **Model performance:** holdout metrics, confusion matrix and reproducible model configuration.

## Coursework API

The existing API remains available on port 8000, and uses the original top-level `customer` JSON structure and exact prediction response keys.

```bash
curl http://localhost:8000/health
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d @test_data/sample_input.json
```

Use `curl.exe` on Windows PowerShell. The JSON file contains every supported field. The 19 base fields are required; the two engineered fields `tenure_years` and `spend_per_month` are optional and calculated from tenure and charges when absent. The supplied engineered values are accepted for existing clients. Blank/null TotalCharges uses the trained numerical imputer. Other numeric values must be finite and non-negative; tenure must be a whole number and SeniorCitizen must be 0 or 1. Categorical values must match the supported telecom feature categories. Missing or malformed input produces HTTP 400 with an error message.

| Endpoint | Behavior |
| --- | --- |
| GET / | Dashboard |
| GET /health | Returns {"status":"ok"} |
| POST /predict | Returns churn_probability (0–1), churn_prediction (Yes/No) |
| POST /api/batch | Multipart CSV with file field; returns summary and row-level results |
| GET /api/model | Holdout metrics and metadata |
| GET /sample.csv | Sample customer CSV download |

A score of 0.5 or above results in Yes; below 0.5 results in No (threshold is applied before the response is rounded). Scores are model estimates, not calibrated guarantees.

## Required HTTP batch scoring

Leave the server running and open a second terminal.

```bash
python batch.py --input test_data/all_customers.csv
```

The CLI sends every customer row to `/predict` separately, preserves original input columns in `scored_customers.csv`, adds probability, prediction and request_error, and logs total requests, successful requests, failures and mean probability in `logs/batch_log.txt`. The process exits nonzero on row failures. A successful sample run is bundled. It can also run against a deployed server:

```bash
python batch.py --input test_data/all_customers.csv --api-url https://YOUR-SERVICE.onrender.com/predict --output scored_customers.csv
```

For nightly execution, schedule the command on a trusted system using cron or Task Scheduler with an absolute input/output path and the Python interpreter in the project's virtual environment. The browser upload is for interactive scoring, while the CLI exercises the original required HTTP integration.

## Train and evaluate

```bash
python train_model.py
```

The supplied `gold_churn_data.csv` contains 7,032 rows from the course reference archive. The original and reference projects contained byte-identical sample CSVs. The training script uses the same feature contract and original 200-tree depth-8 Random Forest design, excludes identifiers and the export index, converts numeric fields, encodes Yes/No labels, imputes numeric missing values and one-hot encodes categoricals. It fits preprocessing only on the 80% training partition before measuring the 20% stratified holdout with seed 42. It then fits fresh artifacts on all available rows for deployment.

The held-out metrics (not measured on the full-data deployment model) are recorded in `app/model_metrics.json`:

| Metric | Score |
|---|---:|
| Accuracy | 79.53% |
| Precision | 65.14% |
| Recall | 49.47% |
| F1 | 56.23% |
| ROC AUC | 83.59% |

Recall is moderate: the model can miss churners. Use the score as a prioritization aid and evaluate model fairness, calibration, and performance on new data before any operational use. Demographic fields are retained for coursework compatibility; review whether they are appropriate before real-world deployment.

Only use trusted model artifacts; loading pickle/joblib files from untrusted sources is unsafe. Keep scikit-learn pinned to the version that trained the bundle. Dataset provenance: the gold training CSV was supplied in the reference archive. It is included in the ZIP for local retraining but deliberately ignored by Git, preserving the original repository policy. Only force-add the dataset if the course permits redistribution. The hosted demo does not need the training CSV; a Git-only clone needs the course dataset supplied separately for retraining.

## Deploy to Render (Docker)

1. Push the project to the existing GitHub repository.
2. In Render, choose a new Web Service and connect that repository, using Docker as the runtime (or use New Blueprint with the included `render.yaml`).
3. Use the repository root and included Dockerfile. The container starts Gunicorn with one worker, four threads, access logs and a 120-second timeout. It binds to `0.0.0.0:$PORT` (defaults to 8000).
4. Health-check path: `/health`. No environment variables or secrets are required for the demo.
5. Open the assigned HTTPS service URL and test both the home page and health endpoint.

The provided blueprint uses the free plan; review available plans and platform limits in your account. Free hosting may sleep or cold-start. The public demonstration has no login, persistent customer store or account-level rate limits. Do not upload production customer data or sensitive personal information; add access controls, rate limits, appropriate data handling and observability before real deployment.

Test locally under Gunicorn (Linux/macOS):

```bash
python -m gunicorn --bind 0.0.0.0:8000 --workers 1 --threads 4 --timeout 120 app.main:app
```

Or using Docker:

```bash
docker build -t churnsignal .
docker run --rm -p 8000:8000 churnsignal
```

Docker and hosted deployment require an available Docker engine/hosting account. The local Gunicorn startup and endpoints have been exercised; this archive does not create a live hosted service.

## Tests

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

Tests cover the dashboard, health, prediction contract, malformed and invalid input, engineered features, sample batch scoring, partial failures, oversized uploads and model metrics. GitHub Actions runs the tests on pushes and pull requests.

## Model maintenance plan

- **Retraining:** use newly labeled customer outcomes each month or after major pricing/product changes. Evaluate a fresh holdout and compare accuracy, precision, recall, F1, ROC AUC and business costs against the prior version before promotion.
- **Data drift:** compare monthly tenure and charges means, contract mix and category distributions against the training baseline in model_metrics.json. Investigate material shifts; use distribution metrics such as PSI when enough observations are available.
- **Prediction drift:** track the CLI log's mean predicted probability and score distribution, failure rate, and eventual actual outcomes. Input or prediction drift does not by itself prove a loss of accuracy.
- **Versioning:** publish model.pkl, transformer.pkl, feature_schema.pkl and model_metrics.json together in a tagged Git release. Record source dataset, training date, model version, dependency pins and measured results. Retain a known-good release for rollback.

## Files

```text
app/                 Flask API, inference helpers, matched artifacts
  templates/         Browser dashboard
  static/            Responsive CSS and client-side JS
test_data/           Existing example JSON and CSV
tests/               Regression tests
gold_churn_data.csv  Course-supplied training data
train_model.py       Reproducible model training
batch.py             HTTP-based batch scoring
scored_customers.csv Example CLI output
logs/batch_log.txt   Example batch log
Dockerfile           Production container
render.yaml          Render blueprint
.github/workflows/   Continuous integration
```

## Scope

This update was based on the repository's documented coursework requirements and the provided reference archive, rather than a separate official rubric. It preserves the expected API and batch interface, training and maintenance plan; confirm any institution-specific submission rules separately.

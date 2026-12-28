# ChurnSignal local verification

Tested using Python 3.12, scikit-learn 1.8.0, Flask 3.1.2 and Gunicorn 23.0.0.

- Retraining completed from the provided 7,032-row course dataset; model, transformer, schema and evaluation metadata regenerated together.
- 24 regression tests passed.
- Gunicorn startup and health endpoint passed.
- HTTP batch CLI: 100 requests, 100 successful predictions, 0 failures; mean predicted probability 0.2697. See bundled logs/batch_log.txt and scored_customers.csv.
- Browser batch endpoint: all 100 sample rows passed via Flask regression tests.
- JavaScript syntax check passed with Node.
- Browser rendering and interaction were not visually verified: the local Chromium executable was unavailable, and installation was blocked.
- Docker/Render configuration is supplied; container build and actual Render hosting were not exercised in this environment.

The checks above verify local API behavior, not production readiness for sensitive customer information or any guarantee of coursework grading.

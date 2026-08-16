"""
main.py

Real-time inference API for the customer churn model.

Run from the project root as a module (this matters -- it's what makes the
relative imports below work, and what the auto-grader invokes):

    cd customer-churn-api
    python -m app.main

Listens on localhost:8000.
"""

import logging

from flask import Flask, request, jsonify

from app.utils import load_artifacts, predict_churn, InvalidCustomerPayload

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

app = Flask(__name__)

# Load the model, transformer, and feature schema once at startup rather than
# on every request -- this is the main reason the API can serve requests in
# milliseconds instead of re-reading pickles from disk each time.
try:
    model, transformer, schema = load_artifacts()
    logger.info("Model, transformer, and feature schema loaded successfully.")
except FileNotFoundError as e:
    # Fail loudly at startup rather than on the first request -- easier to
    # debug a crash on `python -m app.main` than a mysterious 500 later.
    logger.error(str(e))
    raise


@app.route("/predict", methods=["POST"])
def predict():
    body = request.get_json(silent=True)

    if body is None or "customer" not in body:
        logger.warning("Rejected request: missing 'customer' key in request body.")
        return jsonify({"error": "Request body must be JSON with a top-level 'customer' object."}), 400

    try:
        result = predict_churn(body["customer"], model, transformer, schema)
    except InvalidCustomerPayload as e:
        logger.warning(f"Rejected request: {e}")
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        # Anything unexpected (bad types, transformer edge cases, etc.) --
        # log the full detail server-side, but keep the client response
        # generic so internals aren't leaked over the API.
        logger.exception("Unexpected error during prediction.")
        return jsonify({"error": "Internal error while generating prediction."}), 500

    logger.info(f"Prediction served: {result}")
    return jsonify(result), 200


@app.route("/health", methods=["GET"])
def health():
    """Simple liveness check -- not required by the assignment spec, but
    useful for the batch script (and any future monitoring) to confirm the
    API is up before sending real traffic."""
    return jsonify({"status": "ok"}), 200


if __name__ == "__main__":
    app.run(host="localhost", port=8000)

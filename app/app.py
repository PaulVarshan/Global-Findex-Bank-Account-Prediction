"""Flask web application for Global Findex bank account ownership prediction.

Run from the repository root:
    python app/app.py
"""

import os
import sys
from pathlib import Path

from flask import Flask, jsonify, render_template, request

# Ensure repository root is importable when launching `python app/app.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DEFAULT_MODEL_VERSION, VALID_REGIONS
from src.predict import BankAccountPredictor

app = Flask(
    __name__,
    template_folder=str(Path(__file__).resolve().parent / "templates"),
    static_folder=str(Path(__file__).resolve().parent / "static"),
)

predictor = BankAccountPredictor()


@app.route("/health", methods=["GET"])
def health():
    """Return service health and loaded model status."""
    return jsonify(
        {
            "status": "ok" if predictor.models else "degraded",
            "loaded_models": sorted(predictor.models.keys()),
            "load_errors": predictor.load_errors,
        }
    )


def _handle_prediction_request():
    if not request.is_json:
        return jsonify({"error": ["Request Content-Type must be application/json."]}), 400

    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": ["Invalid JSON payload."]}), 400

    model_version = data.get("model_version", DEFAULT_MODEL_VERSION)
    results, errors = predictor.predict(data, model_version=model_version)

    if errors:
        status_code = 503 if any("unavailable" in e for e in errors) else 400
        return jsonify({"error": errors}), status_code

    return jsonify({"model_version": model_version, "results": results})


@app.route("/predict", methods=["POST"])
def predict_api():
    """JSON prediction endpoint."""
    return _handle_prediction_request()


@app.route("/", methods=["GET", "POST"])
def home():
    """Render the interactive web UI or process JSON prediction requests."""
    if request.method == "POST":
        return _handle_prediction_request()
    return render_template("index.html", regions=VALID_REGIONS)


if __name__ == "__main__":
    debug_mode = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    port = int(os.environ.get("PORT", "5000"))
    app.run(host="127.0.0.1", port=port, debug=debug_mode)

"""Flask API for accent + age inference."""
from __future__ import annotations

import logging
from http import HTTPStatus

from flask import Flask, jsonify, request
from flask_cors import CORS

from flask_app.service import DEVICE, run_inference

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app)


@app.get("/health")
def health_check():
    return jsonify({"status": "ok", "device": str(DEVICE)})


@app.post("/api/predict")
def predict():
    if "audio" not in request.files:
        return (
            jsonify({"error": "No audio file provided. Expected multipart/form-data with 'audio'."}),
            HTTPStatus.BAD_REQUEST,
        )

    file_storage = request.files["audio"]
    audio_bytes = file_storage.read()
    if not audio_bytes:
        return (
            jsonify({"error": "Uploaded file is empty."}),
            HTTPStatus.BAD_REQUEST,
        )

    try:
        result = run_inference(audio_bytes)
    except FileNotFoundError as exc:
        logger.exception("Missing model file")
        return (jsonify({"error": str(exc)}), HTTPStatus.SERVICE_UNAVAILABLE)
    except Exception:
        logger.exception("Inference failed")
        return (jsonify({"error": "Failed to run inference."}), HTTPStatus.INTERNAL_SERVER_ERROR)

    payload = {
        "accent": result["accent"],
        "accent_confidence": result["accent_confidence"],
        "cuisine": result["cuisine"],
        "age_group": result["age_group"],
        "age_confidence": result["age_confidence"],
        "device": str(DEVICE),
    }
    return jsonify(payload)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000, debug=False)

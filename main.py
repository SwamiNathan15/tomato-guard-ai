"""Production entry point that extends the prototype Flask app additively."""

from __future__ import annotations

import logging
import os
import uuid
from io import BytesIO
from pathlib import Path
from typing import Any

from flask import jsonify, render_template, request, send_from_directory
from PIL import Image, UnidentifiedImageError
from werkzeug.exceptions import RequestEntityTooLarge

from app import app, solutions_db
from scout.chat import (
    ChatConfigurationError,
    ChatProviderError,
    ChatResponseError,
    InsufficientGuideContext,
    ask_follow_up_questions,
    build_plan,
)
from scout.gate import apply_gate, confidence_threshold
from scout.guides import get_reviewed_guide, get_solutions
from scout.i18n import TAMIL_REVIEW_NOTICE, is_supported_language, message
from scout.model import model_status, predict_image
from scout.storage import get_scan, record_scan, set_feedback

logger = logging.getLogger(__name__)
MAX_UPLOAD_BYTES = 5 * 1024 * 1024
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
UPLOAD_DIR = Path(os.environ.get("TOMATO_GUARD_UPLOAD_DIR", "/tmp/tomato_guard_uploads"))
GUIDES_DIR = Path(__file__).resolve().parent / "data" / "guides"
MODEL_VERSION = os.environ.get("MODEL_VERSION", "unknown")

# Allow small multipart headers while enforcing the actual file limit below.
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES + 64 * 1024


class UploadValidationError(ValueError):
    """An uploaded image did not meet the accepted format or size requirements."""


def validate_image_upload(filename: str, data: bytes) -> str:
    """Validate extension, byte size, and image readability; return normalized suffix."""
    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise UploadValidationError("Choose a JPG, JPEG, PNG, or WEBP image.")
    if not data:
        raise UploadValidationError("The uploaded image is empty.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise UploadValidationError("The image must be 5 MB or smaller.")

    try:
        with Image.open(BytesIO(data)) as image:
            image.verify()
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as error:
        raise UploadValidationError("The uploaded file is not a readable image.") from error
    return suffix


def _prediction(image_bytes: bytes) -> dict[str, Any]:
    """Use the model when available and preserve the original simulation as fallback."""
    prediction = predict_image(image_bytes)
    if prediction is not None:
        return prediction
    return {
        "predicted_class": "Tomato_Septoria_leaf_spot",
        "confidence": 94.24,
        "top3": [],
    }


def _diagnosis(image_bytes: bytes) -> dict[str, Any]:
    """Apply prediction, safe advice lookup, and confidence gating."""
    prediction = _prediction(image_bytes)
    solutions = get_solutions(
        prediction["predicted_class"],
        solutions_db,
        guides_dir=GUIDES_DIR,
    )
    gated = apply_gate(
        prediction["predicted_class"],
        prediction["confidence"],
        solutions,
    )
    return {
        **gated,
        "predicted_class": prediction["predicted_class"],
        "top3": prediction["top3"],
    }


def _save_upload(image_bytes: bytes, suffix: str) -> str:
    """Write a validated image under an unpredictable UUID-based filename."""
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    filename = f"{uuid.uuid4().hex}{suffix}"
    (UPLOAD_DIR / filename).write_bytes(image_bytes)
    return filename


def _read_upload() -> tuple[bytes, str]:
    """Read and validate the uploaded image from the current Flask request."""
    upload = request.files.get("image")
    if upload is None or not upload.filename:
        raise UploadValidationError("Choose an image to upload.")
    image_bytes = upload.stream.read(MAX_UPLOAD_BYTES + 1)
    return image_bytes, validate_image_upload(upload.filename, image_bytes)


def _log_scan(diagnosis: dict[str, Any], image_filename: str) -> str:
    """Persist only diagnosis metadata and the generated image filename."""
    status = model_status()
    model_version = MODEL_VERSION if status["status"] == "loaded" else "simulation"
    return record_scan(
        predicted_class=diagnosis["predicted_class"],
        confidence=diagnosis["confidence"],
        model_version=model_version,
        image_filename=image_filename,
    )


@app.get("/uploads/<name>")
def uploaded_image(name: str):
    """Serve images saved for the browser preview."""
    return send_from_directory(UPLOAD_DIR, name)


@app.get("/health")
def health():
    """Expose process and lazy model status for deployment checks."""
    return jsonify({"status": "ok", "model": model_status()})


@app.get("/chat")
def chat_page():
    """Render the separate follow-up chat page."""
    return render_template("chat.html")


@app.errorhandler(RequestEntityTooLarge)
def upload_too_large(_error: RequestEntityTooLarge):
    """Return a short error in the format expected by HTML and API clients."""
    if request.path.startswith("/api/"):
        return jsonify({"error": "The image must be 5 MB or smaller."}), 413
    return "The image must be 5 MB or smaller.", 413


def handle_upload():
    """Handle the prototype's POST /upload route without changing its template."""
    try:
        image_bytes, suffix = _read_upload()
    except UploadValidationError as error:
        return str(error), 400

    try:
        filename = _save_upload(image_bytes, suffix)
    except OSError:
        logger.exception("Could not save uploaded image")
        return "The image could not be saved. Please try again.", 500

    diagnosis = _diagnosis(image_bytes)
    _log_scan(diagnosis, filename)
    return render_template(
        "index.html",
        result=diagnosis["result"],
        confidence=f'{diagnosis["confidence"]:.2f}%',
        danger=diagnosis["danger"],
        solution=diagnosis["solution"],
        image_url=f"/uploads/{filename}",
    )


@app.post("/api/diagnose")
def diagnose_api():
    """Run the same upload pipeline and return a JSON diagnosis."""
    try:
        image_bytes, suffix = _read_upload()
    except UploadValidationError as error:
        return jsonify({"error": str(error)}), 400

    try:
        filename = _save_upload(image_bytes, suffix)
    except OSError:
        logger.exception("Could not save uploaded image")
        return jsonify({"error": "The image could not be saved. Please try again."}), 500

    diagnosis = _diagnosis(image_bytes)
    scan_id = _log_scan(diagnosis, filename)
    return jsonify(
        {
            "class": diagnosis["result"],
            "predicted_class": diagnosis["predicted_class"],
            "confidence": round(diagnosis["confidence"], 2),
            "gated": diagnosis["gated"],
            "solutions": diagnosis["solution"],
            "top3": diagnosis["top3"],
            "scan_id": scan_id,
        }
    )


@app.post("/api/feedback")
def feedback_api():
    """Store a helpful yes/no response for a recorded scan."""
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Send a JSON object with scan_id and helpful."}), 400

    scan_id = payload.get("scan_id")
    helpful = payload.get("helpful")
    if not isinstance(scan_id, str) or not scan_id:
        return jsonify({"error": "scan_id is required."}), 400
    if not isinstance(helpful, str) or helpful.lower() not in {"yes", "no"}:
        return jsonify({"error": "helpful must be yes or no."}), 400

    feedback = helpful.lower()
    if not set_feedback(scan_id, feedback):
        return jsonify({"error": "Scan not found."}), 404
    return jsonify({"scan_id": scan_id, "helpful": feedback})


def _chat_json(payload: dict[str, Any], language: str):
    """Add the required review notice to all Tamil-language API responses."""
    if language == "ta":
        payload["translation_review"] = TAMIL_REVIEW_NOTICE
    return jsonify(payload)


@app.post("/api/chat")
def chat_api():
    """Ask follow-up questions, then produce a plan constrained to a reviewed guide."""
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Send a JSON object with scan_id and language."}), 400

    scan_id = payload.get("scan_id")
    language = payload.get("language", "en")
    if not isinstance(scan_id, str) or not scan_id:
        return jsonify({"error": "scan_id is required."}), 400
    if not isinstance(language, str) or not is_supported_language(language):
        return jsonify({"error": "language must be en or ta."}), 400

    scan = get_scan(scan_id)
    if scan is None:
        return _chat_json({"error": "Scan not found."}, language), 404
    if scan["model_version"] == "simulation":
        return _chat_json(
            {"error": message("simulation", language), "gated": True},
            language,
        ), 409
    if scan["confidence"] < confidence_threshold():
        return _chat_json(
            {"error": message("retake", language), "gated": True},
            language,
        ), 409

    guide = get_reviewed_guide(str(scan["predicted_class"]), GUIDES_DIR)
    if guide is None:
        return _chat_json(
            {"error": message("guide_review_needed", language), "code": "guide_not_reviewed"},
            language,
        ), 409

    answers = payload.get("answers")
    try:
        if answers is None:
            result = ask_follow_up_questions(guide, language)
            if result["needs_expert"] and not result["questions"]:
                result["expert_message"] = message("symptoms_missing", language)
            return _chat_json({"phase": "follow_up", **result}, language)

        if (
            not isinstance(answers, list)
            or not 1 <= len(answers) <= 2
            or any(not isinstance(answer, str) or not answer.strip() or len(answer) > 500 for answer in answers)
        ):
            return _chat_json(
                {"error": "answers must contain one or two non-empty answers, each up to 500 characters."},
                language,
            ), 400

        result = build_plan(guide, answers, language)
        response = {"phase": "plan", **result}
        if result["needs_expert"]:
            response["expert_message"] = message("expert", language)
        return _chat_json(response, language)
    except InsufficientGuideContext:
        return _chat_json(
            {"error": message("symptoms_missing", language), "code": "symptoms_missing"},
            language,
        ), 409
    except ChatConfigurationError as error:
        logger.error("Chat configuration error: %s", error)
        return _chat_json({"error": str(error)}, language), 503
    except ChatProviderError:
        logger.exception("Anthropic chat request failed")
        return _chat_json(
            {"error": "The chat service is temporarily unavailable."},
            language,
        ), 502
    except ChatResponseError:
        logger.exception("Anthropic returned an invalid constrained response")
        return _chat_json(
            {"error": "The chat response could not be safely validated."},
            language,
        ), 502


# Keep app.py unchanged while replacing only its registered POST handler.
app.view_functions["upload"] = handle_upload

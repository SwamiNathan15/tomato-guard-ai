"""Confidence gate for safe, low-confidence diagnosis responses."""

from __future__ import annotations

import os
from typing import Any

RETAKE_MESSAGE = (
    "Please retake the photo in daylight, close to one leaf, "
    "or ask a local agriculture officer."
)
RETAKE_TIPS = [
    "Retake the photo in daylight, close to one leaf.",
    "Ask a local agriculture officer.",
]


def confidence_threshold() -> float:
    """Read and validate the configured minimum confidence percentage."""
    try:
        threshold = float(os.environ.get("CONFIDENCE_THRESHOLD", "60"))
    except ValueError as error:
        raise ValueError("CONFIDENCE_THRESHOLD must be a number from 0 to 100") from error
    if not 0 <= threshold <= 100:
        raise ValueError("CONFIDENCE_THRESHOLD must be a number from 0 to 100")
    return threshold


def apply_gate(
    predicted_class: str,
    confidence: float,
    solutions: list[str],
) -> dict[str, Any]:
    """Build the existing template variables, withholding treatment when unsure."""
    if confidence < confidence_threshold():
        return {
            "result": RETAKE_MESSAGE,
            "confidence": confidence,
            "danger": "⚪ RETAKE PHOTO",
            "solution": RETAKE_TIPS.copy(),
            "gated": True,
        }

    danger = "🟢 HEALTHY" if predicted_class.endswith("healthy") else "🟠 ACT SOON"
    return {
        "result": predicted_class,
        "confidence": confidence,
        "danger": danger,
        "solution": solutions,
        "gated": False,
    }

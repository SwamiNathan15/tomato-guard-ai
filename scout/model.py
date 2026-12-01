"""Model loading and image prediction without Flask dependencies."""

from __future__ import annotations

import json
import logging
import threading
from io import BytesIO
from pathlib import Path
from typing import Any

from PIL import Image

logger = logging.getLogger(__name__)

MODEL_PATH = Path(__file__).resolve().parents[1] / "model.h5"
CLASS_NAMES_PATH = Path(__file__).resolve().parents[1] / "class_names.json"

_model: Any | None = None
_model_attempted = False
_model_error: str | None = None
_model_lock = threading.Lock()


def _set_unavailable(error: Exception | str) -> None:
    """Record an inference failure and make the fallback visible in logs."""
    global _model_error
    _model_error = str(error)
    logger.warning("Disease model unavailable; simulated diagnosis will be used: %s", error)


def _is_lfs_pointer(path: Path) -> bool:
    """Check the Git LFS signature before passing a pointer to Keras."""
    with path.open("rb") as model_file:
        return model_file.read(128).startswith(b"version https://git-lfs.github.com/spec/v1")


def _get_model() -> Any | None:
    """Load the Keras model at most once, on the first inference request."""
    global _model, _model_attempted, _model_error

    with _model_lock:
        if _model_attempted:
            return _model
        _model_attempted = True

        try:
            if not MODEL_PATH.is_file():
                raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")
            if _is_lfs_pointer(MODEL_PATH):
                raise ValueError("model.h5 is a Git LFS pointer; fetch the actual model file")

            import tensorflow as tf

            _model = tf.keras.models.load_model(MODEL_PATH, compile=False)
            _class_names()
            _input_dimensions(_model.input_shape)
            _model_error = None
        except Exception as error:
            _set_unavailable(error)
            _model = None

    return _model


def _class_names() -> list[str]:
    """Load class names ordered by the integer indices in class_names.json."""
    with CLASS_NAMES_PATH.open(encoding="utf-8") as names_file:
        name_to_index = json.load(names_file)

    if not isinstance(name_to_index, dict):
        raise ValueError("class_names.json must contain a name-to-index object")
    ordered = sorted(name_to_index.items(), key=lambda item: item[1])
    indices = [index for _, index in ordered]
    if indices != list(range(len(ordered))):
        raise ValueError("class_names.json indices must be unique and contiguous from zero")
    return [name for name, _ in ordered]


def _input_dimensions(input_shape: Any) -> tuple[int, int, int]:
    """Return fixed height, width, and RGB channel dimensions from the model."""
    if isinstance(input_shape, list):
        if len(input_shape) != 1:
            raise ValueError("Only models with a single image input are supported")
        input_shape = input_shape[0]
    if len(input_shape) != 4:
        raise ValueError(f"Expected a four-dimensional model input, got {input_shape}")

    height, width, channels = input_shape[1:]
    if height is None or width is None or channels != 3:
        raise ValueError(f"Expected fixed image dimensions with three channels, got {input_shape}")
    return int(height), int(width), int(channels)


def _model_has_preprocessing(model: Any) -> bool:
    """Avoid scaling images twice when scaling is already part of the model."""
    for layer in getattr(model, "layers", ()):
        class_name = type(layer).__name__.lower()
        module_name = type(layer).__module__.lower()
        layer_name = str(getattr(layer, "name", "")).lower()
        if (
            class_name in {"rescaling", "normalization"}
            or "preprocessing" in module_name
            or "preprocess" in layer_name
        ):
            return True
    return False


def _prepare_image(image_bytes: bytes, model: Any) -> Any:
    """Decode, resize, and scale image bytes to the model's input batch shape."""
    import numpy as np

    height, width, _ = _input_dimensions(model.input_shape)
    with Image.open(BytesIO(image_bytes)) as image:
        resized = image.convert("RGB").resize((width, height))
        pixels = np.asarray(resized, dtype=np.float32)

    if not _model_has_preprocessing(model):
        pixels /= 255.0
    return np.expand_dims(pixels, axis=0)


def predict_image(image_bytes: bytes) -> dict[str, Any] | None:
    """Return top-1 and top-3 predictions, or None when inference is unavailable."""
    model = _get_model()
    if model is None:
        return None

    try:
        import numpy as np

        class_names = _class_names()
        scores = np.asarray(model.predict(_prepare_image(image_bytes, model), verbose=0))
        if scores.ndim != 2 or scores.shape[0] != 1 or scores.shape[1] != len(class_names):
            raise ValueError(f"Unexpected model output shape: {scores.shape}")

        values = scores[0]
        top_indices = np.argsort(values)[::-1][:3]
        top3 = [
            {"class": class_names[int(index)], "confidence": float(values[index]) * 100}
            for index in top_indices
        ]
        top = top3[0]
        return {
            "predicted_class": top["class"],
            "confidence": top["confidence"],
            "top3": top3,
        }
    except Exception as error:
        _set_unavailable(error)
        return None


def model_status() -> dict[str, Any]:
    """Load once if needed, then describe model availability for health checks."""
    _get_model()
    if _model_error is not None:
        return {"status": "unavailable", "loaded": False, "error": _model_error}
    if _model is not None:
        return {"status": "loaded", "loaded": True, "error": None}
    return {"status": "not_loaded", "loaded": False, "error": None}


def _reset_model_state() -> None:
    """Reset cached state for isolated tests."""
    global _model, _model_attempted, _model_error
    with _model_lock:
        _model = None
        _model_attempted = False
        _model_error = None

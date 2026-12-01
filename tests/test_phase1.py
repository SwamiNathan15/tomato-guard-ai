from __future__ import annotations

import re
from io import BytesIO

import numpy as np
import pytest
from PIL import Image

import main
from scout import model
from scout.gate import RETAKE_MESSAGE, apply_gate
from scout.guides import get_solutions, normalize
from scout import storage


def image_bytes() -> bytes:
    output = BytesIO()
    Image.new("RGB", (4, 4), color="green").save(output, format="PNG")
    return output.getvalue()


def test_normalize_collapses_underscores_and_lowercases():
    assert normalize("Tomato__Target___Spot") == "tomato_target_spot"


def test_solution_lookup_matches_normalized_name():
    advice = ["Use existing advice."]
    assert get_solutions("Tomato_Target_Spot", {"Tomato__Target_Spot": advice}) == advice


def test_gate_recommends_retake_below_threshold(monkeypatch):
    monkeypatch.setenv("CONFIDENCE_THRESHOLD", "60")

    result = apply_gate("Tomato_Early_blight", 59.99, ["Existing treatment"])

    assert result["gated"] is True
    assert result["result"] == RETAKE_MESSAGE
    assert result["solution"]
    assert result["solution"] != ["Existing treatment"]


def test_gate_keeps_solutions_at_threshold(monkeypatch):
    monkeypatch.setenv("CONFIDENCE_THRESHOLD", "60")
    advice = ["Existing treatment"]

    result = apply_gate("Tomato_Early_blight", 60, advice)

    assert result["gated"] is False
    assert result["solution"] == advice


def test_upload_validation_rejects_bad_extension():
    with pytest.raises(main.UploadValidationError, match="JPG"):
        main.validate_image_upload("leaf.gif", image_bytes())


def test_upload_validation_rejects_oversized_file():
    oversized = b"x" * (main.MAX_UPLOAD_BYTES + 1)

    with pytest.raises(main.UploadValidationError, match="5 MB"):
        main.validate_image_upload("leaf.png", oversized)


def test_upload_validation_rejects_unreadable_image():
    with pytest.raises(main.UploadValidationError, match="readable image"):
        main.validate_image_upload("leaf.png", b"not an image")


def test_lfs_pointer_falls_back_without_crashing(tmp_path, monkeypatch, caplog):
    pointer = tmp_path / "model.h5"
    pointer.write_text(
        "version https://git-lfs.github.com/spec/v1\n"
        "oid sha256:" + "0" * 64 + "\nsize 100\n",
        encoding="ascii",
    )
    monkeypatch.setattr(model, "MODEL_PATH", pointer)
    model._reset_model_state()

    assert model.predict_image(image_bytes()) is None
    assert model.model_status()["status"] == "unavailable"
    assert "Git LFS pointer" in caplog.text


def test_preprocess_scales_only_when_model_has_no_preprocessor():
    class Model:
        input_shape = (None, 4, 4, 3)
        layers = []

    batch = model._prepare_image(image_bytes(), Model())

    assert batch.shape == (1, 4, 4, 3)
    assert batch.dtype == np.float32
    assert batch[0, 0, 0, 1] == pytest.approx(128 / 255)


def test_preprocess_does_not_scale_with_rescaling_layer():
    class Rescaling:
        name = "rescaling"

    class Model:
        input_shape = (None, 4, 4, 3)
        layers = [Rescaling()]

    batch = model._prepare_image(image_bytes(), Model())

    assert batch[0, 0, 0, 1] == 128


def test_prediction_returns_class_confidence_and_top_three(monkeypatch):
    class Model:
        input_shape = (None, 4, 4, 3)
        layers = []

        def predict(self, _batch, verbose):
            assert verbose == 0
            return np.array([[0.01, 0.02, 0.03, 0.04, 0.8, 0.05, 0.01, 0.01, 0.01, 0.02]])

    monkeypatch.setattr(model, "_get_model", lambda: Model())

    result = model.predict_image(image_bytes())

    assert result["predicted_class"] == "Tomato_Septoria_leaf_spot"
    assert result["confidence"] == pytest.approx(80)
    assert len(result["top3"]) == 3


def test_health_route_reports_model_status():
    response = main.app.test_client().get("/health")

    assert response.status_code == 200
    assert response.get_json()["status"] == "ok"
    assert "model" in response.get_json()


def test_post_upload_preserves_template_contract(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "UPLOAD_DIR", tmp_path)
    monkeypatch.setattr(storage, "DATABASE_PATH", tmp_path / "scans.sqlite3")
    monkeypatch.setattr(
        main,
        "_diagnosis",
        lambda _contents: {
            "result": "Tomato_Septoria_leaf_spot",
            "predicted_class": "Tomato_Septoria_leaf_spot",
            "confidence": 94.24,
            "danger": "🟠 ACT SOON",
            "solution": ["Existing advice"],
            "top3": [],
        },
    )

    client = main.app.test_client()
    response = client.post(
        "/upload",
        data={"image": (BytesIO(image_bytes()), "leaf.PNG")},
        content_type="multipart/form-data",
    )

    assert response.status_code == 200
    assert b"Tomato_Septoria_leaf_spot" in response.data
    assert b"94.24%" in response.data
    assert b"/uploads/" in response.data
    assert len(list(tmp_path.glob("*.png"))) == 1
    image_url = re.search(rb'src="([^"]+)"', response.data).group(1).decode()
    served_image = client.get(image_url)
    assert served_image.status_code == 200
    assert served_image.mimetype == "image/png"

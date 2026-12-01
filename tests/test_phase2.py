from __future__ import annotations

import json
import sqlite3
from io import BytesIO

from PIL import Image

import main
from scout import storage
from scout.guides import get_solutions


def image_bytes() -> bytes:
    output = BytesIO()
    Image.new("RGB", (4, 4), color="green").save(output, format="PNG")
    return output.getvalue()


def test_unreviewed_guide_uses_existing_database(tmp_path):
    guides_dir = tmp_path / "guides"
    guides_dir.mkdir()
    (guides_dir / "leaf.json").write_text(
        json.dumps(
            {
                "disease": "Tomato__Target_Spot",
                "organic_options": ["Unreviewed text"],
                "chemical_options": [],
                "reviewed_by": None,
                "reviewed_on": None,
            }
        ),
        encoding="utf-8",
    )
    existing = ["Existing approved fallback"]

    assert get_solutions(
        "Tomato_Target_Spot",
        {"Tomato__Target_Spot": existing},
        guides_dir,
    ) == existing


def test_reviewed_guide_supplies_advice(tmp_path):
    guides_dir = tmp_path / "guides"
    guides_dir.mkdir()
    (guides_dir / "leaf.json").write_text(
        json.dumps(
            {
                "disease": "Tomato_Target_Spot",
                "organic_options": ["Reviewed option"],
                "chemical_options": [],
                "reviewed_by": "Agronomist",
                "reviewed_on": "2026-12-01",
            }
        ),
        encoding="utf-8",
    )

    assert get_solutions("Tomato_Target_Spot", {}, guides_dir) == ["Reviewed option"]


def test_scan_storage_and_feedback(tmp_path, monkeypatch):
    database = tmp_path / "scans.sqlite3"
    monkeypatch.setattr(storage, "DATABASE_PATH", database)
    scan_id = storage.record_scan(
        predicted_class="Tomato_healthy",
        confidence=90.0,
        model_version="simulation",
        image_filename="uuid.png",
    )

    assert storage.set_feedback(scan_id, "yes") is True
    assert storage.set_feedback("missing", "no") is False
    with sqlite3.connect(database) as connection:
        row = connection.execute(
            "SELECT crop, district, feedback FROM scans WHERE id = ?",
            (scan_id,),
        ).fetchone()
    assert row == ("tomato", None, "yes")


def test_diagnose_api_returns_pipeline_result_and_scan_id(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "UPLOAD_DIR", tmp_path / "uploads")
    monkeypatch.setattr(storage, "DATABASE_PATH", tmp_path / "scans.sqlite3")
    monkeypatch.setattr(
        main,
        "_diagnosis",
        lambda _contents: {
            "result": "Tomato_healthy",
            "predicted_class": "Tomato_healthy",
            "confidence": 91.25,
            "gated": False,
            "solution": ["Existing advice"],
            "top3": [],
        },
    )

    response = main.app.test_client().post(
        "/api/diagnose",
        data={"image": (BytesIO(image_bytes()), "leaf.png")},
        content_type="multipart/form-data",
    )

    assert response.status_code == 200
    payload = response.get_json()
    assert payload["class"] == "Tomato_healthy"
    assert payload["confidence"] == 91.25
    assert payload["gated"] is False
    assert payload["solutions"] == ["Existing advice"]
    feedback = main.app.test_client().post(
        "/api/feedback",
        json={"scan_id": payload["scan_id"], "helpful": "no"},
    )
    assert feedback.status_code == 200
    assert feedback.get_json()["helpful"] == "no"


def test_feedback_api_validates_input(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DATABASE_PATH", tmp_path / "scans.sqlite3")
    client = main.app.test_client()

    response = client.post("/api/feedback", json={"scan_id": "missing", "helpful": "maybe"})

    assert response.status_code == 400
    assert response.get_json()["error"]

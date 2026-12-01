"""SQLite persistence for anonymous scan metadata and feedback."""

from __future__ import annotations

import os
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path

DATABASE_PATH = Path(
    os.environ.get("SCOUT_DATABASE_PATH", "/tmp/tomato_guard_scans.sqlite3")
)


def _connect() -> sqlite3.Connection:
    """Open the configured database and ensure the scans table exists."""
    connection = sqlite3.connect(DATABASE_PATH, timeout=10)
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS scans (
            id TEXT PRIMARY KEY,
            created_at TEXT NOT NULL,
            crop TEXT NOT NULL,
            predicted_class TEXT NOT NULL,
            confidence REAL NOT NULL,
            model_version TEXT NOT NULL,
            image_filename TEXT NOT NULL,
            district TEXT,
            feedback TEXT CHECK (feedback IS NULL OR feedback IN ('yes', 'no'))
        )
        """
    )
    return connection


def record_scan(
    predicted_class: str,
    confidence: float,
    model_version: str,
    image_filename: str,
) -> str:
    """Persist a scan without storing a person's identity or exact location."""
    scan_id = uuid.uuid4().hex
    created_at = datetime.now(timezone.utc).isoformat()
    connection = _connect()
    try:
        with connection:
            connection.execute(
                """
                INSERT INTO scans (
                    id, created_at, crop, predicted_class, confidence,
                    model_version, image_filename, district, feedback
                ) VALUES (?, ?, ?, ?, ?, ?, ?, NULL, NULL)
                """,
                (
                    scan_id,
                    created_at,
                    "tomato",
                    predicted_class,
                    confidence,
                    model_version,
                    image_filename,
                ),
            )
    finally:
        connection.close()
    return scan_id


def set_feedback(scan_id: str, helpful: str) -> bool:
    """Update an existing scan with a yes/no helpfulness response."""
    if helpful not in {"yes", "no"}:
        raise ValueError("helpful must be yes or no")
    connection = _connect()
    try:
        with connection:
            cursor = connection.execute(
                "UPDATE scans SET feedback = ? WHERE id = ?",
                (helpful, scan_id),
            )
            return cursor.rowcount == 1
    finally:
        connection.close()


def get_scan(scan_id: str) -> dict[str, str | float] | None:
    """Return the minimal diagnosis metadata needed for a follow-up chat."""
    connection = _connect()
    try:
        row = connection.execute(
            """
            SELECT predicted_class, confidence, model_version
            FROM scans WHERE id = ?
            """,
            (scan_id,),
        ).fetchone()
    finally:
        connection.close()
    if row is None:
        return None
    return {
        "predicted_class": row[0],
        "confidence": row[1],
        "model_version": row[2],
    }

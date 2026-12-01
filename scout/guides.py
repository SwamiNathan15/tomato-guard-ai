"""Disease advice lookup with safe fallback to the existing solutions database."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path

logger = logging.getLogger(__name__)


def normalize(name: str) -> str:
    """Collapse repeated underscores and lowercase a disease name."""
    return re.sub(r"_+", "_", name).lower()


def get_solutions(
    disease: str,
    solutions_db: dict[str, list[str]],
    guides_dir: Path | None = None,
) -> list[str]:
    """Return advice from a reviewed guide, otherwise match the existing database."""
    if guides_dir is not None and guides_dir.is_dir():
        for guide_path in guides_dir.glob("*.json"):
            try:
                with guide_path.open(encoding="utf-8") as guide_file:
                    guide = json.load(guide_file)
            except (OSError, json.JSONDecodeError) as error:
                logger.warning("Could not read guide %s: %s", guide_path.name, error)
                continue
            if not isinstance(guide, dict):
                logger.warning("Guide %s must contain a JSON object", guide_path.name)
                continue
            if normalize(str(guide.get("disease", ""))) != normalize(disease):
                continue
            if guide.get("reviewed_by") and guide.get("reviewed_on"):
                organic = guide.get("organic_options", [])
                chemical = guide.get("chemical_options", [])
                if isinstance(organic, list) and isinstance(chemical, list):
                    return organic + chemical
                logger.warning("Guide %s options must be lists", guide_path.name)
            break

    for key, advice in solutions_db.items():
        if normalize(key) == normalize(disease):
            return list(advice)
    return ["Consult an agricultural expert."]


def get_reviewed_guide(disease: str, guides_dir: Path) -> dict[str, object] | None:
    """Return a matching guide only when reviewer and date are both present."""
    for guide_path in guides_dir.glob("*.json"):
        try:
            with guide_path.open(encoding="utf-8") as guide_file:
                guide = json.load(guide_file)
        except (OSError, json.JSONDecodeError) as error:
            logger.warning("Could not read guide %s: %s", guide_path.name, error)
            continue
        if not isinstance(guide, dict):
            logger.warning("Guide %s must contain a JSON object", guide_path.name)
            continue
        if normalize(str(guide.get("disease", ""))) != normalize(disease):
            continue
        if guide.get("reviewed_by") and guide.get("reviewed_on"):
            return guide
        return None
    return None

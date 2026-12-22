"""Persistence for settings, recommendation history and the report library (JSON files
in ``storage/``), mirrored into Streamlit session state."""
from __future__ import annotations

import json
import uuid
from datetime import datetime
from pathlib import Path

from utils.config import HISTORY_PATH, REPORT_INDEX_PATH, REPORTS_DIR, SETTINGS_PATH, STORAGE_DIR

DEFAULT_SETTINGS = {
    "workspace_name": "Pakistan workspace",
    "language": "English + Urdu",      # crop name display
    "units": "Metric",                 # Metric (°C, mm) | Imperial (°F, in)
    "default_model": "Best model",     # "Best model" or a model name
    "top_n_alternatives": 4,
    "min_alt_probability": 0.0,        # hide alternatives below this probability
    "persist_history": True,
    "report_include_shap": True,
    "report_include_inputs": True,
    "report_include_evaluation": True,
}


def _read_json(path: Path, default):
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def _write_json(path: Path, data) -> None:
    STORAGE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, default=str)
    tmp.replace(path)


# ------------------------------------------------------------------ settings
def load_settings() -> dict:
    saved = _read_json(SETTINGS_PATH, {})
    return {**DEFAULT_SETTINGS, **{k: v for k, v in saved.items() if k in DEFAULT_SETTINGS}}


def save_settings(settings: dict) -> None:
    _write_json(SETTINGS_PATH, settings)


# ------------------------------------------------------------------ history
def load_history() -> list[dict]:
    return _read_json(HISTORY_PATH, [])


def save_history(history: list[dict]) -> None:
    _write_json(HISTORY_PATH, history)


def new_id(prefix: str) -> str:
    return f"{prefix}-{datetime.now():%Y%m%d%H%M%S}-{uuid.uuid4().hex[:4]}"


# ------------------------------------------------------------------ reports
def load_report_index() -> list[dict]:
    items = _read_json(REPORT_INDEX_PATH, [])
    for it in items:  # status reflects whether the file still exists
        it["status"] = "Ready" if (REPORTS_DIR / it["filename"]).exists() else "Missing file"
    return items


def save_report_index(items: list[dict]) -> None:
    _write_json(REPORT_INDEX_PATH, [{k: v for k, v in it.items() if k != "status"} for it in items])

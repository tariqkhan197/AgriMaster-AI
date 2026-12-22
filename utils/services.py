"""Streamlit glue: cached loading of data / models / explainers, session state, and the
end-to-end recommendation workflow used by the pages."""
from __future__ import annotations

from datetime import datetime

import joblib
import streamlit as st

from utils.config import (ALL_MODELS_PATH, CROP_INFO, DATASET_PATH, FEATURE_SHORT, FEATURES,
                          METRICS_PATH, MODEL_NAMES, PREPROCESSING_PATH, SHAP_GLOBAL_PATH)
from utils.data_processing import DatasetError, clean_dataset, load_dataset, quality_report
from utils.prediction import make_frame, predict
from utils.shap_explainer import CropExplainer
from utils.state import load_history, load_settings, new_id, save_history


# ------------------------------------------------------------------ data & models
def _mtime(path) -> float:
    return path.stat().st_mtime if path.exists() else 0.0


@st.cache_data(show_spinner=False)
def _load_data(_mtime_key: float):
    raw = load_dataset(DATASET_PATH)
    clean, log = clean_dataset(raw)
    return raw, clean, quality_report(raw), log


def get_data():
    """(raw_df, clean_df, quality_report, cleaning_log) or raises DatasetError."""
    return _load_data(_mtime(DATASET_PATH))


def artifacts_exist() -> bool:
    return all(p.exists() for p in (ALL_MODELS_PATH, PREPROCESSING_PATH, METRICS_PATH, SHAP_GLOBAL_PATH))


@st.cache_resource(show_spinner=False)
def _load_artifacts(_mtime_key: float):
    return {
        "models": joblib.load(ALL_MODELS_PATH),
        "preprocessing": joblib.load(PREPROCESSING_PATH),
        "metrics": joblib.load(METRICS_PATH),
        "shap_global": joblib.load(SHAP_GLOBAL_PATH),
    }


def get_artifacts():
    """Load trained artefacts; trains them once (with a spinner) if they are missing."""
    if not artifacts_exist():
        from utils.model_training import train_and_save
        with st.spinner("No trained models found - training Decision Tree, KNN and Random Forest (≈30 s)..."):
            train_and_save(verbose=False)
    return _load_artifacts(_mtime(METRICS_PATH))


def retrain():
    from utils.model_training import train_and_save
    metrics = train_and_save(verbose=False)
    _load_artifacts.clear()
    _explainer.clear()
    return metrics


@st.cache_resource(show_spinner=False)
def _explainer(model_name: str, _mtime_key: float) -> CropExplainer:
    art = get_artifacts()
    return CropExplainer(model_name, art["models"][model_name], art["preprocessing"]["X_train"])


def get_explainer(model_name: str) -> CropExplainer:
    return _explainer(model_name, _mtime(METRICS_PATH))


# ------------------------------------------------------------------ session state
def init_state():
    ss = st.session_state
    if "settings" not in ss:
        ss.settings = load_settings()
    if "history" not in ss:
        ss.history = load_history() if ss.settings.get("persist_history", True) else []
    ss.setdefault("selected_prediction", ss.history[0]["id"] if ss.history else None)


def settings() -> dict:
    init_state()
    return st.session_state.settings


def crop_label(code: str, lang: str | None = None) -> str:
    lang = lang or settings().get("language", "English + Urdu")
    en = CROP_INFO.get(code, {}).get("en", code)
    if lang == "English":
        return en
    if lang == "Urdu (Roman)":
        return code
    return f"{en} ({code})" if en != code else code


def crop_emoji(code: str) -> str:
    return CROP_INFO.get(code, {}).get("emoji", "🌱")


def active_model_name() -> str:
    s = settings()
    m = s.get("default_model", "Best model")
    if m in MODEL_NAMES:
        return m
    return get_artifacts()["metrics"]["best_model"]


def get_prediction(pred_id: str | None):
    for rec in st.session_state.get("history", []):
        if rec["id"] == pred_id:
            return rec
    return None


def run_recommendation(values: dict, entered: dict, model_name: str, warnings: list[str]) -> dict:
    """Predict + explain + record in history. ``values`` are in model units."""
    art = get_artifacts()
    s = settings()
    pipe = art["models"][model_name]
    result = predict(pipe, values, top_n=9)
    explanation = get_explainer(model_name).explain_instance(make_frame(values), result["crop"])
    record = {
        "id": new_id("REC"),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "model": model_name,
        "inputs": {f: float(values[f]) for f in FEATURES},
        "entered": entered,
        "units": s.get("units", "Metric"),
        "crop": result["crop"],
        "probability": result["probability"],
        "ranking": result["ranking"],
        "explanation": explanation,
        "warnings": warnings,
    }
    st.session_state.history.insert(0, record)
    st.session_state.selected_prediction = record["id"]
    st.session_state.last_prediction = record["id"]
    if s.get("persist_history", True):
        save_history(st.session_state.history)
    return record


def inputs_summary(inputs: dict) -> str:
    return (f"N {inputs['N']:.0f} · P {inputs['P']:.0f} · K {inputs['K']:.0f} · "
            f"{inputs['temperature']:.1f}°C · {inputs['humidity']:.0f}% · pH {inputs['ph']:.1f} · "
            f"{inputs['rainfall']:.0f} mm")


def explanation_sentences(rec: dict, n: int = 3) -> list[tuple[str, str]]:
    """Plain-language statements derived from the actual SHAP values of a prediction."""
    from utils.config import FEATURE_UNITS
    exp = rec["explanation"]
    rows = sorted(zip(exp["features"], exp["feature_values"], exp["shap_values"]),
                  key=lambda t: abs(t[2]), reverse=True)
    crop = crop_label(rec["crop"])
    out = []
    for f, v, sv in rows[:n]:
        name = FEATURE_SHORT[f]
        unit = FEATURE_UNITS[f]
        val = f"{v:.1f} {unit}" if unit != "pH" else f"pH {v:.1f}"
        if sv >= 0:
            title = f"{name} supported the result"
            body = (f"The reading of {val} raised the model's {crop} probability by "
                    f"{sv:+.3f} relative to the baseline of {exp['base_value']:.3f}.")
        else:
            title = f"{name} lowered the score"
            body = (f"At {val}, {name.lower()} pulled the {crop} probability down by "
                    f"{abs(sv):.3f} relative to the baseline.")
        out.append((title, body))
    return out

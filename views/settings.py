"""Page 8 - Settings."""
from datetime import datetime

import streamlit as st

from utils import services, ui
from utils.config import (APP_NAME, APP_VERSION, DATASET_PATH, FEATURES, MODEL_NAMES)
from utils.state import DEFAULT_SETTINGS, save_settings

raw, df, quality, _ = services.get_data()
art = services.get_artifacts()
metrics = art["metrics"]
s = services.settings()

ui.page_header("Preferences", "Settings", "Manage workspace defaults, measurement units, and preferences.")

if st.session_state.pop("settings_msg", None):
    st.success("Settings saved and applied.")

LANGS = ["English + Urdu", "English", "Urdu (Roman)"]
UNITS = ["Metric", "Imperial"]
MODELS = ["Best model"] + MODEL_NAMES

l, r = st.columns([1.75, 1], gap="medium")
with l:
    with st.container(key="card_ws"):
        ui.card_title("Workspace preferences", "Defaults used when starting a new assessment.")
        a, b = st.columns(2)
        ws = a.text_input("Workspace name", s["workspace_name"], max_chars=40)
        lang = b.selectbox("Language (crop names)", LANGS, index=LANGS.index(s["language"]),
                           help="Interface text is English. Controls how crop names are displayed, e.g. "
                                "'Wheat (Gandum)', 'Wheat' or 'Gandum'.")
        units = a.selectbox("Measurement units", UNITS, index=UNITS.index(s["units"]),
                            format_func=lambda u: "Metric (°C, mm, kg/ha)" if u == "Metric" else "Imperial (°F, in, kg/ha)",
                            help="Affects Crop Predictor inputs. Values are converted to °C / mm before prediction.")
        model = b.selectbox("Default prediction model", MODELS, index=MODELS.index(s["default_model"]),
                            format_func=lambda m: f"Best model ({metrics['best_model']})" if m == "Best model" else m)
        st.markdown('<div class="section-label">Crop recommendation preferences</div>', unsafe_allow_html=True)
        c, d = st.columns(2)
        top_n = c.slider("Alternative crops to show", 1, 9, int(s["top_n_alternatives"]))
        min_p = d.slider("Minimum probability for alternatives", 0.0, 0.5, float(s["min_alt_probability"]), 0.01,
                         format="%.2f")
        persist = st.toggle("Keep recommendation history between sessions (saved to storage/history.json)",
                            value=s["persist_history"])

with r:
    with st.container(key="card_rp"):
        ui.card_title("Report preferences", "Choose what to include by default.")
        inc_shap = st.toggle("Include SHAP explanations", value=s["report_include_shap"],
                             help="Feature contributions in field reports")
        inc_inputs = st.toggle("Include input readings", value=s["report_include_inputs"],
                               help="Soil and climate readings in exported PDFs")
        inc_eval = st.toggle("Include model evaluation", value=s["report_include_evaluation"],
                             help="Accuracy, precision, recall and F1 in reports")

new = {"workspace_name": ws.strip() or DEFAULT_SETTINGS["workspace_name"], "language": lang, "units": units,
       "default_model": model, "top_n_alternatives": top_n, "min_alt_probability": min_p, "persist_history": persist,
       "report_include_shap": inc_shap, "report_include_inputs": inc_inputs, "report_include_evaluation": inc_eval}


def apply(values: dict):
    old_units = st.session_state.settings.get("units")
    st.session_state.settings = values
    save_settings(values)
    if values["units"] != old_units:  # predictor inputs are stored in display units -> reset them
        for f in FEATURES:
            st.session_state.pop(f"in_{f}", None)
    st.session_state.settings_msg = True


b1, _, b2 = st.columns([1, 2.5, 1.2])
if b1.button("Reset to defaults", width="stretch"):
    apply(dict(DEFAULT_SETTINGS))
    st.rerun()
if b2.button("Save settings  ✓", type="primary", width="stretch"):
    apply(new)
    st.rerun()
if new != s:
    st.caption("You have unsaved changes.")

with st.container(key="card_sys"):
    ui.card_title("System information", "")
    best = metrics["best_model"]
    ui.html_table(["Item", "Value"], [
        ["Application", f"{APP_NAME} v{APP_VERSION}"],
        ["Dataset", f"{DATASET_PATH.name} · {quality['rows']:,} rows · {quality['classes']} crops · {len(FEATURES)} features"],
        ["Best model (by evaluation)", f"{best} · {metrics['results'][best]['accuracy']:.1%} test accuracy"],
        ["Selected prediction model", services.active_model_name()],
        ["Models trained", f"{datetime.fromisoformat(metrics['trained_at']):%d %b %Y %H:%M} · scikit-learn "
                           f"{metrics['sklearn_version']}"],
        ["Recommendations in history", str(len(st.session_state.history))],
    ])
    st.markdown('<div style="height:.6rem"></div>', unsafe_allow_html=True)
    if st.button("Retrain models from dataset"):
        with st.spinner("Retraining Decision Tree, KNN and Random Forest and recomputing SHAP (≈30 s)..."):
            m = services.retrain()
        st.success(f"Retrained. Best model: {m['best_model']} ({m['results'][m['best_model']]['accuracy']:.1%}).")

ui.note("Where settings apply",
        "Workspace name → sidebar, header and reports · Language → crop names everywhere · Units → Crop Predictor "
        "inputs · Default model → Crop Predictor and header · Alternatives → Other strong matches · Report "
        "preferences → defaults on the Reports page. Settings are saved to storage/settings.json.")

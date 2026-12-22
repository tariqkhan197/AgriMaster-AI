"""Page 2 - Crop Predictor."""
import numpy as np
import streamlit as st

from utils import services, ui
from utils import visualization as viz
from utils.config import FEATURE_LABELS, FEATURE_SHORT, FEATURES, MODEL_NAMES
from utils.prediction import c_to_f, mm_to_in, to_model_units, validate_inputs
from utils.shap_explainer import contributions_frame

raw, df, quality, _ = services.get_data()
art = services.get_artifacts()
pp = art["preprocessing"]
ranges = pp["feature_ranges"]          # training-split ranges (used for extrapolation warnings)
s = services.settings()
units = s.get("units", "Metric")
label = services.crop_label

UNIT_LABEL = {"N": "kg/ha", "P": "kg/ha", "K": "kg/ha", "ph": "pH", "humidity": "%",
              "temperature": "°F" if units == "Imperial" else "°C",
              "rainfall": "in" if units == "Imperial" else "mm"}


def to_display(f, v):
    """Model units -> display units."""
    if units == "Imperial" and f == "temperature":
        return c_to_f(v)
    if units == "Imperial" and f == "rainfall":
        return mm_to_in(v)
    return v


def set_values(values: dict):
    for f in FEATURES:
        st.session_state[f"in_{f}"] = round(float(to_display(f, values[f])), 2)


def reset_values():
    set_values({f: ranges[f]["median"] for f in FEATURES})
    st.session_state.example_info = None


def load_example():
    rng = np.random.default_rng()
    i = int(rng.integers(len(df)))
    row = df.iloc[i]
    set_values({f: float(row[f]) for f in FEATURES})
    st.session_state.example_info = (i, row["label"])


if "in_N" not in st.session_state:
    reset_values()

ui.page_header("Intelligence", "Crop Predictor",
               "Enter soil and climate readings to see which crops suit a field and why.")

left, right = st.columns([1.75, 1], gap="medium")

with left:
    with st.container(key="card_form"):
        h1, h2 = st.columns([3, 1.3], vertical_alignment="top")
        with h1:
            ui.card_title("Field conditions", "Start with a recent soil test and local climate readings.")
        with h2:
            info = st.session_state.get("example_info")
            if info:
                st.markdown(f'<div style="text-align:right"><span class="badge">Example: dataset row {info[0]}</span></div>',
                            unsafe_allow_html=True)

        default_model = services.active_model_name()
        mcol, ucol = st.columns(2)
        with mcol:
            model_name = st.selectbox("Prediction model", MODEL_NAMES, index=MODEL_NAMES.index(default_model),
                                      help="Default comes from Settings. All three models were trained on the same split.")
        with ucol:
            st.text_input("Measurement units", value=f"{units} ({UNIT_LABEL['temperature']}, {UNIT_LABEL['rainfall']})",
                          disabled=True, help="Change in Settings. Inputs are converted to °C / mm before prediction.")

        st.markdown('<div class="hr"></div><div class="section-label">Soil nutrients and pH</div>',
                    unsafe_allow_html=True)

        def num(f, col, step=1.0, fmt="%.1f"):
            r = ranges[f]
            lo, hi = to_display(f, r["min"]), to_display(f, r["max"])
            with col:
                st.number_input(f"{FEATURE_LABELS[f]} ({UNIT_LABEL[f]})", key=f"in_{f}", step=step,
                                format=fmt, placeholder="Required",
                                help=f"Training data range: {lo:.1f} – {hi:.1f} {UNIT_LABEL[f]}")

        c = st.columns(3)
        num("N", c[0]); num("P", c[1]); num("K", c[2])
        c = st.columns(2)
        num("ph", c[0], step=0.1, fmt="%.2f")
        st.markdown('<div class="section-label">Climate</div>', unsafe_allow_html=True)
        c = st.columns(3)
        num("temperature", c[0], step=0.5)
        num("humidity", c[1])
        num("rainfall", c[2], step=5.0 if units == "Metric" else 0.2, fmt="%.1f" if units == "Metric" else "%.2f")

        st.markdown('<div class="hr"></div>', unsafe_allow_html=True)
        b1, b2, _, b3 = st.columns([1, 1.1, 0.6, 1.6])
        b1.button("Reset values", on_click=reset_values, width="stretch")
        b2.button("Example input", on_click=load_example, width="stretch",
                  help="Loads a random real observation from the dataset")
        run = b3.button("Run recommendation  →", type="primary", width="stretch")

    if run:
        entered = {f: st.session_state.get(f"in_{f}") for f in FEATURES}
        missing = [FEATURE_LABELS[f] for f, v in entered.items() if v is None]
        if missing:
            st.error("Please provide: " + ", ".join(missing))
        else:
            values = to_model_units({f: float(v) for f, v in entered.items()}, units)
            errors, warns = validate_inputs(values, ranges)
            if errors:
                for e in errors:
                    st.error(e)
            else:
                with st.spinner("Running model and computing SHAP explanation..."):
                    services.run_recommendation(values, {f: float(v) for f, v in entered.items()}, model_name, warns)
                st.session_state.show_result = True

rec = services.get_prediction(st.session_state.get("last_prediction")) if st.session_state.get("show_result") else None

with right:
    if rec:
        exp = rec["explanation"]
        contrib = contributions_frame(exp, FEATURE_LABELS)
        pos = [FEATURE_SHORT[f] for f in contrib[contrib["shap"] > 0].head(2)["feature"]]
        why = (f"{' and '.join(pos)} {'were' if len(pos) > 1 else 'was'} the strongest positive "
               f"{'factors' if len(pos) > 1 else 'factor'} for this field." if pos else
               "No single reading pushed strongly towards this crop.")
        with st.container(key="tint_result"):
            st.markdown(
                f'<div class="ct"><div class="rec-eyebrow">TOP RECOMMENDATION</div><span class="badge" '
                f'style="background:#fff">{ui.esc(rec["model"])}</span></div>'
                f'<div class="rec-crop"><div class="rec-emoji">{services.crop_emoji(rec["crop"])}</div>'
                f'<div><div class="rec-name">{ui.esc(label(rec["crop"], "English"))}</div>'
                f'<div class="rec-code">Dataset label: {ui.esc(rec["crop"])}</div></div></div>'
                f'<div class="rec-score">{rec["probability"]:.0%} model probability</div>'
                f'<div class="rec-text">{ui.esc(why)}</div>', unsafe_allow_html=True)
            if st.button("See what influenced this  →", type="primary", key="to_xai"):
                st.session_state.selected_prediction = rec["id"]
                st.switch_page("views/explainable_ai.py")
        with st.container(key="card_matches"):
            ui.card_title("Other strong matches", "Ranked for the same field conditions.")
            n, thr = int(s.get("top_n_alternatives", 4)), float(s.get("min_alt_probability", 0.0))
            alts = [a for a in rec["ranking"][1:n + 1] if a["probability"] >= thr]
            if alts:
                st.markdown("".join(f'<div class="match"><span>{services.crop_emoji(a["crop"])} '
                                    f'{ui.esc(label(a["crop"]))}</span><b>{a["probability"]:.0%}</b></div>'
                                    for a in alts), unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="muted">No other crop reached the {thr:.0%} probability threshold set in '
                            'Settings - the model is confident in a single crop.</div>', unsafe_allow_html=True)
    else:
        with st.container(key="tint_empty"):
            st.markdown('<div class="rec-eyebrow">TOP RECOMMENDATION</div>', unsafe_allow_html=True)
            ui.empty_state("Awaiting field readings",
                           "Enter the seven parameters (or load an example) and run the recommendation.")
        with st.container(key="card_how"):
            ui.card_title("How it works", "")
            st.markdown(
                '<div class="rec-text">1. Inputs are validated and converted to model units.<br>'
                '2. The selected classifier scores all 10 crops using the same preprocessing as training.<br>'
                '3. SHAP measures how each reading moved the top crop\'s score.</div>', unsafe_allow_html=True)

if rec:
    for w in rec.get("warnings", []):
        st.warning(w)
    with st.container(key="card_breakdown"):
        ui.card_title("Prediction breakdown", f"{rec['model']} · {services.inputs_summary(rec['inputs'])}")
        a, b = st.columns(2, gap="large")
        with a:
            st.markdown('<div class="section-label">Model probability by crop (top 5)</div>', unsafe_allow_html=True)
            st.plotly_chart(viz.probability_bars(rec["ranking"], label, n=5, height=270), width="stretch",
                            config={"displayModeBar": False})
        with b:
            st.markdown(f'<div class="section-label">SHAP contributions to {ui.esc(label(rec["crop"]))}</div>',
                        unsafe_allow_html=True)
            st.plotly_chart(viz.shap_contribution_bars(contributions_frame(rec["explanation"], FEATURE_LABELS),
                                                       height=270), width="stretch", config={"displayModeBar": False})
        st.markdown(
            f'<div class="muted">Baseline {rec["explanation"]["base_value"]:.3f} + sum of SHAP values = '
            f'{rec["explanation"]["reconstructed_output"]:.3f}, matching the model output of '
            f'{rec["explanation"]["model_output"]:.3f}. Model probability is the share of trees (RF), training samples '
            f'in the leaf (DT) or distance-weighted neighbours (KNN) voting for a crop; it ranks crops but is not a '
            f'calibrated likelihood or a yield estimate.</div>', unsafe_allow_html=True)

ui.note("Check locally before planting",
        "This is a data-driven decision-support tool based on soil and climate readings only. It does not estimate "
        "yield, account for location, season, water availability or market conditions, and is not a substitute for "
        "professional agricultural advice.")

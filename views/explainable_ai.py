"""Page 5 - Explainable AI (SHAP)."""
from datetime import datetime

import numpy as np
import streamlit as st

from utils import services, ui
from utils import visualization as viz
from utils.config import FEATURE_LABELS, FEATURE_SHORT, FEATURE_UNITS, FEATURES, MODEL_NAMES
from utils.prediction import make_frame
from utils.shap_explainer import contributions_frame, shap_explanation_object

art = services.get_artifacts()
pp, metrics, shap_global = art["preprocessing"], art["metrics"], art["shap_global"]
label = services.crop_label
cfg = {"displayModeBar": False}

ui.page_header("Intelligence", "Explainable AI",
               "See which field conditions pushed a crop recommendation up or down.")

# ------------------------------------------------------------------ choose what to explain
history = st.session_state.history
TEST = "__test__"
options = [r["id"] for r in history] + [TEST]


def fmt(opt):
    if opt == TEST:
        return "Held-out test sample (from the dataset)"
    r = services.get_prediction(opt)
    return (f"{label(r['crop'])} · {r['probability']:.0%} · {r['model']} · "
            f"{datetime.fromisoformat(r['timestamp']):%d %b %H:%M}")


sel_default = st.session_state.get("selected_prediction")
idx = options.index(sel_default) if sel_default in options else 0

with st.container(key="tint_banner"):
    c1, c2 = st.columns([2, 1.4], vertical_alignment="center")
    with c2:
        choice = st.selectbox("Change prediction", options, index=idx, format_func=fmt)
        st.session_state.selected_prediction = choice if choice != TEST else sel_default

    if choice == TEST:
        with c2:
            t1, t2 = st.columns([1.3, 1])
            st.session_state.setdefault("xai_test_row", 0)
            i = t1.number_input("Test row", 0, len(pp["X_test"]) - 1, key="xai_test_row")
            m = t2.selectbox("Model", MODEL_NAMES, index=MODEL_NAMES.index(services.active_model_name()),
                             label_visibility="hidden")
        x = pp["X_test"].iloc[[int(i)]]
        pipe = art["models"][m]
        proba = pipe.predict_proba(x)[0]
        classes = list(pipe.steps[-1][1].classes_)
        order = np.argsort(proba)[::-1]
        rec = {"id": TEST, "model": m, "crop": classes[order[0]], "probability": float(proba[order[0]]),
               "inputs": {f: float(x.iloc[0][f]) for f in FEATURES},
               "ranking": [{"crop": classes[j], "probability": float(proba[j])} for j in order],
               "explanation": services.get_explainer(m).explain_instance(x, classes[order[0]]),
               "timestamp": None, "actual": pp["y_test"].iloc[int(i)]}
    else:
        rec = services.get_prediction(choice) if history else None

    with c1:
        if rec:
            sub = (f"Actual label: {label(rec['actual'])} · {rec['model']}" if rec["id"] == TEST else
                   f"{rec['model']} · {datetime.fromisoformat(rec['timestamp']):%d %b %Y, %H:%M}")
            st.markdown(f'<div class="rec-name" style="font-size:1.7rem">{services.crop_emoji(rec["crop"])} '
                        f'{ui.esc(label(rec["crop"]))} · {rec["probability"]:.0%} model probability</div>'
                        f'<div class="rec-text" style="margin-top:.3rem">{ui.esc(sub)} · '
                        f'{ui.esc(services.inputs_summary(rec["inputs"]))}</div>', unsafe_allow_html=True)

if rec is None:
    with st.container(key="card_none"):
        ui.empty_state("No prediction selected", "Run the crop predictor, or choose a held-out test sample above.")
        if st.button("Open crop predictor  →"):
            st.switch_page("views/crop_predictor.py")
    st.stop()

# Optional: explain the score of another crop for the same inputs (counterfactual view).
classes = [r_["crop"] for r_ in rec["ranking"]]
target = st.selectbox("Explain the model's score for", classes, index=0,
                      format_func=lambda c: f"{label(c)} ({next(q['probability'] for q in rec['ranking'] if q['crop'] == c):.0%})"
                      + ("  · predicted" if c == rec["crop"] else ""),
                      help="Default is the recommended crop. Pick another crop to see why it scored lower.")
if target == rec["crop"]:
    exp = rec["explanation"]
else:
    exp = services.get_explainer(rec["model"]).explain_instance(make_frame(rec["inputs"]), target)
contrib = contributions_frame(exp, FEATURE_LABELS)
tname = label(target)

# ------------------------------------------------------------------ local explanation
l, r = st.columns([1.75, 1], gap="medium")
with l:
    with st.container(key="card_contrib"):
        ui.card_title("Feature contributions", f"How each reading influenced the model's {tname} score for this field.")
        st.markdown('<span class="pill pill-ok">■ Positive contribution</span>&nbsp; '
                    '<span class="pill pill-warn">■ Negative contribution</span>', unsafe_allow_html=True)
        st.plotly_chart(viz.shap_contribution_bars(contrib, height=330), width="stretch", config=cfg)
        st.markdown(f'<div class="muted">Baseline (average model output for {ui.esc(tname)}) = '
                    f'{exp["base_value"]:.3f}; baseline + Σ SHAP = {exp["reconstructed_output"]:.3f}; model output = '
                    f'{exp["model_output"]:.3f}. Method: {exp["method"]}.</div>', unsafe_allow_html=True)
with r:
    with st.container(key="card_means"):
        ui.card_title("What this means", "Reasons behind this result, not growing instructions.")
        rows = contrib.head(3).itertuples()
        items = []
        for k, row in enumerate(rows, 1):
            f = row.feature
            val = f"pH {row.value:.1f}" if f == "ph" else f"{row.value:.1f} {FEATURE_UNITS[f]}"
            if row.shap >= 0:
                t = f"{FEATURE_SHORT[f]} {'helped most' if k == 1 else 'supported the result'}"
                b = f"The reading of {val} raised the {tname} score by {row.shap:.3f} above the baseline."
            else:
                t = f"{FEATURE_SHORT[f]} lowered the score"
                b = f"At {val}, {FEATURE_SHORT[f].lower()} reduced the {tname} score by {abs(row.shap):.3f}."
            items.append(f'<div class="why-item"><div class="t"><span>{k:02d}</span>{ui.esc(t)}</div>'
                         f'<div class="b">{ui.esc(b)}</div></div>')
        npos, nneg = int((contrib["shap"] > 0).sum()), int((contrib["shap"] < 0).sum())
        items.append(f'<div class="why-item"><div class="b">Overall, {npos} reading(s) pushed towards {ui.esc(tname)} '
                     f'and {nneg} pushed away. Together they moved the score from {exp["base_value"]:.2f} to '
                     f'{exp["model_output"]:.2f}.</div></div>')
        st.markdown("".join(items), unsafe_allow_html=True)
        if st.button("Open crop predictor  →", key="xai_pred"):
            st.switch_page("views/crop_predictor.py")

l2, r2 = st.columns([1.3, 1], gap="medium")
with l2:
    with st.container(key="card_waterfall"):
        ui.card_title("SHAP waterfall", f"From the baseline E[f(x)] to the model output f(x) for {tname}")
        fig = viz.shap_waterfall_figure(shap_explanation_object(exp, FEATURE_SHORT))
        st.pyplot(fig, width="stretch")
with r2:
    with st.container(key="card_rank"):
        ui.card_title("Feature importance ranking", "Ordered by absolute contribution")
        ui.html_table(["#", "Feature", "Input", "SHAP", "Effect"],
                      [[str(q.rank), FEATURE_SHORT[q.feature], f"{q.value:.1f}", f"{q.shap:+.3f}",
                        ui.pill("raised", "ok") if q.shap >= 0 else ui.pill("lowered", "warn")]
                       for q in contrib.itertuples()], raw_cols=(4,))

# ------------------------------------------------------------------ global explanation
with st.container(key="card_global"):
    h1, h2 = st.columns([3, 1.2], vertical_alignment="center")
    with h1:
        ui.card_title("Global feature importance", "Which parameters matter most across all predictions")
    with h2:
        gm = st.selectbox("Model ", MODEL_NAMES, index=MODEL_NAMES.index(rec["model"]), label_visibility="collapsed")
    g = shap_global[gm]
    st.markdown('<div class="section-label">Overall importance (mean |SHAP|)</div>', unsafe_allow_html=True)
    st.plotly_chart(viz.global_importance_bars(g["features"], g["overall"], height=300), width="stretch", config=cfg)
    top = sorted(zip(g["features"], g["overall"]), key=lambda t: t[1], reverse=True)
    st.markdown(f'<div class="muted">For the {ui.esc(gm)}, {FEATURE_LABELS[top[0][0]]} and '
                f'{FEATURE_LABELS[top[1][0]]} have the largest average influence; '
                f'{FEATURE_LABELS[top[-1][0]]} the smallest. Computed with {g["method"]} on {g["n_samples"]} '
                f'held-out test samples.</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-label" style="margin-top:1rem">Importance by crop (mean |SHAP| for each crop\'s score)</div>',
                unsafe_allow_html=True)
    st.plotly_chart(viz.per_class_importance_heatmap(g["features"], g["classes"], g["per_class"], label,
                                                     height=420), width="stretch", config=cfg)
    bc = st.selectbox("Beeswarm for crop", g["classes"], index=g["classes"].index(target) if target in g["classes"] else 0,
                      format_func=label)
    st.markdown(f'<div class="section-label">SHAP beeswarm – {ui.esc(label(bc))}</div>', unsafe_allow_html=True)
    fig = viz.shap_beeswarm_figure(g["values"], g["data"], g["classes"].index(bc), [FEATURE_SHORT[f] for f in FEATURES])
    c, _ = st.columns([2, 1])
    c.pyplot(fig, width="stretch")
    st.markdown('<div class="muted">Each dot is one test sample. Position = SHAP value for this crop; colour = the '
                'feature value (red high, blue low). E.g. high rainfall with positive SHAP means wet conditions push '
                'the model towards this crop.</div>', unsafe_allow_html=True)

ui.note("Reading the charts",
        "SHAP values are shown in units of the model's predicted probability for the explained crop, not percentage "
        "points of importance. They describe how this model reached this prediction relative to its average output, "
        "and do not establish agronomic cause and effect.")

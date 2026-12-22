"""Page 1 - Overview."""
from datetime import datetime

import streamlit as st

from utils import services, ui
from utils import visualization as viz
from utils.config import FEATURE_SHORT, FEATURES

raw, df, quality, _ = services.get_data()
art = services.get_artifacts()
metrics = art["metrics"]
best = metrics["best_model"]
best_res = metrics["results"][best]
label = services.crop_label

FIELDS_SVG = """<svg class="fields" viewBox="0 0 600 300" preserveAspectRatio="xMaxYMid slice">
<g fill="none" stroke="#2C6B50" stroke-width="1.2">
<path d="M80 300 L190 0"/><path d="M230 300 L300 0"/><path d="M360 300 L420 0"/>
<path d="M0 60 L600 20"/><path d="M0 140 L600 100"/><path d="M0 220 L600 185"/></g>
<g fill="#1E5A41"><path d="M95 250 L180 245 L205 170 L120 178Z"/><path d="M215 165 L300 158 L318 95 L235 102Z"/>
<path d="M330 240 L410 236 L428 175 L348 180Z"/><path d="M440 160 L540 152 L556 92 L455 100Z"/>
<path d="M120 150 L200 144 L222 78 L142 85Z"/><path d="M350 150 L420 146 L440 80 L366 86Z"/></g>
<g fill="#24654A"><path d="M225 250 L320 244 L338 178 L245 186Z"/><path d="M450 240 L560 232 L575 170 L465 178Z"/>
<path d="M240 85 L310 80 L326 25 L256 30Z"/><path d="M460 80 L560 72 L575 18 L475 26Z"/></g>
<path d="M600 0 C520 90 470 120 500 190 C525 250 470 280 450 300" stroke="#3E8A68" stroke-width="16" fill="none" opacity=".55"/>
<circle cx="497" cy="150" r="6" fill="none" stroke="#D4A24C" stroke-width="2"/><circle cx="497" cy="150" r="2" fill="#D4A24C"/>
</svg>"""

st.markdown(
    f'<div class="hero">{FIELDS_SVG}<div class="hero-in">'
    f'<div class="eyebrow"><span class="dot"></span>PAKISTAN / DECISION INTELLIGENCE</div>'
    f'<h1>Agricultural Intelligence,<br>Powered by Data</h1>'
    f'<p>Explore soil and climate data, compare models, and see which crops suit your fields and why.</p>'
    f'</div></div>', unsafe_allow_html=True)
with st.container(key="hero_btn"):
    if st.button("Launch Crop Predictor  →", key="launch", type="secondary"):
        st.switch_page("views/crop_predictor.py")
st.markdown('<div style="height:1.4rem"></div>', unsafe_allow_html=True)

ui.stat_cards([
    ("database", "Dataset records", f"{quality['rows']:,}", f"{len(df):,} after cleaning · 0 imputed"),
    ("leaf", "Crop categories", str(df["label"].nunique()), "Target classes in the dataset"),
    ("layers", "Input features", str(len(FEATURES)), "Soil nutrients, pH and climate"),
    ("target", "Best model accuracy", f"{best_res['accuracy']:.1%}", f"{best} · held-out test set"),
])

left, right = st.columns([1.75, 1], gap="medium")
with left:
    with st.container(key="card_dist"):
        ui.card_title("Crop distribution in the dataset", "Records per crop category used to train the models",
                      f"{df['label'].nunique()} crops")
        st.plotly_chart(viz.crop_distribution(df["label"].value_counts(), label, height=300),
                        width="stretch", config={"displayModeBar": False})

with right:
    with st.container(key="card_why"):
        rec = services.get_prediction(st.session_state.get("last_prediction")) or (
            st.session_state.history[0] if st.session_state.history else None)
        if rec:
            exp = rec["explanation"]
            ui.card_title(f"Why {label(rec['crop'], 'English').lower()} ranks first", f"Top SHAP factors · {rec['model']}",
                          "XAI")
            rows = sorted(zip(exp["features"], exp["shap_values"]), key=lambda t: abs(t[1]), reverse=True)[:4]
            mx = max(abs(v) for _, v in rows) or 1
            html = []
            for f, v in rows:
                color = "#5E9E62" if v >= 0 else "#D4A24C"
                html.append(f'<div class="br"><div class="br-top"><span>{FEATURE_SHORT[f]}</span><b>{v:+.3f}</b></div>'
                            f'<div class="br-track"><div class="br-fill" style="width:{100*abs(v)/mx:.0f}%;'
                            f'background:{color}"></div></div></div>')
            st.markdown("".join(html), unsafe_allow_html=True)
            st.markdown(f'<div class="muted">Contributions to the model\'s {label(rec["crop"])} probability '
                        f'({rec["probability"]:.0%}). Green raised it, gold lowered it.</div>', unsafe_allow_html=True)
            if st.button("View explanation  →", key="ov_xai"):
                st.session_state.selected_prediction = rec["id"]
                st.switch_page("views/explainable_ai.py")
        else:
            ui.card_title("Why this crop?", "Most influential features for the latest prediction", "XAI")
            ui.empty_state("No predictions yet", "Run the crop predictor to see which readings drove the recommendation.")
            if st.button("Open crop predictor  →", key="ov_open"):
                st.switch_page("views/crop_predictor.py")

with st.container(key="card_recent"):
    h1, h2 = st.columns([4, 1], vertical_alignment="center")
    with h1:
        ui.card_title("Recent recommendations", "Predictions made in this workspace (stored locally)")
    with h2:
        if st.button("View reports  →", key="ov_reports", width="stretch"):
            st.switch_page("views/reports.py")
    hist = st.session_state.history[:6]
    if hist:
        rows = [[f"{services.crop_emoji(r['crop'])} {label(r['crop'])}", services.inputs_summary(r["inputs"]),
                 f"{r['probability']:.0%}", r["model"],
                 datetime.fromisoformat(r["timestamp"]).strftime("%d %b %Y, %H:%M")] for r in hist]
        ui.html_table(["Crop", "Input conditions", "Model probability", "Model", "Date / time"], rows)
    else:
        ui.empty_state("No recommendations recorded", "Predictions you run will appear here with their inputs and confidence.")

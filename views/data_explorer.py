"""Page 3 - Data Explorer."""
import math

import streamlit as st

from utils import services, ui
from utils import visualization as viz
from utils.config import CROP_INFO, FEATURE_LABELS, FEATURE_SHORT, FEATURES
from utils.data_processing import (class_feature_means, search_filter, summary_statistics,
                                   top_correlations)

raw, df, quality, cleaning_log = services.get_data()
label = services.crop_label
cfg = {"displayModeBar": False}

act = ui.header_with_actions("Workspace", "Data Explorer",
                             "Inspect the soil and climate observations behind crop recommendations.")
with act:
    st.download_button("Export dataset  ↓", raw.to_csv(index=False).encode("utf-8"),
                       file_name="crop_recommendation.csv", mime="text/csv", width="stretch")

ui.stat_cards([
    ("database", "Observations", f"{quality['rows']:,}", "Rows in the dataset"),
    ("leaf", "Crop classes", str(quality["classes"]), "Target labels"),
    ("drop", "Input features", str(len(FEATURES)), "Soil and climate readings"),
    ("check", "Missing values", str(quality["missing_total"]), "Across all columns"),
    ("copy", "Duplicate records", str(quality["duplicates"]), "Exact duplicate rows"),
])

# ------------------------------------------------------------------ table
with st.container(key="card_table"):
    ui.card_title("Crop recommendation dataset", "Search, filter and page through every observation.",
                  "Source: data/crop_recommendation.csv")
    c1, c2, c3 = st.columns([2.2, 1.6, 0.8])
    query = c1.text_input("Search", placeholder="Search crop labels, e.g. wheat or gandum", label_visibility="collapsed")
    crops = c2.multiselect("Crops", sorted(df["label"].unique()), format_func=label, placeholder="All crops",
                           label_visibility="collapsed")
    page_size = c3.selectbox("Rows", [10, 25, 50, 100], index=0, label_visibility="collapsed",
                             format_func=lambda n: f"{n} / page")
    names = {k: v["en"] for k, v in CROP_INFO.items()}
    filtered = search_filter(raw, query, crops, names)

    pages = max(1, math.ceil(len(filtered) / page_size))
    key = f"{query}|{','.join(crops)}|{page_size}"
    if st.session_state.get("de_filter_key") != key:
        st.session_state.de_filter_key, st.session_state.de_page = key, 1
    page = min(st.session_state.get("de_page", 1), pages)
    start = (page - 1) * page_size
    view = filtered.iloc[start:start + page_size].copy()
    view.insert(0, "Crop", view["label"].map(label))
    view = view.rename(columns={"N": "N (kg/ha)", "P": "P (kg/ha)", "K": "K (kg/ha)", "temperature": "Temp. (°C)",
                                "humidity": "Humidity (%)", "ph": "pH", "rainfall": "Rainfall (mm)", "label": "Label"})
    st.dataframe(view, width="stretch", hide_index=False, height=min(38 * (len(view) + 1) + 4, 420),
                 column_config={c: st.column_config.NumberColumn(format="%.2f") for c in view.columns
                                if c not in ("Crop", "Label")})

    f1, f2, f3, f4 = st.columns([3, 0.7, 0.7, 1.4], vertical_alignment="center")
    shown_to = min(start + page_size, len(filtered))
    f1.markdown(f'<div class="muted">Showing {start + 1 if len(filtered) else 0}–{shown_to} of {len(filtered):,} '
                f'observations · page {page} of {pages}</div>', unsafe_allow_html=True)
    if f2.button("‹ Prev", disabled=page <= 1, width="stretch"):
        st.session_state.de_page = page - 1
        st.rerun()
    if f3.button("Next ›", disabled=page >= pages, width="stretch"):
        st.session_state.de_page = page + 1
        st.rerun()
    f4.download_button("Download filtered CSV", filtered.to_csv(index=False).encode("utf-8"),
                       file_name="crop_recommendation_filtered.csv", mime="text/csv", width="stretch",
                       disabled=len(filtered) == 0)

# ------------------------------------------------------------------ quality + stats
q1, q2 = st.columns([1, 1.6], gap="medium")
with q1:
    with st.container(key="card_quality"):
        ui.card_title("Data quality & preprocessing", "Checks run before training")
        rows = [[FEATURE_LABELS.get(c, "Label"), str(quality["missing_by_column"][c]),
                 str(quality["invalid_by_column"].get(c, "–"))] for c in FEATURES + ["label"]]
        ui.html_table(["Column", "Missing", "Out of range"], rows)
        st.markdown('<div style="height:.6rem"></div>' + "".join(
            f'<div class="muted">• {ui.esc(line)}</div>' for line in cleaning_log), unsafe_allow_html=True)
with q2:
    with st.container(key="card_stats"):
        ui.card_title("Descriptive statistics", "Computed from the cleaned dataset")
        stats = summary_statistics(df).rename(index=FEATURE_LABELS)
        st.dataframe(stats[["mean", "std", "min", "25%", "50%", "75%", "max", "skew"]], width="stretch")
        pairs = top_correlations(df, 2)
        txt = "; ".join(f"{FEATURE_SHORT[a]} ↔ {FEATURE_SHORT[b]} (r = {r:+.2f})" for a, b, r in pairs)
        st.markdown(f'<div class="muted">Strongest linear relationships: {ui.esc(txt)}. All classes have '
                    f'{df["label"].value_counts().min()}–{df["label"].value_counts().max()} records, so the '
                    f'dataset is balanced.</div>', unsafe_allow_html=True)

# ------------------------------------------------------------------ EDA
with st.container(key="card_eda"):
    ui.card_title("Exploratory data analysis", "All charts are generated from the dataset")
    t1, t2, t3, t4 = st.tabs(["Crop distribution", "Feature distributions", "Correlation", "Feature comparison by crop"])
    with t1:
        st.plotly_chart(viz.crop_distribution(df["label"].value_counts(), label, height=360), width="stretch", config=cfg)
    with t2:
        bins = st.slider("Histogram bins", 10, 60, 30, 5)
        cols = st.columns(2)
        for i, f in enumerate(FEATURES):
            with cols[i % 2]:
                st.plotly_chart(viz.feature_histogram(df, f, bins=bins, height=250), width="stretch", config=cfg,
                                key=f"hist_{f}")
        st.markdown('<div class="muted">Dotted line = median. Rainfall is strongly right-skewed: most crops need '
                    'under 500 mm while sugarcane records exceed 1,000 mm.</div>', unsafe_allow_html=True)
    with t3:
        st.plotly_chart(viz.correlation_heatmap(df, height=440), width="stretch", config=cfg)
        st.markdown('<div class="muted">Pearson correlation between the seven input features. Low pairwise '
                    'correlation means each feature carries largely independent information for the classifiers.</div>',
                    unsafe_allow_html=True)
    with t4:
        feat = st.selectbox("Feature", FEATURES, format_func=lambda f: FEATURE_LABELS[f], index=0)
        st.plotly_chart(viz.feature_by_crop_box(df, feat, label, height=380), width="stretch", config=cfg)
        st.markdown('<div class="section-label">Average conditions per crop</div>', unsafe_allow_html=True)
        st.plotly_chart(viz.class_profile_heatmap(class_feature_means(df), label, height=420), width="stretch",
                        config=cfg)
        st.markdown('<div class="muted">Cell text = mean value; colour = relative level within each feature column.</div>',
                    unsafe_allow_html=True)

ui.note("About the dataset",
        f"Each row combines soil nutrients (N, P, K), soil pH, temperature, humidity and rainfall with a crop label "
        f"(Urdu crop names; English names shown for readability). {quality['rows']:,} observations, "
        f"{quality['classes']} crops. Nutrient units are not specified in the source file and are shown as kg/ha.")

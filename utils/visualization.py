"""Chart builders. Plotly for the interactive dashboard, Matplotlib/Seaborn for SHAP plots
and PDF report images. Every chart takes real data from the dataset or trained models.

Colour rules: single-series magnitude -> one green; 3-series categorical palette
(validated for colour-vision deficiency) -> SERIES; SHAP polarity -> green (+) / gold (-);
correlation -> diverging with a neutral midpoint; confusion matrix -> sequential greens.
"""
from __future__ import annotations

import io

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import seaborn as sns  # noqa: E402

from utils.config import COLORS, FEATURE_LABELS, FEATURE_SHORT, FEATURE_UNITS, FEATURES  # noqa: E402

BAR = "#2F7F57"
SERIES = ["#2F7F57", "#C98A1E", "#3E7CB1"]
POS, NEG = "#5E9E62", "#D4A24C"
SEQ_GREENS = [[0, "#F4F8F2"], [0.25, "#CFE3CB"], [0.5, "#8DBB91"], [0.75, "#3F8A5F"], [1, "#0B4935"]]
DIVERGING = [[0, "#B7791F"], [0.25, "#E9CF9E"], [0.5, "#F2F2EE"], [0.75, "#9CC5A0"], [1, "#0B4935"]]
FONT = "Inter, Segoe UI, system-ui, sans-serif"


def style(fig: go.Figure, height: int = 340, legend: bool = False) -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=8, r=8, t=30, b=8), paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)", font=dict(family=FONT, color=COLORS["text"], size=12),
        showlegend=legend, hoverlabel=dict(bgcolor="white", font_family=FONT, bordercolor=COLORS["border"]),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, title=None),
        title=dict(font=dict(size=14), x=0, xanchor="left"),
        bargap=0.35,
    )
    fig.update_xaxes(showgrid=False, linecolor=COLORS["border"], tickfont=dict(color=COLORS["muted"]))
    fig.update_yaxes(gridcolor="#EEF2EC", zeroline=False, tickfont=dict(color=COLORS["muted"]))
    return fig


def _rounded(fig):
    try:
        fig.update_traces(marker_cornerradius=4, selector=dict(type="bar"))
    except (ValueError, TypeError):
        pass
    return fig


# ------------------------------------------------------------------ dataset / EDA
def crop_distribution(counts: pd.Series, label_fn, height=330) -> go.Figure:
    df = counts.sort_values(ascending=False).rename_axis("crop").reset_index(name="count")
    df["name"] = df["crop"].map(label_fn)
    fig = go.Figure(go.Bar(x=df["name"], y=df["count"], marker_color=BAR, text=df["count"],
                           textposition="outside", cliponaxis=False,
                           hovertemplate="%{x}<br>%{y} records<extra></extra>"))
    fig.update_yaxes(title="Records", rangemode="tozero")
    fig.update_xaxes(title=None, tickangle=-30 if len(df) > 6 else 0)
    return _rounded(style(fig, height))


def feature_histogram(df: pd.DataFrame, feature: str, bins: int = 30, height=260) -> go.Figure:
    unit = FEATURE_UNITS[feature]
    fig = go.Figure(go.Histogram(x=df[feature], nbinsx=bins, marker_color=BAR,
                                 marker_line=dict(color="white", width=1),
                                 hovertemplate=f"%{{x}} {unit}<br>%{{y}} records<extra></extra>"))
    med = float(df[feature].median())
    fig.add_vline(x=med, line=dict(color=COLORS["primary"], dash="dot", width=1.5),
                  annotation_text=f"median {med:.1f}", annotation_font_size=10,
                  annotation_font_color=COLORS["muted"])
    fig.update_layout(title=f"{FEATURE_LABELS[feature]} distribution", bargap=0.02)
    fig.update_xaxes(title=f"{FEATURE_SHORT[feature]} ({unit})")
    fig.update_yaxes(title="Records")
    return style(fig, height)


def correlation_heatmap(df: pd.DataFrame, height=420) -> go.Figure:
    corr = df[FEATURES].corr()
    names = [FEATURE_SHORT[f] for f in FEATURES]
    fig = go.Figure(go.Heatmap(z=corr.values, x=names, y=names, zmin=-1, zmax=1, colorscale=DIVERGING,
                               text=corr.round(2).values, texttemplate="%{text}", textfont=dict(size=11),
                               hovertemplate="%{y} × %{x}<br>r = %{z:.3f}<extra></extra>",
                               colorbar=dict(title="r", thickness=10)))
    fig.update_yaxes(autorange="reversed", gridcolor="rgba(0,0,0,0)")
    return style(fig, height)


def feature_by_crop_box(df: pd.DataFrame, feature: str, label_fn, height=380) -> go.Figure:
    d = df.assign(crop=df["label"].map(label_fn))
    order = d.groupby("crop")[feature].median().sort_values(ascending=False).index.tolist()
    fig = px.box(d, x="crop", y=feature, category_orders={"crop": order}, points=False)
    fig.update_traces(marker_color=BAR, line_color=COLORS["primary"], fillcolor="rgba(111,169,123,.35)")
    fig.update_xaxes(title=None, tickangle=-30)
    fig.update_yaxes(title=f"{FEATURE_SHORT[feature]} ({FEATURE_UNITS[feature]})")
    fig.update_layout(title=f"{FEATURE_LABELS[feature]} by crop (sorted by median)")
    return style(fig, height)


def class_profile_heatmap(means: pd.DataFrame, label_fn, height=400) -> go.Figure:
    """Crop × feature mean values, min-max normalised per feature so columns are comparable."""
    norm = (means - means.min()) / (means.max() - means.min()).replace(0, 1)
    fig = go.Figure(go.Heatmap(
        z=norm.values, x=[FEATURE_SHORT[f] for f in means.columns], y=[label_fn(c) for c in means.index],
        colorscale=SEQ_GREENS, text=means.round(1).values, texttemplate="%{text}", textfont=dict(size=10),
        hovertemplate="%{y}<br>%{x}: %{text}<extra></extra>",
        colorbar=dict(title="relative", thickness=10, tickvals=[0, 1], ticktext=["low", "high"])))
    fig.update_yaxes(autorange="reversed")
    return style(fig, height)


# ------------------------------------------------------------------ models
def accuracy_bars(results: dict, best: str, height=230) -> go.Figure:
    rows = sorted(results.values(), key=lambda r: r["accuracy"])
    fig = go.Figure(go.Bar(
        y=[r["model"] for r in rows], x=[r["accuracy"] * 100 for r in rows], orientation="h",
        marker_color=[COLORS["primary"] if r["model"] == best else "#8DBB91" for r in rows],
        text=[f"{r['accuracy']:.1%}" for r in rows], textposition="outside", cliponaxis=False,
        hovertemplate="%{y}<br>Test accuracy %{x:.2f}%<extra></extra>"))
    fig.update_xaxes(range=[0, 114], tickvals=[0, 20, 40, 60, 80, 100], title="Held-out test accuracy (%) · scale starts at 0", showgrid=True,
                     gridcolor="#EEF2EC")
    fig.update_yaxes(title=None, gridcolor="rgba(0,0,0,0)")
    return _rounded(style(fig, height))


def metric_comparison(results: dict, height=330) -> go.Figure:
    metrics = [("precision_macro", "Precision"), ("recall_macro", "Recall"), ("f1_macro", "F1-score")]
    names = list(results)
    fig = go.Figure()
    for (key, label), color in zip(metrics, SERIES):
        vals = [results[n][key] for n in names]
        fig.add_bar(name=label, x=names, y=vals, marker_color=color, text=[f"{v:.3f}" for v in vals],
                    textposition="outside", textfont=dict(size=10, color=COLORS["text"]), cliponaxis=False,
                    hovertemplate=f"%{{x}}<br>{label} (macro): %{{y:.4f}}<extra></extra>")
    lo = min(min(results[n][k] for n in names) for k, _ in metrics)
    fig.update_yaxes(range=[max(0, lo - 0.05), 1.01], title="Macro-averaged score (axis zoomed)")
    fig.update_layout(barmode="group", bargroupgap=0.12)
    return _rounded(style(fig, height, legend=True))


def confusion_heatmap(cm, labels, label_fn, height=520) -> go.Figure:
    cm = np.asarray(cm)
    names = [label_fn(c) for c in labels]
    fig = go.Figure(go.Heatmap(z=cm, x=names, y=names, colorscale=SEQ_GREENS, text=cm, texttemplate="%{text}",
                               hovertemplate="Actual %{y}<br>Predicted %{x}<br>%{z} samples<extra></extra>",
                               colorbar=dict(title="count", thickness=10)))
    fig.update_xaxes(title="Predicted crop", tickangle=-35)
    fig.update_yaxes(title="Actual crop", autorange="reversed", gridcolor="rgba(0,0,0,0)")
    return style(fig, height)


def per_class_f1(report: dict, labels, label_fn, height=330) -> go.Figure:
    vals = [(label_fn(c), report[c]["f1-score"]) for c in labels]
    vals.sort(key=lambda t: t[1])
    fig = go.Figure(go.Bar(y=[v[0] for v in vals], x=[v[1] for v in vals], orientation="h", marker_color=BAR,
                           text=[f"{v[1]:.2f}" for v in vals], textposition="outside", cliponaxis=False,
                           hovertemplate="%{y}<br>F1 %{x:.3f}<extra></extra>"))
    fig.update_xaxes(range=[0, 1.18], tickvals=[0, 0.5, 1], title="F1-score per crop (test set)")
    fig.update_yaxes(gridcolor="rgba(0,0,0,0)")
    return _rounded(style(fig, height))


# ------------------------------------------------------------------ predictions / SHAP
def probability_bars(ranking: list[dict], label_fn, n=5, height=240) -> go.Figure:
    top = ranking[:n][::-1]
    fig = go.Figure(go.Bar(
        y=[label_fn(r["crop"]) for r in top], x=[r["probability"] for r in top], orientation="h",
        marker_color=[COLORS["primary"] if i == len(top) - 1 else "#8DBB91" for i in range(len(top))],
        text=[f"{r['probability']:.0%}" for r in top], textposition="outside", cliponaxis=False,
        hovertemplate="%{y}<br>Model probability %{x:.3f}<extra></extra>"))
    fig.update_xaxes(range=[0, 1.12], tickformat=".0%", title="Model probability")
    fig.update_yaxes(gridcolor="rgba(0,0,0,0)")
    return _rounded(style(fig, height))


def shap_contribution_bars(contrib: pd.DataFrame, height=330) -> go.Figure:
    """Diverging horizontal bars of SHAP values (largest |value| on top)."""
    d = contrib.sort_values("abs")
    labels = [f"{r.label} = {r.value:.1f}" for r in d.itertuples()]
    fig = go.Figure(go.Bar(
        y=labels, x=d["shap"], orientation="h", marker_color=[POS if v >= 0 else NEG for v in d["shap"]],
        text=[f"{v:+.3f}" for v in d["shap"]], textposition="outside", cliponaxis=False,
        hovertemplate="%{y}<br>SHAP contribution %{x:+.4f}<extra></extra>"))
    m = float(d["abs"].max()) or 1.0
    fig.update_xaxes(range=[-m * 1.35, m * 1.35], zeroline=True, zerolinecolor="#9AA89F", zerolinewidth=1.5,
                     title="SHAP value (probability units)")
    fig.update_yaxes(gridcolor="rgba(0,0,0,0)")
    return _rounded(style(fig, height))


def global_importance_bars(features, overall, height=320) -> go.Figure:
    d = sorted(zip(features, overall), key=lambda t: t[1])
    fig = go.Figure(go.Bar(y=[FEATURE_LABELS[f] for f, _ in d], x=[v for _, v in d], orientation="h",
                           marker_color=BAR, text=[f"{v:.3f}" for _, v in d], textposition="outside",
                           cliponaxis=False, hovertemplate="%{y}<br>mean |SHAP| %{x:.4f}<extra></extra>"))
    fig.update_xaxes(title="Mean |SHAP value| across crops and test samples", range=[0, max(overall) * 1.2])
    fig.update_yaxes(gridcolor="rgba(0,0,0,0)")
    return _rounded(style(fig, height))


def per_class_importance_heatmap(features, classes, per_class, label_fn, height=420) -> go.Figure:
    z = np.asarray(per_class).T  # (classes, features)
    fig = go.Figure(go.Heatmap(z=z, x=[FEATURE_SHORT[f] for f in features], y=[label_fn(c) for c in classes],
                               colorscale=SEQ_GREENS, text=np.round(z, 3), texttemplate="%{text:.3f}",
                               textfont=dict(size=11), colorbar=dict(title="mean |SHAP|", thickness=10),
                               hovertemplate="%{y}<br>%{x}: mean |SHAP| %{z:.4f}<extra></extra>"))
    fig.update_yaxes(autorange="reversed")
    return style(fig, height)


def shap_waterfall_figure(explanation_obj, max_display=8):
    import shap
    plt.close("all")
    shap.plots.waterfall(explanation_obj, max_display=max_display, show=False)
    fig = plt.gcf()
    fig.set_size_inches(7.5, 4.2)
    fig.tight_layout()
    return fig


def shap_beeswarm_figure(values, data, class_index, feature_names, max_display=7):
    import shap
    plt.close("all")
    exp = shap.Explanation(values=values[:, :, class_index], data=data, feature_names=feature_names)
    shap.plots.beeswarm(exp, max_display=max_display, show=False, plot_size=(7.5, 3.8))
    fig = plt.gcf()
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ static images for PDF reports
def _png(fig) -> io.BytesIO:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return buf


def mpl_shap_bars(contrib: pd.DataFrame) -> io.BytesIO:
    d = contrib.sort_values("abs")
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.barh([f"{r.label} = {r.value:.1f}" for r in d.itertuples()], d["shap"],
            color=[POS if v >= 0 else NEG for v in d["shap"]], height=0.55)
    for i, v in enumerate(d["shap"]):
        ax.text(v, i, f" {v:+.3f} " if v >= 0 else f" {v:+.3f} ", va="center",
                ha="left" if v >= 0 else "right", fontsize=8, color=COLORS["text"])
    m = float(d["abs"].max()) or 1
    ax.set_xlim(-m * 1.4, m * 1.4)
    ax.axvline(0, color="#9AA89F", lw=1)
    ax.set_xlabel("SHAP contribution to predicted probability")
    sns.despine(ax=ax, left=True)
    ax.tick_params(labelsize=8)
    return _png(fig)


def mpl_accuracy(results: dict, best: str) -> io.BytesIO:
    rows = sorted(results.values(), key=lambda r: r["accuracy"])
    fig, ax = plt.subplots(figsize=(7, 2.2))
    ax.barh([r["model"] for r in rows], [r["accuracy"] * 100 for r in rows], height=0.5,
            color=[COLORS["primary"] if r["model"] == best else "#8DBB91" for r in rows])
    for i, r in enumerate(rows):
        ax.text(r["accuracy"] * 100 + 0.5, i, f"{r['accuracy']:.1%}", va="center", fontsize=8)
    ax.set_xlim(0, 108)
    ax.set_xlabel("Held-out test accuracy (%)")
    sns.despine(ax=ax, left=True)
    ax.tick_params(labelsize=8)
    return _png(fig)


def mpl_confusion(cm, labels, title: str) -> io.BytesIO:
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    sns.heatmap(np.asarray(cm), annot=True, fmt="d", cmap="Greens", cbar=False, ax=ax,
                xticklabels=labels, yticklabels=labels, annot_kws={"size": 8}, linewidths=.5, linecolor="white")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title, fontsize=10)
    ax.tick_params(labelsize=8)
    plt.setp(ax.get_xticklabels(), rotation=40, ha="right")
    return _png(fig)


def mpl_correlation(df: pd.DataFrame) -> io.BytesIO:
    fig, ax = plt.subplots(figsize=(5.6, 4.4))
    corr = df[FEATURES].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="BrBG", vmin=-1, vmax=1, ax=ax, annot_kws={"size": 8},
                xticklabels=[FEATURE_SHORT[f] for f in FEATURES], yticklabels=[FEATURE_SHORT[f] for f in FEATURES])
    ax.tick_params(labelsize=8)
    ax.set_title("Feature correlation (Pearson r)", fontsize=10)
    return _png(fig)


def mpl_crop_distribution(counts: pd.Series, label_fn) -> io.BytesIO:
    s = counts.sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(7, 2.6))
    ax.bar([label_fn(c) for c in s.index], s.values, color=BAR, width=0.6)
    ax.set_ylabel("Records")
    sns.despine(ax=ax)
    ax.tick_params(labelsize=7)
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    return _png(fig)


def mpl_global_importance(features, overall) -> io.BytesIO:
    d = sorted(zip(features, overall), key=lambda t: t[1])
    fig, ax = plt.subplots(figsize=(7, 2.8))
    ax.barh([FEATURE_LABELS[f] for f, _ in d], [v for _, v in d], color=BAR, height=0.55)
    ax.set_xlabel("Mean |SHAP value|")
    sns.despine(ax=ax, left=True)
    ax.tick_params(labelsize=8)
    return _png(fig)

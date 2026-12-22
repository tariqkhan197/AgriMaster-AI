"""Page 4 - Model Performance."""
from datetime import datetime

import pandas as pd
import streamlit as st

from utils import services, ui
from utils import visualization as viz
from utils.config import MODEL_NAMES
from utils.report_generator import evaluation_csv

art = services.get_artifacts()
metrics, pp = art["metrics"], art["preprocessing"]
res, best, labels = metrics["results"], metrics["best_model"], metrics["labels"]
b = res[best]
label = services.crop_label
cfg = {"displayModeBar": False}

act = ui.header_with_actions("Intelligence", "Model Performance",
                             "Compare classifiers on the same held-out test set before choosing a model.")
with act:
    st.download_button("Export evaluation  ↓", evaluation_csv(metrics), file_name="model_evaluation.csv",
                       mime="text/csv", width="stretch")

best_f1 = max(res.values(), key=lambda r: r["f1_macro"])
ui.stat_cards([
    ("check", "Best test accuracy", f"{b['accuracy']:.1%}", best),
    ("leaf", "Best macro F1", f"{best_f1['f1_macro']:.3f}", best_f1["model"]),
    ("database", "Test observations", str(pp["split"]["n_test"]),
     f"{pp['split']['test_size']:.0%} held out · stratified"),
    ("layers", "Models evaluated", str(len(res)), f"Same split · {pp['split']['cv_folds']}-fold CV tuning"),
])

l, r = st.columns([1.75, 1], gap="medium")
with l:
    with st.container(key="card_acc"):
        ui.card_title("Held-out accuracy", "Accuracy by classifier on the test set · scale starts at 0%")
        st.plotly_chart(viz.accuracy_bars(res, best, height=230), width="stretch", config=cfg)
with r:
    with st.container(key="tint_best"):
        st.markdown(f'<span class="badge" style="background:#fff">BEST MODEL ✓</span>'
                    f'<div class="rec-name" style="font-size:1.6rem;margin:.6rem 0 .4rem">{ui.esc(best)}</div>'
                    f'<div class="rec-text">Selected for its {ui.esc(metrics["selection_reason"])}.</div>',
                    unsafe_allow_html=True)
        rows = "".join(f'<div class="match"><span>{ui.esc(k)}</span><b>{ui.esc(v)}</b></div>'
                       for k, v in list(b["complexity"].items())[:2])
        rows += (f'<div class="match"><span>Evaluation split</span><b>{100 - pp["split"]["test_size"] * 100:.0f} / '
                 f'{pp["split"]["test_size"] * 100:.0f}</b></div>'
                 f'<div class="match"><span>CV accuracy</span><b>{b["cv_mean"]:.1%} ± {b["cv_std"]:.1%}</b></div>')
        st.markdown(rows, unsafe_allow_html=True)
        if st.button("Inspect explanations  →", type="primary", key="mp_xai"):
            st.switch_page("views/explainable_ai.py")

with st.container(key="card_prf"):
    ui.card_title("Precision, recall and F1-score", "Macro averages weight each crop class equally")
    st.plotly_chart(viz.metric_comparison(res, height=330), width="stretch", config=cfg)

with st.container(key="card_table"):
    ui.card_title("Evaluation metrics", "All figures computed on the held-out test set unless noted")
    rows = []
    for name in MODEL_NAMES:
        x = res[name]
        rows.append([name + (" ★" if name == best else ""), f"{x['accuracy']:.1%}", f"{x['precision_macro']:.3f}",
                     f"{x['recall_macro']:.3f}", f"{x['f1_macro']:.3f}", f"{x['cv_mean']:.1%} ± {x['cv_std']:.1%}",
                     f"{x['train_accuracy']:.1%}", ", ".join(f"{k}={v}" for k, v in x["best_params"].items())])
    ui.html_table(["Model", "Accuracy", "Precision", "Recall", "Macro F1", "CV accuracy (train)", "Train accuracy",
                   "Tuned hyper-parameters"], rows)

with st.container(key="card_cm"):
    h1, h2 = st.columns([3, 1.2], vertical_alignment="center")
    with h1:
        ui.card_title("Confusion matrix & per-class results", "Rows = actual crop, columns = predicted crop")
    with h2:
        sel = st.selectbox("Model", MODEL_NAMES, index=MODEL_NAMES.index(best), label_visibility="collapsed")
    x = res[sel]
    c1, c2 = st.columns([1.5, 1], gap="medium")
    with c1:
        st.plotly_chart(viz.confusion_heatmap(x["confusion_matrix"], labels, label, height=500), width="stretch",
                        config=cfg)
    with c2:
        st.plotly_chart(viz.per_class_f1(x["classification_report"], labels, label, height=330), width="stretch",
                        config=cfg)
        cm = x["confusion_matrix"]
        errors = sorted(((cm[i][j], labels[i], labels[j]) for i in range(len(labels)) for j in range(len(labels))
                         if i != j and cm[i][j] > 0), reverse=True)
        if errors:
            txt = "; ".join(f"{label(a, 'English')} → {label(p, 'English')} ({n})" for n, a, p in errors[:4])
            st.markdown(f'<div class="muted"><b>Misclassifications:</b> {ui.esc(txt)}</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="muted">No misclassifications on the test set.</div>', unsafe_allow_html=True)
    with st.expander("Full classification report"):
        rep = pd.DataFrame(x["classification_report"]).T
        rep.index = [label(i) if i in labels else i for i in rep.index]
        st.dataframe(rep.round(3), width="stretch")

with st.container(key="card_select"):
    ui.card_title("Model selection explanation", "Derived from the measured results above")
    ranked = sorted(res.values(), key=lambda q: q["accuracy"], reverse=True)
    dt, knn, rf = res["Decision Tree"], res["K-Nearest Neighbors"], res["Random Forest"]
    gap = {n: res[n]["train_accuracy"] - res[n]["accuracy"] for n in res}
    st.markdown(f"""
- **Selected: {best}** – {metrics['selection_reason']}. Ranking by test accuracy:
  {', '.join(f"{q['model']} {q['accuracy']:.1%}" for q in ranked)}.
- **Fair comparison** – every model used the same stratified {pp['split']['n_train']}/{pp['split']['n_test']} split
  (random_state {pp['split']['random_state']}). Hyper-parameters were tuned with {pp['split']['cv_folds']}-fold
  stratified CV on the training data only; the test set was used once for the final scores.
- **Preprocessing** – KNN is distance-based, so a `StandardScaler` is fitted inside its pipeline on training data only
  (no leakage). The tree models are scale-invariant and use raw features.
- **Generalisation** – train-minus-test accuracy gap: DT {gap['Decision Tree']:+.1%}, KNN
  {gap['K-Nearest Neighbors']:+.1%}, RF {gap['Random Forest']:+.1%}. CV accuracy (DT {dt['cv_mean']:.1%},
  KNN {knn['cv_mean']:.1%}, RF {rf['cv_mean']:.1%}) is consistent with the test results.
- **Trade-offs** – the Decision Tree ({dt['complexity'].get('Leaves')} leaves, depth {dt['complexity'].get('Tree depth')})
  is the most directly interpretable; the Random Forest ({rf['complexity'].get('Trees')} trees) is more complex, which
  is why SHAP is used to explain its predictions; KNN (k = {knn['complexity'].get('Neighbours (k)')}) keeps the whole
  training set and depends on feature scaling.
""")
    st.markdown(f'<div class="muted">Models trained {datetime.fromisoformat(metrics["trained_at"]):%d %b %Y %H:%M} '
                f'on {metrics["dataset_rows"]:,} rows · scikit-learn {metrics["sklearn_version"]}. '
                'Retrain from Settings if the dataset changes.</div>', unsafe_allow_html=True)

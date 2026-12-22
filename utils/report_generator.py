"""PDF (fpdf2) and CSV report generation from actual application results."""
from __future__ import annotations

from datetime import datetime

import pandas as pd
from fpdf import FPDF

from utils import visualization as viz
from utils.config import (APP_NAME, APP_TAGLINE, APP_VERSION, FEATURE_LABELS, FEATURE_UNITS,
                          FEATURES, REPORTS_DIR)
from utils.shap_explainer import contributions_frame

GREEN = (11, 73, 53)
TEXT = (38, 59, 50)
MUTED = (107, 124, 115)
SOFT = (234, 242, 231)

_REPL = {"–": "-", "—": "-", "’": "'", "‘": "'", "“": '"', "”": '"', "·": "-", "…": "...",
         "≥": ">=", "≤": "<=", "×": "x", "→": "->", "•": "-"}


def t(s) -> str:
    """fpdf2 core fonts are Latin-1 only: map common Unicode punctuation, drop the rest."""
    s = str(s)
    for a, b in _REPL.items():
        s = s.replace(a, b)
    return s.encode("latin-1", "ignore").decode("latin-1")


class ReportPDF(FPDF):
    def __init__(self, title: str, workspace: str):
        super().__init__(format="A4")
        self.report_title, self.workspace = title, workspace
        self.set_auto_page_break(True, margin=16)
        self.set_margins(16, 16, 16)
        self.add_page()

    def header(self):
        self.set_fill_color(*GREEN)
        self.rect(0, 0, 210, 11, "F")
        self.set_xy(16, 3)
        self.set_text_color(255, 255, 255)
        self.set_font("Helvetica", "B", 9)
        self.cell(90, 5, t(f"{APP_NAME}  |  {self.workspace}"))
        self.set_font("Helvetica", "", 8)
        self.cell(0, 5, t(APP_TAGLINE), align="R")
        self.set_y(17)
        self.set_text_color(*TEXT)

    def footer(self):
        self.set_y(-11)
        self.set_font("Helvetica", "", 7)
        self.set_text_color(*MUTED)
        self.cell(0, 5, t(f"Generated {datetime.now():%d %b %Y %H:%M} - {APP_NAME} v{APP_VERSION} - "
                          "decision-support output, not a substitute for professional agronomic advice"),
                  align="L")
        self.cell(0, 5, f"Page {self.page_no()}", align="R")

    # ---------------------------------------------------------- helpers
    def title_block(self, eyebrow: str, subtitle: str):
        self.set_font("Helvetica", "B", 8)
        self.set_text_color(23, 107, 75)
        self.cell(0, 5, t(eyebrow.upper()), new_x="LMARGIN", new_y="NEXT")
        self.set_font("Helvetica", "B", 19)
        self.set_text_color(*TEXT)
        self.multi_cell(0, 9, t(self.report_title), new_x="LMARGIN", new_y="NEXT")
        self.set_font("Helvetica", "", 9.5)
        self.set_text_color(*MUTED)
        self.multi_cell(0, 5, t(subtitle), new_x="LMARGIN", new_y="NEXT")
        self.ln(3)

    def h2(self, text: str):
        if self.get_y() > 250:
            self.add_page()
        self.ln(2)
        self.set_font("Helvetica", "B", 12.5)
        self.set_text_color(*GREEN)
        self.cell(0, 7, t(text), new_x="LMARGIN", new_y="NEXT")
        self.set_draw_color(214, 229, 210)
        self.line(16, self.get_y(), 194, self.get_y())
        self.ln(2.5)
        self.set_text_color(*TEXT)

    def para(self, text: str, size=9.5, color=TEXT, style=""):
        self.set_font("Helvetica", style, size)
        self.set_text_color(*color)
        self.multi_cell(0, 5, t(text), new_x="LMARGIN", new_y="NEXT")
        self.ln(1)

    def kv(self, rows: list[tuple[str, str]], w1=55):
        for k, v in rows:
            self.set_font("Helvetica", "B", 9)
            self.set_text_color(*MUTED)
            self.cell(w1, 6, t(k))
            self.set_font("Helvetica", "", 9)
            self.set_text_color(*TEXT)
            self.multi_cell(0, 6, t(v), new_x="LMARGIN", new_y="NEXT")

    def table(self, headers: list[str], rows: list[list], widths: list[float] | None = None):
        widths = widths or [178 / len(headers)] * len(headers)
        if self.get_y() > 255:  # keep the header with at least a few rows
            self.add_page()
        self.set_font("Helvetica", "B", 8.5)
        self.set_fill_color(*SOFT)
        self.set_text_color(*TEXT)
        for h, w in zip(headers, widths):
            self.cell(w, 7, t(h), border=0, fill=True)
        self.ln()
        self.set_font("Helvetica", "", 8.5)
        for r in rows:
            if self.get_y() > 272:
                self.add_page()
            for c, w in zip(r, widths):
                self.cell(w, 6.2, t(c), border="B")
            self.ln()
        self.ln(2)

    def image_buf(self, buf, w=170):
        if self.get_y() > 200:
            self.add_page()
        self.image(buf, x=(210 - w) / 2, w=w)
        self.ln(2)


# ------------------------------------------------------------------ sections
def _section_prediction(pdf: ReportPDF, rec: dict, label_fn, opts: dict):
    pdf.h2("Crop recommendation")
    pdf.kv([("Recommended crop", label_fn(rec["crop"])),
            ("Model probability", f"{rec['probability']:.1%} (share of model votes / neighbour weight; not a yield estimate)"),
            ("Model", rec["model"]),
            ("Prediction time", datetime.fromisoformat(rec["timestamp"]).strftime("%d %b %Y %H:%M")),
            ("Record ID", rec["id"])])
    alts = rec["ranking"][1:6]
    if alts:
        pdf.ln(1)
        pdf.para("Other strong matches", style="B")
        pdf.table(["Rank", "Crop", "Model probability"],
                  [[i + 2, label_fn(a["crop"]), f"{a['probability']:.1%}"] for i, a in enumerate(alts)],
                  [20, 100, 58])
    if rec.get("warnings"):
        pdf.para("Input warnings: " + " ".join(rec["warnings"]), size=8.5, color=(138, 100, 22))

    if opts.get("include_inputs", True):
        pdf.h2("Agricultural input parameters")
        pdf.table(["Parameter", "Value (model units)", "Unit"],
                  [[FEATURE_LABELS[f], f"{rec['inputs'][f]:.2f}", FEATURE_UNITS[f]] for f in FEATURES],
                  [70, 60, 48])
        if rec.get("units") == "Imperial":
            pdf.para("Values were entered in imperial units and converted to °C / mm before prediction.", size=8.5,
                     color=MUTED)

    if opts.get("include_shap", True):
        exp = rec["explanation"]
        contrib = contributions_frame(exp, FEATURE_LABELS)
        pdf.h2("SHAP explanation")
        pdf.para(f"SHAP values show how much each reading moved the model's predicted probability for "
                 f"{label_fn(rec['crop'])} away from the baseline (average model output = {exp['base_value']:.3f}). "
                 f"Baseline + sum of contributions = {exp['reconstructed_output']:.3f} "
                 f"(model output {exp['model_output']:.3f}). Values are contributions, not percentages. "
                 f"Method: {exp['method']}.", size=9)
        pdf.image_buf(viz.mpl_shap_bars(contrib), w=160)
        pdf.table(["Rank", "Feature", "Input value", "SHAP value", "Effect"],
                  [[r.rank, r.label, f"{r.value:.2f}", f"{r.shap:+.4f}",
                    "raised score" if r.shap >= 0 else "lowered score"] for r in contrib.itertuples()],
                  [16, 52, 36, 36, 38])


def _section_evaluation(pdf: ReportPDF, metrics: dict, label_fn):
    res, best = metrics["results"], metrics["best_model"]
    pdf.h2("Model performance evaluation")
    pdf.para(f"Three classifiers were tuned with stratified {5}-fold cross-validation on the training split and "
             f"evaluated on the same held-out stratified test set. Selected model: {best} - "
             f"{metrics['selection_reason']}.", size=9)
    pdf.table(["Model", "Accuracy", "Precision", "Recall", "F1 (macro)", "CV acc."],
              [[r["model"], f"{r['accuracy']:.2%}", f"{r['precision_macro']:.3f}", f"{r['recall_macro']:.3f}",
                f"{r['f1_macro']:.3f}", f"{r['cv_mean']:.2%}"] for r in res.values()],
              [48, 26, 26, 26, 26, 26])
    pdf.image_buf(viz.mpl_accuracy(res, best), w=150)
    pdf.table(["Model", "Best hyper-parameters"],
              [[r["model"], ", ".join(f"{k}={v}" for k, v in r["best_params"].items())] for r in res.values()],
              [48, 130])
    pdf.image_buf(viz.mpl_confusion(res[best]["confusion_matrix"], [label_fn(c) for c in metrics["labels"]],
                                    f"Confusion matrix - {best} (test set)"), w=125)


def _section_dataset(pdf: ReportPDF, df: pd.DataFrame, quality: dict, cleaning_log: list[str], label_fn):
    pdf.h2("Dataset analysis summary")
    pdf.kv([("Observations", f"{quality['rows']:,}"), ("Crop classes", str(quality["classes"])),
            ("Input features", str(len(FEATURES))), ("Missing values", str(quality["missing_total"])),
            ("Duplicate records", str(quality["duplicates"])),
            ("Out-of-range values", str(quality["invalid_total"]))])
    pdf.para("Preprocessing log: " + " ".join(cleaning_log), size=8.5, color=MUTED)
    stats = df[FEATURES].describe().T
    pdf.table(["Feature", "Mean", "Std", "Min", "Median", "Max"],
              [[FEATURE_LABELS[f], f"{stats.loc[f, 'mean']:.2f}", f"{stats.loc[f, 'std']:.2f}",
                f"{stats.loc[f, 'min']:.2f}", f"{stats.loc[f, '50%']:.2f}", f"{stats.loc[f, 'max']:.2f}"]
               for f in FEATURES], [48, 26, 26, 26, 26, 26])
    pdf.image_buf(viz.mpl_crop_distribution(df["label"].value_counts(), label_fn), w=160)
    pdf.image_buf(viz.mpl_correlation(df), w=120)


def _section_global_shap(pdf: ReportPDF, shap_global: dict, model: str):
    g = shap_global[model]
    pdf.h2(f"Global feature importance ({model})")
    pdf.para(f"Mean absolute SHAP value per feature, averaged over all crop classes and {g['n_samples']} "
             f"held-out test samples ({g['method']}).", size=9)
    pdf.image_buf(viz.mpl_global_importance(g["features"], g["overall"]), w=150)


# ------------------------------------------------------------------ public API
REPORT_TYPES = ["Field assessment", "Model evaluation", "Dataset analysis", "Full system report"]


def build_report(kind: str, *, title: str, workspace: str, label_fn, metrics: dict, shap_global: dict,
                 df: pd.DataFrame, quality: dict, cleaning_log: list[str], record: dict | None = None,
                 opts: dict | None = None) -> bytes:
    opts = opts or {}
    pdf = ReportPDF(title, workspace)
    subtitle = {
        "Field assessment": "Crop recommendation, input readings and the factors that influenced the model.",
        "Model evaluation": "Comparison of Decision Tree, K-Nearest Neighbors and Random Forest classifiers.",
        "Dataset analysis": "Quality checks and exploratory analysis of the crop recommendation dataset.",
        "Full system report": "Recommendation, explanation, model evaluation and dataset analysis.",
    }[kind]
    pdf.title_block(kind, subtitle)
    if kind in ("Field assessment", "Full system report"):
        if record is None:
            raise ValueError("A recommendation is required for this report type.")
        _section_prediction(pdf, record, label_fn, opts)
        if kind == "Field assessment" and opts.get("include_evaluation", True):
            r = metrics["results"][record["model"]]
            pdf.h2("Model reliability")
            pdf.para(f"{record['model']} scored {r['accuracy']:.2%} accuracy and {r['f1_macro']:.3f} macro F1 on "
                     f"the held-out test set ({sum(sum(x) for x in r['confusion_matrix'])} samples).", size=9)
    if kind == "Model evaluation" or (kind == "Full system report" and opts.get("include_evaluation", True)):
        _section_evaluation(pdf, metrics, label_fn)
        if opts.get("include_shap", True):
            _section_global_shap(pdf, shap_global, metrics["best_model"])
    if kind in ("Dataset analysis", "Full system report"):
        _section_dataset(pdf, df, quality, cleaning_log, label_fn)
    pdf.ln(3)
    pdf.para("Disclaimer: AgriMaster AI is a data-driven decision-support tool trained on a 1,000-row dataset of "
             "soil and climate readings. It does not consider location, season, market or irrigation factors and "
             "is not a substitute for professional agricultural advice.", size=8, color=MUTED)
    return bytes(pdf.output())


def save_report(data: bytes, filename: str) -> str:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / filename).write_bytes(data)
    return filename


def history_csv(history: list[dict], label_fn) -> bytes:
    rows = []
    for r in history:
        row = {"id": r["id"], "timestamp": r["timestamp"], "model": r["model"], "crop_label": r["crop"],
               "crop": label_fn(r["crop"]), "probability": round(r["probability"], 4)}
        row.update({f: r["inputs"][f] for f in FEATURES})
        for f, v in zip(r["explanation"]["features"], r["explanation"]["shap_values"]):
            row[f"shap_{f}"] = round(v, 5)
        alts = r["ranking"][1:4]
        row["alternatives"] = "; ".join(f"{label_fn(a['crop'])} {a['probability']:.2f}" for a in alts)
        rows.append(row)
    return pd.DataFrame(rows).to_csv(index=False).encode("utf-8")


def evaluation_csv(metrics: dict) -> bytes:
    rows = [{"model": r["model"], "accuracy": r["accuracy"], "precision_macro": r["precision_macro"],
             "recall_macro": r["recall_macro"], "f1_macro": r["f1_macro"], "precision_weighted": r["precision_weighted"],
             "recall_weighted": r["recall_weighted"], "f1_weighted": r["f1_weighted"], "cv_mean": r["cv_mean"],
             "cv_std": r["cv_std"], "train_accuracy": r["train_accuracy"],
             "best_params": "; ".join(f"{k}={v}" for k, v in r["best_params"].items()),
             "selected": r["model"] == metrics["best_model"]} for r in metrics["results"].values()]
    return pd.DataFrame(rows).round(5).to_csv(index=False).encode("utf-8")

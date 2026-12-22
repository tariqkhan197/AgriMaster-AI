"""Page 7 - Reports."""
from datetime import datetime

import streamlit as st

from utils import services, ui
from utils.config import REPORTS_DIR
from utils.report_generator import REPORT_TYPES, build_report, evaluation_csv, history_csv, save_report
from utils.state import load_report_index, new_id, save_report_index

raw, df, quality, cleaning_log = services.get_data()
art = services.get_artifacts()
metrics, shap_global = art["metrics"], art["shap_global"]
s = services.settings()
label = services.crop_label
history = st.session_state.history

reports = load_report_index()

act = ui.header_with_actions("Workspace", "Reports", "Generate, review and export field assessments and model summaries.")
with act:
    if st.button("New report  →", type="primary", width="stretch"):
        st.session_state.show_new_report = True

ready = sum(r["status"] == "Ready" for r in reports)
ui.stat_cards([
    ("database", "Workspace reports", str(len(reports)), f"{len({r['type'] for r in reports})} report type(s)"),
    ("leaf", "Field assessments", str(len(history)), "Recommendations in history"),
    ("download", "Ready to download", str(ready),
     "All files available" if ready == len(reports) else f"{len(reports) - ready} file(s) missing"),
])

# ------------------------------------------------------------------ generator
if st.session_state.get("show_new_report") or not reports:
    with st.container(key="card_new"):
        ui.card_title("Generate a report", "Reports contain results produced by this application.")
        c1, c2 = st.columns(2)
        kind = c1.selectbox("Report type", REPORT_TYPES)
        needs_rec = kind in ("Field assessment", "Full system report")
        rec = None
        if needs_rec:
            if history:
                rid = c2.selectbox("Recommendation", [r["id"] for r in history],
                                   format_func=lambda i: (lambda r: f"{label(r['crop'])} · {r['probability']:.0%} · "
                                                          f"{datetime.fromisoformat(r['timestamp']):%d %b %H:%M}")(
                                       services.get_prediction(i)))
                rec = services.get_prediction(rid)
            else:
                c2.markdown('<div class="muted" style="margin-top:2rem">No recommendations yet – run the Crop '
                            'Predictor first.</div>', unsafe_allow_html=True)
        default_title = {
            "Field assessment": f"{label(rec['crop'], 'English')} recommendation" if rec else "Field assessment",
            "Model evaluation": "Model evaluation summary",
            "Dataset analysis": "Crop recommendation dataset analysis",
            "Full system report": "AgriMaster AI system report",
        }[kind]
        title = st.text_input("Report title", value=default_title, key=f"title_{kind}_{rec['id'] if rec else ''}")
        o1, o2, o3 = st.columns(3)
        opts = {
            "include_shap": o1.toggle("Include SHAP explanations", value=s["report_include_shap"]),
            "include_inputs": o2.toggle("Include input readings", value=s["report_include_inputs"]),
            "include_evaluation": o3.toggle("Include model evaluation", value=s["report_include_evaluation"]),
        }
        g1, g2, _ = st.columns([1.2, 0.8, 3])
        disabled = needs_rec and rec is None
        if g1.button("Generate PDF report", type="primary", disabled=disabled, width="stretch"):
            with st.spinner("Building PDF..."):
                try:
                    pdf = build_report(kind, title=title, workspace=s["workspace_name"], label_fn=label,
                                       metrics=metrics, shap_global=shap_global, df=df, quality=quality,
                                       cleaning_log=cleaning_log, record=rec, opts=opts)
                    rid = new_id("RPT")
                    fname = save_report(pdf, f"{rid}.pdf")
                    reports.insert(0, {"id": rid, "title": title, "type": kind, "format": "PDF", "filename": fname,
                                       "created": datetime.now().isoformat(timespec="seconds"),
                                       "source": rec["id"] if rec else None, "size_kb": round(len(pdf) / 1024, 1)})
                    save_report_index(reports)
                    st.session_state.show_new_report = False
                    st.session_state.just_generated = rid
                    st.rerun()
                except Exception as exc:  # surface failures instead of silently creating a broken entry
                    st.error(f"Report generation failed: {exc}")
        if reports and g2.button("Cancel", width="stretch"):
            st.session_state.show_new_report = False
            st.rerun()

if st.session_state.get("just_generated"):
    st.success("Report generated and added to the library.")
    st.session_state.just_generated = None

# ------------------------------------------------------------------ library
with st.container(key="card_library"):
    h1, h2 = st.columns([3, 1], vertical_alignment="center")
    with h1:
        ui.card_title("Report library", "Reports generated in this workspace (stored in storage/reports).")
    with h2:
        tfilter = st.selectbox("Type", ["All report types"] + REPORT_TYPES, label_visibility="collapsed")
    items = [r for r in reports if tfilter == "All report types" or r["type"] == tfilter]
    if not items:
        ui.empty_state("No reports yet", "Use “New report” to generate your first PDF.")
    else:
        hdr = st.columns([2.6, 1.3, 1.3, 0.9, 0.7, 1.1, 0.5])
        for col, h in zip(hdr, ["Report", "Type", "Generated", "Status", "Format", "", ""]):
            col.markdown(f'<div class="muted" style="font-weight:600">{h}</div>', unsafe_allow_html=True)
        for it in items:
            c = st.columns([2.6, 1.3, 1.3, 0.9, 0.7, 1.1, 0.5], vertical_alignment="center")
            c[0].markdown(f"**{ui.esc(it['title'])}**")
            c[1].markdown(it["type"])
            c[2].markdown(f"{datetime.fromisoformat(it['created']):%d %b %Y %H:%M}")
            c[3].markdown(ui.pill(it["status"], "ok" if it["status"] == "Ready" else "warn"), unsafe_allow_html=True)
            c[4].markdown(it["format"])
            path = REPORTS_DIR / it["filename"]
            if path.exists():
                c[5].download_button("Download", path.read_bytes(), file_name=f"{it['title']}.pdf".replace("/", "-"),
                                     mime="application/pdf", key=f"dl_{it['id']}", width="stretch")
            if c[6].button("✕", key=f"del_{it['id']}", help="Delete report"):
                path.unlink(missing_ok=True)
                save_report_index([r for r in reports if r["id"] != it["id"]])
                st.rerun()
        st.markdown(f'<div class="muted" style="margin-top:.6rem">Showing {len(items)} of {len(reports)} report(s)</div>',
                    unsafe_allow_html=True)

# ------------------------------------------------------------------ CSV exports + history
with st.container(key="card_history"):
    ui.card_title("Recommendation history & data exports", "CSV exports of actual application results")
    e1, e2, e3, e4 = st.columns(4)
    e1.download_button("History (CSV)", history_csv(history, label) if history else b"",
                       file_name="recommendation_history.csv", mime="text/csv", disabled=not history, width="stretch")
    e2.download_button("Model evaluation (CSV)", evaluation_csv(metrics), file_name="model_evaluation.csv",
                       mime="text/csv", width="stretch")
    e3.download_button("Dataset (CSV)", raw.to_csv(index=False).encode("utf-8"), file_name="crop_recommendation.csv",
                       mime="text/csv", width="stretch")
    if e4.button("Clear history", disabled=not history, width="stretch"):
        st.session_state.confirm_clear = True
    if st.session_state.get("confirm_clear"):
        st.warning(f"Delete all {len(history)} recommendation(s) from history? Generated PDFs are kept.")
        y, n, _ = st.columns([1, 1, 4])
        if y.button("Yes, clear", type="primary"):
            from utils.state import save_history
            st.session_state.history = []
            st.session_state.selected_prediction = st.session_state.last_prediction = None
            save_history([])
            st.session_state.confirm_clear = False
            st.rerun()
        if n.button("Cancel "):
            st.session_state.confirm_clear = False
            st.rerun()
    if history:
        ui.html_table(["Crop", "Model probability", "Model", "Inputs", "Date / time"],
                      [[f"{services.crop_emoji(r['crop'])} {label(r['crop'])}", f"{r['probability']:.0%}", r["model"],
                        services.inputs_summary(r["inputs"]),
                        f"{datetime.fromisoformat(r['timestamp']):%d %b %Y %H:%M}"] for r in history[:15]])

ui.note("Share the evidence, not just the score",
        "Field assessments include input readings, the model used, its probability, and the most influential factors "
        "according to SHAP. Report content can be configured in Settings.")

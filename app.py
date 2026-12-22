"""AgriMaster AI - Explainable Data Mining-Based Intelligent Crop Recommendation System.

Run with:  streamlit run app.py
"""
import streamlit as st

st.set_page_config(page_title="AgriMaster AI", page_icon="🌱", layout="wide",
                   initial_sidebar_state="auto")

from utils import services, ui  # noqa: E402
from utils.data_processing import DatasetError  # noqa: E402

ui.load_css()
services.init_state()

pages = [st.Page(path, title=label, icon=ico, default=(path == "views/overview.py"))
         for _, items in ui.NAV for path, label, ico in items]
nav = st.navigation(pages, position="hidden")

workspace = services.settings()["workspace_name"]
model_name = None
load_error = None
try:
    services.get_data()
    model_name = services.active_model_name()
except DatasetError as exc:
    load_error = str(exc)
except Exception as exc:  # corrupt / incompatible model files
    load_error = f"Could not load trained models ({exc}). Run `python train_model.py` to rebuild them."

ui.render_sidebar(workspace, model_name)
ui.top_bar(nav.title, workspace, model_name)

if load_error:
    ui.missing_resource(load_error)

nav.run()

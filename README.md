# AgriMaster AI
**Agricultural Intelligence, Powered by Data.**

An explainable, data-mining-based crop recommendation system (CEN4003 Data Warehousing and Mining CEP).
It analyses seven soil and climate parameters (N, P, K, temperature, humidity, soil pH and rainfall),
recommends a crop using classification models, and uses **SHAP** to explain each recommendation.

## Quick start

```bash
cd AgriMaster_AI
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python train_model.py              # optional: trained models are already included in models/
streamlit run app.py
```

Then open http://localhost:8501. If the `models/` files are missing or deleted, the app trains them automatically
the first time it starts (about 30 seconds).

## Results (from `python train_model.py`)

Stratified 80/20 split (800 train / 200 test, `random_state=42`). Hyper-parameters were tuned with stratified
5-fold cross-validation on the training split only.

| Model | Test accuracy | Macro precision | Macro recall | Macro F1 | CV accuracy |
|---|---|---|---|---|---|
| Decision Tree | 97.0% | 0.970 | 0.970 | 0.970 | 98.3% |
| K-Nearest Neighbors (scaled) | 96.5% | 0.965 | 0.965 | 0.965 | 97.6% |
| **Random Forest (selected)** | **98.5%** | **0.985** | **0.985** | **0.985** | **98.8%** |

The app reads these numbers from `models/model_metrics.pkl`; none are hard-coded. Retraining with different
data updates every page.

## Pages

| # | Page | What it does |
|---|---|---|
| 1 | Overview | Dataset and model statistics, crop distribution, SHAP factors for the latest prediction, recent recommendations |
| 2 | Crop Predictor | Validated input form (example / reset / run), prediction, model probability, alternatives, SHAP breakdown |
| 3 | Data Explorer | Quality checks, searchable / filterable / paginated table, CSV export, 10 EDA charts |
| 4 | Model Performance | DT vs KNN vs RF: accuracy, precision, recall, F1, CV, confusion matrix, per-class F1, selection rationale |
| 5 | Explainable AI | Local SHAP (bar, waterfall, ranking, plain-language summary), global importance, per-crop heatmap, beeswarm |
| 6 | Pakistan Agriculture | Province and season reference information, clearly separated from model output |
| 7 | Reports | PDF reports (field assessment, model evaluation, dataset analysis, full system), report library, CSV exports |
| 8 | Settings | Workspace name, crop-name language, units (metric/imperial), default model, alternatives, report defaults, retraining |

## Project structure

```
AgriMaster_AI/
├── app.py                     # entry point: navigation, sidebar, header
├── train_model.py             # trains, evaluates, selects and saves models + global SHAP
├── views/                     # the 8 dashboard pages (named views/, not pages/, to avoid Streamlit's auto-nav)
├── utils/
│   ├── config.py              # paths, feature and crop metadata, colours
│   ├── data_processing.py     # FADP module: loading, quality report, cleaning, statistics
│   ├── model_training.py      # CE module: pipelines, grid search, evaluation, selection, persistence
│   ├── prediction.py          # validation, unit conversion, inference
│   ├── shap_explainer.py      # SHAP TreeExplainer / KernelExplainer wrapper
│   ├── visualization.py       # Plotly (dashboard) and Matplotlib/Seaborn (SHAP + PDF) charts
│   ├── report_generator.py    # fpdf2 PDF reports, CSV exports
│   ├── services.py            # cached loaders, session state, recommendation workflow
│   ├── state.py               # JSON persistence (settings, history, report index)
│   └── ui.py                  # shared layout components
├── data/crop_recommendation.csv
├── models/                    # trained_model.pkl, all_models.pkl, preprocessing_pipeline.pkl,
│                              # model_metrics.pkl, shap_global.pkl
├── storage/                   # settings.json, history.json, reports/ (created at runtime)
├── assets/styles.css
└── .streamlit/config.toml     # theme
```

## Methodology notes

- **Preprocessing.** Rows with missing values, exact duplicates and physically impossible values are removed (the
  supplied dataset has none of these). KNN uses a `StandardScaler` inside its scikit-learn `Pipeline`, so the scaler is
  fitted only on training data (no leakage). The tree models are scale-invariant and use raw features.
- **Selection.** Models are ranked by held-out test accuracy, then macro F1, then CV accuracy.
- **SHAP.** The tree models use `TreeExplainer` and KNN uses `KernelExplainer` over the full pipeline, with a k-means
  summary of the training data as background. SHAP values are in units of predicted probability:
  `baseline + Σ SHAP = model probability`. The app checks and displays this identity for every prediction.
- **Model probability** is the share of tree votes (RF), the class share in the leaf (DT) or the distance-weighted
  neighbour share (KNN). It is used to rank crops and is not a calibrated likelihood or a yield estimate.
- **Validation.** Physically invalid inputs (for example humidity > 100% or pH > 14) are rejected. Values outside the
  training range are accepted, with an extrapolation warning.

## Limitations

- The model uses only the seven soil and climate features. It has **no knowledge of province, district, season,
  irrigation or market conditions**. The Pakistan Agriculture page is general reference material.
- The dataset has 1,000 rows across 10 crops. Labels are Urdu crop names, and the app adds English names for display.
  The source file does not state nutrient units, so the app shows them as kg/ha.
- This is a decision-support prototype, not a substitute for professional agricultural advice.

"""Central configuration: paths, feature metadata, crop metadata and brand colours."""
from pathlib import Path

APP_NAME = "AgriMaster AI"
APP_TAGLINE = "Agricultural Intelligence, Powered by Data."
APP_VERSION = "1.0.0"

# ----------------------------------------------------------------------------- paths
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
ASSETS_DIR = ROOT_DIR / "assets"
STORAGE_DIR = ROOT_DIR / "storage"
REPORTS_DIR = STORAGE_DIR / "reports"

DATASET_PATH = DATA_DIR / "crop_recommendation.csv"
TRAINED_MODEL_PATH = MODELS_DIR / "trained_model.pkl"          # best model (full pipeline)
ALL_MODELS_PATH = MODELS_DIR / "all_models.pkl"                # every trained pipeline
PREPROCESSING_PATH = MODELS_DIR / "preprocessing_pipeline.pkl"  # scaler, feature order, ranges, split data
METRICS_PATH = MODELS_DIR / "model_metrics.pkl"                # evaluation results
SHAP_GLOBAL_PATH = MODELS_DIR / "shap_global.pkl"              # pre-computed global SHAP values

SETTINGS_PATH = STORAGE_DIR / "settings.json"
HISTORY_PATH = STORAGE_DIR / "history.json"
REPORT_INDEX_PATH = STORAGE_DIR / "reports_index.json"

# ----------------------------------------------------------------------------- ML
RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5
TARGET = "label"
FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]

FEATURE_LABELS = {
    "N": "Nitrogen (N)",
    "P": "Phosphorus (P)",
    "K": "Potassium (K)",
    "temperature": "Temperature",
    "humidity": "Humidity",
    "ph": "Soil pH",
    "rainfall": "Rainfall",
}
FEATURE_SHORT = {
    "N": "Nitrogen", "P": "Phosphorus", "K": "Potassium", "temperature": "Temperature",
    "humidity": "Humidity", "ph": "Soil pH", "rainfall": "Rainfall",
}
FEATURE_UNITS = {
    "N": "kg/ha", "P": "kg/ha", "K": "kg/ha", "temperature": "°C",
    "humidity": "%", "ph": "pH", "rainfall": "mm",
}
# Physically valid bounds (hard validation). Values outside the *training* range but
# inside these bounds are accepted with an extrapolation warning.
PHYSICAL_BOUNDS = {
    "N": (0.0, 400.0), "P": (0.0, 300.0), "K": (0.0, 400.0),
    "temperature": (-20.0, 60.0), "humidity": (0.0, 100.0),
    "ph": (0.0, 14.0), "rainfall": (0.0, 5000.0),
}

MODEL_NAMES = ["Decision Tree", "K-Nearest Neighbors", "Random Forest"]
MODEL_SHORT = {"Decision Tree": "DT", "K-Nearest Neighbors": "KNN", "Random Forest": "RF"}

# ----------------------------------------------------------------------------- crops
# Dataset labels are Urdu crop names. English names are added for display only.
CROP_INFO = {
    "Gandum": {"en": "Wheat", "emoji": "🌾", "season": "Rabi"},
    "Chawal": {"en": "Rice", "emoji": "🍚", "season": "Kharif"},
    "Kapas": {"en": "Cotton", "emoji": "☁️", "season": "Kharif"},
    "Ganna": {"en": "Sugarcane", "emoji": "🎋", "season": "Kharif / perennial"},
    "Makki": {"en": "Maize", "emoji": "🌽", "season": "Kharif & spring"},
    "Masoor": {"en": "Lentil", "emoji": "🫘", "season": "Rabi"},
    "Chana": {"en": "Chickpea", "emoji": "🫛", "season": "Rabi"},
    "Moong": {"en": "Mung bean", "emoji": "🌱", "season": "Kharif"},
    "Sarson": {"en": "Mustard", "emoji": "🌼", "season": "Rabi"},
    "Aloo": {"en": "Potato", "emoji": "🥔", "season": "Autumn / Rabi"},
}

# ----------------------------------------------------------------------------- brand
COLORS = {
    "primary": "#0B4935",
    "secondary": "#176B4B",
    "accent": "#A7C9A2",
    "background": "#F4F7F2",
    "card": "#FFFFFF",
    "text": "#263B32",
    "muted": "#6B7C73",
    "positive": "#5E9E62",
    "negative": "#D4A24C",
    "border": "#E3EADF",
}
# Sequential greens (dark -> light) for categorical bars ordered by value.
GREEN_SCALE = ["#0B4935", "#176B4B", "#2F7F57", "#4F9468", "#6FA97B",
               "#8DBB91", "#A7C9A2", "#BFD7BA", "#D3E4CF", "#E4EFE1"]

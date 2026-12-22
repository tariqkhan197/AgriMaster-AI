"""Feature Analysis and Data Preprocessing (FADP) module.

Loading, inspection, quality checks and cleaning of the crop recommendation dataset.
Pure pandas/numpy - no Streamlit dependency, so it can be used by the training script.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from utils.config import DATASET_PATH, FEATURES, PHYSICAL_BOUNDS, TARGET

_COLUMN_ALIASES = {
    "n": "N", "nitrogen": "N", "p": "P", "phosphorus": "P", "k": "K", "potassium": "K",
    "temperature": "temperature", "temp": "temperature", "humidity": "humidity",
    "ph": "ph", "soil_ph": "ph", "rainfall": "rainfall", "rain": "rainfall",
    "label": "label", "crop": "label",
}


class DatasetError(Exception):
    """Raised when the dataset is missing or does not have the expected schema."""


def load_dataset(path: Path | str = DATASET_PATH) -> pd.DataFrame:
    """Load the CSV, normalise column names and coerce feature columns to numeric."""
    path = Path(path)
    if not path.exists():
        raise DatasetError(f"Dataset not found at '{path}'. Place the CSV at data/crop_recommendation.csv.")
    df = pd.read_csv(path)
    df = df.rename(columns={c: _COLUMN_ALIASES.get(c.strip().lower(), c.strip()) for c in df.columns})
    missing = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing:
        raise DatasetError(f"Dataset is missing required columns: {', '.join(missing)}")
    df = df[FEATURES + [TARGET]].copy()
    for col in FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df[TARGET] = df[TARGET].astype(str).str.strip()
    return df


def quality_report(df: pd.DataFrame) -> dict:
    """Inspect the raw dataset: size, missing values, duplicates, out-of-range values."""
    invalid = {}
    for col, (lo, hi) in PHYSICAL_BOUNDS.items():
        invalid[col] = int(((df[col] < lo) | (df[col] > hi)).sum())
    return {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "features": len(FEATURES),
        "classes": int(df[TARGET].nunique()),
        "missing_by_column": {c: int(v) for c, v in df.isna().sum().items()},
        "missing_total": int(df.isna().sum().sum()),
        "duplicates": int(df.duplicated().sum()),
        "invalid_by_column": invalid,
        "invalid_total": int(sum(invalid.values())),
        "class_counts": {k: int(v) for k, v in df[TARGET].value_counts().sort_index().items()},
    }


def clean_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Drop rows with missing values, exact duplicates and physically impossible values.

    Returns the cleaned frame and a human-readable log of what was done.
    """
    log = []
    out = df.copy()
    n0 = len(out)

    na_rows = int(out.isna().any(axis=1).sum())
    out = out.dropna()
    log.append(f"Missing values: {na_rows} row(s) with missing values removed.")

    dup_rows = int(out.duplicated().sum())
    out = out.drop_duplicates()
    log.append(f"Duplicates: {dup_rows} exact duplicate row(s) removed.")

    mask = pd.Series(True, index=out.index)
    for col, (lo, hi) in PHYSICAL_BOUNDS.items():
        mask &= out[col].between(lo, hi)
    bad = int((~mask).sum())
    out = out[mask]
    log.append(f"Validity: {bad} row(s) outside physical bounds removed (e.g. humidity > 100%, pH > 14).")

    out = out.reset_index(drop=True)
    log.append(f"Result: {len(out)} of {n0} rows retained.")
    return out, log


def feature_ranges(df: pd.DataFrame) -> dict:
    """Min / max / median / quartiles per feature, used for input widgets and validation."""
    out = {}
    for col in FEATURES:
        s = df[col]
        out[col] = {
            "min": float(s.min()), "max": float(s.max()), "median": float(s.median()),
            "q1": float(s.quantile(0.25)), "q3": float(s.quantile(0.75)), "mean": float(s.mean()),
        }
    return out


def summary_statistics(df: pd.DataFrame) -> pd.DataFrame:
    """Descriptive statistics for the numeric features (transposed for readability)."""
    stats = df[FEATURES].describe().T
    stats["skew"] = df[FEATURES].skew()
    return stats.round(2)


def class_feature_means(df: pd.DataFrame) -> pd.DataFrame:
    return df.groupby(TARGET)[FEATURES].mean().round(2)


def top_correlations(df: pd.DataFrame, n: int = 3) -> list[tuple[str, str, float]]:
    corr = df[FEATURES].corr()
    pairs = []
    for i, a in enumerate(FEATURES):
        for b in FEATURES[i + 1:]:
            pairs.append((a, b, float(corr.loc[a, b])))
    pairs.sort(key=lambda t: abs(t[2]), reverse=True)
    return pairs[:n]


def search_filter(df: pd.DataFrame, query: str = "", crops: list[str] | None = None,
                  display_names: dict | None = None) -> pd.DataFrame:
    """Filter by crop labels and a free-text query matched against crop names."""
    out = df
    if crops:
        out = out[out[TARGET].isin(crops)]
    q = (query or "").strip().lower()
    if q:
        names = out[TARGET].map(lambda c: f"{c} {(display_names or {}).get(c, '')}".lower())
        out = out[names.str.contains(q, regex=False)]
    return out


def to_numpy(df: pd.DataFrame) -> np.ndarray:
    return df[FEATURES].to_numpy(dtype=float)

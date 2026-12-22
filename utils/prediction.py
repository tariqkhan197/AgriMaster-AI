"""Prediction service: input validation, unit conversion and model inference."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from utils.config import FEATURE_LABELS, FEATURE_UNITS, FEATURES, PHYSICAL_BOUNDS


def f_to_c(f: float) -> float:
    return (f - 32.0) * 5.0 / 9.0


def c_to_f(c: float) -> float:
    return c * 9.0 / 5.0 + 32.0


def in_to_mm(v: float) -> float:
    return v * 25.4


def mm_to_in(v: float) -> float:
    return v / 25.4


def to_model_units(values: dict, units: str) -> dict:
    """Convert user-entered values to the units the model was trained on (°C, mm)."""
    out = dict(values)
    if units == "Imperial":
        out["temperature"] = f_to_c(values["temperature"])
        out["rainfall"] = in_to_mm(values["rainfall"])
    return out


def validate_inputs(values: dict, training_ranges: dict) -> tuple[list[str], list[str]]:
    """Hard errors for missing / non-numeric / physically impossible values, warnings for
    values outside the range seen in training data (model would be extrapolating).
    ``values`` must already be in model units."""
    errors, warnings = [], []
    for f in FEATURES:
        v = values.get(f)
        if v is None or (isinstance(v, float) and math.isnan(v)):
            errors.append(f"{FEATURE_LABELS[f]} is required.")
            continue
        try:
            v = float(v)
        except (TypeError, ValueError):
            errors.append(f"{FEATURE_LABELS[f]} must be a number.")
            continue
        lo, hi = PHYSICAL_BOUNDS[f]
        if not lo <= v <= hi:
            errors.append(f"{FEATURE_LABELS[f]} = {v:g} is outside the valid range {lo:g}–{hi:g} {FEATURE_UNITS[f]}.")
            continue
        r = training_ranges.get(f)
        if r and not r["min"] <= v <= r["max"]:
            warnings.append(f"{FEATURE_LABELS[f]} = {v:.1f} {FEATURE_UNITS[f]} is outside the training "
                            f"range ({r['min']:.1f}–{r['max']:.1f}); the prediction is an extrapolation.")
    return errors, warnings


def make_frame(values: dict) -> pd.DataFrame:
    return pd.DataFrame([[float(values[f]) for f in FEATURES]], columns=FEATURES)


def predict(pipeline, values: dict, top_n: int = 5) -> dict:
    """Run the full pipeline (same preprocessing as training) and rank all classes."""
    X = make_frame(values)
    clf = pipeline.steps[-1][1]
    proba = pipeline.predict_proba(X)[0]
    order = np.argsort(proba)[::-1]
    ranking = [{"crop": str(clf.classes_[i]), "probability": float(proba[i])} for i in order]
    return {
        "crop": ranking[0]["crop"],
        "probability": ranking[0]["probability"],
        "ranking": ranking,
        "alternatives": ranking[1:top_n + 1],
    }

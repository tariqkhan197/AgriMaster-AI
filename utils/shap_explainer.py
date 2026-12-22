"""Explainable AI module: SHAP explanations for the trained classifiers.

* Decision Tree / Random Forest -> shap.TreeExplainer (exact, fast). With the default
  ``model_output="raw"`` the explained output of a scikit-learn tree classifier is its
  predicted class probability, so  base_value + sum(SHAP values) == predict_proba.
* K-Nearest Neighbors -> shap.KernelExplainer on the full pipeline's ``predict_proba``
  (scaler + KNN), using a k-means summary of the *training* data as background.

All SHAP values are therefore expressed in units of the model's predicted probability for
the explained crop. They are contributions relative to a baseline, not percentages of
importance.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import shap

from utils.config import FEATURES

TREE_MODELS = {"Decision Tree", "Random Forest"}


def _final_estimator(pipeline):
    return pipeline.steps[-1][1] if hasattr(pipeline, "steps") else pipeline


def _normalise(values, n_classes: int) -> np.ndarray:
    """Return SHAP values as an array of shape (n_samples, n_features, n_classes)."""
    if isinstance(values, list):
        return np.stack(values, axis=-1)
    arr = np.asarray(values)
    if arr.ndim == 2:  # single-output edge case
        arr = arr[..., None]
    if arr.shape[-1] != n_classes and arr.shape[1] == n_classes:
        arr = np.transpose(arr, (0, 2, 1))
    return arr


class CropExplainer:
    """Wraps a SHAP explainer for one fitted pipeline."""

    def __init__(self, model_name: str, pipeline, background: pd.DataFrame):
        self.model_name = model_name
        self.pipeline = pipeline
        self.classes = list(_final_estimator(pipeline).classes_)
        if model_name in TREE_MODELS:
            # Tree pipelines contain only the classifier (no scaling), so raw features go in.
            self.kind = "tree"
            self.explainer = shap.TreeExplainer(_final_estimator(pipeline))
        else:
            self.kind = "kernel"
            summary = shap.kmeans(background[FEATURES].to_numpy(dtype=float), 25)

            def f(x):
                return pipeline.predict_proba(pd.DataFrame(x, columns=FEATURES))

            self.explainer = shap.KernelExplainer(f, summary)

    @property
    def expected_values(self) -> np.ndarray:
        return np.atleast_1d(np.asarray(self.explainer.expected_value, dtype=float))

    def shap_values(self, X: pd.DataFrame, nsamples: int = 500) -> np.ndarray:
        X = X[FEATURES].astype(float)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if self.kind == "tree":
                vals = self.explainer.shap_values(X, check_additivity=False)
            else:
                vals = self.explainer.shap_values(X.to_numpy(), nsamples=nsamples, silent=True)
        return _normalise(vals, len(self.classes))

    def explain_instance(self, x: pd.DataFrame, target_class: str | None = None) -> dict:
        """Explain one row for ``target_class`` (default: the predicted class)."""
        x = x[FEATURES].astype(float).iloc[[0]]
        proba = self.pipeline.predict_proba(x)[0]
        if target_class is None:
            target_class = self.classes[int(np.argmax(proba))]
        c = self.classes.index(target_class)
        vals = self.shap_values(x)[0, :, c]
        base = float(self.expected_values[c])
        return {
            "model": self.model_name,
            "crop": target_class,
            "features": list(FEATURES),
            "feature_values": [float(v) for v in x.iloc[0].tolist()],
            "shap_values": [float(v) for v in vals],
            "base_value": base,
            "model_output": float(proba[c]),
            "reconstructed_output": base + float(np.sum(vals)),
            "method": "TreeExplainer" if self.kind == "tree" else "KernelExplainer",
        }


def global_importance(explainer: CropExplainer, X: pd.DataFrame, nsamples: int = 300) -> dict:
    """Mean |SHAP| per feature (overall and per class) on a reference set."""
    vals = explainer.shap_values(X, nsamples=nsamples)  # (n, f, c)
    per_class = np.abs(vals).mean(axis=0)                # (f, c)
    overall = per_class.mean(axis=1)                     # (f,)
    return {
        "model": explainer.model_name,
        "method": "TreeExplainer" if explainer.kind == "tree" else "KernelExplainer",
        "n_samples": int(len(X)),
        "features": list(FEATURES),
        "classes": explainer.classes,
        "overall": overall.tolist(),
        "per_class": per_class.tolist(),
        "values": vals,                       # raw values for beeswarm plots
        "data": X[FEATURES].to_numpy(dtype=float),
        "expected_values": explainer.expected_values.tolist(),
    }


def contributions_frame(explanation: dict, labels: dict | None = None) -> pd.DataFrame:
    """Tidy table of per-feature contributions, sorted by absolute size."""
    df = pd.DataFrame({
        "feature": explanation["features"],
        "value": explanation["feature_values"],
        "shap": explanation["shap_values"],
    })
    df["label"] = df["feature"].map(labels or {}).fillna(df["feature"])
    df["direction"] = np.where(df["shap"] >= 0, "Positive", "Negative")
    df["abs"] = df["shap"].abs()
    df = df.sort_values("abs", ascending=False).reset_index(drop=True)
    df["rank"] = np.arange(1, len(df) + 1)
    return df


def shap_explanation_object(explanation: dict, labels: dict | None = None) -> shap.Explanation:
    """Build a shap.Explanation for waterfall plots."""
    names = [(labels or {}).get(f, f) for f in explanation["features"]]
    return shap.Explanation(
        values=np.asarray(explanation["shap_values"]),
        base_values=explanation["base_value"],
        data=np.asarray(explanation["feature_values"]),
        feature_names=names,
    )

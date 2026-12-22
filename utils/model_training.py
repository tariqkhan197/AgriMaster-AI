"""Classification module: training, evaluation, model selection and persistence.

Run from the project root:

    python train_model.py

Pipeline
    1. Load + inspect + clean the dataset           (utils.data_processing)
    2. Stratified 80/20 train/test split           (same split for every model)
    3. Hyper-parameter search with stratified 5-fold CV on the TRAINING set only
         - Decision Tree       : no scaling (trees are scale-invariant)
         - K-Nearest Neighbors : StandardScaler + KNN inside one Pipeline, so the scaler
                                 is fitted on training folds only (no leakage)
         - Random Forest       : no scaling
    4. Evaluate every tuned model on the untouched test set
    5. Select the best model from the measured results
    6. Persist models, preprocessing artefacts, metrics and global SHAP values
"""
from __future__ import annotations

import time
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from utils.config import (ALL_MODELS_PATH, CV_FOLDS, DATASET_PATH, FEATURES, METRICS_PATH,
                          MODELS_DIR, PREPROCESSING_PATH, RANDOM_STATE, SHAP_GLOBAL_PATH,
                          TARGET, TEST_SIZE, TRAINED_MODEL_PATH)
from utils.data_processing import clean_dataset, feature_ranges, load_dataset, quality_report


def model_specs() -> dict:
    """Pipelines and hyper-parameter grids for the three required classifiers."""
    return {
        "Decision Tree": (
            Pipeline([("clf", DecisionTreeClassifier(random_state=RANDOM_STATE))]),
            {"clf__criterion": ["gini", "entropy"], "clf__max_depth": [None, 6, 10, 15],
             "clf__min_samples_leaf": [1, 2, 4]},
        ),
        "K-Nearest Neighbors": (
            Pipeline([("scaler", StandardScaler()), ("clf", KNeighborsClassifier())]),
            {"clf__n_neighbors": [3, 5, 7, 9, 11, 15], "clf__weights": ["uniform", "distance"],
             "clf__p": [1, 2]},
        ),
        "Random Forest": (
            Pipeline([("clf", RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1))]),
            {"clf__n_estimators": [200, 400], "clf__max_depth": [None, 12],
             "clf__min_samples_leaf": [1, 2], "clf__max_features": ["sqrt", None]},
        ),
    }


def complexity_info(name: str, pipeline) -> dict:
    clf = pipeline.named_steps["clf"]
    if name == "Decision Tree":
        return {"Tree depth": int(clf.get_depth()), "Leaves": int(clf.get_n_leaves()),
                "Interpretability": "High - a single readable tree"}
    if name == "Random Forest":
        depths = [e.get_depth() for e in clf.estimators_]
        return {"Trees": int(clf.n_estimators), "Mean tree depth": round(float(np.mean(depths)), 1),
                "Interpretability": "Medium - ensemble, explained with SHAP"}
    return {"Neighbours (k)": int(clf.n_neighbors), "Distance": "Manhattan" if clf.p == 1 else "Euclidean",
            "Interpretability": "Medium - instance-based, needs feature scaling"}


def evaluate(name: str, search: GridSearchCV, X_train, y_train, X_test, y_test, labels) -> dict:
    model = search.best_estimator_
    t0 = time.perf_counter()
    y_pred = model.predict(X_test)
    predict_ms = (time.perf_counter() - t0) * 1000
    best_idx = search.best_index_
    return {
        "model": name,
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision_macro": float(precision_score(y_test, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_test, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_test, y_pred, average="macro", zero_division=0)),
        "precision_weighted": float(precision_score(y_test, y_pred, average="weighted", zero_division=0)),
        "recall_weighted": float(recall_score(y_test, y_pred, average="weighted", zero_division=0)),
        "f1_weighted": float(f1_score(y_test, y_pred, average="weighted", zero_division=0)),
        "train_accuracy": float(accuracy_score(y_train, model.predict(X_train))),
        "cv_mean": float(search.cv_results_["mean_test_score"][best_idx]),
        "cv_std": float(search.cv_results_["std_test_score"][best_idx]),
        "best_params": {k.replace("clf__", ""): v for k, v in search.best_params_.items()},
        "confusion_matrix": confusion_matrix(y_test, y_pred, labels=labels).tolist(),
        "classification_report": classification_report(y_test, y_pred, labels=labels,
                                                        output_dict=True, zero_division=0),
        "predict_ms": float(predict_ms),
        "complexity": complexity_info(name, model),
        "y_pred": list(map(str, y_pred)),
    }


def select_best(results: dict) -> tuple[str, str]:
    """Rank by test accuracy, then macro F1, then CV accuracy. Returns (name, reason)."""
    ranked = sorted(results.values(),
                    key=lambda r: (round(r["accuracy"], 6), round(r["f1_macro"], 6), r["cv_mean"]),
                    reverse=True)
    best, runner = ranked[0], ranked[1]
    if round(best["accuracy"], 6) > round(runner["accuracy"], 6):
        why = (f"highest held-out test accuracy ({best['accuracy']:.1%} vs "
               f"{runner['accuracy']:.1%} for {runner['model']})")
    elif round(best["f1_macro"], 6) > round(runner["f1_macro"], 6):
        why = f"tied on accuracy with {runner['model']} but higher macro F1 ({best['f1_macro']:.3f})"
    else:
        why = f"tied with {runner['model']} on test metrics; higher cross-validation accuracy ({best['cv_mean']:.1%})"
    return best["model"], why


def train_and_save(dataset_path=DATASET_PATH, verbose: bool = True, compute_shap: bool = True) -> dict:
    log = print if verbose else (lambda *a, **k: None)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. load + inspect + clean
    raw = load_dataset(dataset_path)
    raw_quality = quality_report(raw)
    df, cleaning_log = clean_dataset(raw)
    log(f"[data] {raw_quality['rows']} rows loaded, {len(df)} after cleaning")
    for line in cleaning_log:
        log("       " + line)

    X, y = df[FEATURES], df[TARGET]
    labels = sorted(y.unique())

    # 2. stratified split (identical for every model)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)
    log(f"[split] train={len(X_train)}  test={len(X_test)}  (stratified, random_state={RANDOM_STATE})")

    # 3 + 4. tune on training folds, evaluate on the test set
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    fitted, results = {}, {}
    for name, (pipe, grid) in model_specs().items():
        t0 = time.perf_counter()
        search = GridSearchCV(pipe, grid, cv=cv, scoring="accuracy", n_jobs=-1, refit=True)
        search.fit(X_train, y_train)
        train_s = time.perf_counter() - t0
        res = evaluate(name, search, X_train, y_train, X_test, y_test, labels)
        res["train_seconds"] = float(train_s)
        res["grid_size"] = int(len(search.cv_results_["params"]))
        fitted[name], results[name] = search.best_estimator_, res
        log(f"[model] {name:20s} acc={res['accuracy']:.4f}  f1={res['f1_macro']:.4f}  "
            f"cv={res['cv_mean']:.4f}±{res['cv_std']:.4f}  params={res['best_params']}")

    # 5. select
    best_name, reason = select_best(results)
    log(f"[select] best model: {best_name} - {reason}")

    # 6. persist
    scaler = fitted["K-Nearest Neighbors"].named_steps["scaler"]
    preprocessing = {
        "features": FEATURES,
        "target": TARGET,
        "classes": labels,
        "scaler": scaler,  # fitted on the training split only (used by the KNN pipeline)
        "scaling_applied_to": ["K-Nearest Neighbors"],
        "feature_ranges": feature_ranges(X_train),
        "raw_quality": raw_quality,
        "cleaning_log": cleaning_log,
        "clean_rows": int(len(df)),
        "split": {"test_size": TEST_SIZE, "random_state": RANDOM_STATE, "stratified": True,
                  "n_train": int(len(X_train)), "n_test": int(len(X_test)), "cv_folds": CV_FOLDS},
        "X_train": X_train.reset_index(drop=True),
        "y_train": y_train.reset_index(drop=True),
        "X_test": X_test.reset_index(drop=True),
        "y_test": y_test.reset_index(drop=True),
    }
    metrics = {
        "results": results,
        "best_model": best_name,
        "selection_reason": reason,
        "labels": labels,
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "dataset_rows": int(len(df)),
        "sklearn_version": __import__("sklearn").__version__,
    }
    joblib.dump(fitted[best_name], TRAINED_MODEL_PATH)
    joblib.dump(fitted, ALL_MODELS_PATH)
    joblib.dump(preprocessing, PREPROCESSING_PATH)
    joblib.dump(metrics, METRICS_PATH)
    log(f"[save] models written to {MODELS_DIR}")

    if compute_shap:
        compute_global_shap(fitted, preprocessing, log)
    return metrics


def compute_global_shap(fitted: dict, preprocessing: dict, log=print) -> dict:
    """Global SHAP importance for every model on the held-out test set."""
    from utils.shap_explainer import CropExplainer, global_importance

    out = {}
    X_train, X_test = preprocessing["X_train"], preprocessing["X_test"]
    for name, pipe in fitted.items():
        t0 = time.perf_counter()
        expl = CropExplainer(name, pipe, X_train)
        # KernelExplainer is model-agnostic but slow: use a stratified subsample of the test set.
        if expl.kind == "kernel":
            y_test = preprocessing["y_test"]
            idx = [i for c in sorted(y_test.unique())
                   for i in y_test[y_test == c].sample(min((y_test == c).sum(), 8),
                                                       random_state=RANDOM_STATE).index]
            ref = X_test.loc[idx]
        else:
            ref = X_test
        out[name] = global_importance(expl, ref)
        log(f"[shap] {name:20s} {out[name]['method']} on {len(ref)} test rows ({time.perf_counter() - t0:.1f}s)")
    joblib.dump(out, SHAP_GLOBAL_PATH)
    return out


if __name__ == "__main__":
    train_and_save()

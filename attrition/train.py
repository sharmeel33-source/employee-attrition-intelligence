"""Model comparison, tuning, selection and persistence.

Selection rule: the model with the best mean cross-validated PR-AUC on the TRAINING
split. The test split is scored once afterwards and never influences any choice.
"""
from __future__ import annotations

import platform
import warnings
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (GridSearchCV, StratifiedKFold, cross_val_predict,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from . import config, evaluate
from .data import load_dataset, target_vector
from .features import build_preprocessor, feature_list, prepare_input

PIPELINE_VERSION = 4  # raise when features or the threshold rule change
SCORING = {"pr_auc": "average_precision", "roc_auc": "roc_auc", "f1": "f1",
           "precision": "precision", "recall": "recall", "accuracy": "accuracy"}


def candidates(quick: bool = False) -> dict[str, tuple[object, dict]]:
    """Estimators and their search grids. No class weighting: it distorts probabilities."""
    seed = config.SEED
    models = {
        "Dummy (majority baseline)": (DummyClassifier(strategy="prior"), {}),
        "Logistic Regression": (LogisticRegression(max_iter=5000, random_state=seed),
                                {"model__C": [0.03, 0.1, 0.3, 1.0, 3.0]}),
        "Decision Tree": (DecisionTreeClassifier(random_state=seed),
                          {"model__max_depth": [3, 4, 5, 6],
                           "model__min_samples_leaf": [10, 25, 50]}),
        "Random Forest": (RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=1),
                          {"model__max_depth": [6, 10, None],
                           "model__min_samples_leaf": [2, 5, 10]}),
        "Gradient Boosting": (GradientBoostingClassifier(random_state=seed),
                              {"model__n_estimators": [100, 200],
                               "model__learning_rate": [0.03, 0.1],
                               "model__max_depth": [2, 3]}),
    }
    if quick:  # one grid point each; used by the tests
        models = {name: (est, {k: v[:1] for k, v in grid.items()})
                  for name, (est, grid) in models.items()}
        models["Random Forest"][0].set_params(n_estimators=30)
    return models


def split(frame: pd.DataFrame):
    return train_test_split(frame, test_size=0.2, stratify=target_vector(frame),
                            random_state=config.SEED)


def train_variant(frame: pd.DataFrame, variant: str, quick: bool = False) -> dict:
    features = feature_list(variant)
    train, test = split(frame)
    X_train, y_train = prepare_input(train, features), target_vector(train)
    X_test, y_test = prepare_input(test, features), target_vector(test)
    folds = StratifiedKFold(n_splits=3 if quick else 5, shuffle=True, random_state=config.SEED)

    models: dict[str, dict] = {}
    for name, (estimator, grid) in candidates(quick).items():
        pipeline = Pipeline([("prep", build_preprocessor(features)), ("model", estimator)])
        search = GridSearchCV(pipeline, grid, scoring=SCORING, refit="pr_auc", cv=folds,
                              n_jobs=1)  # one process per core would exhaust a small host's memory
        with warnings.catch_warnings():
            # The majority baseline never predicts a leaver, so its precision is undefined.
            warnings.filterwarnings("ignore", message="Precision is ill-defined")
            search.fit(X_train, y_train)
        best = search.best_index_
        cv = {metric: (float(search.cv_results_[f"mean_test_{metric}"][best]),
                       float(search.cv_results_[f"std_test_{metric}"][best]))
              for metric in SCORING}
        models[name] = {
            "pipeline": search.best_estimator_,
            "params": {k.replace("model__", ""): v for k, v in search.best_params_.items()},
            "cv": cv,
            "test_probability": search.best_estimator_.predict_proba(X_test)[:, 1],
        }

    real = [n for n in models if not n.startswith("Dummy")]
    selected = max(real, key=lambda n: models[n]["cv"]["pr_auc"][0])
    chosen = models[selected]["pipeline"]

    # Threshold comes from out-of-fold predictions on the training split only.
    oof_train = cross_val_predict(chosen, X_train, y_train, cv=folds, method="predict_proba")[:, 1]
    # Standard: highest F1. "Find more leavers": highest F2, which finds more of them at the
    # cost of more false alarms and a wider age gap. F1 is the default for that reason.
    threshold = evaluate.best_f1_threshold(y_train, oof_train)
    more_threshold = evaluate.recall_weighted_threshold(y_train, oof_train)

    for name, info in models.items():
        cut = threshold if name == selected else 0.5
        info["test"] = evaluate.metrics_at(y_test, info["test_probability"], cut)
        info["test_threshold"] = cut

    # Out-of-fold predictions for every record, for the fairness audit.
    X_all, y_all = prepare_input(frame, features), target_vector(frame)
    oof_all = cross_val_predict(chosen, X_all, y_all, cv=folds, method="predict_proba")[:, 1]

    return {
        "variant": variant,
        "features": features,
        "models": models,
        "selected": selected,
        "threshold": threshold,
        "thresholds": {"standard": threshold, "more": more_threshold},
        "mode": "standard",
        "tradeoff": evaluate.tradeoff_table(
            y_train, oof_train, {"Standard: highest F1 (default)": threshold,
                                 "Find more leavers: highest F2": more_threshold}),
        "y_test": y_test.to_numpy(),
        "oof_probability": oof_all,
        "background": X_train.sample(min(100, len(X_train)), random_state=config.SEED),
        "n_train": len(train),
        "n_test": len(test),
    }


def train_bundle(frame: pd.DataFrame | None = None, quick: bool = False) -> dict:
    frame = load_dataset() if frame is None else frame
    return {
        "variants": {v: train_variant(frame, v, quick) for v in config.VARIANTS},
        "metadata": {
            "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "numpy": np.__version__,
            "seed": config.SEED,
            "pipeline_version": PIPELINE_VERSION,
            "rows": len(frame),
            "leavers": int(target_vector(frame).sum()),
            "quick_mode": quick,
            "data_notice": config.FICTIONAL_NOTICE,
        },
    }


MODES = {"standard": "Standard (default)", "more": "Find more leavers"}


def with_mode(bundle: dict, mode: str) -> dict:
    """The same trained models, read at the threshold for this mode."""
    if mode not in MODES:
        raise ValueError(f"Unknown mode: {mode}")
    variants = {}
    for key, variant in bundle["variants"].items():
        cut, chosen = variant["thresholds"][mode], variant["selected"]
        info = variant["models"][chosen]
        info = {**info, "test_threshold": cut,
                "test": evaluate.metrics_at(variant["y_test"], info["test_probability"], cut)}
        variants[key] = {**variant, "threshold": cut, "mode": mode,
                         "models": {**variant["models"], chosen: info}}
    return {**bundle, "variants": variants}


def predict_probability(variant: dict, frame: pd.DataFrame, model: str | None = None) -> np.ndarray:
    pipeline = variant["models"][model or variant["selected"]]["pipeline"]
    return pipeline.predict_proba(prepare_input(frame, variant["features"]))[:, 1]


def comparison_table(variant: dict) -> pd.DataFrame:
    rows = []
    for name, info in variant["models"].items():
        rows.append({
            "model": name,
            "selected": name == variant["selected"],
            "cv_pr_auc": info["cv"]["pr_auc"][0], "cv_pr_auc_std": info["cv"]["pr_auc"][1],
            "cv_roc_auc": info["cv"]["roc_auc"][0], "cv_f1": info["cv"]["f1"][0],
            "cv_precision": info["cv"]["precision"][0], "cv_recall": info["cv"]["recall"][0],
            "cv_accuracy": info["cv"]["accuracy"][0],
            "test_threshold": info["test_threshold"],
            **{f"test_{k}": info["test"][k]
               for k in ("accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "brier")},
        })
    return pd.DataFrame(rows).sort_values("cv_pr_auc", ascending=False, ignore_index=True)


def save_bundle(bundle: dict, path: Path = config.MODEL_PATH) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)
    return path


def load_bundle(path: Path = config.MODEL_PATH) -> dict | None:
    """Load a locally trained bundle. Returns None if absent or built by other versions.

    joblib files execute code when loaded, so only load files this project wrote.
    """
    path = Path(path)
    if not path.exists():
        return None
    try:
        bundle = joblib.load(path)
    except Exception:  # corrupt or incompatible file: retrain instead
        return None
    meta = bundle.get("metadata", {})
    if meta.get("pipeline_version") != PIPELINE_VERSION or meta.get("scikit_learn") != sklearn.__version__ or meta.get("numpy") != np.__version__:
        return None
    return bundle

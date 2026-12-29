"""SHAP explanations, with a permutation-based fallback.

One-hot columns are summed back to their source column so explanations read in terms
of the original variables. Explanations describe the MODEL, not causes of attrition.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression

from . import config
from .features import prepare_input, source_column


@dataclass
class Explanation:
    values: pd.DataFrame  # one row per record, one column per source variable
    base_value: float
    units: str            # "log-odds", "probability" or "probability change"
    method: str


def shap_explain(variant: dict, frame: pd.DataFrame, model: str | None = None) -> Explanation:
    import shap

    pipeline = variant["models"][model or variant["selected"]]["pipeline"]
    estimator = pipeline.named_steps["model"]
    if isinstance(estimator, DummyClassifier):
        raise ValueError("The baseline ignores its inputs, so there is nothing to explain.")
    prep = pipeline.named_steps["prep"]
    encoded = prep.transform(prepare_input(frame, variant["features"]))
    names = list(prep.named_steps["columns"].get_feature_names_out())

    if isinstance(estimator, LogisticRegression):
        background = prep.transform(variant["background"])
        explainer = shap.LinearExplainer(estimator, background)
        values, base, units = explainer.shap_values(encoded), explainer.expected_value, "log-odds"
    else:
        explainer = shap.TreeExplainer(estimator)
        values = explainer.shap_values(encoded)
        base = explainer.expected_value
        values = np.asarray(values)
        if values.ndim == 3:  # sklearn forests and trees: (rows, columns, classes)
            values, base, units = values[:, :, 1], np.ravel(base)[1], "probability"
        else:
            units = "log-odds"

    grouped = pd.DataFrame(np.asarray(values), columns=names, index=frame.index)
    grouped = grouped.T.groupby([source_column(n) for n in names]).sum().T
    return Explanation(grouped, float(np.ravel(base)[0]), units, "SHAP")


def reference_profile(variant: dict) -> dict:
    """A 'typical' employee from training data: median numbers, most common categories."""
    background = variant["background"]
    return {c: (background[c].median() if c in config.NUMERIC_RANGES else background[c].mode()[0])
            for c in variant["features"]}


def starting_profile(training: pd.DataFrame, features: list[str]) -> dict:
    """The profile the Predict page opens with, made of values that go together.

    Taking each column's typical value on its own can pair a job role with a department it
    never appears in. So: the most common job role, department and level combination, and
    the typical values of the people who have it.
    """
    together = ["JobRole", "Department", "JobLevel"]
    common = training.groupby(together).size().idxmax()
    same = training[(training[together] == pd.Series(common, index=together)).all(axis=1)]
    profile = reference_profile({"background": same, "features": features})
    return {**profile, **{c: v for c, v in zip(together, common) if c in features}}


def fallback_explain(variant: dict, frame: pd.DataFrame, model: str | None = None) -> Explanation:
    """Without SHAP: how much the probability changes when one value is made typical.

    Effects are computed one variable at a time, so they do not add up to the prediction.
    """
    pipeline = variant["models"][model or variant["selected"]]["pipeline"]
    X = prepare_input(frame, variant["features"])
    actual = pipeline.predict_proba(X)[:, 1]
    reference = reference_profile(variant)
    effects = {}
    for column in variant["features"]:
        changed = X.copy()
        changed[column] = reference[column]
        effects[column] = actual - pipeline.predict_proba(changed)[:, 1]
    base = pipeline.predict_proba(pd.DataFrame([reference]))[0, 1]
    return Explanation(pd.DataFrame(effects, index=frame.index), float(base),
                       "probability change", "one-variable replacement")


def explain(variant: dict, frame: pd.DataFrame, model: str | None = None) -> Explanation:
    try:
        return shap_explain(variant, frame, model)
    except ImportError:
        return fallback_explain(variant, frame, model)


def global_importance(explanation: Explanation) -> pd.DataFrame:
    importance = explanation.values.abs().mean().sort_values(ascending=False)
    return importance.rename("mean_abs_impact").rename_axis("variable").reset_index()


def permutation_table(variant: dict, frame: pd.DataFrame, y: np.ndarray,
                      model: str | None = None, repeats: int = 5) -> pd.DataFrame:
    """Model-agnostic importance: drop in PR-AUC when a column is shuffled."""
    pipeline = variant["models"][model or variant["selected"]]["pipeline"]
    result = permutation_importance(pipeline, prepare_input(frame, variant["features"]), y,
                                    scoring="average_precision", n_repeats=repeats,
                                    random_state=config.SEED)
    out = pd.DataFrame({"variable": variant["features"], "pr_auc_drop": result.importances_mean,
                        "std": result.importances_std})
    return out.sort_values("pr_auc_drop", ascending=False, ignore_index=True)

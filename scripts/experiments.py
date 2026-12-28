"""Can more leavers be found, and can the age gap be narrowed? Training data only.

Everything here is repeated stratified cross-validation on the training split. The
test split is created so that it can be left alone. The adoption rules below were
written before the results were seen:

* A change to the model is adopted only if mean PR-AUC rises by at least MIN_GAIN.
* A fairness change is adopted only if the age-group gap in detected leavers falls by at
  least MIN_GAP_CUT and PR-AUC falls by no more than MAX_COST.

Run:  python scripts/experiments.py   (writes documentation/EXPERIMENTS.md)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import average_precision_score, r2_score, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from attrition import config, evaluate, fairness  # noqa: E402
from attrition.data import load_dataset, target_vector  # noqa: E402
from attrition.features import build_preprocessor, feature_list, prepare_input  # noqa: E402
from attrition.train import split  # noqa: E402

MIN_GAIN = 0.01
MIN_GAP_CUT = 0.05
MAX_COST = 0.02
REPEATS = 5


def pipeline(features: list[str], estimator, extra: bool = True) -> Pipeline:
    return Pipeline([("prep", build_preprocessor(features, extra)), ("model", estimator)])


def logistic(**kw):
    return LogisticRegression(max_iter=5000, random_state=config.SEED, **{"C": 0.1, **kw})


def reweighing(groups: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Weights that make age group and outcome independent in the training data."""
    frame = pd.DataFrame({"g": groups, "y": y})
    joint = frame.groupby(["g", "y"]).size() / len(frame)
    g, label = frame["g"].value_counts(normalize=True), frame["y"].value_counts(normalize=True)
    return np.array([g[a] * label[b] / joint[(a, b)] for a, b in zip(groups, y)])


def out_of_fold(model, X, y, seed, weights=None) -> np.ndarray:
    folds = StratifiedKFold(5, shuffle=True, random_state=seed)
    params = None if weights is None else {"model__sample_weight": weights}
    return cross_val_predict(model, X, y, cv=folds, method="predict_proba", params=params)[:, 1]


def evaluate_candidate(model, X, y, frame, weights=None) -> dict:
    """Average over repeated cross-validation; the threshold rule is applied inside each."""
    rows = []
    for seed in range(REPEATS):
        p = out_of_fold(model, X, y, seed, weights)
        threshold = evaluate.recall_weighted_threshold(y, p)
        m = evaluate.metrics_at(y, p, threshold)
        table = fairness.audit(frame, y, p, threshold, "Age group")
        gap = fairness.gaps(table)
        rows.append({"PR-AUC": average_precision_score(y, p), "ROC-AUC": roc_auc_score(y, p),
                     "recall": m["recall"], "precision": m["precision"],
                     "found": m["tp"], "missed": m["fn"], "false alarms": m["fp"],
                     "age gap (detected)": gap["true_positive_rate"],
                     "age gap (false alarms)": gap["false_positive_rate"]})
    return pd.DataFrame(rows).mean().to_dict()


def markdown(table: pd.DataFrame) -> str:
    def cell(value):
        if isinstance(value, (float, np.floating)):
            return f"{value:.0f}" if abs(value) >= 2 else f"{value:.3f}"
        return str(value)
    lines = ["| " + " | ".join(table.columns) + " |", "|" + "---|" * len(table.columns)]
    lines += ["| " + " | ".join(cell(v) for v in row) + " |" for row in table.itertuples(index=False)]
    return "\n".join(lines)


def main() -> None:
    train, _ = split(load_dataset())
    train = train.reset_index(drop=True)
    y = target_vector(train).to_numpy()
    features = feature_list(config.DEFAULT_VARIANT)
    X = prepare_input(train, features)
    age_group = fairness.group_labels(train, "Age group").to_numpy()

    # 1. Better models?
    forest = dict(n_estimators=300, max_depth=10, min_samples_leaf=5, random_state=config.SEED,
                  n_jobs=-1)
    candidates = {
        "Logistic regression, original features": (logistic(), False, None),
        "Logistic regression, original + balanced weights": (logistic(class_weight="balanced"), False, None),
        "Logistic regression, extra features": (logistic(), True, None),
        "Logistic regression, extra features + balanced": (logistic(class_weight="balanced"), True, None),
        "Random forest": (RandomForestClassifier(**forest), False, None),
        "Random forest, balanced class weights": (
            RandomForestClassifier(class_weight="balanced_subsample", **forest), False, None),
        "Gradient boosting": (GradientBoostingClassifier(random_state=config.SEED, max_depth=2,
                                                         learning_rate=0.03, n_estimators=200),
                              False, None),
    }
    models = pd.DataFrame([{"candidate": name, **evaluate_candidate(
        pipeline(features, est, extra), X, y, train, weights)}
        for name, (est, extra, weights) in candidates.items()])
    base = models.iloc[0]
    models["PR-AUC change"] = models["PR-AUC"] - base["PR-AUC"]
    winners = models[models["PR-AUC change"] >= MIN_GAIN]

    # 2. Where to put the threshold.
    p = out_of_fold(pipeline(features, logistic()), X, y, config.SEED)
    rules = {"Highest F1 (standard, default)": evaluate.best_f1_threshold(y, p),
             "Highest F2 (find more leavers)": evaluate.recall_weighted_threshold(y, p)}
    for target in (0.6, 0.7, 0.8, 0.9):
        cuts = np.sort(p[y == 1])[::-1]
        rules[f"Find at least {target:.0%} of leavers"] = float(cuts[int(np.ceil(target * len(cuts))) - 1])
    thresholds = []
    for name, cut in rules.items():
        m = evaluate.metrics_at(y, p, cut)
        thresholds.append({"rule": name, "threshold": cut, "leavers found": m["tp"],
                           "leavers missed": m["fn"], "false alarms": m["fp"],
                           "recall": m["recall"], "precision": m["precision"],
                           "false alarms per leaver found": m["fp"] / max(m["tp"], 1)})
    thresholds = pd.DataFrame(thresholds)

    # 3. Which features stand in for age?
    folds = KFold(5, shuffle=True, random_state=config.SEED)
    age = train["Age"].to_numpy(float)
    proxies = []
    for feature in features:
        single = prepare_input(train, [feature])
        predicted = cross_val_predict(
            Pipeline([("prep", build_preprocessor([feature])), ("model", LinearRegression())]),
            single, age, cv=folds)
        proxies.append({"feature": feature, "share of age variation explained": r2_score(age, predicted)})
    together = cross_val_predict(
        Pipeline([("prep", build_preprocessor(features)), ("model", LinearRegression())]),
        X, age, cv=folds)
    proxies = pd.DataFrame(proxies).sort_values("share of age variation explained", ascending=False)
    all_r2 = r2_score(age, together)

    # 4. Ways to narrow the gap. None uses age when making a prediction.
    strong = proxies[proxies["share of age variation explained"] >= 0.1]["feature"].tolist()
    reduced = [f for f in features if f not in strong]
    fair = {
        "Adopted model": evaluate_candidate(pipeline(features, logistic()), X, y, train),
        f"Drop strong age proxies ({', '.join(strong)})": evaluate_candidate(
            pipeline(reduced, logistic()), prepare_input(train, reduced), y, train),
        "Reweigh training rows (age used in training only)": evaluate_candidate(
            pipeline(features, logistic()), X, y, train, reweighing(age_group, y)),
        "Stronger regularisation (C=0.01)": evaluate_candidate(
            pipeline(features, logistic(C=0.01)), X, y, train),
    }
    fair = pd.DataFrame([{"option": k, **v} for k, v in fair.items()])
    now = fair.iloc[0]
    fair["gap cut"] = now["age gap (detected)"] - fair["age gap (detected)"]
    fair["PR-AUC cost"] = now["PR-AUC"] - fair["PR-AUC"]
    fair["meets rule"] = np.where((fair["gap cut"] >= MIN_GAP_CUT) & (fair["PR-AUC cost"] <= MAX_COST),
                                  "yes", "no")

    groups = fairness.audit(train, y, p, rules["Highest F2 (find more leavers)"],
                            "Age group")[["group", "n", "leavers", "true_positive_rate",
                                          "tpr_low", "tpr_high", "reliable"]]
    keep = ["candidate", "PR-AUC", "PR-AUC change", "ROC-AUC", "recall", "precision", "missed",
            "false alarms"]
    text = f"""# Experiments: finding more leavers and narrowing the age gap

{config.FICTIONAL_NOTICE}

Written by `scripts/experiments.py`. **Training split only** ({len(train)} rows,
{int(y.sum())} leavers); the test split was not used to choose anything. Figures are
means over {REPEATS} repeats of 5-fold cross-validation.

## 1. Model changes

Rule set in advance: adopt only if PR-AUC rises by at least {MIN_GAIN}.

{markdown(models[keep])}

Changes are measured against the first row. The sections below use the adopted
model (with the extra features).

**Result:** {("adopted: " + ", ".join(winners["candidate"])) if len(winners) else
             "no candidate met the rule, so the model is unchanged."}

The recall and precision columns use the same threshold rule for every candidate, so
a change there is a change in the model, not in the cut-off. Class weights mainly
shift the probabilities upwards; moving the threshold does the same job without
distorting them.

## 2. Threshold: missed leavers against false alarms

Adopted model, out-of-fold predictions on the training split.

{markdown(thresholds)}

Finding more leavers always costs more false alarms. F1 is the default because the lower
F2 threshold also widens the age gap; it is offered as "find more leavers". The age-gap
figures below are measured at the F2 threshold.

## 3. Features that stand in for age

Age is not a model input. All remaining features together still explain
**{all_r2:.0%}** of the variation in age.

{markdown(proxies.head(8))}

## 4. Ways to narrow the age-group gap

Rule set in advance: adopt only if the gap in detected leavers falls by at least
{MIN_GAP_CUT * 100:.0f} points and PR-AUC falls by no more than {MAX_COST}. No option
uses a different threshold for different ages.

{markdown(fair[["option", "PR-AUC", "recall", "age gap (detected)", "age gap (false alarms)",
                "gap cut", "PR-AUC cost", "meets rule"]])}

## 5. How much can each group be trusted?

Detected share of leavers by age group, with 95% Wilson intervals. Groups with fewer
than {fairness.MIN_POSITIVES} leavers are marked unreliable.

{markdown(groups)}
"""
    out = config.ROOT / "documentation" / "EXPERIMENTS.md"
    out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()

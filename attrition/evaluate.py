"""Metrics, curves, threshold and calibration analysis."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, average_precision_score, brier_score_loss, classification_report,
    confusion_matrix, f1_score, precision_recall_curve, precision_score, recall_score,
    roc_auc_score, roc_curve,
)


def metrics_at(y_true, probability, threshold: float) -> dict[str, float]:
    y_true = np.asarray(y_true)
    probability = np.asarray(probability)
    predicted = (probability >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predicted, labels=[0, 1]).ravel()
    both = len(np.unique(y_true)) == 2
    return {
        "accuracy": float(accuracy_score(y_true, predicted)),
        "precision": float(precision_score(y_true, predicted, zero_division=0)),
        "recall": float(recall_score(y_true, predicted, zero_division=0)),
        "f1": float(f1_score(y_true, predicted, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probability)) if both else float("nan"),
        "pr_auc": float(average_precision_score(y_true, probability)) if both else float("nan"),
        "brier": float(brier_score_loss(y_true, probability)),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
    }


def report_table(y_true, probability, threshold: float) -> pd.DataFrame:
    predicted = (np.asarray(probability) >= threshold).astype(int)
    report = classification_report(y_true, predicted, labels=[0, 1],
                                   target_names=["Stayed", "Left"],
                                   output_dict=True, zero_division=0)
    return pd.DataFrame(report).T


def curves(y_true, probability) -> dict[str, pd.DataFrame]:
    fpr, tpr, _ = roc_curve(y_true, probability)
    precision, recall, _ = precision_recall_curve(y_true, probability)
    return {"roc": pd.DataFrame({"fpr": fpr, "tpr": tpr}),
            "pr": pd.DataFrame({"recall": recall, "precision": precision})}


def threshold_table(y_true, probability, steps: int = 19) -> pd.DataFrame:
    rows = []
    for threshold in np.linspace(0.05, 0.95, steps):
        m = metrics_at(y_true, probability, threshold)
        rows.append({"threshold": round(float(threshold), 2),
                     **{k: m[k] for k in ("precision", "recall", "f1", "tp", "fp", "fn", "tn")}})
    return pd.DataFrame(rows)


def best_f1_threshold(y_true, probability) -> float:
    """Threshold with the highest F1. Call this on training data only."""
    precision, recall, thresholds = precision_recall_curve(y_true, probability)
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    return float(thresholds[int(np.argmax(f1))])


def recall_weighted_threshold(y_true, probability, beta: float = 2.0) -> float:
    """Threshold with the highest F-beta; beta 2 counts recall twice. Training data only."""
    precision, recall, thresholds = precision_recall_curve(y_true, probability)
    precision, recall = precision[:-1], recall[:-1]
    score = (1 + beta**2) * precision * recall / np.maximum(beta**2 * precision + recall, 1e-12)
    return float(thresholds[int(np.argmax(score))])


def tradeoff_table(y_true, probability, named: dict[str, float],
                   targets=(0.6, 0.7, 0.8, 0.9)) -> pd.DataFrame:
    """Missed leavers against false alarms at several cut-offs. Call on training data."""
    y_true, probability = np.asarray(y_true), np.asarray(probability)
    scores = np.sort(probability[y_true == 1])[::-1]
    rules = dict(named)
    for target in targets:
        rules[f"Find at least {target:.0%}"] = float(scores[int(np.ceil(target * len(scores))) - 1])
    rows = []
    for name, cut in sorted(rules.items(), key=lambda item: -item[1]):
        m = metrics_at(y_true, probability, cut)
        rows.append({"rule": name, "threshold": cut, "found": m["tp"], "missed": m["fn"],
                     "false alarms": m["fp"], "recall": m["recall"], "precision": m["precision"]})
    return pd.DataFrame(rows)


def calibration_table(y_true, probability, bins: int = 8) -> pd.DataFrame:
    """Equal-count bins: mean predicted probability against observed rate."""
    frame = pd.DataFrame({"y": np.asarray(y_true), "p": np.asarray(probability)})
    frame["bin"] = pd.qcut(frame["p"].rank(method="first"), min(bins, len(frame)), labels=False)
    out = frame.groupby("bin").agg(predicted=("p", "mean"), observed=("y", "mean"), count=("y", "size"))
    return out.reset_index(drop=True)

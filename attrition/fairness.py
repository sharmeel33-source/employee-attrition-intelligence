"""Subgroup performance and error-rate comparison."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

from . import labels

MIN_GROUP = 50      # smallest group size reported as reliable
MIN_POSITIVES = 10  # smallest number of leavers for rates that depend on them

ATTRIBUTES = ["Gender", "Age group", "Department", "Job level"]


def group_labels(frame: pd.DataFrame, attribute: str) -> pd.Series:
    if attribute == "Age group":
        return pd.cut(frame["Age"], [0, 29, 39, 49, 200],
                      labels=["Under 30", "30-39", "40-49", "50+"]).astype(str)
    if attribute == "Job level":
        return "Level " + frame["JobLevel"].astype(int).astype(str)
    return frame[attribute].astype(str)


def wilson_interval(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """95% confidence interval for a proportion; stays inside [0, 1] for small samples."""
    if total == 0:
        return (float("nan"), float("nan"))
    p = successes / total
    denom = 1 + z**2 / total
    centre = (p + z**2 / (2 * total)) / denom
    half = z * np.sqrt(p * (1 - p) / total + z**2 / (4 * total**2)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def _rate(successes: int, total: int) -> float:
    return successes / total if total else float("nan")


def audit(frame: pd.DataFrame, y_true, probability, threshold: float, attribute: str) -> pd.DataFrame:
    y_true = np.asarray(y_true)
    probability = np.asarray(probability)
    predicted = probability >= threshold
    labels = group_labels(frame, attribute).to_numpy()
    rows = []
    for group in sorted(set(labels)):
        mask = labels == group
        y, p, yhat = y_true[mask], probability[mask], predicted[mask]
        n, positives = int(mask.sum()), int(y.sum())
        tp, fp = int((yhat & (y == 1)).sum()), int((yhat & (y == 0)).sum())
        tpr_low, tpr_high = wilson_interval(tp, positives)
        fpr_low, fpr_high = wilson_interval(fp, n - positives)
        rows.append({
            "group": group, "n": n, "leavers": positives,
            "observed_rate": _rate(positives, n), "mean_predicted": float(p.mean()),
            "flagged_rate": _rate(int(yhat.sum()), n),
            "true_positive_rate": _rate(tp, positives), "tpr_low": tpr_low, "tpr_high": tpr_high,
            "false_positive_rate": _rate(fp, n - positives), "fpr_low": fpr_low, "fpr_high": fpr_high,
            "false_negative_rate": _rate(positives - tp, positives),
            "precision": _rate(tp, tp + fp),
            "brier": float(brier_score_loss(y, p)),
            "roc_auc": float(roc_auc_score(y, p)) if 0 < positives < n else float("nan"),
            "reliable": n >= MIN_GROUP and positives >= MIN_POSITIVES,
        })
    return pd.DataFrame(rows)


def gaps(table: pd.DataFrame) -> dict[str, float]:
    """Largest minus smallest value across groups that are large enough to compare."""
    usable = table[table["reliable"]]
    metrics = ["flagged_rate", "true_positive_rate", "false_positive_rate", "precision"]
    if len(usable) < 2:
        return {m: float("nan") for m in metrics}
    return {m: float(usable[m].max() - usable[m].min()) for m in metrics}


def gap_interval(table: pd.DataFrame, rate: str = "true_positive_rate") -> dict | None:
    """Largest gap between adequately sized groups, with a 95% interval (Newcombe).

    The pair is picked because it is the most different, so the interval flatters the gap.
    """
    usable = table[table["reliable"]]
    if len(usable) < 2:
        return None
    high, low = usable.loc[usable[rate].idxmax()], usable.loc[usable[rate].idxmin()]
    prefix = "tpr" if rate == "true_positive_rate" else "fpr"
    p1, p2 = high[rate], low[rate]
    gap = p1 - p2
    return {"gap": float(gap), "high": high["group"], "low": low["group"],
            "lower": float(gap - np.hypot(p1 - high[f"{prefix}_low"], low[f"{prefix}_high"] - p2)),
            "upper": float(gap + np.hypot(high[f"{prefix}_high"] - p1, p2 - low[f"{prefix}_low"]))}


def mode_comparison(frame: pd.DataFrame, variant: dict, y_true, attribute: str) -> pd.DataFrame:
    """What the two thresholds cost: test-set counts and group gaps over all records."""
    y_true = np.asarray(y_true)
    y_test = np.asarray(variant["y_test"])
    flagged = variant["models"][variant["selected"]]["test_probability"]
    rows = []
    for mode, label in (("standard", "Standard (default)"), ("more", "Find more leavers")):
        cut = variant["thresholds"][mode]
        found = gaps(audit(frame, y_true, variant["oof_probability"], cut, attribute))
        yes = flagged >= cut
        rows.append({"mode": label, "threshold": round(float(cut), 3),
                     "test leavers found": int((yes & (y_test == 1)).sum()),
                     "test leavers missed": int((~yes & (y_test == 1)).sum()),
                     "test false alarms": int((yes & (y_test == 0)).sum()),
                     "gap in detected leavers": round(found["true_positive_rate"], 3),
                     "gap in false alarms": round(found["false_positive_rate"], 3)})
    return pd.DataFrame(rows)


def in_points(compare: pd.DataFrame) -> pd.DataFrame:
    """The threshold comparison for the screen: gaps in percentage points, readable names."""
    gap_columns = [c for c in compare.columns if c.startswith("gap in ")]
    shown = compare.assign(**{c: [f"{100 * v:.0f}" if v == v else "n/a" for v in compare[c]]
                              for c in gap_columns})
    return labels.table(shown)


def full_audit(frame: pd.DataFrame, variant: dict, y_true) -> pd.DataFrame:
    tables = [audit(frame, y_true, variant["oof_probability"], variant["threshold"], a)
              .assign(attribute=a) for a in ATTRIBUTES]
    out = pd.concat(tables, ignore_index=True)
    return out[["attribute"] + [c for c in out.columns if c != "attribute"]]

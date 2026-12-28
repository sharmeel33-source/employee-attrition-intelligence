"""Predict the voluntary quit rate of groups: two baselines, a Poisson regression and
gradient-boosted trees.

No leakage: what is known about a group before a period is its description, its size at the
start of the period and what happened to it in earlier periods. Models are fitted only on
periods before the one they predict, and chosen on validation periods, never on the test one.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import gamma, nbinom, poisson, spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import PoissonRegressor
from sklearn.preprocessing import OneHotEncoder

from . import config

KEYS = list(config.DIMENSIONS)
BASELINES = {"last": "Baseline: the group's rate in the period before",
             "history": "Baseline: the group's rate over all earlier periods"}
MODELS = {"poisson": "Poisson regression", "trees": "Gradient-boosted trees"}
LABELS = {**BASELINES, **MODELS}


def load_cells(path=config.CELLS_PATH) -> pd.DataFrame:
    cells = pd.read_parquet(path)
    for column in KEYS:
        cells[column] = cells[column].astype(str)
    return cells


def _smoothed(history: pd.DataFrame, rows: pd.DataFrame) -> np.ndarray:
    """Each row's group rate in `history`, pulled towards the rates of its wider groups.

    A very small group says little, so it is mostly judged by its agency-and-service rate,
    and that in turn by the overall rate.
    """
    overall = history["quits"].sum() / history["employees"].sum()
    wider = history.groupby(["agency", "service"])[["quits", "employees"]].sum()
    wider_rate = (wider["quits"] + config.SMOOTHING * overall) / (wider["employees"] + config.SMOOTHING)
    parent = wider_rate.reindex(pd.MultiIndex.from_frame(rows[["agency", "service"]]))
    parent = np.where(parent.isna(), overall, parent.to_numpy())
    own = history.groupby(KEYS)[["quits", "employees"]].sum()
    own = own.reindex(pd.MultiIndex.from_frame(rows[KEYS])).fillna(0).to_numpy()
    return (own[:, 0] + config.SMOOTHING * parent) / (own[:, 1] + config.SMOOTHING)


def baseline(cells: pd.DataFrame, period: int, kind: str) -> np.ndarray:
    """Predicted rate per row of `period`, from earlier periods only."""
    rows = cells[cells["period"] == period]
    past = cells["period"] == period - 1 if kind == "last" else cells["period"] < period
    return _smoothed(cells[past], rows)


def _features(cells: pd.DataFrame, period: int) -> pd.DataFrame:
    """What is known before `period` starts, for each of its rows."""
    rows = cells[cells["period"] == period]
    table = rows[KEYS].copy()
    table["log_last"] = np.log(baseline(cells, period, "last"))
    table["log_history"] = np.log(baseline(cells, period, "history"))
    table["log_size"] = np.log1p(rows["start"].to_numpy())
    return table


class Fitted:
    """One model fitted on the periods before `before`."""

    def __init__(self, cells: pd.DataFrame, kind: str, before: int, cache: dict | None = None):
        cache = {} if cache is None else cache
        periods = [p for p in range(config.FIRST_TARGET, before)]
        if not periods:
            raise ValueError("No earlier period to learn from.")
        for p in periods:
            cache.setdefault(p, _features(cells, p))
        train = pd.concat([cache[p] for p in periods])
        rows = pd.concat([cells[cells["period"] == p] for p in periods])
        weight = rows["employees"].to_numpy(dtype=float)
        rate = rows["quits"].to_numpy(dtype=float) / weight
        self.kind = kind
        if kind == "poisson":
            self.encoder = OneHotEncoder(handle_unknown="ignore").fit(train[KEYS])
            self.model = PoissonRegressor(alpha=1e-6, max_iter=1000)
        else:
            self.levels = {c: sorted(train[c].unique()) for c in KEYS}
            self.model = HistGradientBoostingRegressor(
                loss="poisson", learning_rate=0.05, max_iter=300, max_leaf_nodes=31,
                min_samples_leaf=200, categorical_features=list(range(len(KEYS))),
                random_state=42)
        self.model.fit(self._matrix(train), rate, sample_weight=weight)

    def _matrix(self, table: pd.DataFrame):
        numbers = table[["log_last", "log_history", "log_size"]].to_numpy()
        if self.kind == "poisson":
            from scipy import sparse
            return sparse.hstack([self.encoder.transform(table[KEYS]), sparse.csr_matrix(numbers)],
                                 format="csr")
        codes = [pd.Categorical(table[c], categories=self.levels[c]).codes.astype(float)
                 for c in KEYS]
        codes = [np.where(c < 0, np.nan, c) for c in codes]
        return np.column_stack([*codes, numbers])

    def predict(self, table: pd.DataFrame) -> np.ndarray:
        return self.model.predict(self._matrix(table))


def predict_period(cells: pd.DataFrame, period: int, cache: dict | None = None) -> pd.DataFrame:
    """The rows of `period` with every method's predicted number of quits."""
    cache = {} if cache is None else cache
    cache.setdefault(period, _features(cells, period))
    rows = cells[cells["period"] == period].copy()
    for kind in BASELINES:
        rows[kind] = baseline(cells, period, kind) * rows["employees"]
    for kind in MODELS:
        rows[kind] = Fitted(cells, kind, period, cache).predict(cache[period]) * rows["employees"]
    return rows


def group_table(predicted: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Sum rows into groups and leave out groups too small to show."""
    columns = ["employees", "quits", *[c for c in LABELS if c in predicted]]
    table = predicted.groupby(by, observed=True)[columns].sum().reset_index()
    return table[table["employees"] >= config.MIN_GROUP].reset_index(drop=True)


def deviance(actual: np.ndarray, expected: np.ndarray) -> float:
    """Mean Poisson deviance of group quit counts. Lower is better."""
    expected = np.maximum(expected, 1e-9)
    ratio = np.where(actual > 0, actual * np.log(np.maximum(actual, 1e-9) / expected), 0.0)
    return float(2 * np.mean(ratio - (actual - expected)))


def rate_error(groups: pd.DataFrame, method: str) -> float:
    """Average miss in quits per 100 employees, larger groups counting for more."""
    return float(100 * np.abs(groups["quits"] - groups[method]).sum() / groups["employees"].sum())


def top_share(groups: pd.DataFrame, method: str, fraction: float = 0.1) -> float:
    """Share of all quits found in the groups ranked highest, up to a tenth of employees."""
    order = groups.assign(rate=groups[method] / groups["employees"]).sort_values(
        "rate", ascending=False)
    before = order["employees"].cumsum() - order["employees"]
    target = fraction * order["employees"].sum()
    part = np.clip((target - before) / order["employees"], 0, 1)
    return float((part * order["quits"]).sum() / order["quits"].sum())


def scores(groups: pd.DataFrame, method: str) -> dict:
    actual_rate = groups["quits"] / groups["employees"]
    return {
        "rate error": rate_error(groups, method),
        "deviance": deviance(groups["quits"].to_numpy(), groups[method].to_numpy()),
        "predicted / actual quits": float(groups[method].sum() / groups["quits"].sum()),
        "rank correlation": float(spearmanr(groups[method] / groups["employees"], actual_rate).statistic),
        "quits in top tenth": top_share(groups, method),
    }


def calibration(groups: pd.DataFrame, method: str, bins: int = 10) -> pd.DataFrame:
    """Predicted against actual rate, in bands holding about equal numbers of employees."""
    order = groups.assign(rate=groups[method] / groups["employees"]).sort_values("rate")
    middle = order["employees"].cumsum() - order["employees"] / 2
    band = np.minimum((middle / order["employees"].sum() * bins).astype(int), bins - 1)
    total = order.groupby(band)[["employees", "quits", method]].sum()
    return pd.DataFrame({"predicted": 100 * total[method] / total["employees"],
                         "actual": 100 * total["quits"] / total["employees"],
                         "employees": total["employees"]}).reset_index(drop=True)


def interval(quits, employees, level: float = 0.95):
    """Exact Poisson interval for an observed rate, per 100 employees."""
    quits, employees = np.asarray(quits, float), np.asarray(employees, float)
    tail = (1 - level) / 2
    low = np.where(quits > 0, gamma.ppf(tail, np.maximum(quits, 1e-9)), 0.0)
    high = gamma.ppf(1 - tail, quits + 1)
    return 100 * low / employees, 100 * high / employees


def dispersion(actual: np.ndarray, expected: np.ndarray) -> float:
    """How much more past misses varied than counting noise alone would (negative binomial)."""
    extra = np.sum((actual - expected) ** 2 - expected) / np.sum(expected ** 2)
    return float(max(extra, 0.0))


def predicted_range(expected, employees, spread: float, level: float = 0.8):
    """The range a group's rate should fall in, per 100 employees: counting noise, which
    matters most for small groups, plus the model's usual miss."""
    expected, employees = np.asarray(expected, float), np.asarray(employees, float)
    ends = ((1 - level) / 2, 1 - (1 - level) / 2)
    if spread > 1e-9:
        size = 1 / spread
        low, high = (nbinom.ppf(q, size, size / (size + expected)) for q in ends)
    else:
        low, high = (poisson.ppf(q, expected) for q in ends)
    return 100 * low / employees, 100 * high / employees


def difference_interval(groups: pd.DataFrame, model: str, base: str, draws: int = 1000,
                        seed: int = 42) -> tuple[float, float]:
    """95% range for (model rate error - baseline rate error), resampling whole agencies,
    because groups within an agency move together."""
    rng = np.random.default_rng(seed)
    parts = pd.DataFrame({
        "agency": groups["agency"], "employees": groups["employees"],
        "model": (groups["quits"] - groups[model]).abs(),
        "base": (groups["quits"] - groups[base]).abs()}).groupby("agency").sum()
    values = parts[["employees", "model", "base"]].to_numpy()
    totals = values[rng.integers(0, len(values), (draws, len(values)))].sum(axis=1)
    change = 100 * (totals[:, 1] - totals[:, 2]) / totals[:, 0]
    low, high = np.percentile(change, [2.5, 97.5])
    return float(low), float(high)


def evaluate(cells: pd.DataFrame) -> dict:
    """Choose on the validation periods, then score the test period once."""
    cache: dict = {}
    by = config.EVALUATION_GROUP
    validation, misses = [], {m: [] for m in LABELS}
    for period in config.VALIDATION_PERIODS:
        groups = group_table(predict_period(cells, period, cache), by)
        for method in LABELS:
            validation.append({"period": config.NAMES[period], "method": method,
                               **scores(groups, method)})
            misses[method].append(groups[["quits", method]].to_numpy(dtype=float))
    validation = pd.DataFrame(validation)
    mean = validation.groupby("method")["deviance"].mean()
    chosen = {"baseline": mean[list(BASELINES)].idxmin(), "model": mean[list(MODELS)].idxmin()}

    test_rows = predict_period(cells, config.TEST_PERIOD, cache)
    groups = group_table(test_rows, by)
    test = pd.DataFrame([{"method": m, **scores(groups, m)} for m in LABELS]).set_index("method")
    low, high = difference_interval(groups, chosen["model"], chosen["baseline"])
    past = np.concatenate(misses[chosen["model"]])
    spread = dispersion(past[:, 0], past[:, 1])
    low_rate, high_rate = predicted_range(groups[chosen["model"]], groups["employees"], spread)
    rate = 100 * groups["quits"] / groups["employees"]
    covered = (rate >= low_rate - 1e-9) & (rate <= high_rate + 1e-9)
    model_error, base_error = (test.loc[chosen[k], "rate error"] for k in ("model", "baseline"))
    return {
        "chosen": chosen, "validation": validation, "test": test, "groups": groups,
        "rows": test_rows, "difference": (low, high),
        "beats_baseline": bool(model_error < base_error and high < 0),
        "dispersion": spread, "range_coverage": float(covered.mean()),
        "periods": cells.groupby("period")[["quits", "employees"]].sum(),
    }

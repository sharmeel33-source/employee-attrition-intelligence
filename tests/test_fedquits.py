"""The REAL-data quit-rate model: the target, the counting rules, leakage and hiding."""
import ast
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fedquits import build, config, fit, model

ROOT = Path(__file__).resolve().parents[1]
KEYS = list(config.DIMENSIONS)


def separations(rows: list) -> pd.DataFrame:
    """rows of (category code, DRP flag, effective month, file month)"""
    return pd.DataFrame([{
        "separation_category_code": code, "drp_indicator": drp,
        "personnel_action_effective_date_yyyymm": month, "file_month": filed, "count": "1",
        "agency_code": "AG", "occupational_group": "X", "age_bracket": "30-34",
        "length_of_service_years": "2.0", "duty_station_state": "TEXAS",
    } for code, drp, month, filed in rows])


def test_only_voluntary_quits_outside_the_deferred_program_are_counted():
    table = separations([("SC", "N", "202301", "202301"), ("SC", "Y", "202301", "202301"),
                         ("SD", "N", "202301", "202301"), ("SH", "N", "202301", "202301"),
                         ("SA", "N", "202301", "202301"), ("SJ", "N", "202301", "202301")])
    assert build.quits_only(table).tolist() == [True, False, False, False, False, False]
    assert build.exit_type(table).tolist() == [
        "Voluntary quit (counted)", "Deferred resignation program", "Retirement",
        "Reduction in force", "Transfer to another agency", "Termination or expired appointment"]


def test_a_period_counts_its_own_quits_and_records_filed_up_to_three_months_late():
    staff = separations([("SC", "N", "202301", "202301")] * 10).assign(agency="AGENCY")
    keep = {"agency": {"AG": "Agency"}, "occupation": {"X": "Occupation"}, "location": {"TEXAS"}}
    table = separations([("SC", "N", "202301", "202301"), ("SC", "N", "202306", "202309"),
                         ("SC", "N", "202306", "202310"),   # filed too late
                         ("SC", "N", "202212", "202301"),   # belongs to the period before
                         ("SC", "N", "202307", "202307")])  # belongs to the next one
    cells, _ = build.cells_for(config.PERIODS[1], {"202212": staff, "202306": staff.head(6)},
                               table, keep)
    assert cells["quits"].sum() == 2
    assert cells["start"].sum() == 10 and cells["employees"].sum() == 8


def synthetic() -> pd.DataFrame:
    rng = np.random.default_rng(1)
    groups = [(a, o, g, s, l) for a in ("Alpha", "Beta", "Gamma") for o in ("IT", "Medical")
              for g in ("Under 30", "50-59") for s in ("Under 1 year", "10-19 years")
              for l in [f"State {i}" for i in range(20)]]
    rows = []
    for period in range(len(config.PERIODS)):
        for index, group in enumerate(groups):
            size = 150 + 10 * (index % 7)
            true = 0.10 if group[3] == "Under 1 year" else 0.02
            rows.append({"period": period, **dict(zip(KEYS, group)), "start": size,
                         "employees": size, "quits": float(rng.poisson(true * size))})
    return pd.DataFrame(rows)


@pytest.mark.parametrize("period", [2, config.TEST_PERIOD])
def test_predictions_cannot_see_the_period_they_predict_or_later_ones(period):
    cells = synthetic()
    changed = cells.copy()
    later = changed["period"] >= period
    changed.loc[later, "quits"] = 999.0
    before = model.predict_period(cells, period)
    after = model.predict_period(changed, period)
    for method in model.LABELS:
        np.testing.assert_allclose(before[method], after[method], err_msg=method)


def test_models_learn_a_real_difference():
    rows = model.predict_period(synthetic(), config.TEST_PERIOD)
    groups = model.group_table(rows, ["service"]).set_index("service")
    for method in model.LABELS:
        rate = groups[method] / groups["employees"]
        assert rate["Under 1 year"] > 3 * rate["10-19 years"], method


def test_small_groups_are_never_returned():
    rows = synthetic().query("period == 1").copy()
    rows.loc[rows["agency"] == "Alpha", "employees"] = 0.1
    groups = model.group_table(rows, ["agency"])
    assert set(groups["agency"]) == {"Beta", "Gamma"}
    assert (groups["employees"] >= config.MIN_GROUP).all()


def test_scores_reward_a_perfect_prediction():
    groups = model.group_table(synthetic().query("period == 1"), KEYS)
    groups["perfect"] = groups["quits"]
    got = model.scores(groups, "perfect")
    assert got["rate error"] == 0 and got["deviance"] == pytest.approx(0, abs=1e-6)
    assert got["predicted / actual quits"] == 1 and got["rank correlation"] == pytest.approx(1)


def test_interval_surrounds_the_rate_and_narrows_with_size():
    low, high = model.interval([0, 5, 500], [100, 100, 10_000])
    assert low[0] == 0 and high[0] > 0
    assert low[1] < 5 < high[1] and (high[2] - low[2]) < (high[1] - low[1])


@pytest.fixture(scope="module")
def real():
    return model.load_cells()


def test_committed_counts_are_small_and_hold_no_person(real):
    assert config.CELLS_PATH.stat().st_size < 8e6
    assert list(real.columns) == ["period", *KEYS, "start", "employees", "quits"]
    assert sorted(real["period"].unique()) == list(range(len(config.PERIODS)))
    totals = real.groupby("period")["employees"].sum()
    assert totals.between(1.5e6, 2.6e6).all()


def test_the_saved_results_are_what_the_code_produces(real):
    fresh, saved = model.evaluate(real), fit.load()
    assert fresh["chosen"] == saved["chosen"]
    assert fresh["beats_baseline"] == saved["beats_baseline"]
    pd.testing.assert_series_equal(fresh["test"]["rate error"], saved["test"]["rate error"],
                                   check_like=True, rtol=1e-3)


def test_the_verdict_matches_the_numbers():
    result = fit.load()
    test, chosen = result["test"], result["chosen"]
    better = test.loc[chosen["model"], "rate error"] < test.loc[chosen["baseline"], "rate error"]
    assert result["beats_baseline"] == bool(better and result["difference"][1] < 0)
    assert config.TEST_PERIOD not in config.VALIDATION_PERIODS
    assert (result["groups"]["employees"] >= config.MIN_GROUP).all()


def imports(folder: str) -> set:
    found = set()
    for path in (ROOT / folder).glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                found |= {n.name.split(".")[0] for n in node.names}
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                found.add(node.module.split(".")[0])
    return found


def test_expected_range_narrows_for_large_groups():
    low, high = model.predicted_range([2, 200], [100, 10_000], spread=0.05)
    assert (high[1] - low[1]) < (high[0] - low[0])
    assert model.dispersion(np.array([10.0, 20.0]), np.array([10.0, 20.0])) == 0


def test_the_two_datasets_are_never_mixed():
    assert "attrition" not in imports("fedquits")
    assert "fedquits" not in imports("attrition")
    for view in (ROOT / "views").glob("*.py"):
        text = view.read_text(encoding="utf-8")
        real_page = view.name.startswith("quit_")
        assert ("fedquits" in text) == real_page, view.name
        if real_page:  # only styling is borrowed from the IBM package
            assert "from attrition import ui" in text and "bundled_data" not in text
            assert "active_data" not in text and "ui.bundle" not in text

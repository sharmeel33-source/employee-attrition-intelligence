import io

import numpy as np
import openpyxl
import pandas as pd
import pytest
from pypdf import PdfReader

from attrition import config, data, explain, fairness, reports, train


@pytest.mark.parametrize("model", ["Logistic Regression", "Decision Tree", "Random Forest",
                                   "Gradient Boosting"])
def test_shap_values_add_up_to_the_model_output(frame, variant, model):
    """SHAP's additivity property, checked against the model's own prediction."""
    rows = frame.head(8)
    result = explain.shap_explain(variant, rows, model)
    total = result.base_value + result.values.sum(axis=1).to_numpy()
    probability = train.predict_probability(variant, rows, model)
    expected = probability if result.units == "probability" else np.log(probability / (1 - probability))
    np.testing.assert_allclose(total, expected, atol=1e-4)
    assert "JobRole" in result.values.columns
    assert not set(result.values.columns) & set(config.SENSITIVE_FEATURES)


def test_baseline_cannot_be_explained(frame, variant):
    with pytest.raises(ValueError):
        explain.shap_explain(variant, frame.head(2), "Dummy (majority baseline)")


def test_fallback_is_used_when_shap_is_missing(monkeypatch, frame, variant):
    def missing(*args, **kwargs):
        raise ImportError("no shap")
    monkeypatch.setattr(explain, "shap_explain", missing)
    result = explain.explain(variant, frame.head(3))
    assert result.method == "one-variable replacement"
    assert result.values.shape == (3, len(variant["features"]))
    assert np.abs(result.values.to_numpy()).sum() > 0


def test_importance_tables(frame, variant):
    _, test = train.split(frame)
    table = explain.global_importance(explain.explain(variant, test.head(40)))
    assert table["mean_abs_impact"].is_monotonic_decreasing
    shuffled = explain.permutation_table(variant, test, data.target_vector(test), repeats=2)
    assert set(shuffled["variable"]) == set(variant["features"])


def test_fairness_rates_match_hand_calculation():
    frame = pd.DataFrame({"Gender": ["F"] * 4 + ["M"] * 4})
    y = [1, 1, 0, 0, 1, 0, 0, 0]
    p = [0.9, 0.1, 0.8, 0.2, 0.9, 0.1, 0.1, 0.1]
    table = fairness.audit(frame, y, p, 0.5, "Gender").set_index("group")
    assert table.loc["F", "true_positive_rate"] == 0.5
    assert table.loc["F", "false_positive_rate"] == 0.5
    assert table.loc["M", "true_positive_rate"] == 1
    assert table.loc["M", "false_positive_rate"] == 0
    assert table.loc["F", "flagged_rate"] == 0.5
    assert not table["reliable"].any()
    assert all(np.isnan(v) for v in fairness.gaps(table.reset_index()).values())


def test_wilson_interval():
    low, high = fairness.wilson_interval(5, 10)
    assert low == pytest.approx(0.2366, abs=1e-3) and high == pytest.approx(0.7634, abs=1e-3)
    assert fairness.wilson_interval(0, 5)[0] == 0
    assert np.isnan(fairness.wilson_interval(0, 0)[0])


def test_full_audit_covers_every_record(frame, variant):
    table = fairness.full_audit(frame, variant, data.target_vector(frame))
    for _, group in table.groupby("attribute"):
        assert group["n"].sum() == 1470 and group["leavers"].sum() == 237


def test_exports_open_and_contain_the_fictional_notice(frame, bundle):
    key = "without_sensitive"
    for sections in (reports.workforce_summary(frame), reports.model_evaluation(bundle, key),
                     reports.fairness_report(frame, bundle, key), reports.quality(frame),
                     reports.metadata(bundle, key)):
        assert "FICTIONAL" in reports.to_csv(sections).decode("utf-8-sig")
        book = openpyxl.load_workbook(io.BytesIO(reports.to_excel(sections)))
        assert len(book.sheetnames) == len(sections) + 1
        pdf = PdfReader(io.BytesIO(reports.to_pdf("Report", sections)))
        assert "FICTIONAL" in pdf.pages[0].extract_text()
        for table in sections.values():
            assert "EmployeeNumber" not in table.columns


def test_formula_injection_is_neutralised():
    table = pd.DataFrame({"=cmd": ["=1+1", "@x", "-2", "ok"], "n": [-1, 2, 3, 4]})
    clean = reports.sanitize(table)
    assert list(clean.columns) == ["'=cmd", "n"]
    assert list(clean["'=cmd"]) == ["'=1+1", "'@x", "'-2", "ok"]
    assert clean["n"].iloc[0] == -1
    book = openpyxl.load_workbook(io.BytesIO(reports.to_excel({"s": table})))
    assert book["s"]["A2"].data_type == "s"


def test_gap_interval_by_hand():
    table = pd.DataFrame({"group": ["a", "b", "tiny"], "reliable": [True, True, False],
                          "true_positive_rate": [0.8, 0.5, 0.0], "tpr_low": [0.7, 0.4, 0.0],
                          "tpr_high": [0.9, 0.6, 0.9]})
    out = fairness.gap_interval(table)
    assert (out["gap"], out["high"], out["low"]) == (pytest.approx(0.3), "a", "b")
    assert out["lower"] == pytest.approx(0.3 - np.hypot(0.1, 0.1))
    assert out["upper"] == pytest.approx(0.3 + np.hypot(0.1, 0.1))
    assert fairness.gap_interval(table.iloc[[0, 2]]) is None

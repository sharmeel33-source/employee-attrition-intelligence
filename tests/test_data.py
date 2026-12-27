import pandas as pd
import pytest

from attrition import config, data


def test_dataset_matches_known_facts(frame):
    assert frame.shape == (1470, 35)
    assert data.target_vector(frame).sum() == 237
    assert data.validate(frame, require_target=True).errors == []


def test_attrition_by_overtime_matches_manual_count(frame):
    table = data.attrition_by(frame, "OverTime").set_index("OverTime")
    manual = frame[(frame.OverTime == "Yes") & (frame.Attrition == "Yes")]
    assert table.loc["Yes", "leavers"] == len(manual)
    assert table.loc["Yes", "rate"] == pytest.approx(len(manual) / (frame.OverTime == "Yes").sum())


@pytest.mark.parametrize("content, message", [
    (b"", "empty"),
    (b"Age,Attrition\n", "no rows"),
    (b"\x00\x01binary", "binary"),
    (b'a,b\n"unterminated', "parse"),
])
def test_unreadable_files_are_rejected(content, message):
    with pytest.raises(data.DataError, match=message):
        data.read_csv(content)


def test_oversized_upload_is_rejected():
    with pytest.raises(data.DataError, match="exceeds"):
        data.read_csv(b"a\n" * (data.MAX_UPLOAD_BYTES // 2 + 1))


def test_missing_column_and_bad_target(frame):
    broken = frame.drop(columns=["Age"]).assign(Attrition="Maybe")
    errors = " ".join(data.validate(broken).errors)
    assert "Age" in errors and "Yes/No" in errors


def test_types_ranges_categories_duplicates_and_consistency(frame):
    broken = frame.head(5).copy()
    broken["Age"] = broken["Age"].astype(object)
    broken.iloc[0, broken.columns.get_loc("Age")] = "forty"
    broken.iloc[1, broken.columns.get_loc("JobSatisfaction")] = 9
    broken.iloc[2, broken.columns.get_loc("Department")] = "Legal"
    broken.iloc[3, broken.columns.get_loc("YearsInCurrentRole")] = 60
    broken = pd.concat([broken, broken.tail(1)], ignore_index=True)
    result = data.validate(broken)
    assert any("Age: 1 non-numeric" in e for e in result.errors)
    assert any("JobSatisfaction: 1 values outside" in e for e in result.errors)
    assert any("Legal" in w for w in result.warnings)
    assert any("1 duplicate rows" in w for w in result.warnings)
    assert any("YearsInCurrentRole exceeds" in w for w in result.warnings)


def test_outlier_rule_on_known_values():
    frame = pd.DataFrame({"Age": [30, 31, 32, 33, 34, 79]})
    assert data.outlier_report(frame).loc[0, "outliers"] == 1


def test_quality_report_has_no_record_values(frame):
    report = data.quality_report(frame)
    assert list(report["column"]) == list(frame.columns)
    assert set(config.FEATURES) <= set(report["column"])


def test_reports_survive_a_file_with_no_expected_columns():
    frame = pd.DataFrame({"a": [1], "b": [2]})
    assert data.outlier_report(frame).empty
    assert len(data.quality_report(frame)) == 2
    assert not data.validate(frame).ok

"""Drive the real Streamlit pages headlessly (uses the full model bundle)."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from attrition import data

APP = str(Path(__file__).resolve().parents[1] / "app.py")
PAGES = ["overview", "workforce", "ml_lab", "prediction", "explainability", "fairness",
         "data_management"]


def open_page(name: str) -> AppTest:
    app = AppTest.from_file(APP, default_timeout=600)
    app.run()
    app.switch_page(f"views/{name}.py").run()
    return app


def assert_clean(app: AppTest):
    assert not app.exception, [e.message for e in app.exception]


@pytest.mark.parametrize("name", PAGES)
def test_every_page_renders(name):
    app = open_page(name)
    assert_clean(app)
    assert app.title


def estimate(app: AppTest) -> str:
    return next(m.value for m in app.markdown if m.value.startswith("Estimated model probability"))


def test_prediction_updates_live_with_cautious_output():
    app = open_page("prediction")
    before = estimate(app)
    assert "%" in before
    next(s for s in app.selectbox if s.label == "Overtime").set_value("Yes").run()
    assert_clean(app)
    assert estimate(app) != before
    text = " ".join(m.value for m in app.markdown).lower()
    assert "will resign" not in text and "will leave" not in text


def test_feature_set_switch_and_model_selection():
    app = open_page("ml_lab")
    app.radio[0].set_value("all_features").run()
    next(s for s in app.selectbox if s.label == "Model").set_value("Random Forest").run()
    app.slider[0].set_value(0.2).run()
    assert_clean(app)


def test_workforce_filters_and_empty_selection():
    app = open_page("workforce")
    next(m for m in app.multiselect if m.label == "Department").set_value(["Sales"]).run()
    assert_clean(app)
    assert next(m for m in app.metric if m.label == "Records in view").value == "446"
    next(m for m in app.multiselect if m.label == "Job role").set_value(["Research Scientist"]).run()
    assert_clean(app)
    assert any("No records" in w.value for w in app.warning)


@pytest.mark.parametrize("attribute", ["Age group", "Department", "Job level"])
def test_fairness_attributes(attribute):
    app = open_page("fairness")
    app.selectbox[0].set_value(attribute).run()
    assert_clean(app)


def test_uploaded_dataset_without_target_is_usable():
    app = AppTest.from_file(APP, default_timeout=600)
    app.session_state["uploaded_frame"] = data.load_dataset().head(100).drop(columns=["Attrition"])
    app.run()
    for name in ["overview", "workforce", "data_management"]:
        app.switch_page(f"views/{name}.py").run()
        assert_clean(app)


def test_real_csv_upload_and_invalid_upload():
    app = open_page("data_management")
    good = Path(APP).parent / "data" / "raw" / "emp_attrition.csv"
    app.file_uploader[0].set_value(("ok.csv", good.read_bytes(), "text/csv")).run()
    assert_clean(app)
    assert any("Passed validation" in s.value for s in app.success)
    app.file_uploader[0].set_value(("bad.csv", b"a,b\n1,2\n", "text/csv")).run()
    assert_clean(app)
    assert any("Missing required columns" in e.value for e in app.error)


def test_find_more_leavers_toggle_shows_its_cost():
    app = open_page("overview")
    recall = lambda: next(m for m in app.metric if m.label == "Test recall").value
    standard = recall()
    assert not app.toggle[0].value
    app.toggle[0].set_value(True).run()
    assert_clean(app)
    assert int(recall().rstrip("%")) > int(standard.rstrip("%"))
    assert any("false alarms" in w.value and "age gap" in w.value for w in app.warning)


def test_two_visitors_keep_their_own_file_and_threshold():
    full = data.load_dataset()
    first, second = (AppTest.from_file(APP, default_timeout=600) for _ in range(2))
    first.session_state["uploaded_frame"] = full.head(101)
    second.session_state["uploaded_frame"] = full.iloc[200:523]
    for app in (first, second):
        app.run()
        app.switch_page("views/overview.py").run()
    first.toggle[0].set_value(True).run()
    second.run()
    rows = lambda app: next(m for m in app.metric if m.label == "Employee records").value
    assert (rows(first), rows(second)) == ("101", "323")
    assert first.toggle[0].value and not second.toggle[0].value
    assert any("threshold 0.41" in c.value for c in second.caption)
    assert any("threshold 0.15" in c.value for c in first.caption)


def test_the_first_page_is_the_real_model_and_is_labelled_real():
    app = AppTest.from_file(APP, default_timeout=600)
    app.run()
    assert_clean(app)
    shown = " ".join(str(e.proto) for e in app.get("html"))
    assert "REAL data" in shown and "Real data." in shown and "Fictional example." not in shown
    assert any("may be unusual" in w.value for w in app.warning)


def test_the_ibm_pages_are_labelled_fictional():
    shown = " ".join(str(e.proto) for e in open_page("prediction").get("html"))
    assert "Fictional example." in shown and "Real data." not in shown


@pytest.mark.parametrize("field", ["agency", "occupation", "age", "service", "location"])
def test_quit_rates_can_be_compared_by_every_field(field):
    app = open_page("quit_rates")
    app.radio(key="quit_by").set_value(field).run()
    assert_clean(app)


def test_looking_up_a_group_hides_small_ones():
    app = open_page("quit_rates")
    app.multiselect(key="quit_break").set_value(["agency", "occupation", "location"]).run()
    assert_clean(app)
    table = app.dataframe[0].value
    assert len(table) and (table["Employees"] >= 100).all()
    assert any("hidden" in c.value for c in app.caption)
    app.multiselect(key="quit_break").set_value([]).run()
    assert_clean(app)
    assert any("at least one field" in i.value for i in app.info)


def test_rate_check_states_whether_the_baseline_is_beaten():
    app = open_page("quit_check")
    assert_clean(app)
    shown = " ".join(str(e.proto) for e in app.get("html"))
    assert "beat" in shown and "baseline" in shown


def test_the_prediction_page_opens_on_a_profile_that_exists_in_the_data():
    app = open_page("prediction")
    chosen = {s.label: s.value for s in app.selectbox}
    frame = data.load_dataset()
    assert ((frame["JobRole"] == chosen["Job role"]) & (frame["Department"] == chosen["Department"])).any()
    assert not any("Unrealistic" in w.value for w in app.warning)


def test_the_fairness_gap_is_given_in_percentage_points():
    app = open_page("fairness")
    assert any("percentage points" in m.value for m in app.markdown)
    assert all("%" not in str(m.value) for m in app.metric)


def test_tables_show_readable_names_not_raw_column_names():
    for name in PAGES:
        for shown in open_page(name).dataframe:
            names = [str(c) for c in shown.value.columns]
            assert not [c for c in names if "_" in c or c in ("JobRole", "OverTime", "MonthlyIncome")], (name, names)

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


def test_prediction_form_produces_cautious_output():
    app = open_page("prediction")
    app.button[0].click().run()
    assert_clean(app)
    metric = next(m for m in app.metric if m.label == "Estimated model probability")
    assert metric.value.endswith("%")
    text = " ".join(m.value for m in app.markdown).lower()
    assert "will resign" not in text and "will leave" not in text


def test_feature_set_switch_and_model_selection():
    app = open_page("ml_lab")
    app.sidebar.radio[0].set_value("all_features").run()
    app.selectbox[0].set_value("Random Forest").run()
    app.slider[0].set_value(0.2).run()
    assert_clean(app)


def test_workforce_filters_and_empty_selection():
    app = open_page("workforce")
    app.sidebar.multiselect[0].set_value(["Sales"]).run()
    assert_clean(app)
    assert next(m for m in app.metric if m.label == "Records in view").value == "446"
    app.sidebar.multiselect[1].set_value(["Research Scientist"]).run()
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
    assert not app.sidebar.toggle[0].value
    app.sidebar.toggle[0].set_value(True).run()
    assert_clean(app)
    assert int(recall().rstrip("%")) > int(standard.rstrip("%"))
    assert any("false alarms" in w.value and "age gap" in w.value for w in app.sidebar.warning)

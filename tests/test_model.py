import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

from attrition import config, data, evaluate, train
from attrition.data import load_dataset
from attrition.features import RatioFeatures, feature_list, prepare_input


def test_sensitive_variant_excludes_sensitive_and_identifier_columns():
    reduced = feature_list("without_sensitive")
    assert not set(reduced) & set(config.SENSITIVE_FEATURES)
    for name in ("all_features", "without_sensitive"):
        assert not set(feature_list(name)) & set(config.DROP_COLUMNS + [config.TARGET])
    with pytest.raises(ValueError):
        feature_list("nope")


def test_ratio_features_are_row_wise(frame):
    out = RatioFeatures().fit(frame).transform(frame.head(1))
    row = frame.iloc[0]
    assert out["TenureShareOfCareer"].iloc[0] == pytest.approx(
        row.YearsAtCompany / (row.TotalWorkingYears + 1))


def test_split_is_stratified_disjoint_and_reproducible(frame):
    train_a, test_a = train.split(frame)
    train_b, _ = train.split(frame)
    assert not set(train_a.index) & set(test_a.index)
    assert list(train_a.index) == list(train_b.index)
    assert data.target_vector(test_a).mean() == pytest.approx(237 / 1470, abs=0.005)


def test_preprocessing_is_fitted_on_training_rows_only(frame, variant):
    """Leakage check: the scaler's mean must be the training mean, not the full mean."""
    train_rows, _ = train.split(frame)
    pipeline = variant["models"]["Logistic Regression"]["pipeline"]
    columns = pipeline.named_steps["prep"].named_steps["columns"]
    names = list(columns.transformers_[0][2])
    mean = columns.named_transformers_["num"].named_steps["scale"].mean_
    index = names.index("MonthlyIncome")
    assert mean[index] == pytest.approx(train_rows.MonthlyIncome.mean())
    assert mean[index] != pytest.approx(frame.MonthlyIncome.mean())


def test_changing_test_rows_does_not_change_the_fitted_model(frame):
    altered = frame.copy()
    _, test_rows = train.split(frame)
    altered.loc[test_rows.index, "MonthlyIncome"] = 999_999
    a = train.train_variant(frame, "without_sensitive", quick=True)
    b = train.train_variant(altered, "without_sensitive", quick=True)
    assert a["selected"] == b["selected"]
    assert a["threshold"] == pytest.approx(b["threshold"])
    coefficients = [v["models"]["Logistic Regression"]["pipeline"].named_steps["model"].coef_
                    for v in (a, b)]
    np.testing.assert_allclose(*coefficients)


def test_all_models_train_and_beat_or_match_baseline(variant):
    assert len(variant["models"]) == 5
    baseline = variant["models"]["Dummy (majority baseline)"]["cv"]["pr_auc"][0]
    assert variant["selected"] != "Dummy (majority baseline)"
    assert variant["models"][variant["selected"]]["cv"]["pr_auc"][0] > baseline + 0.2
    table = train.comparison_table(variant)
    assert table["selected"].sum() == 1


def test_probabilities_are_in_range_for_every_model(frame, variant):
    for name in variant["models"]:
        p = train.predict_probability(variant, frame.head(50), name)
        assert ((p >= 0) & (p <= 1)).all() and len(p) == 50


def test_prediction_handles_missing_and_unknown_values(frame, variant):
    odd = frame.head(2).copy()
    odd["Age"] = np.nan
    odd["MonthlyIncome"] = np.nan
    odd["Department"] = "Legal"
    odd["OverTime"] = None
    p = train.predict_probability(variant, odd)
    assert np.isfinite(p).all()


def test_training_is_reproducible(frame, variant):
    again = train.train_variant(frame, "without_sensitive", quick=True)
    np.testing.assert_allclose(again["oof_probability"], variant["oof_probability"])


def test_persistence_round_trip_and_version_guard(tmp_path, frame, bundle):
    path = train.save_bundle(bundle, tmp_path / "b.joblib")
    loaded = train.load_bundle(path)
    key = "without_sensitive"
    np.testing.assert_allclose(train.predict_probability(loaded["variants"][key], frame.head(20)),
                               train.predict_probability(bundle["variants"][key], frame.head(20)))
    stale = dict(bundle, metadata={**bundle["metadata"], "scikit_learn": "0.0"})
    assert train.load_bundle(train.save_bundle(stale, path)) is None
    path.write_bytes(b"not a model")
    assert train.load_bundle(path) is None
    assert train.load_bundle(tmp_path / "absent") is None


def test_the_committed_models_load_with_the_pinned_versions():
    saved = train.load_bundle()  # if this fails, run scripts/train.py and commit the result
    assert saved is not None and not saved["metadata"]["quick_mode"]


def test_metrics_match_hand_calculation():
    y = [1, 1, 1, 0, 0, 0, 0, 0]
    p = [0.9, 0.6, 0.2, 0.7, 0.4, 0.3, 0.1, 0.05]
    m = evaluate.metrics_at(y, p, 0.5)
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (2, 1, 1, 4)
    assert m["accuracy"] == pytest.approx(6 / 8)
    assert m["precision"] == pytest.approx(2 / 3)
    assert m["recall"] == pytest.approx(2 / 3)
    assert m["brier"] == pytest.approx(np.mean((np.array(p) - np.array(y)) ** 2))
    # ROC-AUC = share of (leaver, stayer) pairs ranked correctly: 5 + 4 + 2 of 15.
    assert m["roc_auc"] == pytest.approx(11 / 15)


def test_threshold_calibration_and_curves():
    y = np.array([0, 0, 0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.3, 0.35, 0.4, 0.8])
    assert evaluate.best_f1_threshold(y, p) == pytest.approx(0.4)
    table = evaluate.threshold_table(y, p)
    assert table["recall"].is_monotonic_decreasing
    calibration = evaluate.calibration_table(y, p, bins=3)
    assert calibration["count"].sum() == 6
    assert evaluate.curves(y, p)["roc"]["tpr"].iloc[-1] == 1
    assert evaluate.report_table(y, p, 0.4).loc["Left", "recall"] == 1


def test_stratified_split_used_by_sklearn_is_the_documented_one(frame):
    expected, _ = train_test_split(frame, test_size=0.2, random_state=config.SEED,
                                   stratify=data.target_vector(frame))
    assert list(train.split(frame)[0].index) == list(expected.index)
    assert set(prepare_input(frame, feature_list("all_features")).columns) == set(config.FEATURES)


def test_recall_weighted_threshold_finds_at_least_as_many_leavers_as_f1():
    rng = np.random.default_rng(1)
    y = (rng.random(500) < 0.2).astype(int)
    p = np.clip(0.2 + 0.3 * y + rng.normal(0, 0.2, 500), 0, 1)
    low = evaluate.recall_weighted_threshold(y, p)
    assert low <= evaluate.best_f1_threshold(y, p)
    table = evaluate.tradeoff_table(y, p, {"used": low})
    assert table["found"].is_monotonic_increasing and table["false alarms"].is_monotonic_increasing
    assert (table["found"] + table["missed"] == y.sum()).all()
    assert (table.set_index("rule").loc["Find at least 80%", "recall"]) >= 0.8


def test_engineered_features_are_row_wise_and_use_no_sensitive_column():
    from attrition import config, features
    used = {c for needs, _ in features.DERIVED.values() for c in needs}
    used |= {c for pair in features.ENGINEERED.values() for c in pair}
    assert not used & set(config.SENSITIVE_FEATURES)
    frame = prepare_input(load_dataset().head(20), feature_list("without_sensitive"))
    whole = RatioFeatures().fit(frame).transform(frame)
    one = RatioFeatures().fit(frame).transform(frame.head(1))
    pd.testing.assert_frame_equal(whole.head(1), one)


def test_standard_threshold_is_the_default_and_the_other_mode_finds_more(bundle):
    variant = bundle["variants"]["without_sensitive"]
    assert variant["mode"] == "standard"
    assert variant["threshold"] == variant["thresholds"]["standard"]
    assert variant["thresholds"]["more"] <= variant["threshold"]
    more = train.with_mode(bundle, "more")["variants"]["without_sensitive"]
    selected = variant["selected"]
    assert more["threshold"] == variant["thresholds"]["more"]
    assert more["models"][selected]["test"]["tp"] >= variant["models"][selected]["test"]["tp"]
    assert more["models"][selected]["test"]["fp"] >= variant["models"][selected]["test"]["fp"]
    assert bundle["variants"]["without_sensitive"]["mode"] == "standard"  # not changed in place
    with pytest.raises(ValueError):
        train.with_mode(bundle, "other")

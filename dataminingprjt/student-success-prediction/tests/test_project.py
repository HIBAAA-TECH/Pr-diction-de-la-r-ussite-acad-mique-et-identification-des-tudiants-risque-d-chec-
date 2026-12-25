"""Tests des données, des modèles et de la prédiction : python -m pytest"""
import numpy as np
import pandas as pd
import pytest

from src.classification import OversampledClassifier, build_model
from src.config import SCENARIOS, STUDENTS_CSV, feature_columns
from src.data_loader import DataError, load_raw, load_students
from src.evaluation import compute_metrics, predict_with_threshold
from src.prediction import ModelError, load_artifacts, predict_student, risk_level
from src.preprocessing import build_preprocessor, clean_data, make_degraded_copy, split_data


@pytest.fixture(scope="module")
def df():
    return load_students()


@pytest.fixture(scope="module")
def artifacts():
    return load_artifacts()


@pytest.fixture
def student(artifacts):
    return dict(artifacts[0]["reference"])


# --- Données ---
def test_dataset_and_target(df):
    assert df.shape == (649, 34)
    assert ((df["G3"] >= 10).astype(int) == df["Success"]).all()
    pd.testing.assert_frame_equal(pd.read_csv(STUDENTS_CSV), df, check_dtype=False)


def test_missing_and_invalid_files(tmp_path):
    with pytest.raises(DataError):
        load_raw(tmp_path / "absent.csv")
    bad = tmp_path / "bad.csv"
    bad.write_text("a;b\n1;2\n")
    with pytest.raises(DataError):
        load_raw(bad)


def test_cleaning(df):
    clean, report = clean_data(df)
    pd.testing.assert_frame_equal(clean, df)
    repaired, report = clean_data(make_degraded_copy(df))
    assert len(repaired) == len(df)
    assert report["doublons_supprimes"] == 20
    assert repaired["age"].max() <= 22
    assert set(repaired["internet"].dropna()) == {"yes", "no"}


# --- Fuite de données ---
def test_no_leakage(df):
    for scenario in SCENARIOS:
        assert not {"G3", "Success"} & set(feature_columns(scenario))
    assert "G2" not in feature_columns()
    X_train, X_test, y_train, y_test = split_data(df)
    assert not set(X_train.index) & set(X_test.index)
    assert abs(y_train.mean() - y_test.mean()) < 0.01
    assert "G3" not in X_train
    pre = build_preprocessor().fit(X_train)
    scaler = pre.named_transformers_["num"]["normalisation"]
    assert scaler.mean_[0] == pytest.approx(X_train["age"].mean())


def test_unknown_category_and_missing_value(df):
    X_train, X_test, _, _ = split_data(df)
    row = X_test.head(1).copy()
    row["Mjob"], row["absences"] = "astronaute", np.nan
    assert np.isfinite(build_preprocessor().fit(X_train).transform(row)).all()


# --- Modèles ---
def test_oversampling_balances_training():
    class Spy:
        def get_params(self, deep=True):
            return {}

        def fit(self, X, y):
            self.counts = np.bincount(y).tolist()
            return self

    y = np.array([0] * 3 + [1] * 17)
    assert OversampledClassifier(Spy()).fit(np.arange(20).reshape(-1, 1), y).estimator_.counts == [17, 17]


def test_knn_rejects_class_weight():
    with pytest.raises(ValueError):
        build_model("KNN", imbalance="Pondération")


def test_metrics_target_failures():
    m = compute_metrics([0, 0, 1, 1, 1], [0, 1, 0, 1, 1])
    assert m["confusion"] == [[1, 1], [1, 2]]
    assert m["recall"] == m["precision"] == 0.5
    assert predict_with_threshold([0.2, 0.1], 0.2).tolist() == [0, 1]


def test_saved_model_reproduces_reported_results(df, artifacts):
    """Le modèle rechargé redonne exactement les résultats affichés."""
    bundle, _, results = artifacts
    _, X_test, _, y_test = split_data(df)
    p_fail = bundle["model"].predict_proba(X_test[bundle["columns"]])[:, 0]
    metrics = compute_metrics(y_test, predict_with_threshold(p_fail, bundle["threshold"]), p_fail)
    assert metrics["confusion"] == results["modeles"][results["meilleur"]]["test"]["confusion"]
    best_cv = max(m["cv"]["f2"] for m in results["modeles"].values())
    assert results["modeles"][results["meilleur"]]["cv"]["f2"] == best_cv


# --- Prédiction individuelle ---
def test_prediction_is_coherent(student, artifacts):
    bundle, cluster, _ = artifacts
    weak = predict_student({**student, "G1": 5, "failures": 2, "absences": 20}, bundle, cluster)
    strong = predict_student({**student, "G1": 17, "failures": 0, "absences": 0}, bundle, cluster)
    assert weak["p_success"] < strong["p_success"]
    assert weak["prediction"] == 0 and weak["risk"] == "Élevé"
    assert strong["prediction"] == 1 and strong["risk"] == "Faible"
    assert "G1" in set(weak["factors"]["variable"])


def test_typical_student_has_no_factor(student, artifacts):
    assert predict_student(student, artifacts[0])["factors"].empty


@pytest.mark.parametrize("change", [{"G1": 25}, {"age": -1}, {"sex": "X"}, {"absences": None}, {"G1": "dix"}])
def test_invalid_input_is_rejected(student, artifacts, change):
    with pytest.raises(ModelError):
        predict_student({**student, **change}, artifacts[0])


def test_risk_levels():
    assert [risk_level(p, 0.2) for p in (0.05, 0.1, 0.2)] == ["Faible", "Modéré", "Élevé"]

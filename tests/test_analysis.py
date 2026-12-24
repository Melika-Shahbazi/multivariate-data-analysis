"""Tests with invented rows and the dataset inside scikit-learn: no download needed."""
import numpy as np
import pandas as pd
import pytest
from sklearn.cluster import KMeans

import breast_cancer
from alzheimers import (NUMBERS, SCORES, SYMPTOMS, compare_classifiers, link_to_diagnosis,
                        predict_adl, split)


@pytest.fixture
def table():
    """400 invented rows where only MMSE is linked to the diagnosis."""
    random = np.random.RandomState(1)
    rows = pd.DataFrame({name: random.normal(size=400) for name in NUMBERS})
    for name in SYMPTOMS:
        rows[name] = random.randint(0, 2, 400)
    rows["Diagnosis"] = random.randint(0, 2, 400)
    rows["MMSE"] -= 3 * rows["Diagnosis"]
    rows["PatientID"] = np.arange(400)
    return rows


def test_split_uses_every_row_once(table):
    train, test = split(table)
    assert (len(train), len(test)) == (320, 80)
    assert set(train["PatientID"]) | set(test["PatientID"]) == set(range(400))


def test_only_the_real_link_is_found(table):
    result = link_to_diagnosis(table)
    assert list(result.loc[result["significant"], "variable"]) == ["MMSE"]
    assert "PatientID" not in set(result["variable"])


def test_correction_never_makes_a_p_value_smaller(table):
    result = link_to_diagnosis(table)
    assert (result["p_corrected"] >= result["p_value"]).all()


def test_both_models_get_the_same_variables(table):
    result = compare_classifiers(*split(table))
    assert (result.groupby("variables")["model"].nunique() == 2).all()
    assert result["test_f1"].min() > 0.8


def test_adl_without_a_link_is_no_better_than_the_mean(table):
    result = predict_adl(*split(table)).set_index("model")
    assert result.loc["Linear regression", "r2"] < 0.05


def test_adl_with_a_link_is_better_than_the_mean(table):
    table["ADL"] = 2 * table["MMSE"] + table["FunctionalAssessment"]
    result = predict_adl(*split(table)).set_index("model")
    assert result.loc["Linear regression", "r2"] == pytest.approx(1)


def test_malignant_is_coded_as_one():
    _, diagnosis = breast_cancer.load()
    assert (diagnosis.sum(), len(diagnosis)) == (212, 569)


def test_seven_components_are_enough():
    features, _ = breast_cancer.load()
    assert breast_cancer.components_needed(features) == 7


def test_kmeans_result_in_the_readme():
    features, diagnosis = breast_cancer.load()
    method = KMeans(n_clusters=2, n_init=10, random_state=42)
    groups = breast_cancer.cluster(features, diagnosis, method)
    assert np.sum(groups != diagnosis) == pytest.approx(54, abs=3)


def test_classifier_results_in_the_readme():
    result, p_value = breast_cancer.compare_classifiers(*breast_cancer.load())
    best = result.set_index("model").loc["Logistic regression"]
    assert best["f1_malignant"] == pytest.approx(0.97, abs=0.02)
    assert p_value > 0.05

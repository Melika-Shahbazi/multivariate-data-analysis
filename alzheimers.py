"""Find which variables predict the diagnosis in the synthetic Alzheimer's dataset.

Example: python alzheimers.py alzheimers_disease_data.csv
"""
import argparse

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LinearRegression, Ridge, RidgeClassifier
from sklearn.metrics import f1_score, r2_score, root_mean_squared_error
from sklearn.model_selection import cross_val_score
from sklearn.tree import DecisionTreeClassifier
from statsmodels.stats.multitest import multipletests

OUTCOME = "Diagnosis"
NOT_USED = ["PatientID", "DoctorInCharge"]
NUMBERS = ["Age", "BMI", "AlcoholConsumption", "PhysicalActivity", "DietQuality",
           "SleepQuality", "SystolicBP", "DiastolicBP", "CholesterolTotal", "CholesterolLDL",
           "CholesterolHDL", "CholesterolTriglycerides", "MMSE", "FunctionalAssessment", "ADL"]
SCORES = ["MMSE", "FunctionalAssessment", "ADL"]
SYMPTOMS = ["MemoryComplaints", "BehavioralProblems"]
ALPHAS = [0.1, 1, 10, 100, 1000]


def split(table, test_part=0.2, seed=0):
    """Shuffle the rows and return a training table and a test table."""
    order = np.random.RandomState(seed).permutation(len(table))
    n_test = int(test_part * len(table))
    return table.iloc[order[n_test:]], table.iloc[order[:n_test]]


def link_to_diagnosis(train):
    """Compare every variable between the two diagnosis groups.

    Numbers: Mann-Whitney U test. Categories: chi-square test.
    With about 30 tests, some small p-values appear by chance, so the
    Holm method corrects all p-values together.
    """
    rows = []
    for name in train.columns.drop([OUTCOME] + NOT_USED, errors="ignore"):
        if name in NUMBERS:
            healthy = train.loc[train[OUTCOME] == 0, name]
            sick = train.loc[train[OUTCOME] == 1, name]
            p_value = stats.mannwhitneyu(healthy, sick).pvalue
        else:
            p_value = stats.chi2_contingency(pd.crosstab(train[name], train[OUTCOME])).pvalue
        rows.append({"variable": name, "p_value": p_value})
    result = pd.DataFrame(rows)
    result["p_corrected"] = multipletests(result["p_value"], method="holm")[1]
    result["significant"] = result["p_corrected"] < 0.05
    return result.sort_values("p_value", ignore_index=True)


def compare_classifiers(train, test):
    """F1 score of Ridge and a decision tree, both on the same sets of variables."""
    variable_sets = {
        "15 numbers": NUMBERS,
        "3 scores": SCORES,
        "3 scores + 2 symptoms": SCORES + SYMPTOMS,
    }
    rows = []
    for set_name, names in variable_sets.items():
        # Choose the Ridge alpha with cross-validation, never with the test set.
        ridge_scores = [cross_val_score(RidgeClassifier(alpha=alpha), train[names],
                                        train[OUTCOME], cv=5, scoring="f1").mean()
                        for alpha in ALPHAS]
        ridge = RidgeClassifier(alpha=ALPHAS[int(np.argmax(ridge_scores))])
        tree = DecisionTreeClassifier(max_depth=5, random_state=42)
        for model_name, model in [("Ridge", ridge), ("Decision tree", tree)]:
            cv_f1 = cross_val_score(model, train[names], train[OUTCOME], cv=5, scoring="f1")
            model.fit(train[names], train[OUTCOME])
            rows.append({
                "variables": set_name,
                "model": model_name,
                "cv_f1": cv_f1.mean(),
                "test_f1": f1_score(test[OUTCOME], model.predict(test[names])),
            })
    return pd.DataFrame(rows)


def predict_adl(train, test):
    """Predict the ADL score, next to a baseline that always answers the mean."""
    names = ["MMSE", "FunctionalAssessment"]
    rows = [{
        "model": "Always the mean",
        "rmse": root_mean_squared_error(test["ADL"], np.full(len(test), train["ADL"].mean())),
        "r2": r2_score(test["ADL"], np.full(len(test), train["ADL"].mean())),
    }]
    for model_name, model in [("Linear regression", LinearRegression()),
                              ("Ridge regression", Ridge(alpha=100))]:
        prediction = model.fit(train[names], train["ADL"]).predict(test[names])
        rows.append({"model": model_name,
                     "rmse": root_mean_squared_error(test["ADL"], prediction),
                     "r2": r2_score(test["ADL"], prediction)})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("csv_file")
    arguments = parser.parse_args()

    train, test = split(pd.read_csv(arguments.csv_file))
    print(f"{len(train)} training rows, {len(test)} test rows\n")
    print("Variables linked to the diagnosis (first 8):")
    print(link_to_diagnosis(train).head(8).to_string(index=False), "\n")
    print("Classifiers:")
    print(compare_classifiers(train, test).round(3).to_string(index=False), "\n")
    print("Predicting the ADL score:")
    print(predict_adl(train, test).round(3).to_string(index=False))

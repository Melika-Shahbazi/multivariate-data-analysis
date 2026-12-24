"""Separate malignant and benign tumors, first without and then with the diagnosis.

Example: python breast_cancer.py --plot docs/breast_cancer.png
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.datasets import load_breast_cancer
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.contingency_tables import mcnemar

MALIGNANT, BENIGN = 1, 0


def load():
    """Return the 30 features and the diagnosis (1 = malignant, 0 = benign)."""
    data = load_breast_cancer()
    return data.data, 1 - data.target     # scikit-learn uses 0 for malignant


def components_needed(features, part=0.90):
    """Number of principal components that keep this part of the variance."""
    pca = PCA().fit(StandardScaler().fit_transform(features))
    return int(np.argmax(np.cumsum(pca.explained_variance_ratio_) >= part)) + 1


def cluster(features, diagnosis, method):
    """Make 2 groups without the diagnosis, then name them with the diagnosis."""
    groups = method.fit_predict(StandardScaler().fit_transform(features))
    # The group with the higher share of malignant tumors gets the name "malignant".
    if diagnosis[groups == 0].mean() > diagnosis[groups == 1].mean():
        groups = 1 - groups
    return groups


def compare_classifiers(features, diagnosis):
    """Test scores of three linear models and McNemar's p-value for two of them.

    F1 depends on which group counts as "positive", so both are reported.
    """
    x_train, x_test, y_train, y_test = train_test_split(
        features, diagnosis, test_size=0.2, random_state=42)
    searches = {
        "LDA": (LinearDiscriminantAnalysis(), {}),
        "Ridge": (RidgeClassifier(), {"ridgeclassifier__alpha": [0.01, 0.1, 1, 10, 100]}),
        "Logistic regression": (LogisticRegression(max_iter=1000),
                                {"logisticregression__C": [0.01, 0.1, 1, 10, 100]}),
    }
    rows, correct = [], {}
    for name, (model, choices) in searches.items():
        # The scaler is inside the pipeline, so it never sees the validation part.
        search = GridSearchCV(make_pipeline(StandardScaler(), model), choices, cv=5, scoring="f1")
        prediction = search.fit(x_train, y_train).predict(x_test)
        correct[name] = prediction == y_test
        rows.append({
            "model": name,
            "f1_malignant": f1_score(y_test, prediction, pos_label=MALIGNANT),
            "f1_benign": f1_score(y_test, prediction, pos_label=BENIGN),
            "errors": int(np.sum(prediction != y_test)),
            "test_size": len(y_test),
        })

    ridge, logistic = correct["Ridge"], correct["Logistic regression"]
    table = [[np.sum(ridge & logistic), np.sum(ridge & ~logistic)],
             [np.sum(~ridge & logistic), np.sum(~ridge & ~logistic)]]
    return pd.DataFrame(rows), mcnemar(table, exact=True).pvalue


def plot(features, diagnosis, groups, path):
    """Draw the tumors on the first 2 components: diagnosis left, k-means right."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    points = PCA(n_components=2).fit_transform(StandardScaler().fit_transform(features))
    figure, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharex=True, sharey=True)
    for axis, labels, title in [(axes[0], diagnosis, "Real diagnosis"),
                                (axes[1], groups, "K-means, without the diagnosis")]:
        for value, name, color, marker in [
                (BENIGN, "benign", "#2a78b5", "o"), (MALIGNANT, "malignant", "#d1603d", "^")]:
            chosen = labels == value
            axis.scatter(*points[chosen].T, s=16, alpha=0.7, c=color, marker=marker, label=name)
        axis.set_title(title)
        axis.set_xlabel("Component 1")
    axes[0].set_ylabel("Component 2")
    axes[1].legend(frameon=False)
    figure.tight_layout()
    figure.savefig(path, dpi=130)
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--plot", help="save a picture here")
    arguments = parser.parse_args()

    features, diagnosis = load()
    print(f"{len(diagnosis)} tumors, {diagnosis.sum()} malignant")
    print(f"Components for 90% of the variance: {components_needed(features)} of {features.shape[1]}\n")

    kmeans_groups = cluster(features, diagnosis, KMeans(n_clusters=2, n_init=10, random_state=42))
    ward_groups = cluster(features, diagnosis, AgglomerativeClustering(n_clusters=2, linkage="ward"))
    for name, groups in [("K-means", kmeans_groups), ("Ward", ward_groups)]:
        wrong = int(np.sum(groups != diagnosis))
        missed = int(np.sum((groups == BENIGN) & (diagnosis == MALIGNANT)))
        print(f"{name}: {wrong} of {len(diagnosis)} in the wrong group ({missed} malignant missed)")

    table, p_value = compare_classifiers(features, diagnosis)
    print("\n" + table.round(3).to_string(index=False))
    print(f"McNemar, Ridge against logistic regression: p = {p_value:.2f}")
    if arguments.plot:
        plot(features, diagnosis, kmeans_groups, arguments.plot)

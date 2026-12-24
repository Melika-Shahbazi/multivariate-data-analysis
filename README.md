# Multivariate Data Analysis

[![tests](https://github.com/Melika-Shahbazi/multivariate-data-analysis/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/Melika-Shahbazi/multivariate-data-analysis/actions/workflows/tests.yml)

Statistics and machine learning on two medical datasets in Python. Which few variables predict
Alzheimer's disease? And can tumors be separated without knowing the diagnosis?

By **Melika Shahbazi**, based on the lab project of STAT-H400 (Multivariate Data Analysis),
Université libre de Bruxelles.

> For learning only, not for diagnosis. The Alzheimer's dataset is synthetic: no real patients.

## 1. Alzheimer's disease: `alzheimers.py`

2,149 synthetic records, 32 variables. 80% for training, 20% for the final test.

**Which variables matter?** Each variable was compared between the two diagnosis groups
(Mann-Whitney U or chi-square test, Holm correction). Five of 32 are linked to the diagnosis:
MMSE, functional assessment, ADL, memory complaints and behavioral problems.

**How many are needed?** Three scores predict the diagnosis as well as all 15 numerical variables.

| Variables | Model | F1, cross-validation | F1, test |
|---|---|---|---|
| 15 numerical variables | Ridge | 0.860 | 0.863 |
| 15 numerical variables | Decision tree | 0.841 | 0.871 |
| 3 scores (MMSE, functional assessment, ADL) | Ridge | 0.860 | 0.867 |
| 3 scores | Decision tree | 0.864 | 0.882 |
| 3 scores + 2 symptoms | Ridge | 0.884 | 0.870 |
| 3 scores + 2 symptoms | Decision tree | 0.867 | 0.886 |

**Can the ADL score be predicted from the other two scores?** Hardly. Linear regression has an
error (RMSE) of 2.97. Always answering the mean gives 3.01. The test R² is 0.02.

## 2. Breast cancer: `breast_cancer.py`

569 real tumors, 212 malignant, 30 features per tumor.

- **PCA:** 7 components keep 90% of the variance of the 30 features.
- **Without the diagnosis:** k-means puts 515 of 569 tumors (91%) in the right group, but 36
  malignant tumors land in the benign group. Ward clustering reaches 88%.
- **With the diagnosis:** three linear models on 114 test tumors.

| Model | F1, malignant | F1, benign | Errors |
|---|---|---|---|
| Logistic regression | 0.966 | 0.979 | 3 of 114 |
| Ridge | 0.940 | 0.966 | 5 of 114 |
| LDA | 0.940 | 0.966 | 5 of 114 |

Ridge and logistic regression are not significantly different (McNemar's test, p = 0.62).

![Tumors on the first two components: real diagnosis and k-means groups](docs/breast_cancer.png)

## Try it

```bash
git clone https://github.com/Melika-Shahbazi/multivariate-data-analysis.git
cd multivariate-data-analysis
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python -m pytest                                   # no download needed
python breast_cancer.py --plot breast_cancer.png   # the data comes with scikit-learn
python alzheimers.py alzheimers_disease_data.csv   # download the file first, see below
```

## Data

The Alzheimer's file is not in this repository.

- **Alzheimer's Disease Dataset** by Rabie El Kharoua, on [Kaggle](https://www.kaggle.com/dsv/8668279).
- **Breast Cancer Wisconsin (Diagnostic)**, on
  [UCI](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic), also inside scikit-learn.

## Choices

- **Holm correction.** With 32 tests, one or two small p-values are expected by chance.
  Ethnicity had p = 0.045, but it does not pass the correction.
- **Same variables for both models.** Otherwise a better score could come from the extra
  variables and not from the model.
- **A baseline for the regression.** An RMSE says little until it is compared with the simplest answer.
- **F1 for both groups.** F1 changes with the group that counts as positive. Missing a malignant
  tumor is the worse mistake, so that score comes first.

## Limits

- **Synthetic data** shows that the method works. It says nothing about real Alzheimer's patients.
- **Small test set.** With 114 tumors, one more error changes F1 by about 0.01.
- **Variables chosen on the training set.** Their cross-validation scores are therefore slightly
  optimistic. The test scores are not affected.

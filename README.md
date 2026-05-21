# Heart Disease Prediction

An end-to-end machine learning project that predicts whether a patient has heart disease based on clinical parameters, following the 6-step ML framework.

## Problem Definition

Given clinical parameters about a patient, can we predict whether or not they have heart disease?

This is a **binary classification** problem — the model outputs either `1` (disease present) or `0` (no disease).

## Dataset

The data originates from the **Cleveland database** via the [UCI Machine Learning Repository](https://archive.ics.uci.edu/ml/datasets/heart+Disease), sourced here from `heart-disease.csv`.

- **303 rows**, **14 columns** (13 features + 1 target)
- No missing values
- Balanced target: ~54% positive, ~46% negative

### Feature Dictionary

| Feature | Description |
|---|---|
| `age` | Age in years |
| `sex` | 1 = male, 0 = female |
| `cp` | Chest pain type (0–3) |
| `trestbps` | Resting blood pressure (mm Hg) |
| `chol` | Serum cholesterol (mg/dl) |
| `fbs` | Fasting blood sugar > 120 mg/dl (1 = true) |
| `restecg` | Resting ECG results (0–2) |
| `thalach` | Maximum heart rate achieved |
| `exang` | Exercise-induced angina (1 = yes) |
| `oldpeak` | ST depression induced by exercise |
| `slope` | Slope of peak exercise ST segment (0–2) |
| `ca` | Number of major vessels coloured by fluoroscopy (0–3) |
| `thal` | Thalium stress result |
| `target` | Heart disease present (1 = yes, 0 = no) |

## Project Structure

```
heart+disease/
├── HDP.py               # Main script
├── heart-disease.csv    # Dataset
└── README.md
```

## Workflow

The script follows these steps:

1. **EDA** — value counts, crosstabs, scatter plots, age histogram, correlation heatmap
2. **Modelling** — baseline comparison of KNN, Logistic Regression, and Random Forest
3. **Hyperparameter Tuning** — KNN tuned by hand, Random Forest via `RandomizedSearchCV`, Logistic Regression via `GridSearchCV`
4. **Evaluation** — ROC curve, confusion matrix, classification report, cross-validated precision/recall/F1
5. **Feature Importance** — top features identified from the best Random Forest model

## Installation

```bash
pip install numpy pandas matplotlib seaborn scikit-learn
```

## Usage

Make sure `heart-disease.csv` is in the same directory as `HDP.py`, then run:

```bash
python HDP.py
```

Plots will open sequentially as the script runs.

## Models Used

| Model | Library |
|---|---|
| Logistic Regression | `sklearn.linear_model.LogisticRegression` |
| K-Nearest Neighbors | `sklearn.neighbors.KNeighborsClassifier` |
| Random Forest | `sklearn.ensemble.RandomForestClassifier` |

## Evaluation Goal

> If we can reach **95% accuracy** at predicting whether or not a patient has heart disease during the proof of concept, we'll pursue this project.

## Based On

[Zero to Mastery — Data Science and Machine Learning Bootcamp](https://zerotomastery.io/courses/data-science-bootcamp/)

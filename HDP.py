# Heart Disease Prediction

# Regular EDA and plotting libraries
import numpy as np # np is short for numpy

import pandas as pd # pandas is so commonly used, it's shortened to pd

import matplotlib
import matplotlib.pyplot as plt

import seaborn as sns # seaborn gets shortened to sns, TK - can seaborn be removed for matplotlib (simpler)?

## Models
import sklearn 
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier

## Model evaluators
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.model_selection import RandomizedSearchCV, GridSearchCV
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.metrics import precision_score, recall_score, f1_score
# from sklearn.metrics import plot_roc_curve # note: this was changed in Scikit-Learn 1.2+ to be "RocCurveDisplay" (see below)
from sklearn.metrics import RocCurveDisplay # new in Scikit-Learn 1.2+

import datetime
print(f"Notebook last updated: {datetime.datetime.now()}\n")
print(f"NumPy version: {np.__version__}")
print(f"pandas version: {pd.__version__}")
print(f"matplotlib version: {matplotlib.__version__}")
print(f"Scikit-Learn version: {sklearn.__version__}")

# ── 3. Loading Data ──────────────────────────────────────────────────────────
df = pd.read_csv("heart-disease.csv")
print(f"\nDataset shape: {df.shape}")

# ── 4. EDA ───────────────────────────────────────────────────────────────────
print(df.head())
print(df.tail())

# Target balance
print(df.target.value_counts())
print(df.target.value_counts(normalize=True))

df.target.value_counts().plot(kind="bar", color=["salmon", "lightblue"])
plt.title("Heart Disease Frequency")
plt.xlabel("0 = No Disease, 1 = Disease")
plt.ylabel("Amount")
plt.xticks(rotation=0)
plt.show()

df.info()
print(df.describe())

# Heart disease frequency vs sex
pd.crosstab(df.target, df.sex).plot(kind="bar", figsize=(10, 6), color=["salmon", "lightblue"])
plt.title("Heart Disease Frequency vs Sex")
plt.xlabel("0 = No Disease, 1 = Disease")
plt.ylabel("Amount")
plt.legend(["Female", "Male"])
plt.xticks(rotation=0)
plt.show()

# Age vs max heart rate scatter
plt.figure(figsize=(10, 6))
plt.scatter(df.age[df.target == 1], df.thalach[df.target == 1], c="salmon")
plt.scatter(df.age[df.target == 0], df.thalach[df.target == 0], c="lightblue")
plt.title("Heart Disease in function of Age and Max Heart Rate")
plt.xlabel("Age")
plt.ylabel("Max Heart Rate")
plt.legend(["Disease", "No Disease"])
plt.show()

# Age distribution
df.age.plot.hist()
plt.title("Age Distribution")
plt.show()

# Heart disease vs chest pain type
pd.crosstab(df.cp, df.target).plot(kind="bar", figsize=(10, 6), color=["lightblue", "salmon"])
plt.title("Heart Disease Frequency Per Chest Pain Type")
plt.xlabel("Chest Pain Type")
plt.ylabel("Frequency")
plt.legend(["No Disease", "Disease"])
plt.xticks(rotation=0)
plt.show()

# Correlation heatmap
corr_matrix = df.corr()
plt.figure(figsize=(15, 10))
sns.heatmap(corr_matrix, annot=True, linewidths=0.5, fmt=".2f", cmap="YlGnBu")
plt.show()

# ── 5. Modelling ─────────────────────────────────────────────────────────────
X = df.drop(labels="target", axis=1)
y = df.target.to_numpy()

np.random.seed(42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

models = {
    "KNN": KNeighborsClassifier(),
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Random Forest": RandomForestClassifier(),
}

def fit_and_score(models, X_train, X_test, y_train, y_test):
    np.random.seed(42)
    model_scores = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        model_scores[name] = model.score(X_test, y_test)
    return model_scores

model_scores = fit_and_score(models, X_train, X_test, y_train, y_test)
print(model_scores)

model_compare = pd.DataFrame(model_scores, index=["accuracy"])
model_compare.T.plot.bar()
plt.title("Model Comparison")
plt.xticks(rotation=0)
plt.show()

# ── 6. Hyperparameter Tuning ─────────────────────────────────────────────────

# 6.1 KNN by hand
train_scores = []
test_scores = []
neighbors = range(1, 21)
for i in neighbors:
    knn = KNeighborsClassifier(n_neighbors=i)
    knn.fit(X_train, y_train)
    train_scores.append(knn.score(X_train, y_train))
    test_scores.append(knn.score(X_test, y_test))

plt.plot(neighbors, train_scores, label="Train score")
plt.plot(neighbors, test_scores, label="Test score")
plt.xticks(np.arange(1, 21, 1))
plt.xlabel("Number of neighbors")
plt.ylabel("Model score")
plt.legend()
plt.title("KNN: Varying Number of Neighbors")
plt.show()
print(f"Maximum KNN score on test data: {max(test_scores)*100:.2f}%")

# 6.2 RandomizedSearchCV — Random Forest
rf_grid = {
    "n_estimators": np.arange(10, 1000, 50),
    "max_depth": [None, 3, 5, 10],
    "min_samples_split": np.arange(2, 20, 2),
    "min_samples_leaf": np.arange(1, 20, 2),
}
rs_model = RandomizedSearchCV(RandomForestClassifier(), param_distributions=rf_grid,
                               n_iter=20, cv=5, verbose=True)
rs_model.fit(X_train, y_train)
print(f"Best RF params: {rs_model.best_params_}")
print(f"RS model test score: {rs_model.score(X_test, y_test):.4f}")

# 6.3 GridSearchCV — Logistic Regression
log_reg_grid = {"C": np.logspace(-4, 4, 20), "solver": ["liblinear"]}
gs_model = GridSearchCV(LogisticRegression(max_iter=1000), param_grid=log_reg_grid, cv=5, verbose=True)
gs_model.fit(X_train, y_train)
print(f"Best LR params: {gs_model.best_params_}")
print(f"GS model test score: {gs_model.score(X_test, y_test):.4f}")

# ── 7. Evaluation ─────────────────────────────────────────────────────────────
clf = LogisticRegression(C=gs_model.best_params_["C"], solver="liblinear", max_iter=1000)
clf.fit(X_train, y_train)
y_preds = clf.predict(X_test)

# 7.1 ROC curve
RocCurveDisplay.from_estimator(clf, X_test, y_test)
plt.show()

# 7.2 Confusion matrix
fig, ax = plt.subplots(figsize=(3, 3))
sns.heatmap(confusion_matrix(y_test, y_preds), annot=True, cbar=False, ax=ax)
plt.xlabel("Predicted label")
plt.ylabel("True label")
plt.show()

# 7.3 Classification report
print(classification_report(y_test, y_preds))

# Cross-validated metrics
cv_acc       = cross_val_score(clf, X, y, cv=5, scoring="accuracy")
cv_precision = cross_val_score(clf, X, y, cv=5, scoring="precision")
cv_recall    = cross_val_score(clf, X, y, cv=5, scoring="recall")
cv_f1        = cross_val_score(clf, X, y, cv=5, scoring="f1")

cv_metrics = pd.DataFrame({
    "Accuracy":  [cv_acc.mean()],
    "Precision": [cv_precision.mean()],
    "Recall":    [cv_recall.mean()],
    "F1":        [cv_f1.mean()],
})
print(cv_metrics)
cv_metrics.T.plot.bar(title="Cross-Validated Classification Metrics", legend=False)
plt.xticks(rotation=0)
plt.show()

# ── 8. Feature Importance ─────────────────────────────────────────────────────
rf_clf = rs_model.best_estimator_
feature_df = pd.DataFrame({
    "features": X.columns,
    "feature_importance": rf_clf.feature_importances_,
}).sort_values("feature_importance", ascending=False)

feature_df.plot.bar(x="features", y="feature_importance",
                    title="Random Forest Feature Importance", legend=False)
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.show()
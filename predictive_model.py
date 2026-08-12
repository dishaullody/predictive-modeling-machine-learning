# Step 2: Import libraries

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_breast_cancer
data = load_breast_cancer()
df = pd.DataFrame(data.data, columns=data.feature_names)
df["target"] = data.target
print(df.head())
print("\nDataset Shape:")
print(df.shape)
print("\nColumn Names:")
print(df.columns)
print("\nDataset Information:")
print(df.info())
print("\nMissing Values:")
print(df.isnull().sum())
print("\nTarget Value Counts:")
print(df["target"].value_counts())
print("\nStatistical Summary:")
print(df.describe())
X = df.drop("target", axis=1)
y = df["target"]
print("\nFeatures shape:")
print(X.shape)
print("\nTarget shape:")
print(y.shape)
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
print("\nTraining data shape:")
print(X_train.shape)
print("\nTesting data shape:")
print(X_test.shape)
print("\nTraining target shape:")
print(y_train.shape)
print("\nTesting target shape:")
print(y_test.shape)
from sklearn.tree import DecisionTreeClassifier
dt_model = DecisionTreeClassifier(random_state=42)
dt_model.fit(X_train, y_train)
dt_predictions = dt_model.predict(X_test)
print("\nDecision Tree predictions:")
print(dt_predictions)
from sklearn.metrics import accuracy_score, classification_report
dt_accuracy = accuracy_score(y_test, dt_predictions)
print("\nDecision Tree Accuracy:")
print(dt_accuracy)
print("\nClassification Report:")
print(classification_report(y_test, dt_predictions))
from sklearn.ensemble import RandomForestClassifier
rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)
rf_model.fit(X_train, y_train)
rf_predictions = rf_model.predict(X_test)
print("\nRandom Forest predictions:")
print(rf_predictions)
rf_accuracy = accuracy_score(y_test, rf_predictions)
print("\nRandom Forest Accuracy:")
print(rf_accuracy)
print("\nRandom Forest Classification Report:")
print(classification_report(y_test, rf_predictions))
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
cm = confusion_matrix(y_test, rf_predictions)
print("\nConfusion Matrix:")
print(cm)
disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Class 0", "Class 1"]
)
disp.plot()
plt.title("Random Forest - Confusion Matrix")
plt.show()
from sklearn.metrics import roc_curve, roc_auc_score
rf_probabilities = rf_model.predict_proba(X_test)[:, 1]
fpr, tpr, thresholds = roc_curve(y_test, rf_probabilities)
roc_auc = roc_auc_score(y_test, rf_probabilities)
print("\nROC-AUC Score:")
print(roc_auc)
plt.figure(figsize=(8, 6))
plt.plot(
    fpr,
    tpr,
    label=f"Random Forest (AUC = {roc_auc:.2f})"
)
plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random Guess"
)
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Random Forest - ROC Curve")
plt.legend()
plt.grid()
plt.show()
print("\n========== MODEL COMPARISON ==========")
print(f"Decision Tree Accuracy: {dt_accuracy:.4f}")
print(f"Random Forest Accuracy: {rf_accuracy:.4f}")
print(f"Random Forest ROC-AUC: {roc_auc:.4f}")
if rf_accuracy > dt_accuracy:
    print("\nRandom Forest performed better than Decision Tree.")
else:
    print("\nDecision Tree performed better than Random Forest.")
print("\n========== FINAL RESULT ==========")
print("Best Model: Random Forest")
print(f"Accuracy: {rf_accuracy * 100:.2f}%")
print(f"ROC-AUC: {roc_auc:.2f}")
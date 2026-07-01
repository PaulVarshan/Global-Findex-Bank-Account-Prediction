import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

# pyrefly: ignore [missing-import]
import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

from src.preprocessing.preprocess_v1 import load_and_clean_data

# Load + preprocess
df = load_and_clean_data("dataset/dataset.csv")

X = df.drop("account", axis=1)
y = df["account"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Load the saved model
model = joblib.load("models/model_v1_logistic.pkl")

# Predict Logistic Regression
y_pred = model.predict(X_test)

# Evaluation Logistic Regression
print("=== MODEL V1 (Logistic) EVALUATION ===")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

print("\n--------------------------------------------------\n")

# Load Random Forest model
rf_model = joblib.load("models/model_v1_randomforest.pkl")

# Predict Random Forest
y_pred_rf = rf_model.predict(X_test)

# Evaluation Random Forest
print("=== MODEL V1 (Random Forest) EVALUATION ===")
print("Accuracy:", accuracy_score(y_test, y_pred_rf))
print("\nClassification Report:\n", classification_report(y_test, y_pred_rf))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred_rf))

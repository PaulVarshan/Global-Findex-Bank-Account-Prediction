import sys
import os
# Add the project root to the python path so it can find the 'src' folder
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

# pyrefly: ignore [missing-import]
import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

from src.preprocessing.preprocess_v3 import load_and_clean_data

# Load + preprocess
df = load_and_clean_data("dataset/dataset.csv")

# Prepare data exactly as it was during training
X = df.drop("account", axis=1)
y = df["account"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# Load the saved model_v3
model = joblib.load("models/model_v3_behavioral.pkl")

# Predict
y_pred = model.predict(X_test)

# Evaluation
print("=== MODEL V2 EVALUATION ===")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

# Feature importance
feature_names = model.named_steps["preprocessing"].get_feature_names_out()
feature_importance = pd.DataFrame({
    'feature': feature_names,
    'importance': model.named_steps["model"].coef_[0]
}).sort_values('importance', ascending=False)

print("\nTop 10 Important Features:\n", feature_importance.head(10))
print("\nBottom 10 Important Features:\n", feature_importance.tail(10))

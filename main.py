from src.version2.data_preprocessing import load_and_clean_data # v2 
from src.version2.train import train # v2

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)
import pandas as pd
import joblib

def main():

    # Load cleaned data
    df = load_and_clean_data("dataset/dataset.csv")

    # Train model
    model, X_test, y_test, feature_names = train(df)

    # Predict
    y_pred = model.predict(X_test)
    # joblib.dump(model, "model_v2.pkl")
    # print("Model saved successfully.")

    # Evaluation
    print("=== Logistic Regression ===")
    print("Accuracy:", accuracy_score(y_test, y_pred))

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))


if __name__ == "__main__":
    main()
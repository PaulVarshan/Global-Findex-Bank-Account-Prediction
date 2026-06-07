from preprocessing.data_preprocessing_copy import load_and_clean_data
from models.train_model_withoutRegion import train2

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# pyrefly: ignore [missing-import]
import joblib
import pandas as pd


def main():

    df = load_and_clean_data("dataset/dataset.csv")

    log_model, rf_model, X_test, y_test = train2(df)

    # Logistic Regression
    log_pred = log_model.predict(X_test)

    print("\n=== Logistic Regression ===")
    print("Accuracy:", accuracy_score(y_test, log_pred))
    print(classification_report(y_test, log_pred))
    print(confusion_matrix(y_test, log_pred))

    # Random Forest
    rf_pred = rf_model.predict(X_test)

    print("\n=== Random Forest ===")
    print("Accuracy:", accuracy_score(y_test, rf_pred))
    print(classification_report(y_test, rf_pred))
    print(confusion_matrix(y_test, rf_pred))

    # Save models
    joblib.dump(
        log_model,
        "models/model_v1_noregion_logistic.pkl"
    )

    joblib.dump(
        rf_model,
        "models/model_v1_noregion_randomforest.pkl"
    )

    print("\nModels saved successfully!")


if __name__ == "__main__":
    main()
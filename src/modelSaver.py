from preprocessing.data_preprocessing import load_and_clean_data
from models.train_model_rndfrst import train2

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# pyrefly: ignore [missing-import]
import joblib
import pandas as pd



def main():

    # Load data
    df = load_and_clean_data("dataset/dataset.csv")

    # Train models
    log_model, rf_model, X_test, y_test = train2(df)

    # -------------------------
    # Logistic Regression
    # -------------------------
    log_pred = log_model.predict(X_test)

    print("\n=== Logistic Regression ===")
    print("Accuracy:", accuracy_score(y_test, log_pred))
    print(classification_report(y_test, log_pred))
    print(confusion_matrix(y_test, log_pred))


    # -------------------------
    # Logistic Regression Feature Importance
    # -------------------------
    feature_names = log_model.named_steps[
    "preprocessing"
    ].get_feature_names_out()

    coefficients = log_model.named_steps[
        "model"
    ].coef_[0]

    feature_importance = pd.DataFrame({
        "feature": feature_names,
        "importance": coefficients
    })

    feature_importance = feature_importance.sort_values(
        by="importance",
        key=abs,
        ascending=False
    )

    print("\n=== Logistic Regression Feature Importance ===")
    print(feature_importance.head(20))


    # -------------------------
    # Random Forest
    # -------------------------
    rf_pred = rf_model.predict(X_test)

    print("\n=== Random Forest ===")
    print("Accuracy:", accuracy_score(y_test, rf_pred))
    print(classification_report(y_test, rf_pred))
    print(confusion_matrix(y_test, rf_pred))

    # -------------------------
    # Random Forest Feature Importance
    # -------------------------
    rf_feature_names = rf_model.named_steps[
    "preprocessing"
    ].get_feature_names_out()

    rf_importances = rf_model.named_steps[
        "model"
    ].feature_importances_

    rf_importance_df = pd.DataFrame({
        "feature": rf_feature_names,
        "importance": rf_importances
    })

    rf_importance_df = rf_importance_df.sort_values(
        by="importance",
        ascending=False
    )

    print("\n=== Random Forest Feature Importance ===")
    print(rf_importance_df.head(20))

    # -------------------------
    # Save Models
    # -------------------------
    joblib.dump(log_model, "models/model_v1_logistic.pkl")
    joblib.dump(rf_model, "models/model_v1_randomforest.pkl")

    print("\nModels saved successfully!")


if __name__ == "__main__":
    main()
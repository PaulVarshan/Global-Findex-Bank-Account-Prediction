from src.preprocessing.data_preprocessing import load_and_clean_data
from src.models.train_model import train

from sklearn.metrics import accuracy_score, classification_report
import pandas as pd


# Load + preprocess
df = load_and_clean_data("dataset/dataset.csv")

# Train
model, X_test, y_test, feature_names = train(df)

# Predict
y_pred = model.predict(X_test)

# Evaluation
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

# Feature importance
feature_importance = pd.DataFrame({
    'feature': feature_names,
    'importance': model.coef_[0]
}).sort_values('importance', ascending=False)

print(feature_importance.head(10))

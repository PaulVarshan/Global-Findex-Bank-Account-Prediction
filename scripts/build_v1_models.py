import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# pyrefly: ignore [missing-import]
import joblib
from src.preprocessing.preprocess_v1 import load_and_clean_data
from src.training.train_v1 import train

def main():
    print("Loading data for v1 models...")
    df = load_and_clean_data("dataset/dataset.csv")
    
    print("Training v1 models (Logistic Regression & Random Forest)...")
    log_model, rf_model, X_test, y_test = train(df)
    
    print("Saving v1 models...")
    os.makedirs("models", exist_ok=True)
    joblib.dump(log_model, "models/model_v1_logistic.pkl")
    joblib.dump(rf_model, "models/model_v1_randomforest.pkl")
    
    print("V1 Models built and saved successfully!")

if __name__ == "__main__":
    main()

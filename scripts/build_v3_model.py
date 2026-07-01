import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# pyrefly: ignore [missing-import]
import joblib
from src.preprocessing.preprocess_v3 import load_and_clean_data
from src.training.train_v3 import train

def main():
    print("Loading data for v3 behavioral model...")
    df = load_and_clean_data("dataset/dataset.csv")
    
    print("Training v3 behavioral model (Logistic Regression)...")
    model, X_test, y_test, feature_names = train(df)
    
    print("Saving v3 model...")
    os.makedirs("models", exist_ok=True)
    joblib.dump(model, "models/model_v3_behavioral.pkl")
    
    print("V3 Model built and saved successfully!")

if __name__ == "__main__":
    main()

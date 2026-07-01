# pyrefly: ignore [missing-import]
from flask import Flask, render_template, request, jsonify
# pyrefly: ignore [missing-import]
import joblib
import pandas as pd
import os

app = Flask(__name__)

# Load all available models safely
models = {}
def load_model_if_exists(key, filepath):
    if os.path.exists(filepath):
        models[key] = joblib.load(filepath)

load_model_if_exists("v1_logistic", "models/model_v1_logistic.pkl")
load_model_if_exists("v1_randomforest", "models/model_v1_randomforest.pkl")
load_model_if_exists("v2_logistic", "models/model_v2_logistic.pkl")
load_model_if_exists("v2_randomforest", "models/model_v2_randomforest.pkl")
load_model_if_exists("v3_behavioral", "models/model_v3_behavioral.pkl")

def validate_input(data, model_version):
    errors = []

    if not (0 <= data.get("age", 0) <= 100):
        errors.append("Age must be between 0 and 100")
    if data.get("female") not in [1, 2]:
        errors.append("Invalid gender")
    if data.get("educ") not in [1, 2, 3]:
        errors.append("Invalid education level")
    if data.get("inc_q") not in [1, 2, 3, 4, 5]:
        errors.append("Invalid income group")
    if data.get("emp_in") not in [1, 2]:
        errors.append("Invalid employment status")
    if data.get("internet_use") not in [0, 1]:
        errors.append("Invalid internet use")

    if model_version in ["v1", "v2"]:
        if data.get("urbanicity") not in [1, 2]:
            errors.append("Invalid urbanicity")
            
    if model_version == "v1":
        valid_regions = [
            "South Asia",
            "Europe & Central Asia (excluding high income)",
            "East Asia & Pacific (excluding high income)",
            "Middle East & North Africa (excluding high income)"
        ]
        if data.get("regionwb") not in valid_regions:
            errors.append("Invalid region")
            
    if model_version == "v3":
        if data.get("con1") not in [1, 2]:
            errors.append("Invalid mobile phone selection")
        if data.get("saved") not in [0, 1]:
            errors.append("Invalid saved money selection")
        if data.get("borrowed") not in [0, 1]:
            errors.append("Invalid borrowed money selection")

    return errors

@app.route("/", methods=["GET", "POST"])
def home():
    if request.method == "POST":
        if request.is_json:
            data = request.json
            model_version = data.get("model_version", "v1")
            
            errors = validate_input(data, model_version)

            if errors:
                return jsonify({
                    "error": errors
                }), 400
                
            # Filter data strictly to what the model expects
            if model_version == "v1":
                cols = ["age", "female", "educ", "inc_q", "emp_in", "urbanicity", "internet_use", "regionwb"]
                model_keys = ["v1_logistic", "v1_randomforest"]
            elif model_version == "v2":
                cols = ["age", "female", "educ", "inc_q", "emp_in", "urbanicity", "internet_use"]
                model_keys = ["v2_logistic", "v2_randomforest"]
            elif model_version == "v3":
                cols = ["age", "female", "educ", "inc_q", "emp_in", "internet_use", "con1", "saved", "borrowed"]
                model_keys = ["v3_behavioral"]
            else:
                return jsonify({"error": ["Invalid model version"]}), 400
                
            filtered_data = {k: data[k] for k in cols if k in data}
            df = pd.DataFrame([filtered_data])
            
            print(f"--- DEBUG: Input to Models ({model_version}) ---")
            print("input_df:")
            print(df)
            print("------------------------------------------")
            
            results = {}
            for key in model_keys:
                if key in models:
                    model = models[key]
                    
                    pred = model.predict(df)
                    prob = model.predict_proba(df)
                    
                    print(f"--- DEBUG: {key} ---")
                    print(f"{key}.predict(input_df):", pred)
                    print(f"{key}.predict_proba(input_df):", prob)
                    print("------------------------------------------")
                    
                    prediction = int(pred[0])
                    probability = float(prob[0][1])
                    
                    alg_name = "Logistic Regression" if "logistic" in key or "behavioral" in key else "Random Forest"
                    
                    results[alg_name] = {
                        "prediction": prediction,
                        "probability": round(probability, 3)
                    }

            return jsonify({
                "results": results
            })
        else:
            return jsonify({"error": ["Only JSON accepted"]}), 400

    return render_template("index.html")

if __name__ == "__main__":
    app.run(debug=True)
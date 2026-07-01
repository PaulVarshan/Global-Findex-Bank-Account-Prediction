from flask import Flask, render_template, request, jsonify
import joblib
import pandas as pd

app = Flask(__name__)
model = joblib.load("models/model_v1_logistic.pkl")

def validate_input(data):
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

    if data.get("urbanicity") not in [1, 2]:
        errors.append("Invalid urbanicity")

    if data.get("internet_use") not in [0, 1]:
        errors.append("Invalid internet use")

    valid_regions = [
        "South Asia",
        "Europe & Central Asia (excluding high income)",
        "East Asia & Pacific (excluding high income)",
        "Middle East & North Africa (excluding high income)"
    ]

    if data.get("regionwb") not in valid_regions:
        errors.append("Invalid region")

    return errors

@app.route("/", methods=["GET", "POST"])
def home():
    if request.method == "POST":
        if request.is_json:
            data = request.json
            #  VALIDATION HERE
            errors = validate_input(data)

            if errors:
                return jsonify({
                    "error": errors
                }), 400
            df = pd.DataFrame([data])

            # debug
            print("RAW DATA:", data)
            print("DATAFRAME:\n", df)
            
            # Model prediction
            prediction = int(model.predict(df)[0])
            probability = float(model.predict_proba(df)[0][1])
            print("PRED:", prediction, "PROB:", probability) # debug

            return jsonify({
                "prediction": prediction,
                "probability": round(probability, 3)
            })
        else:
            # Fallback for standard form submission
            data = {
                "age": int(request.form["age"]),
                "female": int(request.form["female"]),
                "educ": int(request.form["educ"]),
                "inc_q": int(request.form["inc_q"]),
                "emp_in": int(request.form["emp_in"]),
                "urbanicity": int(request.form["urbanicity"]),
                "internet_use": int(request.form["internet_use"]),
                "regionwb": request.form["regionwb"]
            }

            df = pd.DataFrame([data])

            prediction = model.predict(df)[0]
            probability = model.predict_proba(df)[0][1]

            return render_template(
                "index.html",
                prediction=prediction,
                probability=round(probability, 3)
            )



    return render_template("index.html" , prediction=None, probability=None)



if __name__ == "__main__":
    app.run(debug=True)
import joblib
import pandas as pd



model = joblib.load("models\modelv1.pkl21")

print("Enter the following details:\n")

age = int(input("Age: "))
female = int(input("Gender (1 for male, 2 for female): "))
educ = int(input("Education level (1-3): "))
inc_q = int(input("Income quantile (1-5): "))
emp_in = int(input("Employment status (1 for employed, 2 for unemployed): "))
urbanicity = int(input("Urbanicity (1 for urban, 2 for rural): "))
internet_use = int(input("Internet use (0 for no, 1 for yes): "))   
regionwb = input("Region (e.g., 'Latin America & Caribbean (excluding high income)','Sub-Saharan Africa (excluding high income)','High income','Europe & Central Asia (excluding high income)','East Asia & Pacific (excluding high income)','Middle East & North Africa (excluding high income)','South Asia'): ")



data = {
    "age": age,
    "female": female,
    "educ": educ,
    "inc_q": inc_q,
    "emp_in": emp_in,
    "urbanicity": urbanicity,
    "internet_use": internet_use,
    "regionwb": regionwb
}

df = pd.DataFrame([data])

prediction = model.predict(df)
probability = model.predict_proba(df)

print("Prediction:", prediction[0])
print("Probability of having an account:", probability[0][1])
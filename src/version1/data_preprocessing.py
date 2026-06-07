import pandas as pd

def load_and_clean_data(path):
    df = pd.read_csv(path)
    cols = [     "age",
    "female",  # or gender equivalent
    "educ",
    "inc_q",
    "emp_in",
    "internet_use",
    "digital_payments",
    "savings",
    "borrowing",
    "mobile_use",
    "phone_ownership",
    "account"]

    df_final = df[cols].dropna()

    return df_final

import pandas as pd

def load_and_clean_data(path):
    df = pd.read_csv(path)

    

    cols = [
        "age",
        "female",
        "educ",
        "inc_q",
        "emp_in",
        "internet_use",
        "con1", # have a mobile phone
        "saved",
        "borrowed",
        "account"
        ]
    df_final = df[cols].dropna()

    # remove invalid phone responses
    df_final = df_final[df_final["con1"].isin([1, 2])]


    return df_final


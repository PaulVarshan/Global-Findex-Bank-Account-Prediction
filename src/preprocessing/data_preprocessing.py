import pandas as pd

def load_and_clean_data(path):
    df = pd.read_csv(path)

    # Remove columns with too many nulls
    nulls = df.isnull().sum()
    high_nulls = nulls[nulls > len(df) * 0.5]
    good_cols = df.columns.difference(high_nulls.index)
    df_clean = df[good_cols]

    # Select relevant columns
    cols = [
        "age", "female", "educ", "inc_q",
        "emp_in", "urbanicity", "internet_use",
        "regionwb", "account"
    ]

    df_final = df_clean[cols].dropna()

    return df_final

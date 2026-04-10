from src.data_preprocessing import load_and_clean_data
import pandas as pd


df = load_and_clean_data("dataset/dataset.csv")
for col in df.columns:
    print(f"\n{col}:")
    print(df[col].unique())
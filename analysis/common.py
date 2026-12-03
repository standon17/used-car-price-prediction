"""Shared data preparation: identical split and features in every analysis script."""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

CSV = "iranian_used_cars_train.csv"

def load_split(csv=CSV):
    df = pd.read_csv(csv, keep_default_na=False, na_values=[""])
    df["Car_Age"] = 1404 - df["Year"]
    y = np.log(df["Price_Million_Tomans"])
    X = df.drop(columns=["Price_Million_Tomans", "Car_ID", "Year", "City", "Color"])
    return train_test_split(X, y, test_size=0.25, random_state=42, stratify=df["Brand"])

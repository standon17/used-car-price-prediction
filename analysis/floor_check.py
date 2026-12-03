"""Are the rows with price == minimum (50) an artificial floor?"""
import pandas as pd
df = pd.read_csv("iranian_used_cars_train.csv", keep_default_na=False, na_values=[""])
df["Car_Age"] = 1404 - df["Year"]
floor = df[df["Price_Million_Tomans"] == df["Price_Million_Tomans"].min()]
print(len(floor))
print(floor["Brand"].value_counts())
print(floor["Car_Age"].describe())
print(floor["Damage_History"].value_counts())

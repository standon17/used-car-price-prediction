"""
Final model: Hist Gradient Boosting on log(Price), trained on the 75% training part,
evaluated ONCE on the untouched 25% hold-out. Run: python train.py [path/to/csv]
"""
import sys
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

CSV = sys.argv[1] if len(sys.argv) > 1 else "iranian_used_cars_train.csv"
CURRENT_YEAR = 1404
SEED = 42

# keep_default_na=False so the string 'None' in Damage_History stays a real category
df = pd.read_csv(CSV, keep_default_na=False, na_values=[""])
df["Car_Age"] = CURRENT_YEAR - df["Year"]
y = np.log(df["Price_Million_Tomans"])
X = df.drop(columns=["Price_Million_Tomans", "Car_ID", "Year", "City", "Color"])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=SEED, stratify=df["Brand"]
)

num_cols = ["Engine_Volume_CC", "Car_Age", "Distance_KM"]
cat_cols = ["Brand", "Transmission", "Fuel_Type", "Damage_History"]

prep = ColumnTransformer(
    [
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("sc", StandardScaler())]), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ],
    sparse_threshold=0,
)

model = Pipeline([
    ("prep", prep),
    ("model", HistGradientBoostingRegressor(
        learning_rate=0.1, max_iter=246, early_stopping=False, random_state=SEED)),
])
model.fit(X_train, y_train)

pred_price = np.exp(model.predict(X_test))
true_price = np.exp(y_test.values)
pct = np.abs(true_price - pred_price) / true_price * 100

print(f"train rows: {len(X_train)} | hold-out rows: {len(X_test)}")
print(f"MAE (million Tomans) : {mean_absolute_error(true_price, pred_price):.2f}")
print(f"RMSE (million Tomans): {np.sqrt(mean_squared_error(true_price, pred_price)):.2f}")
print(f"R2 on log(Price)     : {r2_score(y_test, model.predict(X_test)):.4f}")
print(f"median % error       : {np.median(pct):.2f}")

Path("models").mkdir(exist_ok=True)
joblib.dump(model, "models/model.pkl")
print("saved: models/model.pkl")

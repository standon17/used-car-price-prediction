"""
Step 8: compare models with 5-fold CV on the TRAINING part only (untuned, reasonable defaults).
Same data preparation and split as step7_baseline.py. X_test / y_test are never used here.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, KFold
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score

CSV = "iranian_used_cars_train.csv"
CURRENT_YEAR = 1404

df = pd.read_csv(CSV, keep_default_na=False, na_values=[""])
df["Car_Age"] = CURRENT_YEAR - df["Year"]
y = np.log(df["Price_Million_Tomans"])
X = df.drop(columns=["Price_Million_Tomans", "Car_ID", "Year", "City", "Color"])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=df["Brand"]
)

num_cols = ["Engine_Volume_CC", "Car_Age", "Distance_KM"]
cat_cols = ["Brand", "Transmission", "Fuel_Type", "Damage_History"]

prep = ColumnTransformer(
    [
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("sc", StandardScaler())]), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ],
    sparse_threshold=0,          # always dense output (HistGradientBoosting needs dense input)
)

models = {
    "Linear Regression (baseline)": LinearRegression(),
    "Decision Tree (max_depth=10)": DecisionTreeRegressor(max_depth=10, random_state=42),
    "Random Forest (200 trees)": RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=1),
    "Hist Gradient Boosting": HistGradientBoostingRegressor(random_state=42),
}
kf = KFold(n_splits=5, shuffle=True, random_state=42)

rows, pct_by_model = [], {}
for name, model in models.items():
    pipe = Pipeline([("prep", prep), ("model", model)])
    oof, fold_mae = np.zeros(len(y_train)), []
    for tr_idx, va_idx in kf.split(X_train):
        pipe.fit(X_train.iloc[tr_idx], y_train.iloc[tr_idx])
        oof[va_idx] = pipe.predict(X_train.iloc[va_idx])
        fold_mae.append(mean_absolute_error(np.exp(y_train.iloc[va_idx]), np.exp(oof[va_idx])))
    price_true, price_pred = np.exp(y_train.values), np.exp(oof)
    pct = np.abs(price_true - price_pred) / price_true * 100
    pct_by_model[name] = pct
    rows.append({
        "model": name,
        "MAE mean (million)": round(np.mean(fold_mae), 1),
        "MAE std": round(np.std(fold_mae), 1),
        "median % err": round(np.median(pct), 1),
        "R2 (log)": round(r2_score(y_train, oof), 4),
    })

print("\n=== Model comparison (5-fold CV on training data) ===")
print(pd.DataFrame(rows).to_string(index=False))

print("\n=== Median % error by Damage_History level ===")
dmg = X_train["Damage_History"].values
table = pd.DataFrame({
    n: pd.Series(p).groupby(dmg).median().round(1) for n, p in pct_by_model.items()
})
table["n"] = pd.Series(dmg).value_counts()
print(table.to_string())

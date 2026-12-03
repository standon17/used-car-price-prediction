"""
Steps 5-7: hold-out split, preprocessing Pipeline, baseline models (CV on TRAIN only).

X_test / y_test are created here but NEVER used in this file.
They stay untouched until the final evaluation (step 9).
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, KFold
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error, r2_score

CSV = "iranian_used_cars_train.csv"
CURRENT_YEAR = 1404

# 1) Read: only truly empty cells become NaN, so 'None' in Damage_History stays a real category
df = pd.read_csv(CSV, keep_default_na=False, na_values=[""])

# 2) Row-by-row transformations (they learn nothing from the data) -> safe before the split
df["Car_Age"] = CURRENT_YEAR - df["Year"]
y = np.log(df["Price_Million_Tomans"])                      # target on the log scale
X = df.drop(columns=["Price_Million_Tomans", "Car_ID", "Year", "City", "Color"])

# 3) Split BEFORE any imputing / scaling / encoding
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=df["Brand"]
)
print(f"train rows: {len(X_train)} | hold-out rows (untouched): {len(X_test)}")

# 4) Preprocessing: everything is fitted inside the Pipeline, on the training folds only
num_cols = ["Engine_Volume_CC", "Car_Age", "Distance_KM"]
cat_cols = ["Brand", "Transmission", "Fuel_Type", "Damage_History"]

prep = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                      ("sc", StandardScaler())]), num_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
])

# 5) Baselines, evaluated with 5-fold CV on the training part
models = {
    "Dummy (always predicts the training median)": DummyRegressor(strategy="median"),
    "Linear Regression (baseline)": LinearRegression(),
}
kf = KFold(n_splits=5, shuffle=True, random_state=42)


def evaluate(name, model):
    pipe = Pipeline([("prep", prep), ("model", model)])
    oof = np.zeros(len(y_train))                             # out-of-fold predictions (log scale)
    fold_mae = []
    for tr_idx, va_idx in kf.split(X_train):
        pipe.fit(X_train.iloc[tr_idx], y_train.iloc[tr_idx])
        oof[va_idx] = pipe.predict(X_train.iloc[va_idx])
        # MAE is reported in million Tomans: go back from log to the original scale with exp()
        fold_mae.append(mean_absolute_error(np.exp(y_train.iloc[va_idx]), np.exp(oof[va_idx])))

    price_true, price_pred = np.exp(y_train.values), np.exp(oof)
    pct_err = np.abs(price_true - price_pred) / price_true * 100
    print(f"\n{name}")
    print(f"   MAE (CV)            : {np.mean(fold_mae):6.1f} +- {np.std(fold_mae):.1f} million Tomans")
    print(f"   median % error      : {np.median(pct_err):6.1f} %")
    print(f"   mean % error        : {pct_err.mean():6.1f} %")
    print(f"   R2 on log(Price)    : {r2_score(y_train, oof):6.4f}")


for name, model in models.items():
    evaluate(name, model)

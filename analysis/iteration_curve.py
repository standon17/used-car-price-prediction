"""Step 10: CV error as a function of boosting iterations (learning_rate fixed)."""
import numpy as np
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error
from common import load_split

X_train, X_test, y_train, y_test = load_split()
num = ["Engine_Volume_CC", "Car_Age", "Distance_KM"]
cat = ["Brand", "Transmission", "Fuel_Type", "Damage_History"]
prep = ColumnTransformer(
    [("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num),
     ("cat", OneHotEncoder(handle_unknown="ignore"), cat)], sparse_threshold=0)

N = 1000
res = np.zeros((5, N))
for k, (a, b) in enumerate(KFold(5, shuffle=True, random_state=42).split(X_train)):
    Pa = prep.fit_transform(X_train.iloc[a]); Pb = prep.transform(X_train.iloc[b])
    m = HistGradientBoostingRegressor(learning_rate=0.1, max_iter=N, early_stopping=False,
                                      random_state=42).fit(Pa, y_train.iloc[a])
    for i, p in enumerate(m.staged_predict(Pb)):
        res[k, i] = mean_absolute_error(np.exp(y_train.iloc[b]), np.exp(p))
mean = res.mean(0)
print("best iteration:", mean.argmin() + 1, "| CV MAE:", round(mean.min(), 2))
print({i: round(mean[i - 1], 2) for i in [50, 100, 200, 246, 300, 500, 1000]})

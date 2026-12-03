"""Step 11: error analysis on the hold-out, using the model saved by train.py."""
import numpy as np, joblib
from common import load_split

X_train, X_test, y_train, y_test = load_split()
model = joblib.load("models/model.pkl")
r = X_test.copy()
r["actual"] = np.exp(y_test.values)
r["pred"] = np.exp(model.predict(X_test))
r["abs"] = (r.actual - r.pred).abs()
r["pct"] = r["abs"] / r.actual * 100
r["signed_pct"] = (r.actual - r.pred) / r.actual * 100   # negative = over-estimate

def summary(col):
    return r.groupby(col).agg(n=("abs", "size"), mean_price=("actual", "mean"),
                              MAE=("abs", "mean"), median_pct=("pct", "median"),
                              bias_pct=("signed_pct", "mean")).round(1)

for col in ["Brand", "Damage_History", "Car_Age"]:
    print(summary(col), "\n")

# NOTE: grouping by ACTUAL price creates artificial bias (regression to the mean);
# group by PREDICTED price to look for real bias.
r["pred_bin"] = np.quantile(r.pred, np.linspace(0, 1, 9)).searchsorted(r.pred, side="right").clip(1, 8)
print(r.groupby("pred_bin").agg(n=("abs", "size"), bias_pct=("signed_pct", "mean"),
                                std_pct=("signed_pct", "std")).round(2))

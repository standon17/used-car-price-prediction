"""Step 12: permutation importance (single columns, then Brand + Engine_Volume_CC together)."""
import numpy as np, pandas as pd, joblib
from sklearn.inspection import permutation_importance
from common import load_split

X_train, X_test, y_train, y_test = load_split()
model = joblib.load("models/model.pkl")

res = permutation_importance(model, X_test, y_test, scoring="r2", n_repeats=10, random_state=42)
out = pd.DataFrame({"feature": X_test.columns, "r2_drop": res.importances_mean,
                    "std": res.importances_std}).sort_values("r2_drop", ascending=False)
print(out.round(4).to_string(index=False))

# Brand and Engine_Volume_CC carry almost the same information, so shuffle them together
rng = np.random.default_rng(42)
base = model.score(X_test, y_test)
drops = []
for _ in range(10):
    Xp = X_test.copy()
    perm = rng.permutation(len(Xp))
    Xp[["Brand", "Engine_Volume_CC"]] = X_test[["Brand", "Engine_Volume_CC"]].values[perm]
    drops.append(base - model.score(Xp, y_test))
print("group (Brand + Engine) r2 drop:", round(np.mean(drops), 4), "+-", round(np.std(drops), 4))

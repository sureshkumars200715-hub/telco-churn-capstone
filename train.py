"""Raw data -> trained model -> held-out evaluation. Run: python train.py"""
import json
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score,
                             PrecisionRecallDisplay, ConfusionMatrixDisplay)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate, train_test_split

import churn

warnings.filterwarnings("ignore")
SEED = 42
# ASSUMPTION (not measured from data): missing a churner costs 5x a wasted retention offer.
COST_FN, COST_FP = 5.0, 1.0

raw = churn.load_raw()
print("Raw shape:", raw.shape, "| duplicate rows:", raw.duplicated().sum(),
      "| duplicate customer IDs:", raw[churn.ID_COL].duplicated().sum())
y = churn.target_to_int(raw[churn.TARGET])
X = raw.drop(columns=[churn.TARGET])          # keep RAW columns; cleaning is inside the pipeline
print("Churn rate:", round(y.mean(), 3))

# One held-out test set, touched once at the end.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=SEED, stratify=y)
print("Train:", X_train.shape, "Test:", X_test.shape)

# ---- 1. Model selection by cross-validation on the TRAIN set only ----
candidates = {
    "Baseline (always predict class prior)": DummyClassifier(strategy="prior"),
    "Logistic Regression": LogisticRegression(max_iter=2000),
    "Random Forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=5, random_state=SEED, n_jobs=-1),
    "Gradient Boosting": HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200, random_state=SEED),
}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
rows = []
for name, est in candidates.items():
    s = cross_validate(churn.build_pipeline(est), X_train, y_train, cv=cv, n_jobs=-1,
                       scoring={"roc_auc": "roc_auc", "pr_auc": "average_precision"})
    rows.append({"model": name, "cv_roc_auc": s["test_roc_auc"].mean(), "cv_roc_auc_std": s["test_roc_auc"].std(),
                 "cv_pr_auc": s["test_pr_auc"].mean(), "cv_pr_auc_std": s["test_pr_auc"].std()})
cv_table = pd.DataFrame(rows).round(4)
print("\nCross-validation (train set only):\n", cv_table.to_string(index=False))
cv_table.to_csv("reports/model_selection_cv.csv", index=False)

best_name = cv_table[cv_table.model != list(candidates)[0]].sort_values("cv_pr_auc", ascending=False).iloc[0]["model"]
print("\nSelected model (best CV PR-AUC):", best_name)

# ---- 2. Choose the decision threshold from out-of-fold TRAIN predictions ----
pipe = churn.build_pipeline(candidates[best_name])
oof = cross_val_predict(pipe, X_train, y_train, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]
grid = np.linspace(0.05, 0.95, 91)
def cost_at(t, yt, p):
    pred = (p >= t).astype(int)
    fn = ((pred == 0) & (yt == 1)).sum(); fp = ((pred == 1) & (yt == 0)).sum()
    return COST_FN * fn + COST_FP * fp
threshold = float(grid[np.argmin([cost_at(t, y_train.values, oof) for t in grid])])
print(f"Chosen threshold (min expected cost, FN:FP = {COST_FN:g}:{COST_FP:g}): {threshold:.2f}")

# ---- 3. Fit on all training data, evaluate ONCE on the test set ----
pipe.fit(X_train, y_train)
proba = pipe.predict_proba(X_test)[:, 1]

def report(p, t):
    pred = (p >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    return {"threshold": round(t, 2), "precision": precision_score(y_test, pred), "recall": recall_score(y_test, pred),
            "f1": f1_score(y_test, pred), "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
            "expected_cost": COST_FN * fn + COST_FP * fp}
metrics = {
    "model": best_name,
    "test_roc_auc": roc_auc_score(y_test, proba),
    "test_pr_auc": average_precision_score(y_test, proba),
    "test_churn_rate": float(y_test.mean()),
    "at_default_0.5": report(proba, 0.5),
    "at_chosen_threshold": report(proba, threshold),
    "cost_if_no_one_flagged": COST_FN * int(y_test.sum()),
    "assumed_cost_fn_fp": [COST_FN, COST_FP],
}
metrics = json.loads(json.dumps(metrics, default=float))
json.dump(metrics, open("reports/metrics.json", "w"), indent=2)
print("\nTEST METRICS:\n", json.dumps(metrics, indent=2))

# ---- 4. Save artefacts ----
joblib.dump({"model": pipe, "threshold": threshold}, "models/churn_model.joblib")
test = X_test.copy()
test["y_true"] = y_test.values
test["proba"] = proba
test["y_pred"] = (proba >= threshold).astype(int)
test.to_csv("reports/test_predictions.csv", index=False)
X_test.drop(columns=[]).head(5).to_csv("data/sample_customers.csv", index=False)

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ConfusionMatrixDisplay.from_predictions(y_test, test.y_pred, display_labels=["stay", "churn"], ax=ax[0], colorbar=False)
ax[0].set_title(f"Confusion matrix (threshold {threshold:.2f})")
PrecisionRecallDisplay.from_predictions(y_test, proba, ax=ax[1])
ax[1].axhline(y_test.mean(), color="grey", ls="--", label="no-skill")
ax[1].legend(); ax[1].set_title("Precision-recall curve (test)")
plt.tight_layout(); plt.savefig("reports/test_performance.png", dpi=120); plt.close()

# Permutation importance on RAW columns (what a business reader understands)
imp = permutation_importance(pipe, X_test, y_test, scoring="average_precision", n_repeats=10, random_state=SEED)
pd.DataFrame({"feature": X_test.columns, "importance": imp.importances_mean, "std": imp.importances_std}) \
    .sort_values("importance", ascending=False).round(4).to_csv("reports/feature_importance.csv", index=False)
print("\nDone. Next: python error_analysis.py")

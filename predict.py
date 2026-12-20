"""Raw customer rows -> churn probability + flag.

Usage:
    python predict.py                              # uses data/sample_customers.csv
    python predict.py path/to/customers.csv        # any CSV with the original raw columns
"""
import sys
import joblib
import pandas as pd
import churn  # needed so the saved pipeline can find its cleaning function

path = sys.argv[1] if len(sys.argv) > 1 else "data/sample_customers.csv"
saved = joblib.load("models/churn_model.joblib")
model, threshold = saved["model"], saved["threshold"]

raw = pd.read_csv(path)
proba = model.predict_proba(raw)[:, 1]
out = pd.DataFrame({
    churn.ID_COL: raw[churn.ID_COL] if churn.ID_COL in raw else range(len(raw)),
    "churn_probability": proba.round(3),
    "flag_for_retention": (proba >= threshold).astype(int),
})
print(f"Decision threshold: {threshold:.2f}\n")
print(out.to_string(index=False))

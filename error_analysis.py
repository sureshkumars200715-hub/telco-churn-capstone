"""Where does the model go wrong? Run after train.py:  python error_analysis.py"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

t = pd.read_csv("reports/test_predictions.csv")
t["error"] = np.where((t.y_true == 1) & (t.y_pred == 0), "missed churner (FN)",
              np.where((t.y_true == 0) & (t.y_pred == 1), "false alarm (FP)", "correct"))
t["tenure_bucket"] = pd.cut(t.tenure, [-1, 12, 24, 48, 100], labels=["0-12 mo", "13-24 mo", "25-48 mo", "49+ mo"])
t["TotalCharges"] = pd.to_numeric(t.TotalCharges, errors="coerce")  # raw column is text
t["SeniorCitizen"] = t.SeniorCitizen.map({0: "No", 1: "Yes"})

print("Error counts:\n", t.error.value_counts().to_string(), "\n")

rows = []
for seg in ["Contract", "tenure_bucket", "InternetService", "PaymentMethod", "SeniorCitizen"]:
    for val, g in t.groupby(seg, observed=True):
        pos, neg = (g.y_true == 1).sum(), (g.y_true == 0).sum()
        rows.append({"segment": seg, "value": val, "n": len(g),
                     "actual_churn_rate": round(g.y_true.mean(), 3),
                     "missed_churner_rate": round(((g.error == "missed churner (FN)").sum() / pos), 3) if pos else np.nan,
                     "false_alarm_rate": round(((g.error == "false alarm (FP)").sum() / neg), 3) if neg else np.nan,
                     "n_churners": int(pos), "n_missed": int((g.error == "missed churner (FN)").sum()),
                     "n_false_alarms": int((g.error == "false alarm (FP)").sum())})
seg = pd.DataFrame(rows)
seg.to_csv("reports/errors_by_segment.csv", index=False)
print(seg.to_string(index=False), "\n")

cols = ["customerID", "tenure", "Contract", "InternetService", "PaymentMethod", "MonthlyCharges", "proba", "y_true"]
fn = t[t.error == "missed churner (FN)"].sort_values("proba").head(10)[cols]
fp = t[t.error == "false alarm (FP)"].sort_values("proba", ascending=False).head(10)[cols]
pd.concat([fn.assign(kind="most confident miss"), fp.assign(kind="most confident false alarm")]) \
    .to_csv("reports/worst_errors.csv", index=False)
print("Most confident MISSES (churned, model said stay):\n", fn.round(3).to_string(index=False), "\n")
print("Most confident FALSE ALARMS (stayed, model said churn):\n", fp.round(3).to_string(index=False), "\n")

# Mean feature values: missed churners vs caught churners
caught = t[(t.y_true == 1) & (t.y_pred == 1)]; missed = t[t.error == "missed churner (FN)"]
cmp = pd.DataFrame({"caught_churners": caught[["tenure", "MonthlyCharges", "TotalCharges"]].mean(),
                    "missed_churners": missed[["tenure", "MonthlyCharges", "TotalCharges"]].mean()}).round(1)
print("Caught vs missed churners (means):\n", cmp.to_string(), "\n")
print("Contract mix of missed churners:\n", missed.Contract.value_counts(normalize=True).round(3).to_string())

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
for a, s in zip(ax, ["tenure_bucket", "Contract"]):
    d = seg[seg.segment == s].set_index("value")[["missed_churner_rate", "false_alarm_rate"]]
    d.plot.bar(ax=a, rot=0); a.set_title(f"Error rates by {s}"); a.set_ylabel("rate"); a.set_xlabel("")
plt.tight_layout(); plt.savefig("reports/errors_by_segment.png", dpi=120)

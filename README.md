# Telecom Customer Churn: from raw data to a model I would defend

**Problem:** predict which telecom customers will churn (leave), so a retention team can contact them first.
**Data:** Telco Customer Churn, 7,043 customers, 20 raw columns plus the `Churn` label (26.5% churn). A sample dataset published by IBM, saved in `data/telco_churn_raw.csv`. Treat it as illustrative, not as a real company's customers.

## How to run
```bash
pip install -r requirements.txt
python train.py            # raw CSV -> cleaning -> model selection -> held-out test -> models/ + reports/
python predict.py          # raw customer rows -> churn probability + flag (uses data/sample_customers.csv)
python error_analysis.py   # where the model goes wrong -> reports/
```
`python predict.py my_customers.csv` works on any CSV with the same raw columns as the original file. Everything runs in about a minute.

## The pipeline (raw data to prediction)
One scikit-learn `Pipeline`, saved as `models/churn_model.joblib`, so the model accepts **raw rows**:

1. **Clean** (`churn.py`): `TotalCharges` arrives as text, and 11 rows are blank. All 11 are customers with tenure 0, so I set them to 0 (see assumptions).
2. **Prepare:** median-impute and scale numeric columns; one-hot encode categoricals (unseen categories are ignored at prediction time).
3. **Model:** chosen by cross-validation (below).
4. **Threshold:** chosen from out-of-fold training predictions, not from the test set.

The 20% test set is split off first, stratified, and used **once** at the end.

## Results

**Model selection** (5-fold CV on the training set only):

| Model | ROC-AUC | PR-AUC |
|---|---|---|
| Baseline (class prior) | 0.500 | 0.265 |
| Logistic Regression | 0.846 ± 0.013 | 0.662 ± 0.019 |
| Random Forest | 0.845 ± 0.009 | 0.655 ± 0.021 |
| Gradient Boosting | 0.848 ± 0.011 | 0.668 ± 0.021 |

Gradient Boosting was selected by the rule "best CV PR-AUC". **Honest note:** the three real models are within noise of each other (differences are smaller than one standard deviation). Logistic Regression would be almost as good and easier to explain.

**Held-out test set (1,409 customers, 374 churners):** ROC-AUC 0.844, PR-AUC 0.661 (a model with no skill scores 0.265).

Accuracy is a poor measure here, because predicting "nobody churns" is already 73% accurate. So I report precision, recall and cost at a chosen threshold:

| Decision threshold | Precision | Recall | Churners caught | False alarms | Missed churners |
|---|---|---|---|---|---|
| 0.50 (default) | 0.67 | 0.53 | 197 | 97 | 177 |
| **0.21 (chosen)** | 0.49 | 0.84 | 316 | 334 | 58 |

**Why 0.21:** I assumed a missed churner costs 5 times as much as a wasted retention offer. Under that assumption the expected cost on the test set is 624, versus 982 at threshold 0.5, 1,035 if everyone is flagged and 1,870 if no one is flagged. The 5:1 ratio is my assumption, not something measured from the data. A different ratio gives a different threshold.

![performance](reports/test_performance.png)

## Error analysis (`reports/errors_by_segment.csv`, `worst_errors.csv`)

At the chosen threshold the model makes 334 false alarms and 58 misses. They fall in very different places:

![errors](reports/errors_by_segment.png)

- **False alarms cluster in "classic risk" profiles.** 67% of month-to-month customers who stayed were still flagged, as were 63% of customers in their first year who stayed. The most confident false alarms are all new, month-to-month, fibre customers on electronic check. The model has learned that this profile churns often (about 43% of month-to-month customers churn in the test set), and it flags the whole group.
- **Misses cluster in "safe" profiles.** The model misses 24 of 36 churners on one-year contracts and all 9 on two-year contracts. It also misses 17 of 35 churners with 49+ months of tenure, and 14 of 25 churners with no internet service. Missed churners have an average tenure of 33 months, against 13 for the caught ones. The most confident misses are long-tenure, two-year-contract customers with a predicted churn probability below 2%.
- **My interpretation (a hypothesis, not tested):** customers who leave despite loyalty signals probably leave for reasons this dataset does not contain, such as moving, a competitor's offer or a life event. If so, more tuning on these features will not fix it; it needs new data.
- **What drives the model** (permutation importance, `reports/feature_importance.csv`): tenure, then contract type, then total charges and tech support. This shows what the model uses, not what causes churn.

## Assumptions
- Tenure-0 customers have `TotalCharges = 0` (all 11 blank values are tenure-0 rows).
- Missing a churner costs 5x a wasted offer (not measured; drives the threshold).
- Past customers behave like future ones, and each row is independent (no duplicate customers were found).
- The label is churn at one point in time.

## Limits
- **One snapshot, no dates.** I cannot test whether the model degrades over time. It would need monitoring and periodic retraining.
- **Small test set.** With 374 churners, a recall of 0.84 carries roughly ±4 points of uncertainty. The "Two year" miss rate (9 of 9) rests on only 9 customers.
- **Precision is about 49% at the chosen threshold.** About half the customers contacted would not have left. That is acceptable only if offers are cheap relative to losing a customer.
- **Probabilities are not calibrated.** Treat them as a ranking, not as literal percentages.
- **Sensitive attributes.** The model uses `gender` and `SeniorCitizen`. Their importance is low here, but a real deployment should review whether they should be used at all.
- The data is a sample dataset, so none of this proves the model would work on a real company's customers.

## Files
| File | Purpose |
|---|---|
| `churn.py` | Cleaning step and pipeline definition |
| `train.py` | Model selection, threshold choice, test evaluation, saves the model |
| `predict.py` | Raw rows to churn probability and flag |
| `error_analysis.py` | Error breakdown by segment and worst cases |
| `data/` | Raw dataset and 5 sample customers |
| `reports/` | Metrics, tables and figures produced by the scripts |

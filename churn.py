"""Shared code: raw-data cleaning and the model pipeline.

The cleaning step lives INSIDE the sklearn Pipeline, so the saved model accepts
raw customer rows (same columns as the original CSV) and returns a prediction.
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

RAW_PATH = "data/telco_churn_raw.csv"
TARGET = "Churn"
ID_COL = "customerID"
NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"]
CATEGORICAL = [
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod",
]


def load_raw(path=RAW_PATH):
    return pd.read_csv(path)


def clean_features(df):
    """Raw rows -> tidy feature frame. Safe to call on new data (no target needed)."""
    X = df.copy()
    # TotalCharges arrives as text; 11 rows are blank strings (customers with tenure 0).
    X["TotalCharges"] = pd.to_numeric(X["TotalCharges"], errors="coerce")
    # Assumption: a customer with tenure 0 has not been billed yet -> total charges 0.
    X.loc[(X["tenure"] == 0) & X["TotalCharges"].isna(), "TotalCharges"] = 0.0
    return X[NUMERIC + CATEGORICAL]


def target_to_int(series):
    return (series == "Yes").astype(int)


def build_pipeline(estimator):
    pre = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])
    return Pipeline([
        ("clean", FunctionTransformer(clean_features)),
        ("prep", pre),
        ("model", estimator),
    ])

# ============================================================
# data_pipeline.py
# ============================================================

import pandas as pd
import numpy as np


def load_data():
    return pd.read_csv("Loan_default.csv")


def preprocess_data(df):
    df = df.copy()

    # Drop ID column if present
    if "LoanID" in df.columns:
        df.drop(columns=["LoanID"], inplace=True)

    # 🔑 MINIMAL FIX: normalize Yes/No columns
    for col in ["HasMortgage", "HasDependents", "HasCoSigner"]:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip().str.title()

    num_cols = df.select_dtypes(include=["int64", "float64"]).columns
    cat_cols = df.select_dtypes(include=["object"]).columns

    for col in num_cols:
        df[col] = df[col].fillna(df[col].median())

    for col in cat_cols:
        df[col] = df[col].fillna(df[col].mode()[0])

    return df


def feature_engineering(df):
    df = df.copy()

    df["credit_score_band"] = pd.cut(
        df["CreditScore"],
        bins=[0, 600, 700, 800, 900],
        labels=["Poor", "Fair", "Good", "Excellent"]
    )

    df["high_dti_flag"] = (df["DTIRatio"] > 40).astype(int)
    df["income_loan_ratio"] = df["Income"] / (df["LoanAmount"] + 1)
    df["employment_stable_flag"] = (df["MonthsEmployed"] >= 24).astype(int)

    return df


def encode_features(df):
    df = pd.get_dummies(df, drop_first=True)
    df.columns = df.columns.str.replace(r"[^A-Za-z0-9_]+", "_", regex=True)
    return df


def prepare_features(df):
    X = df.drop("Default", axis=1, errors="ignore")
    y = df["Default"] if "Default" in df.columns else None
    return X, y


def run_data_pipeline(show_overview=False):
    df = load_data()
    df = preprocess_data(df)
    df = feature_engineering(df)
    df = encode_features(df)
    return prepare_features(df)


# 🔑 VERY IMPORTANT FOR FLASK
def transform_user_input(user_df, reference_columns):
    """
    Transforms raw user input into model-ready format
    """
    user_df = preprocess_data(user_df)
    user_df = feature_engineering(user_df)
    user_df = encode_features(user_df)

    # Align columns with training data
    user_df = user_df.reindex(columns=reference_columns, fill_value=0)
    return user_df

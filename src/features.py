"""Cleaning and feature engineering for the UCI "Default of Credit Card Clients" dataset.

Used by the notebooks so that every notebook prepares the data in exactly the same way.
"""
from pathlib import Path

import numpy as np
import pandas as pd

PAY_STATUS = [f"PAY_{i}" for i in range(1, 7)]    # repayment status, month 1 = most recent (September 2005)
BILL_AMT = [f"BILL_AMT{i}" for i in range(1, 7)]  # bill statement amount (New Taiwan dollars)
PAY_AMT = [f"PAY_AMT{i}" for i in range(1, 7)]    # amount paid (New Taiwan dollars)
TARGET = "DEFAULT"                                 # 1 = defaulted on the next payment

ENGINEERED = ["AVG_UTILIZATION", "PAYMENT_RATIO", "MONTHS_DELAYED", "MAX_DELAY"]

# SEX is deliberately left out of the model: gender should not drive a lending decision.
FEATURES = ["LIMIT_BAL", "EDUCATION", "MARRIAGE", "AGE"] + PAY_STATUS + BILL_AMT + PAY_AMT + ENGINEERED

LABELS = {
    "SEX": {1: "Male", 2: "Female"},
    "EDUCATION": {1: "Graduate school", 2: "University", 3: "High school", 4: "Other"},
    "MARRIAGE": {1: "Married", 2: "Single", 3: "Other"},
}


def load_raw(path: Path) -> pd.DataFrame:
    """Read the original Excel file. Row 0 holds codes (X1, X2, ...), so the real header is row 1."""
    return pd.read_excel(path, header=1)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Fix column names and undocumented category codes."""
    df = df.rename(columns={"PAY_0": "PAY_1", "default payment next month": TARGET})
    df = df.drop(columns="ID")
    # The data dictionary lists EDUCATION 1-4 and MARRIAGE 1-3 only.
    # Codes 0, 5 and 6 (EDUCATION) and 0 (MARRIAGE) are undocumented, so they join the "other" group.
    df["EDUCATION"] = df["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
    df["MARRIAGE"] = df["MARRIAGE"].replace({0: 3})
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add four summary features that a credit analyst would look at."""
    df = df.copy()
    bills = df[BILL_AMT]
    pays = df[PAY_AMT]
    total_bill = bills.sum(axis=1)

    # How much of the credit limit the customer uses on average (negative bills = overpaid, set to 0).
    df["AVG_UTILIZATION"] = (bills.mean(axis=1) / df["LIMIT_BAL"]).clip(lower=0, upper=3)
    # Share of the 6-month bill that was actually paid (1 = paid everything; capped at 2).
    df["PAYMENT_RATIO"] = np.where(total_bill > 0, pays.sum(axis=1) / total_bill.where(total_bill > 0, 1), 1.0)
    df["PAYMENT_RATIO"] = df["PAYMENT_RATIO"].clip(lower=0, upper=2)
    # Number of months (out of 6) with a late payment, and the longest delay in months.
    df["MONTHS_DELAYED"] = (df[PAY_STATUS] >= 1).sum(axis=1)
    df["MAX_DELAY"] = df[PAY_STATUS].max(axis=1).clip(lower=0)
    return df


def load_clean(root: Path) -> pd.DataFrame:
    """Load the raw file, clean it and add the engineered features in one call."""
    return add_features(clean(load_raw(root / "data" / "raw" / "default_of_credit_card_clients.xls")))

"""Unit tests for src/features.py. They use a tiny hand-made table, so no download is needed.

Run with:  pytest
"""
import pandas as pd
import pytest

from src.features import BILL_AMT, ENGINEERED, FEATURES, PAY_AMT, PAY_STATUS, TARGET, add_features, clean


def raw_rows():
    """Three customers in the same layout as the original Excel file."""
    base = {"ID": [1, 2, 3], "LIMIT_BAL": [10000, 20000, 50000], "SEX": [1, 2, 2],
            "EDUCATION": [0, 5, 2], "MARRIAGE": [0, 1, 2], "AGE": [25, 40, 60],
            "default payment next month": [1, 0, 0]}
    # Repayment status: customer 1 is late 2 and 3 months; customer 2 always pays in full; customer 3 revolves.
    pay = {"PAY_0": [2, -1, 0], "PAY_2": [3, -1, 0], "PAY_3": [0, -1, 0],
           "PAY_4": [0, -1, 0], "PAY_5": [-2, -1, 0], "PAY_6": [-2, -1, 0]}
    bills = {c: [6000, 0, 10000] for c in BILL_AMT}   # customer 2 has no bills at all
    paid = {c: [500, 0, 10000] for c in PAY_AMT}
    return pd.DataFrame({**base, **pay, **bills, **paid})


def test_clean_renames_columns_and_drops_id():
    df = clean(raw_rows())
    assert "PAY_1" in df.columns and "PAY_0" not in df.columns
    assert TARGET in df.columns and "ID" not in df.columns


def test_clean_merges_undocumented_codes_into_other():
    df = clean(raw_rows())
    assert df["EDUCATION"].tolist() == [4, 4, 2]   # codes 0 and 5 become 4 ("other")
    assert df["MARRIAGE"].tolist() == [3, 1, 2]    # code 0 becomes 3 ("other")


def test_engineered_features_match_hand_calculation():
    df = add_features(clean(raw_rows()))
    first = df.iloc[0]
    assert first["AVG_UTILIZATION"] == pytest.approx(6000 / 10000)        # uses 60% of the limit
    assert first["PAYMENT_RATIO"] == pytest.approx(3000 / 36000)          # paid 3,000 of 36,000 billed
    assert first["MONTHS_DELAYED"] == 2                                   # late in 2 of 6 months
    assert first["MAX_DELAY"] == 3                                        # longest delay 3 months


def test_payment_ratio_is_one_when_there_is_nothing_to_pay():
    df = add_features(clean(raw_rows()))
    assert df.iloc[1]["PAYMENT_RATIO"] == 1.0
    assert df.iloc[1]["MONTHS_DELAYED"] == 0 and df.iloc[1]["MAX_DELAY"] == 0


def test_engineered_features_stay_in_their_allowed_range():
    df = add_features(clean(raw_rows()))
    assert df["AVG_UTILIZATION"].between(0, 3).all()
    assert df["PAYMENT_RATIO"].between(0, 2).all()
    assert df["MONTHS_DELAYED"].between(0, 6).all()


def test_feature_list_excludes_sex_and_target():
    assert "SEX" not in FEATURES          # fairness choice: gender is not a model input
    assert TARGET not in FEATURES         # the answer must never be an input
    assert len(FEATURES) == len(set(FEATURES)) == 4 + len(PAY_STATUS) + len(BILL_AMT) + len(PAY_AMT) + len(ENGINEERED)

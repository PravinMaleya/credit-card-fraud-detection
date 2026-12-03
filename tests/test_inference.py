import numpy as np
import pandas as pd
import pytest

from credit_card_fraud_detection.feature_engineering import engineer_features
from credit_card_fraud_detection.feature_engineering import (MODEL_FEATURE_COLUMNS, engineer_features,)
from credit_card_fraud_detection.predict import predict_transactions

@pytest.fixture
def sample_transactions():
    """Load five raw transactions for inference testing."""
    return pd.read_csv(
        "data/raw/train.csv"
    ).drop(columns=["id", "is_fraud"]).head(5)


# --------------------------------------------------
# 1. Feature engineering and prediction tests
# --------------------------------------------------

def test_feature_engineering_output(sample_transactions):
    features = engineer_features(sample_transactions)

    assert features.shape == (5, 36)
    assert features.columns.tolist() == MODEL_FEATURE_COLUMNS
    assert features.isnull().sum().sum() == 0


def test_prediction_output(sample_transactions):
    predictions = predict_transactions(sample_transactions)

    assert len(predictions) == 5
    assert "fraud_risk_score" in predictions.columns
    assert "review_flag" in predictions.columns


def test_prediction_values(sample_transactions):
    predictions = predict_transactions(sample_transactions)

    assert predictions["fraud_risk_score"].between(0, 1).all()
    assert predictions["review_flag"].isin([True, False]).all()


# --------------------------------------------------
# 2. Binary flag validation tests
# --------------------------------------------------

@pytest.mark.parametrize(
    "column, invalid_value",
    [
        ("is_foreign_transaction", 2),
        ("is_new_merchant", "yes"),
        ("used_vpn", -1),
        ("ip_country_mismatch", 3),
        ("billing_shipping_mismatch", "unknown"),
        ("is_ai_generated_scam_attempt", 2),
    ],
)
def test_invalid_binary_flags(sample_transactions, column, invalid_value):
    data = sample_transactions.copy()
    data[column] = data[column].astype(object)
    data.at[data.index[0], column] = invalid_value

    with pytest.raises(ValueError):
        engineer_features(data)


# --------------------------------------------------
# 3. Discrete numeric validation tests
# --------------------------------------------------

@pytest.mark.parametrize(
    "column, invalid_value",
    [
        ("txn_count_last_24h", 2.5),
        ("card_age_months", 12.7),
        ("customer_age", 25.5),
        ("cvv_retry_count", 1.5),
        ("time_of_day_hour", 10.5),
        ("day_of_week", 3.5),
        ("prior_disputes", 2.5),
    ],
)
def test_fractional_discrete_features(
    sample_transactions, column, invalid_value
):
    data = sample_transactions.copy()
    data[column] = data[column].astype(object)
    data.at[data.index[0], column] = invalid_value

    with pytest.raises(ValueError):
        engineer_features(data)


# --------------------------------------------------
# 4. Numeric integrity tests
# --------------------------------------------------

@pytest.mark.parametrize(
    "column",
    [
        "amount_usd",
        "velocity_score",
        "txn_count_last_24h",
    ],
)
def test_non_finite_numeric_values(sample_transactions, column):
    data = sample_transactions.copy()
    data[column] = data[column].astype(float)
    data.at[data.index[0], column] = np.inf

    with pytest.raises(ValueError):
        engineer_features(data)


@pytest.mark.parametrize(
    "column, invalid_value",
    [
        ("amount_usd", -1),
        ("account_balance_usd", -1),
    ],
)
def test_negative_numeric_values(
    sample_transactions, column, invalid_value
):
    data = sample_transactions.copy()
    data[column] = data[column].astype(float)
    data.at[data.index[0], column] = invalid_value

    with pytest.raises(ValueError):
        engineer_features(data)


# --------------------------------------------------
# 5. Input and time-range validation tests
# --------------------------------------------------

def test_empty_input(sample_transactions):
    data = sample_transactions.iloc[0:0]

    with pytest.raises(ValueError, match="at least one transaction"):
        engineer_features(data)


@pytest.mark.parametrize(
    "column, invalid_value",
    [
        ("time_of_day_hour", 24),
        ("day_of_week", 7),
    ],
)
def test_invalid_time_ranges(
    sample_transactions, column, invalid_value
):
    data = sample_transactions.copy()
    data.at[data.index[0], column] = invalid_value

    with pytest.raises(ValueError):
        engineer_features(data)


# --------------------------------------------------
# 6. Valid binary representation tests
# --------------------------------------------------

def test_binary_flags_accept_zero_and_one(sample_transactions):
    data = sample_transactions.copy()

    data["is_foreign_transaction"] = 0
    data["is_new_merchant"] = 1

    features = engineer_features(data)

    assert features["is_foreign_transaction"].eq(False).all()
    assert features["is_new_merchant"].eq(True).all()
    assert features["is_foreign_transaction"].dtype == bool
    assert features["is_new_merchant"].dtype == bool


# --------------------------------------------------
# 7. Schema and missing-value validation tests
# --------------------------------------------------

def test_missing_required_columns(sample_transactions):
    data = sample_transactions.drop(columns=["amount_usd"])

    with pytest.raises(ValueError, match="Missing required columns"):
        engineer_features(data)

@pytest.mark.parametrize(
    "column",
    [
        "amount_usd",
        "merchant_category",
        "is_foreign_transaction",
    ],
)
def test_missing_values(sample_transactions, column):
    data = sample_transactions.copy()
    data[column] = data[column].astype(object)
    data.at[data.index[0], column] = None

    with pytest.raises(ValueError, match="missing values"):
        engineer_features(data)
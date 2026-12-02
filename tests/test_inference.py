
import pandas as pd
import pytest

from credit_card_fraud_detection.feature_engineering import engineer_features
from credit_card_fraud_detection.predict import predict_transactions


@pytest.fixture
def sample_transactions():
    """Load five raw transactions for inference testing."""
    return pd.read_csv(
        "data/raw/train.csv"
    ).drop(columns=["id", "is_fraud"]).head(5)


def test_feature_engineering_output(sample_transactions):
    features = engineer_features(sample_transactions)

    assert features.shape == (5, 36)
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

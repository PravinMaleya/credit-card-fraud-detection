
import json
from pathlib import Path

import joblib
import pandas as pd

from credit_card_fraud_detection.feature_engineering import engineer_features


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = PROJECT_ROOT / "models" / "catboost_fraud_pipeline.joblib"
METADATA_PATH = PROJECT_ROOT / "models" / "model_metadata.json"


def load_model():
    """Load the persisted preprocessing and CatBoost pipeline."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    return joblib.load(MODEL_PATH)


def load_metadata():
    """Load model configuration and inference metadata."""
    if not METADATA_PATH.exists():
        raise FileNotFoundError(f"Metadata not found: {METADATA_PATH}")

    with METADATA_PATH.open("r", encoding="utf-8") as file:
        return json.load(file)


def predict_transactions(data: pd.DataFrame) -> pd.DataFrame:
    """
    Generate fraud risk scores and review flags for raw transactions.

    Parameters
    ----------
    data : pd.DataFrame
        Raw transaction data containing the required predictor columns.

    Returns
    -------
    pd.DataFrame
        Original transactions with fraud risk scores and review flags.
    """
    if not isinstance(data, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    metadata = load_metadata()
    model = load_model()

    threshold = metadata["decision_threshold"]

    features = engineer_features(data)

    probabilities = model.predict_proba(features)[:, 1]

    results = data.copy()
    results["fraud_risk_score"] = probabilities
    results["review_flag"] = probabilities >= threshold

    return results

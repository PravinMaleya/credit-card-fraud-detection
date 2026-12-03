
import numpy as np
import pandas as pd


RAW_FEATURE_COLUMNS = [
    "amount_usd",
    "hours_since_last_txn",
    "txn_count_last_24h",
    "distance_from_home_km",
    "card_age_months",
    "customer_age",
    "account_balance_usd",
    "cvv_retry_count",
    "velocity_score",
    "time_of_day_hour",
    "day_of_week",
    "merchant_risk_score",
    "prior_disputes",
    "merchant_category",
    "card_type",
    "auth_method",
    "channel",
    "device_type",
    "is_foreign_transaction",
    "is_new_merchant",
    "used_vpn",
    "ip_country_mismatch",
    "billing_shipping_mismatch",
    "is_ai_generated_scam_attempt",
]

CONTINUOUS_NUMERIC_COLUMNS = [
    "amount_usd",
    "hours_since_last_txn",
    "distance_from_home_km",
    "account_balance_usd",
    "velocity_score",
    "merchant_risk_score",
]

DISCRETE_NUMERIC_COLUMNS = [
    "txn_count_last_24h",
    "card_age_months",
    "customer_age",
    "cvv_retry_count",
    "time_of_day_hour",
    "day_of_week",
    "prior_disputes",
]

NUMERIC_FEATURE_COLUMNS = (
    CONTINUOUS_NUMERIC_COLUMNS + DISCRETE_NUMERIC_COLUMNS
)

BINARY_COLUMNS = [
    "is_foreign_transaction",
    "is_new_merchant",
    "used_vpn",
    "ip_country_mismatch",
    "billing_shipping_mismatch",
    "is_ai_generated_scam_attempt",
]

MODEL_FEATURE_COLUMNS = RAW_FEATURE_COLUMNS + [
    "has_cvv_retry",
    "has_prior_dispute",
    "hour_sin",
    "hour_cos",
    "day_sin",
    "day_cos",
    "amount_usd_log",
    "account_balance_usd_log",
    "hours_since_last_txn_log",
    "distance_from_home_km_log",
    "foreign_ip_mismatch",
    "vpn_ip_mismatch",
]


def engineer_features(data: pd.DataFrame) -> pd.DataFrame:
    """
    Transform raw transaction data into the 36 features
    expected by the trained fraud detection pipeline.
    """

    df = data.copy()

    # 1. Validate required raw features
    missing_columns = set(RAW_FEATURE_COLUMNS) - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    df = df[RAW_FEATURE_COLUMNS].copy()

    if df.empty:
        raise ValueError("Input data must contain at least one transaction.")

    if df.isnull().any().any():
        raise ValueError("Input data contains missing values.")

    # 2. Validate numeric features
    for column in NUMERIC_FEATURE_COLUMNS:
        values = pd.to_numeric(df[column], errors="raise")

        if not np.isfinite(values).all():
            raise ValueError(
                f"{column} must contain finite numeric values."
            )

        if (values < 0).any():
            raise ValueError(
                f"{column} must contain non-negative values."
            )

        df[column] = values

    # 3. Validate discrete numeric features
    for column in DISCRETE_NUMERIC_COLUMNS:
        if not (df[column] % 1 == 0).all():
            raise ValueError(
                f"{column} must contain whole-number values."
            )

    # 4. Validate cyclical time ranges
    if not df["time_of_day_hour"].between(0, 23).all():
        raise ValueError("time_of_day_hour must be between 0 and 23.")

    if not df["day_of_week"].between(0, 6).all():
        raise ValueError("day_of_week must be between 0 and 6.")

    # 5. Validate and normalize binary flags
    for column in BINARY_COLUMNS:
        if not df[column].isin([True, False, 0, 1]).all():
            raise ValueError(
                f"{column} must contain only boolean or 0/1 values."
            )

        df[column] = df[column].astype(bool)

    # 6. Binary indicator features
    df["has_cvv_retry"] = (
        df["cvv_retry_count"] > 0
    ).astype("int8")

    df["has_prior_dispute"] = (
        df["prior_disputes"] > 0
    ).astype("int8")

    # 7. Cyclical time features
    df["hour_sin"] = np.sin(
        2 * np.pi * df["time_of_day_hour"] / 24
    )

    df["hour_cos"] = np.cos(
        2 * np.pi * df["time_of_day_hour"] / 24
    )

    df["day_sin"] = np.sin(
        2 * np.pi * df["day_of_week"] / 7
    )

    df["day_cos"] = np.cos(
        2 * np.pi * df["day_of_week"] / 7
    )

    # 8. Log transformations
    df["amount_usd_log"] = np.log1p(df["amount_usd"])

    df["account_balance_usd_log"] = np.log1p(
        df["account_balance_usd"]
    )

    df["hours_since_last_txn_log"] = np.log1p(
        df["hours_since_last_txn"]
    )

    df["distance_from_home_km_log"] = np.log1p(
        df["distance_from_home_km"]
    )

    # 9. Interaction features
    df["foreign_ip_mismatch"] = (
        df["is_foreign_transaction"]
        & df["ip_country_mismatch"]
    ).astype("int8")

    df["vpn_ip_mismatch"] = (
        df["used_vpn"]
        & df["ip_country_mismatch"]
    ).astype("int8")

    # 10. Return features in the exact training order
    return df[MODEL_FEATURE_COLUMNS]

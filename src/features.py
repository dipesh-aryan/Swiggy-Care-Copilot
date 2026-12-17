
import pandas as pd


def build_features(df):
    """Create useful features from the cleaned orders dataset."""

    features = df.copy()

    # 1. Extract date-related features
    features["order_month"] = features["order_date"].dt.month
    features["order_dayofweek"] = features["order_date"].dt.dayofweek

    # Saturday and Sunday are weekends
    features["is_weekend"] = features["order_dayofweek"].isin([5, 6])

    # 2. Calculate delivery-related features
    features["delay_min"] = (
        features["actual_delivery_min"] - features["promised_eta_min"]
    )

    features["delay_ratio"] = (
        features["delay_min"] / features["promised_eta_min"]
    )

    # 3. Calculate value per item
    features["value_per_item"] = (
        features["order_value_inr"] / features["items_count"]
    )

    # 4. Create delivery distance categories
    bins = [float("-inf"), 3, 6, 9, 12, float("inf")]

    labels = [
        "Very Short",
        "Short",
        "Medium",
        "Long",
        "Very Long"
    ]

    features["distance_band"] = pd.cut(
        features["delivery_distance_km"],
        bins=bins,
        labels=labels
    )

    # 5. Convert membership levels into numeric values
    membership_mapping = {
        "Basic": 0,
        "Silver": 1,
        "Gold": 2
    }

    features["membership_level_code"] = (
        features["membership_level"].map(membership_mapping)
    )

    if features["membership_level_code"].isna().any():
        raise ValueError("Unknown membership level found.")

    # 6. Convert categorical columns into one-hot encoded columns
    features = pd.get_dummies(
        features,
        columns=[
            "city_tier",
            "cuisine_category",
            "payment_mode",
            "weather"
        ],
        prefix=[
            "city_tier",
            "cuisine",
            "payment",
            "weather"
        ],
        dtype=int
    )

    if features["distance_band"].isna().any():
        raise ValueError("Some delivery distances could not be categorized.")

    return features


from pathlib import Path

import joblib
import pandas as pd


# --------------------------------------------------
# PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_ROOT / "models" / "model_v2.pkl"

RISK_THRESHOLD = 0.20

METADATA_COLUMNS = [
    "order_id",
    "customer_id",
    "order_date",
    "refund_requested"
]


# --------------------------------------------------
# MODEL LOADING
# --------------------------------------------------

def load_model(model_path=MODEL_PATH):
    """Load the trained refund-risk model."""

    return joblib.load(model_path)


# --------------------------------------------------
# INPUT PREPARATION
# --------------------------------------------------

def prepare_prediction_features(orders, model):
    """
    Prepare input data using the exact feature columns
    expected by the trained model.
    """

    if isinstance(orders, dict):
        orders = pd.DataFrame([orders])

    elif not isinstance(orders, pd.DataFrame):
        orders = pd.DataFrame(orders)

    features = orders.drop(
        columns=METADATA_COLUMNS,
        errors="ignore"
    ).copy()

    # Match Boolean conversion used during training.
    for column in features.select_dtypes(
        include="bool"
    ).columns:
        features[column] = features[column].astype(int)

    expected_columns = list(model.feature_names_in_)

    missing_columns = [
        column for column in expected_columns
        if column not in features.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing model features: {missing_columns}"
        )

    # Keep exactly the feature order used during training.
    features = features[expected_columns]

    return features


# --------------------------------------------------
# SINGLE-ORDER PREDICTION
# --------------------------------------------------

def predict_one(order, model=None):
    """Predict refund risk for one prepared order."""

    if model is None:
        model = load_model()

    features = prepare_prediction_features(order, model)

    probability = float(
        model.predict_proba(features)[0, 1]
    )

    return {
        "refund_probability": probability,
        "is_risky": probability >= RISK_THRESHOLD,
        "risk_threshold": RISK_THRESHOLD
    }


# --------------------------------------------------
# IN-MEMORY BATCH PREDICTION
# --------------------------------------------------

def predict_batch_frame(orders, model=None):
    """
    Predict refund risk for an in-memory DataFrame.

    Returns a DataFrame containing identifiers,
    probabilities and risk flags.
    """

    if model is None:
        model = load_model()

    if not isinstance(orders, pd.DataFrame):
        raise TypeError(
            "orders must be a pandas DataFrame."
        )

    if orders.empty:
        raise ValueError(
            "No orders supplied for prediction."
        )

    features = prepare_prediction_features(
        orders,
        model
    )

    probabilities = model.predict_proba(
        features
    )[:, 1]

    results = pd.DataFrame(index=orders.index)

    for column in ["order_id", "customer_id"]:
        if column in orders.columns:
            results[column] = orders[column]

    results["refund_probability"] = probabilities

    results["is_risky"] = (
        probabilities >= RISK_THRESHOLD
    )

    results["risk_threshold"] = RISK_THRESHOLD

    return results.reset_index(drop=True)


# --------------------------------------------------
# CSV BATCH PREDICTION
# --------------------------------------------------

def predict_batch(input_csv, output_csv, model=None):
    """
    Read a prepared order CSV, predict all orders,
    save results to another CSV and return the DataFrame.
    """

    input_path = Path(input_csv)
    output_path = Path(output_csv)

    if not input_path.exists():
        raise FileNotFoundError(
            f"Input CSV not found: {input_path}"
        )

    orders = pd.read_csv(input_path)

    if orders.empty:
        raise ValueError(
            "Input CSV contains no orders."
        )

    results = predict_batch_frame(
        orders,
        model=model
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    results.to_csv(
        output_path,
        index=False
    )

    return results

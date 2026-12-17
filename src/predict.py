
import joblib
import pandas as pd

MODEL_PATH = "models/model_v2.pkl"

# Selected using the assignment's false-positive and false-negative costs
RISK_THRESHOLD = 0.20


def load_model(model_path=MODEL_PATH):
    """Load the trained refund-risk model."""
    return joblib.load(model_path)


def predict_one(order, model=None):
    """Predict refund risk for a single order."""

    if model is None:
        model = load_model()

    # Convert a dictionary into a one-row DataFrame
    if isinstance(order, dict):
        order = pd.DataFrame([order])

    probability = float(model.predict_proba(order)[0, 1])

    return {
        "refund_probability": round(probability, 6),
        "is_risky": probability >= RISK_THRESHOLD,
        "risk_threshold": RISK_THRESHOLD
    }


def predict_batch(orders, model=None):
    """Predict refund risk for multiple orders."""

    if model is None:
        model = load_model()

    probabilities = model.predict_proba(orders)[:, 1]

    results = pd.DataFrame({
        "refund_probability": probabilities,
        "is_risky": probabilities >= RISK_THRESHOLD
    })

    return results

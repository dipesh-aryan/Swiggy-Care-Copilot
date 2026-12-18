
from pathlib import Path
import pandas as pd

from src.predict import predict_one
from src.rag import retrieve_policy


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent

ORDERS_FILE = PROJECT_ROOT / "data" / "processed" / "orders_model.csv"


def load_orders():
    """Load the processed order dataset."""
    if not ORDERS_FILE.exists():
        raise FileNotFoundError(
            f"Order dataset not found: {ORDERS_FILE}"
        )

    return pd.read_csv(ORDERS_FILE)


def validate_order_id(order_id):
    """Check whether an order ID follows the expected format."""
    import re

    if not isinstance(order_id, str):
        return False

    return bool(re.fullmatch(r"ORD\d{6}", order_id.strip()))


def get_order_details(order_id):
    """
    Retrieve details for one order.

    Expected format: ORD followed by exactly six digits.
    """
    if not validate_order_id(order_id):
        return {
            "success": False,
            "error": "Invalid order ID. Expected format: ORD000123."
        }

    order_id = order_id.strip()

    orders = load_orders()

    matching = orders[
        orders["order_id"].astype(str) == order_id
    ]

    if matching.empty:
        return {
            "success": False,
            "error": f"Order {order_id} was not found."
        }

    order = matching.iloc[0]

    actual_delivery = float(order["actual_delivery_min"])
    promised_delivery = float(order["promised_eta_min"])

    delay = max(0, actual_delivery - promised_delivery)

    return {
        "success": True,
        "order_id": order_id,
        "customer_id": str(order["customer_id"]),
        "city": str(order["city"]),
        "membership_level": str(order["membership_level"]),
        "order_value_inr": float(order["order_value_inr"]),
        "promised_eta_min": promised_delivery,
        "actual_delivery_min": actual_delivery,
        "delay_min": delay,
        "refund_requested": int(order["refund_requested"]),
        "segment_name": str(order["segment_name"])
    }


def check_delay_compensation(order_id):
    """
    Calculate delivery-delay compensation using policy P01.

    Delay of 60 minutes or more: Rs. 100.
    Delay of 30 to 59 minutes: Rs. 50.
    Delay below 30 minutes: Rs. 0.
    """
    details = get_order_details(order_id)

    if not details["success"]:
        return details

    delay = details["delay_min"]

    if delay >= 60:
        compensation = 100
    elif delay >= 30:
        compensation = 50
    else:
        compensation = 0

    return {
        "success": True,
        "order_id": order_id,
        "delay_min": delay,
        "compensation_inr": compensation,
        "policy_id": "P01"
    }


def predict_refund_risk(order_id):
    """
    Predict refund risk using the trained model_v2.

    Uses the same feature columns as src/train.py.
    """
    if not validate_order_id(order_id):
        return {
            "success": False,
            "error": "Invalid order ID. Expected format: ORD000123."
        }

    order_id = order_id.strip()

    orders = load_orders()

    matching = orders[
        orders["order_id"].astype(str) == order_id
    ]

    if matching.empty:
        return {
            "success": False,
            "error": f"Order {order_id} was not found."
        }

    order = matching.iloc[0]

    excluded_columns = [
        "refund_requested",
        "order_id",
        "customer_id",
        "order_date"
    ]

    features = order.drop(
        labels=excluded_columns,
        errors="ignore"
    ).to_dict()

    # Match the Boolean conversion used during model training.
    for column, value in features.items():
        if isinstance(value, bool):
            features[column] = int(value)

    prediction = predict_one(features)

    return {
        "success": True,
        "order_id": order_id,
        "refund_probability": prediction["refund_probability"],
        "is_risky": prediction["is_risky"],
        "risk_threshold": prediction["risk_threshold"]
    }


def search_policy(query):
    """
    Search the Swiggy policy knowledge base.

    Returns the three most relevant policy chunks.
    """
    if not isinstance(query, str) or not query.strip():
        return {
            "success": False,
            "error": "Please provide a policy question."
        }

    results = retrieve_policy(query.strip(), top_k=3)

    return {
        "success": True,
        "query": query,
        "results": results
    }

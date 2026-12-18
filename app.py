
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.predict import (
    load_model,
    predict_one,
    RISK_THRESHOLD
)
from src.features import build_features
from src.ticket_inference import classify_ticket
from src.agent import run_agent
from src.memory import Memory


# --------------------------------------------------
# PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent

app = FastAPI(
    title="Swiggy Care Copilot API",
    description="Refund risk prediction, ticket triage and AI customer support.",
    version="1.0.0"
)

sessions = {}


# --------------------------------------------------
# LOAD SAVED MODELS
# --------------------------------------------------

@lru_cache(maxsize=1)
def get_risk_model():
    return load_model()


@lru_cache(maxsize=1)
def get_segmenter():
    path = PROJECT_ROOT / "models" / "segmenter.pkl"

    if not path.exists():
        raise FileNotFoundError(
            f"Segmenter not found: {path}"
        )

    return joblib.load(path)


# --------------------------------------------------
# INPUT SCHEMAS
# --------------------------------------------------

class OrderInput(BaseModel):

    order_id: str = Field(min_length=1)
    customer_id: str = Field(min_length=1)
    order_date: date

    order_hour: int = Field(ge=0, le=23)
    city: str = Field(min_length=1)

    city_tier: Literal["Metro", "Tier-2"]

    cuisine_category: Literal[
        "Biryani",
        "Chinese",
        "Desserts",
        "Fast Food",
        "North Indian",
        "South Indian"
    ]

    membership_level: Literal[
        "Basic",
        "Silver",
        "Gold"
    ]

    payment_mode: Literal[
        "Card",
        "Cash on Delivery",
        "UPI",
        "Wallet"
    ]

    weather: Literal[
        "Clear",
        "Rain"
    ]

    items_count: int = Field(gt=0)
    order_value_inr: float = Field(gt=0)
    delivery_distance_km: float = Field(gt=0)

    promised_eta_min: float = Field(gt=0)
    actual_delivery_min: float = Field(gt=0)

    restaurant_rating: float = Field(gt=0, le=5)
    customer_age: int = Field(gt=0)

    customer_tenure_days: int = Field(ge=0)
    orders_last_90d: int = Field(ge=0)
    avg_order_value_inr: float = Field(ge=0)

    is_high_value_order: bool


class TicketInput(BaseModel):

    ticket_text: str = Field(
        min_length=1,
        max_length=5000
    )


class AskInput(BaseModel):

    message: str = Field(
        min_length=1,
        max_length=5000
    )

    session_id: str = Field(
        min_length=1,
        max_length=100
    )


# --------------------------------------------------
# HEALTH CHECK
# --------------------------------------------------

@app.get("/health")
def health_check():

    try:
        get_risk_model()

        return {
            "status": "healthy",
            "model_version": "model_v2",
            "risk_threshold": RISK_THRESHOLD
        }

    except Exception as error:

        raise HTTPException(
            status_code=503,
            detail=str(error)
        )


# --------------------------------------------------
# REFUND RISK PREDICTION
# --------------------------------------------------

@app.post("/predict-risk")
def predict_risk(order: OrderInput):

    try:

        model = get_risk_model()
        segmenter = get_segmenter()

        # Convert incoming request into a DataFrame.
        order_data = pd.DataFrame([
            order.model_dump()
        ])

        # Parse order date for feature engineering.
        order_data["order_date"] = pd.to_datetime(
            order_data["order_date"]
        )

        # Generate the same engineered features
        # used during model training.
        features = build_features(order_data)

        # Calculate customer segment.
        segment_features = segmenter["features"]

        customer_values = features[
            segment_features
        ]

        scaled_values = segmenter["scaler"].transform(
            customer_values
        )

        segment = int(
            segmenter["model"].predict(
                scaled_values
            )[0]
        )

        segment_names = {
            0: "New / Low Engagement Customers",
            1: "Frequent Customers",
            2: "High-Value Customers"
        }

        features["segment"] = segment
        features["segment_name"] = segment_names[segment]

        # Align features with the trained model.
        expected_columns = list(
            model.feature_names_in_
        )

        for column in expected_columns:

            if column not in features.columns:
                features[column] = 0

        features = features[expected_columns]

        # Generate prediction.
        result = predict_one(
            features.iloc[0].to_dict(),
            model=model
        )

        return {
            "success": True,
            "order_id": order.order_id,
            "customer_id": order.customer_id,
            "refund_probability": result["refund_probability"],
            "risk_threshold": result["risk_threshold"],
            "is_risky": result["is_risky"],
            "customer_segment": segment_names[segment]
        }

    except (ValueError, KeyError) as error:

        raise HTTPException(
            status_code=400,
            detail=str(error)
        )


# --------------------------------------------------
# TICKET TRIAGE
# --------------------------------------------------

@app.post("/triage")
def triage_ticket(ticket: TicketInput):

    try:

        result = classify_ticket(
            ticket.ticket_text
        )

        return {
            "success": True,
            "ticket_text": ticket.ticket_text,
            "category": result["category"],
            "confidence": result["confidence"]
        }

    except ValueError as error:

        raise HTTPException(
            status_code=400,
            detail=str(error)
        )


# --------------------------------------------------
# AI CUSTOMER SUPPORT
# --------------------------------------------------

@app.post("/ask")
def ask_agent(request: AskInput):

    if not request.message.strip():

        raise HTTPException(
            status_code=400,
            detail="Message cannot be empty."
        )

    # Create a new memory object for a new session.
    if request.session_id not in sessions:

        sessions[request.session_id] = Memory()

    session = sessions[request.session_id]

    try:

        result = run_agent(
            request.message,
            session=session
        )

        return {
            "success": True,
            "session_id": request.session_id,
            "answer": result["answer"],
            "ticket_classification": result.get(
                "ticket_classification"
            ),
            "tools_used": result.get(
                "tools_used", []
            ),
            "trace": result.get(
                "trace", []
            ),
            "memory_stats": result.get(
                "memory_stats", {}
            )
        }

    except ValueError as error:

        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

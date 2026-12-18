
from pathlib import Path
import time

import numpy as np
import pandas as pd

from src.predict import (
    load_model,
    predict_one,
    predict_batch_frame,
    predict_batch,
)


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = PROJECT_ROOT / "data" / "processed" / "orders_model.csv"
OUTPUT_FILE = PROJECT_ROOT / "outputs" / "batch_predictions.csv"

SAMPLE_SIZE = 20
REALTIME_ITERATIONS = 100

print("\n" + "=" * 60)
print("SWIGGY CARE COPILOT - PREDICTION PERFORMANCE BENCHMARK")
print("=" * 60)


# --------------------------------------------------
# 1. LOAD DATA AND MODEL
# --------------------------------------------------

print("\n1. Loading dataset and model...")

orders = pd.read_csv(INPUT_FILE)
model = load_model()

print(f"Total orders: {len(orders)}")
print("Model loaded successfully.")


# --------------------------------------------------
# 2. COMPARE REAL-TIME AND BATCH PREDICTIONS
# --------------------------------------------------

print("\n2. Comparing real-time and batch predictions...")

sample = orders.head(SAMPLE_SIZE).copy()

realtime_predictions = np.array([
    predict_one(order.to_dict(), model=model)["refund_probability"]
    for _, order in sample.iterrows()
])

batch_results = predict_batch_frame(sample, model=model)

batch_predictions = batch_results["refund_probability"].to_numpy()

max_difference = float(
    np.max(np.abs(realtime_predictions - batch_predictions))
)

agreement = np.allclose(
    realtime_predictions,
    batch_predictions,
    rtol=0,
    atol=1e-9,
)

print(f"Orders compared: {SAMPLE_SIZE}")
print(f"Maximum probability difference: {max_difference:.12f}")
print(f"Agreement within 1e-9: {agreement}")

if not agreement:
    raise AssertionError("Real-time and batch predictions do not match.")


# --------------------------------------------------
# 3. VERIFY CSV BATCH OUTPUT
# --------------------------------------------------

print("\n3. Verifying CSV batch predictions...")

start_time = time.perf_counter()

csv_results = predict_batch(
    INPUT_FILE,
    OUTPUT_FILE,
    model=model,
)

csv_time = time.perf_counter() - start_time

csv_probabilities = csv_results["refund_probability"].to_numpy()

expected_probabilities = model.predict_proba(
    __import__(
        "src.predict",
        fromlist=["prepare_prediction_features"]
    ).prepare_prediction_features(orders, model)
)[:, 1]

csv_max_difference = float(
    np.max(np.abs(csv_probabilities - expected_probabilities))
)

csv_agreement = np.allclose(
    csv_probabilities,
    expected_probabilities,
    rtol=0,
    atol=1e-6,
)

print(f"Orders in CSV: {len(csv_results)}")
print(f"Maximum probability difference: {csv_max_difference:.12f}")
print(f"CSV agreement within 1e-6: {csv_agreement}")
print(f"CSV generation time: {csv_time:.4f} seconds")
print(f"Output file: {OUTPUT_FILE}")

if not csv_agreement:
    raise AssertionError("CSV predictions do not match expected predictions.")


# --------------------------------------------------
# 4. REAL-TIME PREDICTION SPEED
# --------------------------------------------------

print("\n4. Measuring real-time prediction speed...")

test_order = sample.iloc[0].to_dict()

# Warm-up call
predict_one(test_order, model=model)

start_time = time.perf_counter()

for _ in range(REALTIME_ITERATIONS):
    predict_one(test_order, model=model)

realtime_total = time.perf_counter() - start_time

average_realtime = (
    realtime_total / REALTIME_ITERATIONS
) * 1000

print(f"Prediction iterations: {REALTIME_ITERATIONS}")
print(f"Total time: {realtime_total:.6f} seconds")
print(f"Average prediction time: {average_realtime:.4f} ms")


# --------------------------------------------------
# 5. FULL BATCH PREDICTION SPEED
# --------------------------------------------------

print("\n5. Measuring full batch prediction speed...")

start_time = time.perf_counter()

full_results = predict_batch(
    INPUT_FILE,
    OUTPUT_FILE,
    model=model,
)

batch_total = time.perf_counter() - start_time

average_batch = (
    batch_total / len(full_results)
) * 1000

print(f"Total orders processed: {len(full_results)}")
print(f"Total batch time: {batch_total:.4f} seconds")
print(f"Average time per order: {average_batch:.4f} ms")


# --------------------------------------------------
# 6. FINAL SUMMARY
# --------------------------------------------------

print("\n" + "=" * 60)
print("BENCHMARK SUMMARY")
print("=" * 60)

print(f"20-order prediction agreement: {agreement}")
print(f"Maximum difference: {max_difference:.12f}")
print(f"CSV prediction agreement: {csv_agreement}")
print(f"CSV maximum difference: {csv_max_difference:.12f}")
print(f"Average real-time prediction: {average_realtime:.4f} ms")
print(f"Full batch processing time: {batch_total:.4f} seconds")
print(f"Average batch time per order: {average_batch:.4f} ms")

print("\nAll benchmark checks completed successfully.")
print("=" * 60)

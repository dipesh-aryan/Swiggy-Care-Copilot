
import pandas as pd
import joblib

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score


def prepare_customer_data(df):
    """Create one record per customer for segmentation."""

    customer_data = df[
        [
            "customer_id",
            "orders_last_90d",
            "avg_order_value_inr",
            "customer_tenure_days"
        ]
    ].drop_duplicates(subset="customer_id").copy()

    return customer_data.reset_index(drop=True)


def evaluate_clusters(customer_data):
    """Evaluate K-Means clustering for K values from 2 to 6."""

    features = [
        "orders_last_90d",
        "avg_order_value_inr",
        "customer_tenure_days"
    ]

    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(customer_data[features])

    results = []

    for k in range(2, 7):
        model = KMeans(
            n_clusters=k,
            random_state=42,
            n_init=10
        )

        labels = model.fit_predict(scaled_data)

        results.append({
            "k": k,
            "inertia": model.inertia_,
            "silhouette_score": silhouette_score(
                scaled_data, labels
            )
        })

    results_df = pd.DataFrame(results)

    return results_df, scaler, scaled_data


def create_segments(df, output_dir="models"):
    """Create customer segments and attach them to orders."""

    customer_data = prepare_customer_data(df)

    results, scaler, scaled_data = evaluate_clusters(
        customer_data
    )

    print("\nCluster evaluation:")
    print(results.to_string(index=False))

    # Select K with the highest silhouette score
    best_k = int(
        results.loc[
            results["silhouette_score"].idxmax(), "k"
        ]
    )

    print("\nSelected number of clusters:", best_k)

    segmenter = KMeans(
        n_clusters=best_k,
        random_state=42,
        n_init=10
    )

    customer_data["segment"] = segmenter.fit_predict(
        scaled_data
    )

    # Save scaler and clustering model together
    model_package = {
        "scaler": scaler,
        "model": segmenter,
        "features": [
            "orders_last_90d",
            "avg_order_value_inr",
            "customer_tenure_days"
        ]
    }

    joblib.dump(
        model_package,
        f"{output_dir}/segmenter.pkl"
    )

    # Create actual customer profiles
    
    profiles = customer_data.groupby("segment")[
        [
            "orders_last_90d",
            "avg_order_value_inr",
            "customer_tenure_days"
        ]
    ].mean()

    print("\nCustomer segment profiles:")
    print(profiles.round(2))

    # Give segments descriptive names based on customer profiles
    segment_names = {
        0: "New / Low Engagement Customers",
        1: "Frequent Customers",
        2: "High-Value Customers"
    }

    customer_data["segment_name"] = (
        customer_data["segment"].map(segment_names)
    )

    # Attach customer segments to the original order-level data
    orders_model = df.merge(
        customer_data[
            ["customer_id", "segment", "segment_name"]
        ],
        on="customer_id",
        how="left"
    )

    customer_data.to_csv(
        "data/processed/customer_segments.csv",
        index=False
    )

    orders_model.to_csv(
        "data/processed/orders_model.csv",
        index=False
    )

    print("\nSaved customer_segments.csv")
    print("Saved orders_model.csv")
    print("Saved segmenter.pkl")

    return orders_model, customer_data, results


import pandas as pd


def read_orders(path="data/raw/orders.csv"):
    """Read the raw orders dataset."""
    return pd.read_csv(path)


def read_tickets(path="data/raw/tickets.csv"):
    """Read the raw tickets dataset."""
    return pd.read_csv(path)


def audit_orders(df):
    """Generate a basic data quality audit."""
    audit = {
        "shape": df.shape,
        "data_types": df.dtypes.astype(str),
        "missing_values": df.isna().sum(),
        "duplicate_rows": int(df.duplicated().sum()),
        "numeric_description": df.describe().T,
    }

    return audit

def clean_orders(df):
    """Clean orders data without modifying the original dataset."""

    cleaned = df.copy()

    # 1. Remove exact duplicate rows
    cleaned = cleaned.drop_duplicates(keep="first").copy()

    # 2. Convert order_date from text to date format
    cleaned["order_date"] = pd.to_datetime(
        cleaned["order_date"],
        format="%d-%m-%Y",
        errors="raise"
    )

    # 3. Fill missing values using median
    cleaned["restaurant_rating"] = cleaned["restaurant_rating"].fillna(
        cleaned["restaurant_rating"].median()
    )

    cleaned["customer_age"] = cleaned["customer_age"].fillna(
        cleaned["customer_age"].median()
    )

    # 4. Identify unusually high or low order values using IQR
    q1 = cleaned["order_value_inr"].quantile(0.25)
    q3 = cleaned["order_value_inr"].quantile(0.75)

    iqr = q3 - q1

    lower_limit = q1 - 1.5 * iqr
    upper_limit = q3 + 1.5 * iqr

    cleaned["is_high_value_order"] = (
        (cleaned["order_value_inr"] < lower_limit) |
        (cleaned["order_value_inr"] > upper_limit)
    )

    return cleaned.reset_index(drop=True)

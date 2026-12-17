# Data Audit Report

## 1. Dataset Overview

The project uses synthetically generated Swiggy order and customer support ticket data.

The raw orders dataset contains 4,080 rows and 21 columns.

The raw tickets dataset contains 900 rows and 4 columns.

## 2. Raw Orders Data Quality Audit

| Audit Item | Result |
|---|---:|
| Total rows | 4,080 |
| Total columns | 21 |
| Exact duplicate rows | 80 |
| Unique rows after duplicate removal | 4,000 |
| Missing restaurant ratings | 169 |
| Missing customer ages | 195 |
| Other missing values | 0 |

### Data Types

- Categorical/text columns: order_id, customer_id, order_date, city, city_tier, cuisine_category, membership_level, payment_mode and weather.
- Integer columns: order_hour, items_count, order_value_inr, promised_eta_min, actual_delivery_min, customer_tenure_days, orders_last_90d, avg_order_value_inr and refund_requested.
- Floating-point columns: delivery_distance_km, restaurant_rating and customer_age.

The `order_date` column was initially stored as text in DD-MM-YYYY format.

## 3. Data Cleaning Decisions

The following cleaning operations were performed:

1. Removed 80 exact duplicate rows while retaining the first occurrence.
2. Converted order_date into a proper datetime format using the explicit DD-MM-YYYY format.
3. Replaced missing restaurant_rating values with the column median.
4. Replaced missing customer_age values with the column median.
5. Used the IQR method to identify unusually low or high order values.
6. Added a Boolean column named `is_high_value_order`.
7. Retained flagged outliers rather than deleting them.

Median imputation was selected because it is less sensitive to extreme values than mean imputation.

## 4. Cleaned Dataset Validation

| Validation | Result |
|---|---:|
| Total rows | 4,000 |
| Total columns | 22 |
| Missing values | 0 |
| Duplicate rows | 0 |
| Unique order IDs | 4,000 |
| High-value orders flagged | 410 |

The additional column is `is_high_value_order`.

## 5. Important Numerical Statistics

| Metric | Order Value (INR) |
|---|---:|
| Mean | 396.19 |
| Standard deviation | 365.63 |
| Minimum | 95 |
| 25th percentile | 245 |
| Median | 311 |
| 75th percentile | 429 |
| Maximum | 8,874 |

The maximum order value is considerably higher than the median, indicating the presence of extreme values.

## 6. Target Variable

The target variable for refund-risk prediction is `refund_requested`.

- Total orders: 4,000
- Mean refund target: 0.10675
- Refund-requested orders: 427
- Orders without refund requests: 3,573
- Refund request rate: 10.675%

## 7. Conclusion

The raw orders dataset contained duplicate records and missing values in two columns. After cleaning, the dataset contains 4,000 unique orders with no missing values.

The original raw dataset has been preserved, and the cleaned dataset is stored separately at:

`data/processed/orders_clean.csv`

The cleaned dataset is ready for exploratory data analysis and feature engineering.
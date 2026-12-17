# Exploratory Data Analysis (EDA) Findings

## 1. Introduction

Exploratory Data Analysis (EDA) was performed on the cleaned Swiggy orders dataset containing 4,000 unique orders and 22 columns.

The target variable is `refund_requested`, which indicates whether a customer requested a refund.

## 2. Five-Number Summary

The following table presents the minimum, first quartile, median, third quartile and maximum values for selected numerical variables.

| Feature | Min | Q1 | Median | Q3 | Max |
|---|---:|---:|---:|---:|---:|
| Order hour | 10 | 14 | 18 | 20 | 23 |
| Items count | 1 | 2 | 3 | 5 | 9 |
| Order value (INR) | 95 | 245 | 311 | 429 | 8874 |
| Delivery distance (km) | 0.4 | 2.4 | 3.7 | 5.4 | 14 |
| Promised ETA (min) | 15 | 29 | 35 | 42 | 80 |
| Actual delivery (min) | 13 | 39 | 49 | 59 | 290 |
| Restaurant rating | 2.5 | 3.8 | 4.1 | 4.4 | 5.0 |
| Customer age | 18 | 29 | 41 | 52 | 65 |
| Customer tenure (days) | 3 | 416 | 588 | 755 | 1309 |
| Orders in last 90 days | 1 | 5 | 13 | 15 | 22 |
| Average order value (INR) | 156 | 262 | 299 | 355 | 963 |

## 3. Skewness Analysis

| Feature | Skewness |
|---|---:|
| Order hour | -0.397 |
| Items count | 0.592 |
| Order value | 12.594 |
| Delivery distance | 1.065 |
| Promised ETA | 0.908 |
| Actual delivery time | 2.599 |
| Restaurant rating | -0.144 |
| Customer age | -0.011 |
| Customer tenure | -0.268 |
| Orders in last 90 days | -0.257 |
| Average order value | 1.609 |

Order value has very high positive skewness (12.594), indicating a long right tail caused by unusually expensive orders.

Actual delivery time also has positive skewness (2.599), indicating some orders take considerably longer than typical delivery times.

Customer age and restaurant rating are comparatively less skewed.

## 4. IQR Outlier Analysis

The Interquartile Range method was used to identify potential outliers.

| Feature | Outlier Count |
|---|---:|
| Order hour | 0 |
| Items count | 0 |
| Order value | 410 |
| Delivery distance | 105 |
| Promised ETA | 81 |
| Actual delivery time | 105 |
| Restaurant rating | 23 |
| Customer age | 0 |
| Customer tenure | 12 |
| Orders in last 90 days | 0 |
| Average order value | 720 |

Order value and average order value contain substantial numbers of IQR outliers.

These observations were retained because extreme values may represent genuine customer behaviour and can be useful for refund-risk prediction.

## 5. Correlation with Refund Requests

The Pearson correlation between numerical variables and `refund_requested` was calculated.

| Feature | Correlation |
|---|---:|
| Actual delivery time | 0.332 |
| Restaurant rating | -0.120 |
| Order hour | 0.078 |
| Items count | 0.050 |
| Average order value | 0.037 |
| Orders in last 90 days | -0.036 |
| Customer tenure | -0.018 |
| Delivery distance | 0.016 |
| Promised ETA | 0.014 |
| Customer age | -0.007 |
| Order value | 0.003 |

Actual delivery time has the strongest positive correlation with refund requests.

Restaurant rating has a negative correlation, suggesting that lower ratings are associated with a higher likelihood of refund requests.

Correlation does not establish causation.

## 6. Refund Rate by City Tier

| City Tier | Orders | Refunds | Refund Rate |
|---|---:|---:|---:|
| Metro | 3,183 | 320 | 10.05% |
| Tier-2 | 817 | 107 | 13.10% |

Tier-2 cities have a higher observed refund rate than Metro cities.

## 7. Refund Rate by Payment Mode

| Payment Mode | Orders | Refunds | Refund Rate |
|---|---:|---:|---:|
| Card | 743 | 80 | 10.77% |
| Cash on Delivery | 694 | 84 | 12.10% |
| UPI | 2,157 | 217 | 10.06% |
| Wallet | 406 | 46 | 11.33% |

Cash on Delivery has the highest observed refund rate at 12.10%, followed by Wallet at 11.33%.

UPI has the lowest observed refund rate at 10.06%.

## 8. Refund Rate by Weather

| Weather | Orders | Refunds | Refund Rate |
|---|---:|---:|---:|
| Clear | 3,230 | 314 | 9.72% |
| Rain | 770 | 113 | 14.68% |

Orders during rainy weather have a higher refund rate than orders during clear weather.

This may be associated with delivery delays or operational challenges during rainy conditions. Further analysis would be required to establish the reason.

## 9. Key EDA Findings

1. Actual delivery time has the strongest numerical correlation with refund requests.
2. Lower restaurant ratings are associated with a higher refund rate.
3. Tier-2 cities have a higher observed refund rate than Metro cities.
4. Cash on Delivery has the highest refund rate among payment modes.
5. Rainy weather is associated with a higher refund rate.
6. Order value and average order value contain substantial IQR outliers.

## 10. Conclusion

The EDA findings indicate that delivery experience, restaurant ratings, city tier, payment mode and weather may provide useful information for refund-risk prediction.

These observations will guide feature selection and model development in the next stage of the project.
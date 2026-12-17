# Modelling Report – Swiggy Care Copilot

## 1. Objective

The objective of this modelling task is to predict whether a food delivery order is likely to result in a refund request.

The project compares three machine learning algorithms:

- Logistic Regression
- Random Forest
- XGBoost

The primary evaluation metric is F1-score because the refund class is relatively small compared with the non-refund class.

## 2. Dataset and Train-Test Split

The cleaned and feature-engineered dataset was used for modelling.

| Description | Value |
|---|---:|
| Total cleaned orders | 4,000 |
| Training records | 3,200 |
| Testing records | 800 |
| Refund class (training) | 342 |
| Non-refund class (training) | 2,858 |
| Refund class (testing) | 85 |
| Non-refund class (testing) | 715 |

The dataset was split using:

- Test size: 20%
- Random state: 42
- Stratification: Enabled

Stratification preserves the approximate class distribution in both training and testing datasets.

## 3. Baseline Model

An always-no-refund baseline was created. This model predicts that every order will not result in a refund.

| Metric | Result |
|---|---:|
| Accuracy | 89.38% |
| Recall | 0% |

Although the baseline achieves relatively high accuracy, it fails to identify any refund cases. This demonstrates why accuracy alone is not sufficient for this classification problem.

## 4. Model Comparison

Three classification algorithms were trained and evaluated.

| Model | CV Mean F1 | Test Accuracy | Test Precision | Test Recall | Test F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.2648 | 0.9137 | 0.9000 | 0.2118 | 0.3429 | 0.7859 |
| Random Forest | 0.2450 | 0.9113 | 0.9375 | 0.1765 | 0.2970 | 0.7331 |
| XGBoost | 0.2817 | 0.9100 | 0.7600 | 0.2235 | 0.3455 | 0.7520 |

Five-fold Stratified Cross-Validation was performed using the training dataset.

### Observations

- XGBoost achieved the highest mean cross-validation F1-score among the three initial models.
- XGBoost also achieved the highest test F1-score among the initial models.
- Logistic Regression achieved the highest ROC-AUC.
- Random Forest achieved high precision but comparatively low recall.
- All three models performed better than the always-no-refund baseline in identifying refund cases.

## 5. Hyperparameter Tuning

### Random Forest – GridSearchCV

GridSearchCV was performed using three hyperparameters, with three values each.

Parameters tested:

- `n_estimators`: 100, 200, 300
- `max_depth`: None, 10, 20
- `min_samples_split`: 2, 5, 10

Best parameters:

```python
{
    "model__max_depth": 20,
    "model__min_samples_split": 2,
    "model__n_estimators": 100
}
```

Best cross-validation F1-score: **0.2497**

Random Forest OOB score: **0.9059**

### XGBoost – RandomizedSearchCV

RandomizedSearchCV was performed with 10 parameter combinations.

Best parameters:

```python
{
    "model__subsample": 0.8,
    "model__n_estimators": 200,
    "model__max_depth": 4,
    "model__learning_rate": 0.03
}
```

Best cross-validation F1-score: **0.2780**

### Champion Model

The tuned XGBoost model was selected as the champion based on its cross-validation F1-score among the candidate models.

The champion model was saved as:

`models/model_v2.pkl`

The tuned model is used by the prediction module.

## 6. Customer Segmentation

K-Means clustering was performed using the following customer attributes:

- Orders in the last 90 days
- Average order value
- Customer tenure in days

Features were standardized before clustering.

Different cluster counts from K=2 to K=6 were evaluated.

| K | Inertia | Silhouette Score |
|---|---:|---:|
| 2 | 1473.6338 | 0.5337 |
| 3 | 465.9061 | 0.7000 |
| 4 | 362.4479 | 0.5825 |
| 5 | 305.3022 | 0.5770 |
| 6 | 260.3569 | 0.4918 |

K=3 was selected because it achieved the highest silhouette score.

### Customer Segment Profiles

| Segment | Orders Last 90 Days | Average Order Value | Customer Tenure |
|---|---:|---:|---:|
| New / Low Engagement Customers | 2.22 | ₹325.95 | 60.99 days |
| Frequent Customers | 14.00 | ₹278.58 | 704.57 days |
| High-Value Customers | 5.12 | ₹740.00 | 510.99 days |

The segmentation results were saved in:

- `data/processed/customer_segments.csv`
- `data/processed/orders_model.csv`
- `models/segmenter.pkl`

## 7. Cost-Based Threshold Selection

The default classification threshold of 0.50 may not be suitable because missing a genuine refund-risk order can be more expensive than incorrectly flagging an order.

The following costs were defined:

- False Positive (FP): ₹15
- False Negative (FN): ₹120

Total cost:

`Total Cost = (FP × 15) + (FN × 120)`

The following threshold comparison was performed using the tuned XGBoost model.

| Threshold | False Positives | False Negatives | Total Cost |
|---|---:|---:|---:|
| 0.20 | 69 | 46 | ₹6,555 |
| 0.30 | 24 | 57 | ₹7,200 |
| 0.40 | 11 | 60 | ₹7,365 |
| 0.50 | 4 | 66 | ₹7,980 |

The lowest cost was observed at a threshold of **0.20**.

Therefore, the prediction module currently uses:

```python
RISK_THRESHOLD = 0.20
```

Note: This initial threshold comparison used the held-out test set. For a final unbiased performance estimate, threshold selection should be repeated using validation data or training cross-validation, with the test set kept untouched.

## 8. Random Forest Feature Importance

Random Forest impurity-based feature importance was calculated.

### Top 10 Features

| Feature | Importance |
|---|---:|
| delay_ratio | 0.103368 |
| delay_min | 0.098582 |
| actual_delivery_min | 0.082487 |
| order_value_inr | 0.050919 |
| value_per_item | 0.050104 |
| avg_order_value_inr | 0.048852 |
| delivery_distance_km | 0.048588 |
| restaurant_rating | 0.047301 |
| promised_eta_min | 0.043839 |
| customer_tenure_days | 0.043713 |

Delivery delay-related variables are among the strongest predictors according to the Random Forest model.

## 9. Permutation Importance

Permutation importance was calculated on the test dataset using F1-score and 10 repetitions.

### Top 10 Features

| Feature | Mean F1 Importance | Standard Deviation |
|---|---:|---:|
| delay_min | 0.060598 | 0.012020 |
| actual_delivery_min | 0.054436 | 0.005353 |
| delay_ratio | 0.021513 | 0.011817 |
| order_dayofweek | 0.001456 | 0.001456 |
| customer_age | 0.000874 | 0.001334 |
| delivery_distance_km | 0.000582 | 0.001165 |
| membership_level_code | 0.000291 | 0.000874 |
| segment_name | 0.000000 | 0.000000 |
| segment | 0.000000 | 0.000000 |
| payment_Card | 0.000000 | 0.000000 |

Both feature importance methods identify delivery delays as important predictors.

## 10. Logistic Regression: L1 vs L2 Regularization

L1 and L2 regularization were compared using the same training split.

| Metric | L1 | L2 |
|---|---:|---:|
| Total coefficients | 55 | 55 |
| Zero coefficients | 17 | 0 |
| Non-zero coefficients | 38 | 55 |

### Observations

- L1 regularization reduced 17 coefficients to zero.
- L2 regularization retained all 55 coefficients.
- L1 can perform feature selection by eliminating less useful coefficients.
- L2 reduces coefficient magnitudes without generally eliminating features.

## 11. Fairness Evaluation: Metro vs Tier-2

The tuned champion model was evaluated separately for Metro and Tier-2 orders.

| Metric | Metro | Tier-2 |
|---|---:|---:|
| Total Orders | 634 | 166 |
| Actual Refunds | 67 | 18 |
| Predicted Refunds | 18 | 5 |
| Accuracy | 91.64% | 89.76% |
| Precision | 88.89% | 60.00% |
| Recall | 23.88% | 16.67% |
| F1-score | 0.3765 | 0.2609 |

### Confusion Matrices

Metro:

```text
[[565, 2],
 [ 51,16]]
```

Tier-2:

```text
[[146, 2],
 [ 15, 3]]
```

### Fairness Observations

- The model achieved better precision, recall and F1-score for Metro orders.
- Tier-2 recall was lower, meaning fewer actual refund cases were identified.
- The Tier-2 test group contained only 18 actual refund cases.
- The small sample size limits the reliability of the comparison.

Further evaluation with more representative data is required before drawing conclusions about potential fairness differences.

## 12. Model Artifacts

The following model files are maintained:

| File | Description |
|---|---|
| `models/segmenter.pkl` | Trained customer segmentation model and scaler |
| `models/model_v1.pkl` | Initial untuned Random Forest model |
| `models/model_v2.pkl` | Tuned XGBoost champion model |

The champion model is loaded by `src/predict.py` for refund-risk predictions.

## 13. Conclusion

The modelling experiments demonstrate that delivery delay-related variables are important predictors of refund risk.

XGBoost achieved the best initial cross-validation and test F1-scores among the three baseline algorithms. Hyperparameter tuning was performed, and the tuned XGBoost model was selected as the champion based on its cross-validation F1-score.

The cost-based threshold comparison identified 0.20 as the lowest-cost threshold in the initial test-set analysis.

Customer segmentation, feature importance, regularization comparison and city-wise evaluation provide additional insights for understanding model behaviour.

The model should be treated as a decision-support tool rather than an automatic refund approval or rejection system. Further validation, monitoring and fairness testing are recommended before real-world use.


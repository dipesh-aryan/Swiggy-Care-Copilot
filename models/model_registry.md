# Model Registry – Swiggy Care Copilot

This document tracks the trained machine learning models used in the project.

## 1. Model Inventory

| Model File | Algorithm | Purpose | Status |
|---|---|---|---|
| `model_v1.pkl` | XGBoost (untuned) | Initial refund-risk baseline | Available |
| `model_v2.pkl` | XGBoost (tuned) | Champion refund-risk model | Active |
| `random_forest_v1.pkl` | Random Forest | Feature importance and comparison | Available |
| `segmenter.pkl` | K-Means | Customer segmentation | Active |

## 2. Model v1 – Initial Baseline

- Algorithm: XGBoost Classifier
- Training data: 3,200 orders
- Test data: 800 orders
- Random state: 42
- Number of estimators: 200
- Maximum depth: 4
- Learning rate: 0.05
- Initial test F1-score: 0.3455
- File: `models/model_v1.pkl`

## 3. Model v2 – Champion Model

- Algorithm: Tuned XGBoost Classifier
- Hyperparameter tuning: RandomizedSearchCV
- Number of parameter combinations: 10
- Cross-validation: 5-fold Stratified CV
- Best parameters:
  - Number of estimators: 200
  - Maximum depth: 4
  - Learning rate: 0.03
  - Subsample: 0.8
- Best cross-validation F1-score: 0.2780
- Risk threshold: 0.20
- File: `models/model_v2.pkl`

## 4. Random Forest Model

- Algorithm: Random Forest Classifier
- Number of estimators: 200
- Random state: 42
- Out-of-bag score: 0.9059
- Purpose: Model comparison and feature importance analysis
- File: `models/random_forest_v1.pkl`

## 5. Customer Segmentation Model

- Algorithm: K-Means
- Selected clusters: 3
- Random state: 42
- Best silhouette score: 0.7000
- Features:
  - Orders in the last 90 days
  - Average order value
  - Customer tenure
- File: `models/segmenter.pkl`

## 6. Reproducibility

All models use synthetic project data generated with a fixed random seed.

The training and evaluation split uses random state 42 with stratification.

Model files are serialized using Joblib.

## 7. Current Model Usage

The prediction module `src/predict.py` loads:

`models/model_v2.pkl`

The segmentation model is stored separately and used by the customer segmentation workflow.

## 8. Future Model Governance

Before replacing the active champion model:

1. Train and evaluate the candidate model.
2. Compare its F1-score, precision, recall and ROC-AUC.
3. Review false-positive and false-negative costs.
4. Perform city-wise fairness evaluation.
5. Validate the model on an independent dataset.
6. Update the registry and model version.

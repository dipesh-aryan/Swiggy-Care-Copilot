
import os
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score,
    GridSearchCV,
    RandomizedSearchCV
)
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)
from sklearn.inspection import permutation_importance
from xgboost import XGBClassifier


RANDOM_STATE = 42
TARGET = "refund_requested"


def prepare_data(df):
    """Separate model features and target."""

    excluded = [
        TARGET,
        "order_id",
        "customer_id",
        "order_date"
    ]

    X = df.drop(columns=excluded, errors="ignore").copy()
    y = df[TARGET].astype(int)

    # Convert boolean columns to integers
    for column in X.select_dtypes(include="bool").columns:
        X[column] = X[column].astype(int)

    return X, y


def build_preprocessor(X, scale_numeric=False):
    """Build preprocessing without fitting on test data."""

    numeric_columns = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_columns = X.select_dtypes(
        include=["object", "category"]
    ).columns.tolist()

    numeric_steps = [
        ("imputer", SimpleImputer(strategy="median"))
    ]

    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))

    numeric_pipeline = Pipeline(numeric_steps)

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        (
            "onehot",
            OneHotEncoder(handle_unknown="ignore")
        )
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_columns),
        ("categorical", categorical_pipeline, categorical_columns)
    ])

    return preprocessor


def evaluate_model(name, model, X_test, y_test):
    """Print and return test performance metrics."""

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    results = {
        "model": name,
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "f1": f1_score(
            y_test, predictions, zero_division=0
        ),
        "roc_auc": roc_auc_score(y_test, probabilities)
    }

    print(f"\n--- {name} ---")
    for metric, value in results.items():
        if metric != "model":
            print(f"{metric}: {value:.4f}")

    print("\nConfusion matrix:")
    print(confusion_matrix(y_test, predictions))

    return results


def train_models(df):
    """Train, compare and tune refund-risk prediction models."""

    os.makedirs("models", exist_ok=True)

    X, y = prepare_data(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y
    )

    print("Training rows:", len(X_train))
    print("Testing rows:", len(X_test))

    print("\nTraining class counts:")
    print(y_train.value_counts().sort_index())

    print("\nTesting class counts:")
    print(y_test.value_counts().sort_index())

    # Always predict no refund: baseline
    baseline_predictions = np.zeros(len(y_test), dtype=int)

    print("\n--- Always-No-Refund Baseline ---")
    print(
        "Accuracy:",
        round(accuracy_score(y_test, baseline_predictions), 4)
    )
    print(
        "Recall:",
        round(
            recall_score(
                y_test, baseline_predictions, zero_division=0
            ),
            4
        )
    )

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    # Build the three model pipelines
    logistic_pipeline = Pipeline([
        ("preprocessor", build_preprocessor(X_train, True)),
        (
            "model",
            LogisticRegression(
                max_iter=2000,
                random_state=RANDOM_STATE
            )
        )
    ])

    rf_pipeline = Pipeline([
        ("preprocessor", build_preprocessor(X_train)),
        (
            "model",
            RandomForestClassifier(
                n_estimators=200,
                random_state=RANDOM_STATE,
                oob_score=True,
                bootstrap=True,
                n_jobs=-1
            )
        )
    ])

    xgb_pipeline = Pipeline([
        ("preprocessor", build_preprocessor(X_train)),
        (
            "model",
            XGBClassifier(
                n_estimators=200,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.9,
                colsample_bytree=0.9,
                eval_metric="logloss",
                random_state=RANDOM_STATE,
                n_jobs=-1
            )
        )
    ])

    models = {
        "Logistic Regression": logistic_pipeline,
        "Random Forest": rf_pipeline,
        "XGBoost": xgb_pipeline
    }

    cv_results = []
    test_results = []

    for name, model in models.items():
        print(f"\nTraining {name}...")

        scores = cross_val_score(
            model,
            X_train,
            y_train,
            cv=cv,
            scoring="f1",
            n_jobs=1
        )

        print("5-fold CV F1 scores:", scores.round(4))
        print("Mean CV F1:", round(scores.mean(), 4))

        model.fit(X_train, y_train)

        cv_results.append({
            "model": name,
            "mean_cv_f1": scores.mean(),
            "std_cv_f1": scores.std()
        })

        test_results.append(
            evaluate_model(name, model, X_test, y_test)
        )

        # Save untuned baseline models
        if name == "Random Forest":
            joblib.dump(model, "models/model_v1.pkl")

        if name == "Random Forest":
            print(
                "Random Forest OOB score:",
                round(model.named_steps["model"].oob_score_, 4)
            )

    print("\n--- Random Forest Grid Search ---")

    rf_search_pipeline = Pipeline([
        ("preprocessor", build_preprocessor(X_train)),
        (
            "model",
            RandomForestClassifier(
                random_state=RANDOM_STATE,
                oob_score=True,
                bootstrap=True,
                n_jobs=-1
            )
        )
    ])

    rf_parameters = {
        "model__n_estimators": [100, 200, 300],
        "model__max_depth": [None, 10, 20],
        "model__min_samples_split": [2, 5, 10]
    }

    rf_search = GridSearchCV(
        rf_search_pipeline,
        rf_parameters,
        cv=cv,
        scoring="f1",
        n_jobs=-1,
        verbose=1
    )

    rf_search.fit(X_train, y_train)

    print("Best RF parameters:", rf_search.best_params_)
    print("Best RF CV F1:", round(rf_search.best_score_, 4))

    print("\n--- XGBoost Randomized Search ---")

    xgb_search_pipeline = Pipeline([
        ("preprocessor", build_preprocessor(X_train)),
        (
            "model",
            XGBClassifier(
                eval_metric="logloss",
                random_state=RANDOM_STATE,
                n_jobs=-1
            )
        )
    ])

    xgb_parameters = {
        "model__n_estimators": [100, 200, 300],
        "model__max_depth": [3, 4, 5],
        "model__learning_rate": [0.03, 0.05, 0.1],
        "model__subsample": [0.8, 0.9, 1.0]
    }

    xgb_search = RandomizedSearchCV(
        xgb_search_pipeline,
        xgb_parameters,
        n_iter=10,
        cv=cv,
        scoring="f1",
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=1
    )

    xgb_search.fit(X_train, y_train)

    print("Best XGBoost parameters:", xgb_search.best_params_)
    print("Best XGBoost CV F1:", round(xgb_search.best_score_, 4))

    # Compare tuned candidates using training CV scores
    candidates = {
        "Logistic Regression": models["Logistic Regression"],
        "Random Forest": rf_search.best_estimator_,
        "XGBoost": xgb_search.best_estimator_
    }

    candidate_scores = {}

    for name, model in candidates.items():
        if name == "Random Forest":
            score = rf_search.best_score_
        elif name == "XGBoost":
            score = xgb_search.best_score_
        else:
            score = cv_results[0]["mean_cv_f1"]

        candidate_scores[name] = score

    champion_name = max(
        candidate_scores,
        key=candidate_scores.get
    )

    champion = candidates[champion_name]

    joblib.dump(champion, "models/model_v2.pkl")

    print("\nChampion model:", champion_name)
    print("Champion CV F1:", round(
        candidate_scores[champion_name], 4
    ))

    return {
        "models": models,
        "cv_results": pd.DataFrame(cv_results),
        "test_results": pd.DataFrame(test_results),
        "champion_name": champion_name,
        "champion": champion,
        "X_test": X_test,
        "y_test": y_test
    }

def get_random_forest_importance(model, top_n=10):
    """Return the top features by Random Forest importance."""

    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["model"]

    feature_names = preprocessor.get_feature_names_out()
    importances = classifier.feature_importances_

    importance_df = pd.DataFrame({
        "feature": feature_names,
        "importance": importances
    })

    return importance_df.sort_values(
        "importance",
        ascending=False
    ).head(top_n).reset_index(drop=True)
def get_permutation_importance(model, X_test, y_test, top_n=10):
    """Calculate permutation importance on the test dataset."""

    result = permutation_importance(
        model,
        X_test,
        y_test,
        scoring="f1",
        n_repeats=10,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    importance_df = pd.DataFrame({
        "feature": X_test.columns,
        "importance_mean": result.importances_mean,
        "importance_std": result.importances_std
    })

    return importance_df.sort_values(
        "importance_mean",
        ascending=False
    ).head(top_n).reset_index(drop=True)
def compare_logistic_regularization(X_train, y_train):
    """Compare L1 and L2 Logistic Regression coefficients."""

    results = {}

    for penalty in ["l1", "l2"]:

        pipeline = Pipeline([
            ("preprocessor", build_preprocessor(X_train, True)),
            (
                "model",
                LogisticRegression(
                    penalty=penalty,
                    solver="liblinear",
                    max_iter=2000,
                    random_state=RANDOM_STATE
                )
            )
        ])

        pipeline.fit(X_train, y_train)

        coefficients = pipeline.named_steps["model"].coef_[0]

        results[penalty] = {
            "total_coefficients": len(coefficients),
            "zero_coefficients": int(np.sum(np.isclose(coefficients, 0))),
            "nonzero_coefficients": int(np.sum(~np.isclose(coefficients, 0)))
        }

    return pd.DataFrame(results).T
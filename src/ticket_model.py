
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from src.text import preprocess_text


def train_ticket_classifier():

    # Load ticket dataset
    df = pd.read_csv("data/raw/tickets.csv")

    # Preprocess ticket text
    df["processed_text"] = df["ticket_text"].apply(
        lambda text: " ".join(preprocess_text(text))
    )

    X = df["processed_text"]
    y = df["category"]

    # Stratified train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    # Fit TF-IDF only on training data
    vectorizer = TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2)
    )

    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    # Train Logistic Regression
    model = LogisticRegression(
        max_iter=1000,
        random_state=42
    )

    model.fit(X_train_tfidf, y_train)
    joblib.dump(model, "models/ticket_classifier_v1.pkl")
    joblib.dump(vectorizer, "models/ticket_tfidf_v1.pkl")

    # Predictions
    y_pred = model.predict(X_test_tfidf)

    # Evaluation
    print("\n========== TICKET CLASSIFICATION RESULTS ==========")

    print("\nTraining samples:", len(X_train))
    print("Testing samples:", len(X_test))

    print("\nAccuracy:", round(accuracy_score(y_test, y_pred), 4))
    print("Precision (macro):", round(precision_score(y_test, y_pred, average="macro"), 4))
    print("Recall (macro):", round(recall_score(y_test, y_pred, average="macro"), 4))
    print("F1-score (macro):", round(f1_score(y_test, y_pred, average="macro"), 4))

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    return model, vectorizer


if __name__ == "__main__":
    train_ticket_classifier()

def classify_ticket(ticket_text):
    """Classify a new customer support ticket."""

    model = joblib.load("models/ticket_classifier_v1.pkl")
    vectorizer = joblib.load("models/ticket_tfidf_v1.pkl")

    cleaned_text = " ".join(preprocess_text(ticket_text))

    X = vectorizer.transform([cleaned_text])

    prediction = model.predict(X)[0]

    confidence = max(model.predict_proba(X)[0])

    return {
        "category": prediction,
        "confidence": round(float(confidence), 4)
    }

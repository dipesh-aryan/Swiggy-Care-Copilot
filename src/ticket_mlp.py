
import torch
import torch.nn as nn


class TicketMLP(nn.Module):
    """Neural network for customer ticket classification."""

    def __init__(self, input_dim=384, num_classes=6):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        return self.network(x)

import pandas as pd
import numpy as np

from sentence_transformers import SentenceTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


def prepare_ticket_data():
    """Create sentence embeddings and prepare numeric labels."""

    df = pd.read_csv("data/raw/tickets.csv")

    # Load sentence embedding model
    embedder = SentenceTransformer("all-MiniLM-L6-v2")

    # Generate embeddings from original ticket text
    embeddings = embedder.encode(
        df["ticket_text"].tolist(),
        show_progress_bar=True,
        convert_to_numpy=True
    )

    assert embeddings.shape == (900, 384)

    # Convert categories into integer labels
    encoder = LabelEncoder()
    labels = encoder.fit_transform(df["category"])

    # Stratified 80/20 split
    X_train, X_test, y_train, y_test = train_test_split(
        embeddings,
        labels,
        test_size=0.20,
        random_state=42,
        stratify=labels
    )

    print("Embedding shape:", embeddings.shape)
    print("Training shape:", X_train.shape)
    print("Testing shape:", X_test.shape)
    print("Categories:", list(encoder.classes_))
    print("Number of classes:", len(encoder.classes_))

    return X_train, X_test, y_train, y_test, encoder

def train_ticket_mlp():
    """Train and evaluate the PyTorch ticket classifier."""

    import torch
    import torch.nn as nn
    from torch.utils.data import TensorDataset, DataLoader
    from sklearn.metrics import (
        accuracy_score,
        f1_score,
        classification_report,
        confusion_matrix
    )

    # Prepare data
    X_train, X_test, y_train, y_test, encoder = prepare_ticket_data()

    # Convert NumPy arrays into PyTorch tensors
    X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train, dtype=torch.long)

    X_test_tensor = torch.tensor(X_test, dtype=torch.float32)
    y_test_tensor = torch.tensor(y_test, dtype=torch.long)

    # Create batches
    dataset = TensorDataset(X_train_tensor, y_train_tensor)
    loader = DataLoader(dataset, batch_size=32, shuffle=True)

    # Initialize model
    model = TicketMLP(input_dim=384, num_classes=6)

    # Loss function and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001,
        weight_decay=0.0001
    )

    # Training loop
    epochs = 100

    for epoch in range(epochs):
        model.train()
        total_loss = 0

        for batch_X, batch_y in loader:
            optimizer.zero_grad()

            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        if (epoch + 1) % 10 == 0:
            average_loss = total_loss / len(loader)
            print(
                f"Epoch [{epoch + 1}/{epochs}], "
                f"Loss: {average_loss:.4f}"
            )

    # Evaluation
    model.eval()

    with torch.no_grad():
        outputs = model(X_test_tensor)
        predictions = torch.argmax(outputs, dim=1).numpy()

    y_true = y_test_tensor.numpy()

    print("\n========== PYTORCH MLP RESULTS ==========")
    print("Accuracy:", round(accuracy_score(y_true, predictions), 4))
    print("Macro F1:", round(f1_score(y_true, predictions, average="macro"), 4))

    print("\nClassification Report:")
    print(classification_report(
        y_true,
        predictions,
        target_names=encoder.classes_
    ))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_true, predictions))
    # Save trained model and category information
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "classes": encoder.classes_.tolist(),
            "input_dim": 384
        },
        "models/ticket_mlp_v1.pt"
    )

    print("\nModel saved: models/ticket_mlp_v1.pt")
    return model, encoder

def classify_ticket_mlp(ticket_text):
    """Classify a new ticket using the trained PyTorch MLP."""

    import torch
    from sentence_transformers import SentenceTransformer

    # Load saved model information
    checkpoint = torch.load(
        "models/ticket_mlp_v1.pt",
        map_location="cpu",
        weights_only=True
    )

    classes = checkpoint["classes"]

    # Recreate neural network architecture
    model = TicketMLP(
        input_dim=checkpoint["input_dim"],
        num_classes=len(classes)
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # Generate embedding for new ticket
    embedder = SentenceTransformer("all-MiniLM-L6-v2")

    embedding = embedder.encode(
        [ticket_text],
        convert_to_numpy=True
    )

    # Convert embedding into tensor
    input_tensor = torch.tensor(
        embedding,
        dtype=torch.float32
    )

    # Predict category
    with torch.no_grad():
        output = model(input_tensor)
        probabilities = torch.softmax(output, dim=1)
        predicted_index = torch.argmax(probabilities, dim=1).item()

    return {
        "category": classes[predicted_index],
        "confidence": round(
            probabilities[0][predicted_index].item(), 4
        )
    }

def compare_ticket_models():
    """Compare Logistic Regression and PyTorch MLP on the same test set."""

    import joblib
    import torch
    from sentence_transformers import SentenceTransformer
    from src.text import preprocess_text
    from sklearn.metrics import accuracy_score, f1_score

    # Recreate the same test split
    X_train, X_test, y_train, y_test, encoder = prepare_ticket_data()

    df = pd.read_csv("data/raw/tickets.csv")

    _, test_indices = train_test_split(
        np.arange(len(df)),
        test_size=0.20,
        random_state=42,
        stratify=df["category"]
    )

    test_texts = df.iloc[test_indices]["ticket_text"].tolist()
    actual = df.iloc[test_indices]["category"].tolist()

    # Logistic Regression predictions
    lr_model = joblib.load("models/ticket_classifier_v1.pkl")
    vectorizer = joblib.load("models/ticket_tfidf_v1.pkl")

    processed = [
        " ".join(preprocess_text(text))
        for text in test_texts
    ]

    lr_predictions = lr_model.predict(
        vectorizer.transform(processed)
    )

    # MLP predictions
    checkpoint = torch.load(
        "models/ticket_mlp_v1.pt",
        map_location="cpu",
        weights_only=True
    )

    mlp = TicketMLP(384, len(checkpoint["classes"]))
    mlp.load_state_dict(checkpoint["model_state_dict"])
    mlp.eval()

    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    embeddings = embedder.encode(
        test_texts,
        convert_to_numpy=True
    )

    with torch.no_grad():
        outputs = mlp(torch.tensor(embeddings, dtype=torch.float32))
        mlp_predictions = [
            checkpoint["classes"][i]
            for i in outputs.argmax(dim=1).tolist()
        ]

    # Compare metrics
    print("\n========== MODEL COMPARISON ==========")

    for name, predictions in [
        ("Logistic Regression", lr_predictions),
        ("PyTorch MLP", mlp_predictions)
    ]:
        print("\n", name)
        print("Accuracy:", round(accuracy_score(actual, predictions), 4))
        print("Macro F1:", round(
            f1_score(actual, predictions, average="macro"), 4
        ))

    # Show MLP mistakes
    print("\n========== MLP MISCLASSIFIED TICKETS ==========")

    errors = 0

    for text, expected, predicted in zip(
        test_texts, actual, mlp_predictions
    ):
        if expected != predicted:
            errors += 1
            print("\nTicket:", text)
            print("Expected:", expected)
            print("Predicted:", predicted)

    print("\nTotal MLP errors:", errors)

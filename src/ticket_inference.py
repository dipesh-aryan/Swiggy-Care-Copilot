
from functools import lru_cache
from pathlib import Path

import torch
from sentence_transformers import SentenceTransformer

from src.ticket_mlp import TicketMLP


PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_FILE = PROJECT_ROOT / "models" / "ticket_mlp_v1.pt"

EMBEDDING_MODEL = "all-MiniLM-L6-v2"


@lru_cache(maxsize=1)
def load_ticket_resources():
    """Load the trained classifier and embedding model once."""

    if not MODEL_FILE.exists():
        raise FileNotFoundError(
            f"Ticket model not found: {MODEL_FILE}"
        )

    checkpoint = torch.load(
        MODEL_FILE,
        map_location="cpu",
        weights_only=True
    )

    classes = checkpoint["classes"]

    model = TicketMLP(
        input_dim=checkpoint["input_dim"],
        num_classes=len(classes)
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    embedder = SentenceTransformer(EMBEDDING_MODEL)

    return model, embedder, classes


def classify_ticket(ticket_text):
    """Classify a customer ticket using the trained MLP."""

    if not isinstance(ticket_text, str) or not ticket_text.strip():
        raise ValueError("Ticket text cannot be empty.")

    model, embedder, classes = load_ticket_resources()

    embedding = embedder.encode(
        [ticket_text.strip()],
        convert_to_numpy=True
    )

    input_tensor = torch.tensor(
        embedding,
        dtype=torch.float32
    )

    with torch.no_grad():

        output = model(input_tensor)

        probabilities = torch.softmax(
            output,
            dim=1
        )

        predicted_index = torch.argmax(
            probabilities,
            dim=1
        ).item()

    return {
        "category": classes[predicted_index],
        "confidence": round(
            float(probabilities[0][predicted_index]),
            4
        )
    }

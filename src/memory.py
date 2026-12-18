
import re
import numpy as np

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

MAX_CONTEXT_TOKENS = 150
MAX_RECALL = 2

# Load the embedding model once.
embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)


# --------------------------------------------------
# MEMORY CLASS
# --------------------------------------------------

class Memory:
    """
    Store conversation history, key facts and vector memories.

    Memory has three components:
    1. Conversation buffer
    2. Customer key facts
    3. Long-term vector memory
    """

    def __init__(self):
        self.buffer = []
        self.key_facts = {}
        self.vector_memories = []

    # --------------------------------------------------
    # 1. EXTRACT KEY FACTS
    # --------------------------------------------------

    def extract_key_facts(self, text):
        if not isinstance(text, str):
            return

        # Customer name
        name_match = re.search(
            r"\b(?:my name is|i am|i'm)\s+([A-Z][a-z]+)\b",
            text,
            re.IGNORECASE
        )

        if name_match:
            self.key_facts["customer_name"] = name_match.group(1)

        # Customer city
        city_match = re.search(
            r"\b(?:i am from|i'm from|i live in|based in|from)\s+"
            r"([A-Z][a-z]+(?:[\s-][A-Z][a-z]+)*)",
            text,
            re.IGNORECASE
        )

        if city_match:
            self.key_facts["customer_city"] = city_match.group(1)

        # Last valid-format order ID mentioned
        order_match = re.search(
            r"\bORD\d{6}\b",
            text,
            re.IGNORECASE
        )

        if order_match:
            self.key_facts["last_order_id"] = (
                order_match.group(0).upper()
            )

    # --------------------------------------------------
    # 2. ADD A MESSAGE
    # --------------------------------------------------

    def add_message(self, role, text):
        if not isinstance(text, str):
            return

        # The assignment specifies user or AI.
        # Accept assistant as an alias for AI.
        if role == "assistant":
            role = "AI"

        if role not in ("user", "AI"):
            raise ValueError("Role must be 'user' or 'AI'.")

        message = {
            "role": role,
            "text": text
        }

        self.buffer.append(message)

        if role == "user":
            self.extract_key_facts(text)

            # Embed every user turn for long-term recall.
            embedding = embedding_model.encode(
                text,
                convert_to_numpy=True
            )

            user_turn_number = sum(
                1 for item in self.buffer
                if item["role"] == "user"
            )

            self.vector_memories.append({
                "text": text,
                "embedding": embedding,
                "turn_number": user_turn_number
            })

    # --------------------------------------------------
    # 3. GET KEY FACTS
    # --------------------------------------------------

    def get_key_facts(self):
        return self.key_facts.copy()

    # --------------------------------------------------
    # 4. VECTOR MEMORY RECALL
    # --------------------------------------------------

    def recall(self, query, k=MAX_RECALL):
        if not self.vector_memories:
            return []

        if not isinstance(query, str) or not query.strip():
            return []

        if k <= 0:
            return []

        query_embedding = embedding_model.encode(
            query,
            convert_to_numpy=True
        )

        memory_embeddings = np.array([
            item["embedding"]
            for item in self.vector_memories
        ])

        scores = cosine_similarity(
            query_embedding.reshape(1, -1),
            memory_embeddings
        )[0]

        ranked_indices = np.argsort(scores)[::-1][:k]

        recalled = []

        for index in ranked_indices:
            item = self.vector_memories[index]

            recalled.append({
                "text": item["text"],
                "turn_number": item["turn_number"],
                "similarity": round(
                    float(scores[index]), 4
                )
            })

        return recalled

    # --------------------------------------------------
    # 5. APPROXIMATE TOKEN COUNT
    # --------------------------------------------------

    @staticmethod
    def count_tokens(messages):
        """
        Approximate token count using whitespace-separated words.
        """
        return sum(
            len(item.get("text", "").split())
            for item in messages
        )

    # --------------------------------------------------
    # 6. HISTORY FOR PROMPT
    # --------------------------------------------------

    def history_for_prompt(self):
        """
        Return the most recent complete messages that fit
        within MAX_CONTEXT_TOKENS.

        Older messages are excluded from the prompt view,
        but remain stored in the original buffer and
        vector memory.
        """

        selected = []
        token_count = 0

        for message in reversed(self.buffer):
            message_tokens = len(
                message.get("text", "").split()
            )

            if token_count + message_tokens > MAX_CONTEXT_TOKENS:
                break

            selected.append(message.copy())
            token_count += message_tokens

        # Restore chronological order.
        selected.reverse()

        return selected

    # --------------------------------------------------
    # 7. BACKWARD-COMPATIBLE METHOD
    # --------------------------------------------------

    def get_context_history(self):
        """
        Compatibility alias for the existing agent code.
        """
        return self.history_for_prompt()

    # --------------------------------------------------
    # 8. MEMORY STATISTICS
    # --------------------------------------------------

    def get_memory_stats(self):
        context_history = self.history_for_prompt()

        return {
            "total_messages": len(self.buffer),
            "total_user_memories": len(self.vector_memories),
            "messages_in_context": len(context_history),
            "context_token_count": self.count_tokens(
                context_history
            ),
            "dropped_messages": (
                len(self.buffer) - len(context_history)
            )
        }


# Compatibility with the existing src/agent.py import.
ConversationMemory = Memory

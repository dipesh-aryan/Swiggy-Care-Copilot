
import re
import json
import numpy as np

from pathlib import Path
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

POLICY_FILE = PROJECT_ROOT / "data" / "raw" / "policies.md"

CHUNK_STORE = PROJECT_ROOT / "data" / "processed" / "policy_chunks.json"

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)


# --------------------------------------------------
# 2. TEXT MATCHING HELPER
# --------------------------------------------------

def has_any_phrase(query, phrases):
    """
    Match complete words or phrases instead of substrings.

    Example:
    'cod' matches 'COD' but not 'code'.
    'late' matches 'late' but not 'escalate'.
    """

    query = query.lower()

    for phrase in phrases:

        pattern = (
            r"(?<!\w)"
            + re.escape(phrase.lower())
            + r"(?!\w)"
        )

        if re.search(pattern, query):
            return True

    return False


# --------------------------------------------------
# 3. EXTRACT POLICY SECTIONS
# --------------------------------------------------

def extract_policy_sections():
    """Extract policy sections with IDs P01 to P12."""

    policy_text = POLICY_FILE.read_text(encoding="utf-8")

    pattern = r"(?m)^#{1,6}\s*(P\d{2})\s*[-:]\s*(.*)$"

    matches = list(re.finditer(pattern, policy_text))

    sections = []

    for i, match in enumerate(matches):

        section_id = match.group(1)
        title = match.group(2).strip()

        start = match.end()

        end = (
            matches[i + 1].start()
            if i + 1 < len(matches)
            else len(policy_text)
        )

        content = policy_text[start:end].strip()

        sections.append({
            "policy_id": section_id,
            "title": title,
            "text": content
        })

    return sections


# --------------------------------------------------
# 4. FIXED-SIZE CHUNKING
# --------------------------------------------------

def create_fixed_chunks(text, chunk_size=200):
    """Split text into fixed-size chunks and track positions."""

    chunks = []

    for start in range(0, len(text), chunk_size):

        end = min(start + chunk_size, len(text))

        chunks.append({
            "chunk_id": f"FIXED_{len(chunks) + 1:02d}",
            "text": text[start:end],
            "start": start,
            "end": end
        })

    return chunks


# --------------------------------------------------
# 5. FIXED-SIZE CHUNK EMBEDDINGS
# --------------------------------------------------

def create_fixed_chunk_embeddings():
    """Create embeddings for all fixed-size policy chunks."""

    text = POLICY_FILE.read_text(encoding="utf-8")

    chunks = create_fixed_chunks(text)

    texts = [chunk["text"] for chunk in chunks]

    embeddings = embedding_model.encode(
        texts,
        convert_to_numpy=True,
        show_progress_bar=True
    )

    assert embeddings.shape == (len(chunks), 384), (
        f"Unexpected embedding shape: {embeddings.shape}"
    )

    for i, chunk in enumerate(chunks):
        chunk["embedding"] = embeddings[i].tolist()

    return chunks


# --------------------------------------------------
# 6. SECTION-BASED CHUNK EMBEDDINGS
# --------------------------------------------------

def create_section_chunks():
    """Create embeddings for all 12 policy sections."""

    sections = extract_policy_sections()

    assert len(sections) == 12, (
        f"Expected 12 policy sections, found {len(sections)}"
    )

    texts = [section["text"] for section in sections]

    embeddings = embedding_model.encode(
        texts,
        convert_to_numpy=True,
        show_progress_bar=True
    )

    assert embeddings.shape == (12, 384), (
        f"Unexpected embedding shape: {embeddings.shape}"
    )

    chunks = []

    for i, section in enumerate(sections):

        chunks.append({
            "chunk_id": section["policy_id"],
            "title": section["title"],
            "text": section["text"],
            "embedding": embeddings[i].tolist()
        })

    return chunks


# --------------------------------------------------
# 7. SAVE SECTION CHUNKS
# --------------------------------------------------

def save_section_chunks():
    """Save policy chunks and embeddings to a JSON file."""

    chunks = create_section_chunks()

    CHUNK_STORE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(CHUNK_STORE, "w", encoding="utf-8") as file:

        json.dump(
            chunks,
            file,
            indent=2
        )

    print(f"Saved {len(chunks)} policy chunks to:")
    print(CHUNK_STORE)


# --------------------------------------------------
# 8. LOAD SECTION CHUNKS
# --------------------------------------------------

def load_section_chunks():
    """Load saved policy chunks from JSON."""

    with open(CHUNK_STORE, "r", encoding="utf-8") as file:
        return json.load(file)


# --------------------------------------------------
# 9. COSINE SIMILARITY
# --------------------------------------------------

def cosine_sim(vector_a, vector_b):
    """Calculate cosine similarity between two vectors."""

    vector_a = np.array(vector_a)
    vector_b = np.array(vector_b)

    denominator = (
        np.linalg.norm(vector_a) *
        np.linalg.norm(vector_b)
    )

    if denominator == 0:
        return 0.0

    similarity = np.dot(vector_a, vector_b) / denominator

    return float(similarity)


# --------------------------------------------------
# 10. COMPARE COSINE IMPLEMENTATIONS
# --------------------------------------------------

def compare_cosine_implementations():
    """Compare manual cosine similarity with Scikit-learn."""

    chunks = load_section_chunks()

    embeddings = np.array([
        chunk["embedding"] for chunk in chunks
    ])

    differences = []

    for i in range(len(embeddings)):

        for j in range(i + 1, len(embeddings)):

            manual_score = cosine_sim(
                embeddings[i],
                embeddings[j]
            )

            sklearn_score = cosine_similarity(
                embeddings[i].reshape(1, -1),
                embeddings[j].reshape(1, -1)
            )[0][0]

            differences.append(
                abs(manual_score - sklearn_score)
            )

    print("Pairs compared:", len(differences))
    print("Largest difference:", max(differences))
    print("Average difference:", np.mean(differences))


# --------------------------------------------------
# 11. QUERY EXPANSION
# --------------------------------------------------

def expand_policy_query(query):
    """Expand customer questions with relevant policy terminology."""

    query_lower = query.lower()

    expansions = {

        "late_delivery": [
            "late delivery",
            "delayed order",
            "delivery delay",
            "promised ETA",
            "minutes after ETA",
            "wallet credit",
            "delivery compensation",
            "order arrived late"
        ],

        "failed_payment": [
            "payment failed",
            "amount deducted",
            "money deducted",
            "order not confirmed",
            "automatic reversal",
            "payment refund",
            "refund timeline",
            "transaction reference"
        ],

        "wrong_item": [
            "wrong food item",
            "different food item",
            "incorrect food item",
            "item different from ordered",
            "received different item",
            "wrong item delivered",
            "missing food item",
            "item mismatch",
            "affected item refund",
            "replacement"
        ],

        "escalation": [
            "customer support escalation",
            "unresolved customer complaint",
            "issue not resolved",
            "problem not solved",
            "escalate complaint",
            "raise escalation request",
            "contact customer care",
            "contact support team",
            "complaint escalation process",
            "previous complaint unresolved"
        ]
    }

    expanded_terms = []

    if has_any_phrase(query_lower, [
        "late", "delayed", "delay", "eta",
        "minutes after", "minute after"
    ]):
        expanded_terms.extend(expansions["late_delivery"])

    if has_any_phrase(query_lower, [
        "payment", "deducted", "not confirmed",
        "transaction"
    ]):
        expanded_terms.extend(expansions["failed_payment"])

    if has_any_phrase(query_lower, [
        "wrong", "missing", "incorrect", "different",
        "food item", "item"
    ]):
        expanded_terms.extend(expansions["wrong_item"])

    if has_any_phrase(query_lower, [
        "escalate", "escalation", "unresolved",
        "not resolved", "not solved", "customer support",
        "customer care", "complaint", "support team"
    ]):
        expanded_terms.extend(expansions["escalation"])

    expanded_terms = list(dict.fromkeys(expanded_terms))

    return query + " " + " ".join(expanded_terms)


# --------------------------------------------------
# 12. POLICY INTENT DETECTION
# --------------------------------------------------

def detect_policy_intent(query):
    """
    Identify a clearly expressed policy topic.

    Returns a policy ID when a known intent is detected.
    Returns None when the question is ambiguous.
    """

    q = query.lower()

    # P01: Late delivery
    if (
        has_any_phrase(q, [
            "late", "delayed", "delay", "eta",
            "promised delivery time", "delivery compensation",
            "minutes after", "minute after"
        ])
        or re.search(r"\b\d+\s+minutes?\s+after\b", q)
    ):
        return "P01"

    # P05: Failed payment
    if has_any_phrase(q, [
        "payment failed", "payment deducted",
        "amount deducted", "money deducted",
        "order not confirmed", "transaction failed"
    ]):
        return "P05"

    # P03: Missing or wrong item
    if has_any_phrase(q, [
        "wrong item", "missing item", "incorrect item",
        "different item", "wrong food", "missing food",
        "received a different", "different food item"
    ]):
        return "P03"

    # P04: Food quality
    if has_any_phrase(q, [
        "cold food", "food was cold", "poor quality",
        "food quality", "stale food", "spoiled food"
    ]):
        return "P04"

    # P12: Escalation
    if has_any_phrase(q, [
        "escalate", "escalation", "unresolved",
        "not resolved", "not solved",
        "senior care", "complaint unresolved"
    ]):
        return "P12"

    # P06: Cash on delivery
    if has_any_phrase(q, [
        "cash on delivery", "cod",
        "pay online instead"
    ]):
        return "P06"

    # P07: Cancellation
    if has_any_phrase(q, [
        "cancel order", "cancel my order",
        "order cancellation", "cancellation"
    ]):
        return "P07"

    # P08: Promo codes
    if has_any_phrase(q, [
        "promo code", "coupon", "discount code",
        "promo", "offer code"
    ]):
        return "P08"

    # P09: Account and mobile number
    if has_any_phrase(q, [
        "mobile number", "phone number",
        "registered number", "change my number"
    ]):
        return "P09"

    # P10: App problems
    if has_any_phrase(q, [
        "app crashing", "app crashes", "app crash",
        "app keeps crashing", "app not working"
    ]):
        return "P10"

    # P11: Gold membership
    if has_any_phrase(q, [
        "gold member", "gold membership",
        "membership benefits", "gold benefits"
    ]):
        return "P11"

    # P02: Refund timelines
    if has_any_phrase(q, [
        "refund approved", "refund timeline",
        "when will my refund", "refund reach",
        "refund credited", "refund processing"
    ]):
        return "P02"

    return None


# --------------------------------------------------
# 13. SEMANTIC + INTENT-BASED RETRIEVAL
# --------------------------------------------------

def retrieve_policy(query, top_k=3):
    """
    Retrieve policy sections using semantic similarity
    and policy-intent ranking.
    """

    chunks = load_section_chunks()

    expanded_query = expand_policy_query(query)

    query_embedding = embedding_model.encode(
        [expanded_query],
        convert_to_numpy=True
    )[0]

    detected_intent = detect_policy_intent(query)

    results = []

    for chunk in chunks:

        score = cosine_sim(
            query_embedding,
            chunk["embedding"]
        )

        intent_match = (
            chunk["chunk_id"] == detected_intent
            if detected_intent
            else False
        )

        results.append({
            "chunk_id": chunk["chunk_id"],
            "title": chunk["title"],
            "text": chunk["text"],
            "score": score,
            "intent_match": intent_match
        })

    # Prioritise a clearly detected policy intent.
    # Semantic similarity ranks policies within each group.

    results.sort(
        key=lambda x: (
            x["intent_match"],
            x["score"]
        ),
        reverse=True
    )

    return results[:top_k]


# --------------------------------------------------
# 14. KEYWORD RETRIEVAL BASELINE
# --------------------------------------------------

def retrieve_keyword(query, top_k=3):
    """Retrieve policy sections using simple keyword overlap."""

    chunks = load_section_chunks()

    stop_words = {
        "the", "is", "a", "an", "and", "or", "to",
        "of", "in", "on", "for", "my", "i", "me",
        "was", "were", "how", "much", "can", "will",
        "what", "when", "do", "does", "it", "get"
    }

    query_words = set(
        re.findall(r"\b[a-zA-Z]+\b", query.lower())
    ) - stop_words

    results = []

    for chunk in chunks:

        policy_text = (
            chunk["title"] + " " + chunk["text"]
        ).lower()

        policy_words = set(
            re.findall(r"\b[a-zA-Z]+\b", policy_text)
        )

        matched_words = query_words.intersection(policy_words)

        score = (
            len(matched_words) / len(query_words)
            if query_words else 0
        )

        results.append({
            "chunk_id": chunk["chunk_id"],
            "title": chunk["title"],
            "text": chunk["text"],
            "score": score
        })

    results.sort(
        key=lambda x: x["score"],
        reverse=True
    )

    return results[:top_k]


# --------------------------------------------------
# 15. FIXED-SIZE CHUNK RETRIEVAL
# --------------------------------------------------

def retrieve_fixed(query, top_k=3):
    """Retrieve fixed-size chunks using expanded semantic search."""

    chunks = create_fixed_chunk_embeddings()

    expanded_query = expand_policy_query(query)

    query_embedding = embedding_model.encode(
        [expanded_query],
        convert_to_numpy=True
    )[0]

    results = []

    for chunk in chunks:

        score = cosine_sim(
            query_embedding,
            chunk["embedding"]
        )

        results.append({
            "chunk_id": chunk["chunk_id"],
            "title": chunk["chunk_id"],
            "text": chunk["text"],
            "score": score,
            "start": chunk["start"],
            "end": chunk["end"]
        })

    results.sort(
        key=lambda x: x["score"],
        reverse=True
    )

    return results[:top_k]

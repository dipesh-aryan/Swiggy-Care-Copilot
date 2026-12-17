
import re
import string


def clean_text(text):
    """Clean raw customer support ticket text."""

    text = str(text).lower()

    # Remove URLs
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)

    # Remove mentions and hashtags
    text = re.sub(r"@\w+|#\w+", " ", text)

    # Remove order references such as ORD000266
    text = re.sub(r"\bord\d+\b", " ", text)

    # Remove punctuation
    text = text.translate(
        str.maketrans("", "", string.punctuation)
    )

    # Remove digits
    text = re.sub(r"\d+", " ", text)

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()

    # Tokenize
    tokens = text.split()

    return tokens


def preprocess_text(text):
    """Remove common stopwords and apply simple stemming."""

    tokens = clean_text(text)

    stopwords = {
        "the", "is", "am", "are", "was", "were",
        "a", "an", "and", "or", "but", "to", "of",
        "in", "on", "for", "with", "my", "i", "me",
        "we", "our", "it", "this", "that", "have",
        "has", "had", "be", "been", "being", "do",
        "does", "did", "not", "very", "please"
    }

    filtered_tokens = [
        word for word in tokens
        if word not in stopwords
    ]

    # Simple suffix-based stemming
    stemmed_tokens = []

    for word in filtered_tokens:
        if len(word) > 4 and word.endswith("ing"):
            word = word[:-3]
        elif len(word) > 3 and word.endswith("ed"):
            word = word[:-2]
        elif len(word) > 3 and word.endswith("s"):
            word = word[:-1]

        stemmed_tokens.append(word)

    return stemmed_tokens

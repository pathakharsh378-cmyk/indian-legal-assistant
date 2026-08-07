"""
Text preprocessing pipeline for legal query text.

Design note
-----------
The SAME cleaning function must be used at both training time and inference
time. If they drift apart (e.g. you lemmatize during training but forget to
during inference), the model sees a different input distribution in
production than it saw during training — a classic, hard-to-debug ML bug
called "training/serving skew". Centralizing this logic here prevents that.
"""

import re
import string
from typing import List

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize


def _ensure_nltk_resources() -> None:
    """
    Download required NLTK corpora if not already present.

    Wrapped in try/except so this is safe to call repeatedly (e.g. once per
    Kaggle notebook run) without re-downloading every time.
    """
    resources = {
        "tokenizers/punkt": "punkt",
        "tokenizers/punkt_tab": "punkt_tab",
        "corpora/stopwords": "stopwords",
        "corpora/wordnet": "wordnet",
    }
    for path, name in resources.items():
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(name, quiet=True)


_ensure_nltk_resources()
_LEMMATIZER = WordNetLemmatizer()
_STOPWORDS = set(stopwords.words("english"))


def clean_text(text: str) -> str:
    """
    Lowercase, strip URLs/digits/punctuation, collapse whitespace.

    Parameters
    ----------
    text : str
        Raw input text (e.g. a user's legal query).

    Returns
    -------
    str
        Cleaned text, still in natural sentence form (no tokenization yet).

    Example
    -------
    >>> clean_text("My Neighbor's Dog BIT me!! Call 911???")
    'my neighbors dog bit me call'
    """
    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)          # remove URLs
    text = re.sub(r"\d+", " ", text)                         # remove digits
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text).strip()                 # collapse whitespace
    return text


def tokenize(text: str) -> List[str]:
    """Split cleaned text into word tokens."""
    return word_tokenize(text)


def remove_stopwords(tokens: List[str]) -> List[str]:
    """
    Remove common English stopwords (the, is, at, ...).

    NOTE: Only use this before classical ML models (TF-IDF / BoW). Do NOT
    apply this before feeding text into a transformer (BERT), since
    transformers rely on full sentence structure — stopwords carry syntactic
    signal that self-attention uses.
    """
    return [t for t in tokens if t not in _STOPWORDS]


def lemmatize(tokens: List[str]) -> List[str]:
    """Reduce each token to its dictionary base form (e.g. 'stolen' -> 'steal')."""
    return [_LEMMATIZER.lemmatize(t) for t in tokens]


def preprocess_for_classical_ml(text: str) -> str:
    """
    Full pipeline for classical ML models (LR, NB, RF, XGBoost + TF-IDF):
    clean -> tokenize -> remove stopwords -> lemmatize -> rejoin to string.

    Parameters
    ----------
    text : str
        Raw input text.

    Returns
    -------
    str
        Fully preprocessed text, ready to be passed to a TF-IDF vectorizer.
    """
    cleaned = clean_text(text)
    tokens = tokenize(cleaned)
    tokens = remove_stopwords(tokens)
    tokens = lemmatize(tokens)
    return " ".join(tokens)


def preprocess_for_transformer(text: str) -> str:
    """
    Minimal pipeline for transformer models (BERT / Legal-BERT):
    just clean — the tokenizer that ships with the transformer model handles
    subword tokenization itself, so we must NOT tokenize/lemmatize/strip
    stopwords ourselves.
    """
    return clean_text(text)


if __name__ == "__main__":
    sample = "My Neighbor's Dog BIT me at 3am!! I want to file a complaint."
    print("Original:           ", sample)
    print("Classical ML input: ", preprocess_for_classical_ml(sample))
    print("Transformer input:  ", preprocess_for_transformer(sample))

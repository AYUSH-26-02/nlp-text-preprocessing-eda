"""Text cleaning and tokenization utilities."""
import re
from typing import Iterable, List

# Small built-in list keeps this project runnable without downloading corpora.
# Negations are intentionally not included in this set.
STOP_WORDS = {
    "a", "an", "the", "and", "or", "but", "if", "then", "is", "am", "are",
    "was", "were", "be", "been", "being", "to", "of", "in", "on", "at",
    "for", "from", "with", "by", "as", "it", "its", "this", "that", "these",
    "those", "i", "you", "he", "she", "we", "they", "my", "your", "our",
    "their", "me", "him", "her", "them", "do", "does", "did", "have", "has",
    "had", "can", "could", "would", "should", "will", "just", "very"
}

TOKEN_PATTERN = re.compile(r"[a-z]+(?:'[a-z]+)?", flags=re.IGNORECASE)


def clean_text(text: str) -> str:
    """Remove common markup/noise and normalize case and whitespace."""
    if not isinstance(text, str):
        return ""
    text = re.sub(r"<[^>]+>", " ", text)            # HTML tags
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)  # URLs
    text = text.replace("&nbsp;", " ").replace("&amp;", " and ")
    text = re.sub(r"\s+", " ", text).strip()
    return text.lower()


def tokenize(text: str) -> List[str]:
    """Split normalized text into word-like tokens."""
    return TOKEN_PATTERN.findall(text)


def remove_stopwords(tokens: Iterable[str]) -> List[str]:
    """Remove common function words but preserve not/no/never."""
    return [token for token in tokens if token not in STOP_WORDS]


def preprocess_text(text: str, remove_stops: bool = False) -> List[str]:
    """Clean and tokenize one text; optionally remove stop words."""
    tokens = tokenize(clean_text(text))
    if remove_stops:
        tokens = remove_stopwords(tokens)
    return tokens

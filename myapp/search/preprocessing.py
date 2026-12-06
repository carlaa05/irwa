"""
Text pre-processing and field parsing (Part 1 of the project).

The functions are the same ones used in the notebooks of Parts 1-3
(project_progress/part_1/irwa-part1.ipynb, part_3/part3_ranking.ipynb), so the web
search engine indexes and matches exactly the same terms as the evaluated notebooks.

The only change for the web application is speed: the Porter stemmer is wrapped in an
LRU cache, because the same few thousand words are stemmed again and again
(28.080 documents at start-up and every user query afterwards).
"""
import re
from functools import lru_cache

import nltk
from nltk.stem import PorterStemmer


def _load_stopwords():
    """Return the NLTK English stop-word list, downloading it the first time if needed."""
    try:
        from nltk.corpus import stopwords
        return set(stopwords.words("english"))
    except LookupError:
        nltk.download("stopwords", quiet=True)
        from nltk.corpus import stopwords
        return set(stopwords.words("english"))


STOPWORDS = _load_stopwords()
DOMAIN_STOPWORDS = set()  # empty by decision (Part 1 report, Section 3.2)
_STEMMER = PorterStemmer()
_TOKEN_RE = re.compile(r"[a-z0-9]+")


@lru_cache(maxsize=200_000)
def stem(word: str) -> str:
    """Porter stem of one word (cached)."""
    return _STEMMER.stem(word)


def tokenize(text) -> list:
    """Lowercase the text and split it into alphanumeric tokens (punctuation disappears)."""
    if not text:
        return []
    return _TOKEN_RE.findall(str(text).lower())


def remove_stopwords(tokens: list) -> list:
    """Remove NLTK English stop words (and the, empty, domain stop-word set)."""
    return [t for t in tokens if t not in STOPWORDS and t not in DOMAIN_STOPWORDS]


def preprocess_text(text) -> list:
    """Full Part 1 pipeline: lowercase -> tokenize -> remove stop words -> Porter stemming.

    The same function is applied to documents and to user queries, so that a query term and
    the indexed term are always produced in the same way.
    """
    return [stem(t) for t in remove_stopwords(tokenize(text))]


def product_details_to_text(details) -> str:
    """Flatten product_details while keeping the keys: [{"Color": "Blue"}] -> "Color Blue".

    Accepts both the raw list of one-key dictionaries and an already merged dictionary.
    """
    if not details:
        return ""
    if isinstance(details, dict):
        return " ".join(f"{k} {v}" for k, v in details.items())
    parts = []
    for item in details:
        if isinstance(item, dict):
            for key, value in item.items():
                parts.append(f"{key} {value}")
        else:
            parts.append(str(item))
    return " ".join(parts)


def parse_price(value):
    """"2,999" -> 2999.0 ; empty or malformed -> None."""
    if value is None:
        return None
    try:
        text = str(value).replace(",", "").strip()
        return float(text) if text else None
    except ValueError:
        return None


def parse_discount(value):
    """"69% off" -> 69.0 ; missing -> None."""
    if not value:
        return None
    match = re.search(r"(\d+(?:\.\d+)?)\s*%", str(value))
    return float(match.group(1)) if match else None


def parse_rating(value):
    """"3.9" -> 3.9 ; empty -> None (a missing rating is NOT a rating of 0)."""
    if value is None or str(value).strip() == "":
        return None
    try:
        return float(value)
    except ValueError:
        return None


def parse_bool(value):
    """Accept real booleans and the strings "true"/"false"."""
    if isinstance(value, bool):
        return value
    if value is None:
        return None
    text = str(value).strip().lower()
    if text in {"true", "1", "yes"}:
        return True
    if text in {"false", "0", "no"}:
        return False
    return None

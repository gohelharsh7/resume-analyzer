import functools
import re
from typing import Iterable, List, Set, Tuple

import nltk
from nltk.stem import PorterStemmer

WORD_RE = re.compile(r"[A-Za-z0-9+\-_.#]+")

# Fallback stopwords used when NLTK corpora are not available.
FALLBACK_STOPWORDS: Set[str] = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "has",
    "he",
    "in",
    "is",
    "it",
    "its",
    "of",
    "on",
    "or",
    "that",
    "the",
    "to",
    "was",
    "were",
    "will",
    "with",
    "i",
    "you",
    "your",
    "we",
    "they",
    "them",
    "this",
    "these",
    "those",
    "but",
    "not",
    "can",
    "could",
    "should",
    "would",
    "may",
    "might",
    "do",
    "does",
    "did",
    "so",
    "if",
    "than",
    "then",
    "too",
    "very",
}


@functools.lru_cache(maxsize=1)
def _get_stopwords() -> Set[str]:
    try:
        from nltk.corpus import stopwords

        return set(stopwords.words("english"))
    except Exception:
        # If stopwords corpus isn't present (common on fresh machines),
        # fall back to a small built-in list.
        return set(FALLBACK_STOPWORDS)


@functools.lru_cache(maxsize=1)
def _get_stemmer() -> PorterStemmer:
    return PorterStemmer()


def normalize_text(text: str) -> str:
    text = text or ""
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize_lemmas(text: str) -> List[str]:
    """
    Return "normalized" tokens for matching (stopwords filtered).

    We use:
    - regex tokenization (no NLTK punkt dependency)
    - PorterStemmer (no NLTK wordnet dependency)
    """
    text = normalize_text(text)
    if not text:
        return []

    stop = _get_stopwords()
    stemmer = _get_stemmer()

    raw_tokens = [t.lower() for t in WORD_RE.findall(text)]
    lemmas: List[str] = []
    for token in raw_tokens:
        if not token or token in stop:
            continue

        # Keep alphabetic tokens primarily (avoids random punctuation tokens).
        # Resume/job text often contains tech like "c++"/"aws"; those may be dropped.
        if not re.search(r"[a-z]", token):
            continue

        stem = stemmer.stem(token)
        if not stem or stem in stop or len(stem) < 2:
            continue

        lemmas.append(stem)

    return lemmas


def get_lemma_ngrams(text: str, ngram_range: Tuple[int, int] = (1, 2)) -> Set[str]:
    """
    Create lemma-based n-gram strings, e.g. "machine learning".
    """
    min_n, max_n = ngram_range
    lemmas = tokenize_lemmas(text)
    if not lemmas:
        return set()

    out: Set[str] = set()
    for n in range(min_n, max_n + 1):
        if len(lemmas) < n:
            continue
        for i in range(0, len(lemmas) - n + 1):
            ngram = " ".join(lemmas[i : i + n])
            out.add(ngram)
    return out


def unique_ordered(items: Iterable[str]) -> List[str]:
    seen = set()
    out = []
    for x in items:
        if x in seen:
            continue
        seen.add(x)
        out.append(x)
    return out


import math
import re
from collections import Counter
from typing import Dict, Iterable, List, Sequence, Set, Tuple

import nltk


WORD_RE = re.compile(r"[A-Za-z0-9+\-_.#]+")


def get_stopwords() -> Set[str]:
    try:
        from nltk.corpus import stopwords

        return set(stopwords.words("english"))
    except Exception:
        # Fallback: no external NLTK corpora needed.
        return {
            "both",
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
            "have",
            "job",
            "title",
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


def normalize_whitespace(text: str) -> str:
    text = text or ""
    return re.sub(r"\s+", " ", text).strip()


def tokenize_terms(text: str, *, ngram_range: Tuple[int, int] = (1, 2)) -> List[str]:
    """
    Create word tokens then n-grams, e.g. ["machine", "learning", "machine learning"].
    Stopwords are removed after unigram tokenization.
    """
    text = normalize_whitespace(text)
    if not text:
        return []

    stop = get_stopwords()
    raw_tokens = [t.lower() for t in WORD_RE.findall(text)]

    tokens = []
    for t in raw_tokens:
        if len(t) < 2:
            continue
        if t in stop:
            continue
        # Keep tokens that contain letters (avoid many pure symbols).
        if not re.search(r"[a-z]", t):
            continue
        tokens.append(t)

    min_n, max_n = ngram_range
    if not tokens:
        return []

    out: List[str] = []
    for n in range(min_n, max_n + 1):
        if len(tokens) < n:
            continue
        for i in range(0, len(tokens) - n + 1):
            out.append(" ".join(tokens[i : i + n]))
    return out


def build_tfidf_vectors(
    documents: Sequence[str],
    *,
    ngram_range: Tuple[int, int] = (1, 2),
) -> List[Dict[str, float]]:
    """
    Pure-Python TF-IDF for small corpora (2 docs in our use-case).
    Returns list of dict vectors: [{term: tfidf, ...}, ...]
    """
    docs_tokens: List[List[str]] = [tokenize_terms(d, ngram_range=ngram_range) for d in documents]
    counters: List[Counter[str]] = [Counter(toks) for toks in docs_tokens]

    # Compute document frequency per term.
    vocab = set()
    for c in counters:
        vocab.update(c.keys())

    N = len(documents)
    idf: Dict[str, float] = {}
    for term in vocab:
        df = sum(1 for c in counters if term in c)
        # Smooth IDF like sklearn: log((1+N)/(1+df)) + 1
        idf[term] = math.log((1.0 + N) / (1.0 + df)) + 1.0

    vectors: List[Dict[str, float]] = []
    for toks, c in zip(docs_tokens, counters):
        denom = float(len(toks)) if toks else 1.0
        vec: Dict[str, float] = {}
        for term, count in c.items():
            # Normalized TF to reduce doc-length bias
            tf = count / denom
            vec[term] = tf * idf.get(term, 0.0)
        vectors.append(vec)
    return vectors


def cosine_similarity_sparse(v1: Dict[str, float], v2: Dict[str, float]) -> float:
    if not v1 or not v2:
        return 0.0

    # Dot product over intersection only.
    if len(v1) < len(v2):
        small, large = v1, v2
    else:
        small, large = v2, v1

    dot = 0.0
    for term, val in small.items():
        other = large.get(term)
        if other is None:
            continue
        dot += val * other

    norm1 = math.sqrt(sum(x * x for x in v1.values()))
    norm2 = math.sqrt(sum(x * x for x in v2.values()))
    if norm1 == 0.0 or norm2 == 0.0:
        return 0.0
    return dot / (norm1 * norm2)


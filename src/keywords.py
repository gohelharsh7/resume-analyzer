from typing import List, Tuple

from .tfidf_utils import build_tfidf_vectors, tokenize_terms


def extract_tfidf_keywords(
    text: str, *, top_k: int = 20, ngram_range: Tuple[int, int] = (1, 2)
) -> List[Tuple[str, float]]:
    """
    Return top TF-IDF terms as (term, weight).

    This uses a lightweight, pure-Python TF-IDF implementation.
    """
    text = text or ""
    text = " ".join(text.split())
    if not text.strip():
        return []

    # For keyword extraction in the UI, we compute TF-IDF on just this single doc.
    # That keeps the function deterministic without needing a multi-doc vocabulary.
    # (Matching/cosine uses multi-doc TF-IDF inside `scoring.py`.)
    vectors = build_tfidf_vectors([text], ngram_range=ngram_range)
    vec = vectors[0] if vectors else {}
    pairs = list(vec.items())
    pairs.sort(key=lambda x: x[1], reverse=True)
    return pairs[:top_k]


from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

from .keywords import extract_tfidf_keywords
from .nlp_utils import get_lemma_ngrams, tokenize_lemmas, unique_ordered
from .tfidf_utils import build_tfidf_vectors, cosine_similarity_sparse, get_stopwords

# A lightweight “technical skills” filter to avoid generic words like
# “job/title/have/both” entering Missing Keywords.
_TECH_SKILL_TERMS = {
    "python","java","javascript","typescript","c","c++","c#","sql","nosql","mongodb","mysql","postgresql","redis",
    "aws","azure","gcp","docker","kubernetes","k8s","terraform","ansible","linux","ci/cd","cicd","git","github","jenkins",
    "cloud","react","angular","vue","node","nodejs","express","django","flask","fastapi","spring","hibernate",
    "machine learning","deep learning","data science","nlp","natural language processing","computer vision","statistics",
    "pandas","numpy","scikit","scikit-learn","sklearn","spark","hadoop","etl","api","rest","graphql","microservices","grpc",
    "full stack",
}

_TECH_SKILL_PHRASES = {
    "full stack developer",
    "full stack",
    "data science",
    "machine learning",
    "deep learning",
    "natural language processing",
    "computer vision",
    "natural language processing",
}

_GENERIC_KEYWORDS = {
    "job","title","both","have","responsible","responsibilities","required","experience","work",
    "team","teams","company","role","skills","skill",
}

def _normalize_kw(s: str) -> str:
    return (s or "").strip().lower()

def _keyword_word_list(keyword: str) -> List[str]:
    return [w for w in _normalize_kw(keyword).split() if w]

def _is_technical_keyword(keyword: str) -> bool:
    kw_norm = _normalize_kw(keyword)
    if not kw_norm:
        return False
    if kw_norm in _GENERIC_KEYWORDS:
        return False

    stop = get_stopwords()
    words = _keyword_word_list(keyword)
    words_no_stop = [w for w in words if w not in stop and w not in _GENERIC_KEYWORDS]

    if not words_no_stop:
        return False

    if kw_norm in _TECH_SKILL_PHRASES:
        return True

    # Single token
    if len(words) == 1:
        return words_no_stop[0] in _TECH_SKILL_TERMS

    # Multi-token
    for w in words_no_stop:
        if w in _TECH_SKILL_TERMS:
            return True

    return False

def _contains_subphrase(long_kw: str, sub_kw: str) -> bool:
    long_words = _keyword_word_list(long_kw)
    sub_words = _keyword_word_list(sub_kw)
    if not long_words or not sub_words:
        return False
    if len(sub_words) > len(long_words):
        return False
    for i in range(0, len(long_words) - len(sub_words) + 1):
        if long_words[i : i + len(sub_words)] == sub_words:
            return True
    return False

def _consolidate_phrases(
    pairs: List[Tuple[str, float]],
    *,
    max_items: int = 25,
) -> List[Tuple[str, float]]:
    best: Dict[str, float] = {}
    for kw, w in pairs:
        kw_n = kw.strip()
        if not kw_n:
            continue
        w = float(w)
        if kw_n not in best or w > best[kw_n]:
            best[kw_n] = w

    unique_pairs = [(kw, w) for kw, w in best.items()]
    unique_pairs.sort(key=lambda x: (len(x[0].split()), x[1]), reverse=True)

    kept: List[Tuple[str, float]] = []
    for kw, w in unique_pairs:
        if any(_contains_subphrase(kept_kw, kw) for kept_kw, _ in kept):
            continue
        kept.append((kw, w))
        if len(kept) >= max_items:
            break

    kept.sort(key=lambda x: x[1], reverse=True)
    return kept


@dataclass(frozen=True)
class MatchResult:
    match_score: float
    cosine_sim: float
    keyword_coverage: float
    matched_keywords: List[str]
    missing_keywords: List[str]
    job_keywords_with_weights: List[Tuple[str, float]]


def compute_match(
    resume_text: str,
    job_text: str,
    *,
    top_k_keywords: int = 20,
    keyword_ngram_range: Tuple[int, int] = (1, 2),
    cosine_weight: float = 0.75,
    coverage_weight: float = 0.25,
) -> MatchResult:
    resume_text = resume_text or ""
    job_text = job_text or ""

    vectors = build_tfidf_vectors([resume_text, job_text], ngram_range=keyword_ngram_range)
    cosine_sim = float(cosine_similarity_sparse(vectors[0], vectors[1])) if len(vectors) == 2 else 0.0
    cosine_score = max(0.0, min(1.0, cosine_sim)) * 100.0

    job_keywords_with_weights_raw = extract_tfidf_keywords(
        job_text, top_k=top_k_keywords, ngram_range=keyword_ngram_range
    )

    job_keywords_with_weights_filtered = [
        (kw, w) for kw, w in job_keywords_with_weights_raw if _is_technical_keyword(kw)
    ]
    if not job_keywords_with_weights_filtered:
        job_keywords_with_weights_filtered = [
            (kw, w) for kw, w in job_keywords_with_weights_raw if _normalize_kw(kw) not in _GENERIC_KEYWORDS
        ]

    job_keywords_with_weights = _consolidate_phrases(
        job_keywords_with_weights_filtered,
        max_items=max(10, top_k_keywords),
    )
    job_keywords = [kw for kw, _w in job_keywords_with_weights]

    resume_ngrams = get_lemma_ngrams(resume_text, ngram_range=keyword_ngram_range)

    matched: List[str] = []
    missing: List[str] = []
    for kw in job_keywords:
        lemma_tokens = tokenize_lemmas(kw)
        lemma_kw = " ".join(lemma_tokens).strip()
        if not lemma_kw:
            lemma_kw = kw.lower().strip()

        if lemma_kw in resume_ngrams:
            matched.append(kw)
        else:
            missing.append(kw)

    matched = unique_ordered(matched)
    missing = unique_ordered(missing)

    keyword_coverage = (len(matched) / len(job_keywords)) if job_keywords else 0.0
    coverage_score = keyword_coverage * 100.0

    final_score = cosine_weight * cosine_score + coverage_weight * coverage_score
    final_score = max(0.0, min(100.0, final_score))

    return MatchResult(
        match_score=final_score,
        cosine_sim=cosine_sim,
        keyword_coverage=keyword_coverage,
        matched_keywords=matched,
        missing_keywords=missing,
        job_keywords_with_weights=job_keywords_with_weights,
    )

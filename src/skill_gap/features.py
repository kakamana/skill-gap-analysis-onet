"""Skill-name TF-IDF (used as a fallback for sentence embeddings)."""
from __future__ import annotations

from sklearn.feature_extraction.text import TfidfVectorizer


def build_skill_tfidf() -> TfidfVectorizer:
    """TF-IDF over multi-word skill names — proxy for sentence embeddings.

    A character n-gram analyzer would also work; we use word-level for legibility.
    """
    return TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=1,
        sublinear_tf=True,
        lowercase=True,
        token_pattern=r"(?u)\b\w[\w-]+\b",
    )

"""Token utilities for the RAG query pipeline."""

from __future__ import annotations

import math
import re

from lilbee.core.token_pattern import TOKEN_WITH_UNDERSCORE_RE

_MIN_TOKEN_LEN = 1
_CJK_CHARS = (
    "\u3005\u3040-\u30ff\u31f0-\u31ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U0002fa1f"
)
_SCRIPT_RUN_RE = re.compile(f"[{_CJK_CHARS}]+|[^{_CJK_CHARS}]+")
_CJK_RUN_RE = re.compile(f"[{_CJK_CHARS}]+")
_BIGRAM_LEN = 2

# A single-character match counts at most this much: enough to prefer the
# chunk naming the subject (C, R, W-2), too little for a stray contraction
# splinter to outrank a distinctive longer term.
_SINGLE_CHAR_MAX_WEIGHT = 1.0


def _split_script_runs(word: str) -> list[str]:
    """*word* with each Han or Kana run cut into overlapping character pairs."""
    terms: list[str] = []
    for run in _SCRIPT_RUN_RE.findall(word):
        if not _CJK_RUN_RE.fullmatch(run) or len(run) < _BIGRAM_LEN:
            terms.append(run)
            continue
        terms.extend(run[i : i + _BIGRAM_LEN] for i in range(len(run) - _BIGRAM_LEN + 1))
    return terms


def _tokenize(text: str) -> list[str]:
    """Lowercase word tokens with joined joiners kept, Han and Kana runs as pairs."""
    words: list[str] = TOKEN_WITH_UNDERSCORE_RE.findall(text.lower())
    kept = [word for word in words if len(word) >= _MIN_TOKEN_LEN]
    return [term for word in kept for term in _split_script_runs(word)]


def _idf_weights(
    question_terms: set[str],
    chunk_tokens: list[set[str]],
) -> dict[str, float]:
    """Inverse Document Frequency weight per query term over the candidate chunks.

    Classical IDF per Spärck Jones (1972), "A Statistical Interpretation
    of Term Specificity and Its Application in Retrieval", Journal of
    Documentation 28:11-21. Terms that appear in every chunk collapse to
    zero weight, so corpus-specific stopwords are filtered automatically.
    Single-character terms are capped, since a rare one-letter fragment
    would otherwise outrank a distinctive longer term.
    """
    n = len(chunk_tokens)
    df: dict[str, int] = {}
    for tokens in chunk_tokens:
        for term in tokens & question_terms:
            df[term] = df.get(term, 0) + 1
    weights: dict[str, float] = {}
    for term in question_terms:
        weight = max(0.0, math.log(n / (1 + df.get(term, 0))))
        if len(term) <= _MIN_TOKEN_LEN:
            weight = min(weight, _SINGLE_CHAR_MAX_WEIGHT)
        weights[term] = weight
    return weights

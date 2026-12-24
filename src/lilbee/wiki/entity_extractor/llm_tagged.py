"""Entity extractor over the subjects the per-source wiki call declared."""

from __future__ import annotations

import unicodedata
from collections import defaultdict
from collections.abc import Iterable
from typing import TYPE_CHECKING

import regex

from lilbee.core.text import collapse_whitespace, is_valid_label, make_slug
from lilbee.wiki.entity_extractor.base import ChunkRef, EntityKind, ExtractedEntity

if TYPE_CHECKING:
    from lilbee.core.config import Config
    from lilbee.data.store import SearchChunk, Store

LLM_SUBJECT_TYPE = "SUBJECT"

# Characters of scripts that put no space between words.
_UNSPACED = r"[\p{Han}\p{Hiragana}\p{Katakana}\p{Line_Break=SA}\p{Line_Break=ID}\p{Line_Break=CJ}]"
_UNSPACED_RE = regex.compile(_UNSPACED)
_WORD = r"[\p{L}\p{M}\p{N}]"
_WORD_RE = regex.compile(_WORD)
# A run of word characters of the scripts that put spaces between words.
_TOKEN_RE = regex.compile(f"[{_WORD}--{_UNSPACED}]+", regex.V1)
# From this many labels, one pass that indexes the words costs less than a scan for each label.
_INDEX_MIN_LABELS = 200
# A particle follows a Hangul name, and a clitic precedes an Arabic or Hebrew one.
_JOINS_AFTER_RE = regex.compile(r"\p{Hangul}")
_JOINS_BEFORE_RE = regex.compile(r"[\p{Arabic}\p{Hebrew}]")


def _fold(text: str) -> str:
    """*text* in NFC and case-folded, the form two occurrences are compared in."""
    return unicodedata.normalize("NFC", text).casefold()


def _spaced_word_char(char: str) -> bool:
    """Whether *char* is part of a word that spaces delimit."""
    return bool(_WORD_RE.match(char)) and not _UNSPACED_RE.match(char)


def _bounds(needle: str) -> tuple[bool, bool]:
    """Whether a word boundary must precede and follow folded *needle*."""
    first, last = needle[0], needle[-1]
    return (
        _spaced_word_char(first) and not _JOINS_BEFORE_RE.match(first),
        _spaced_word_char(last) and not _JOINS_AFTER_RE.match(last),
    )


def _names(text: str, needle: str) -> bool:
    """Whether folded *text* holds folded *needle* as whole words, where words are spaced."""
    bound_left, bound_right = _bounds(needle)
    start = text.find(needle)
    while start != -1:
        end = start + len(needle)
        inside_left = bound_left and start > 0 and _spaced_word_char(text[start - 1])
        inside_right = bound_right and end < len(text) and _spaced_word_char(text[end])
        if not inside_left and not inside_right:
            return True
        start = text.find(needle, start + 1)
    return False


def _whole_tokens(needle: str) -> list[str]:
    """The words of folded *needle* that every text naming it holds as whole words."""
    bound_left, bound_right = _bounds(needle)
    return [
        match.group()
        for match in _TOKEN_RE.finditer(needle)
        if (match.start() > 0 or bound_left) and (match.end() < len(needle) or bound_right)
    ]


class _WordIndex:
    """Which of the folded chunk texts hold each word."""

    def __init__(self, texts: list[str]) -> None:
        # No whitespace is part of a word, and most pieces repeat from chunk to chunk.
        self._texts_of: defaultdict[str, list[int]] = defaultdict(list)
        for index, text in enumerate(texts):
            for piece in set(text.split()):
                self._texts_of[piece].append(index)
        self._pieces_of: defaultdict[str, list[str]] = defaultdict(list)
        for piece in self._texts_of:
            for word in set(_TOKEN_RE.findall(piece)):
                self._pieces_of[word].append(piece)

    def holding_rarest(self, words: list[str]) -> list[int]:
        """The indices of the texts that hold the rarest of *words*."""
        rarest = min(words, key=self._occurrences)
        return sorted(
            {i for piece in self._pieces_of.get(rarest, []) for i in self._texts_of[piece]}
        )

    def _occurrences(self, word: str) -> int:
        return sum(len(self._texts_of[piece]) for piece in self._pieces_of.get(word, []))


class _FoldedTexts:
    """Folded chunk texts, with their words indexed when many labels are looked up."""

    def __init__(self, texts: list[str], label_count: int) -> None:
        self._texts = texts
        self._index = _WordIndex(texts) if label_count >= _INDEX_MIN_LABELS else None

    def naming(self, needle: str) -> list[int]:
        """The indices of the texts that name folded *needle*."""
        candidates: Iterable[int] = range(len(self._texts))
        words = _whole_tokens(needle) if self._index is not None else []
        if self._index is not None and words:
            candidates = self._index.holding_rarest(words)
        texts = self._texts
        # The substring test is far cheaper than the boundary test, so it goes first.
        return [i for i in candidates if needle in texts[i] and _names(texts[i], needle)]


def _labels_by_slug(labels: Iterable[str]) -> dict[str, list[str]]:
    """The spellings of each slug among the *labels* that pass the label sanity gate."""
    spellings: dict[str, list[str]] = {}
    for raw in labels:
        label = collapse_whitespace(raw)
        if is_valid_label(label):
            spellings.setdefault(make_slug(label), []).append(label)
    return spellings


def ground_subjects(labels: Iterable[str], chunks: list[SearchChunk]) -> list[ExtractedEntity]:
    """The *labels* that occur in *chunks*, as entities naming the chunks they occur in.

    Labels of one slug are one subject, named by the first spelling the text holds.
    A label the text does not name and one that fails the label sanity gate are
    dropped, so a declared subject is never a page the source cannot back.
    """
    by_slug = _labels_by_slug(labels)
    texts = _FoldedTexts([_fold(chunk.chunk) for chunk in chunks], len(by_slug))
    grounded: list[ExtractedEntity] = []
    for slug, spellings in by_slug.items():
        hits = {label: texts.naming(_fold(label)) for label in spellings}
        found = sorted(set().union(*hits.values()))
        if found:
            grounded.append(
                ExtractedEntity(
                    slug=slug,
                    kind=EntityKind.ENTITY,
                    label=next(label for label in spellings if hits[label]),
                    type_hint=LLM_SUBJECT_TYPE,
                    chunk_refs=tuple(
                        ChunkRef(chunks[i].source, chunks[i].chunk_index) for i in found
                    ),
                )
            )
    return grounded


class LlmTaggedExtractor:
    """Entities from the subjects the per-source wiki call declared and the store kept.

    ``extract`` makes no LLM call: it matches each kept subject against every chunk
    it is given, so the subjects a sync lists never name text a document dropped.
    """

    def __init__(self, config: Config, store: Store) -> None:
        self._config = config
        self._store = store

    def available(self, *, quiet: bool = False) -> bool:
        return True

    def extract(
        self, chunks: list[SearchChunk], *, changed: set[str] | None = None
    ) -> list[ExtractedEntity]:
        if not chunks:
            return []
        rows = sorted(self._store.wiki_mention_rows(), key=lambda r: (r["source"], r["label"]))
        labels = list(dict.fromkeys(row["label"] for row in rows))
        if changed is not None:
            # Only a subject a changed source names is matched over the other sources.
            fresh = [chunk for chunk in chunks if chunk.source in changed]
            touched = {entity.slug for entity in ground_subjects(labels, fresh)}
            labels = [lb for lb in labels if make_slug(collapse_whitespace(lb)) in touched]
        floor = self._config.wiki_entity_min_mentions
        kept = [e for e in ground_subjects(labels, chunks) if len(e.chunk_refs) >= floor]
        return sorted(kept, key=lambda e: (e.kind.value, e.slug))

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
_UNSPACED = (
    r"[\p{Han}\p{Hiragana}\p{Katakana}\p{Line_Break=SA}\p{Line_Break=ID}\p{Line_Break=CJ}"
    r"\p{Line_Break=AK}\p{Line_Break=AS}]"
)
_UNSPACED_RE = regex.compile(_UNSPACED)
_WORD_RE = regex.compile(r"[\p{L}\p{M}\p{N}]")
_MARK_RE = regex.compile(r"\p{M}")
# A particle follows a name in Hangul, and a clitic precedes one in Arabic or Hebrew.
_AFTER = r"\p{Hangul}"
_BEFORE = r"\p{Arabic}\p{Hebrew}"
_JOINS_AFTER_RE = regex.compile(f"[{_AFTER}]")
_JOINS_BEFORE_RE = regex.compile(f"[{_BEFORE}]")
# A run of letters and digits with their marks. Hangul, Arabic and Hebrew make runs of their
# own, because a name in another script can touch them.
_TOKEN_RE = regex.compile(
    "|".join(
        rf"[{first}--{_UNSPACED}][[{first}\p{{M}}]--{_UNSPACED}]*"
        for first in (
            rf"[[\p{{L}}\p{{N}}]&&[{_AFTER}]]",
            rf"[[\p{{L}}\p{{N}}]&&[{_BEFORE}]]",
            rf"[[\p{{L}}\p{{N}}]--[{_AFTER}{_BEFORE}]]",
        )
    ),
    regex.V1,
)
# From this many labels, one pass that indexes the words costs less than a scan for each label.
_INDEX_MIN_LABELS = 200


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


def _base_before(text: str, start: int) -> str:
    """The character before *start* in *text*, past its marks; empty at the start."""
    index = start - 1
    while index >= 0 and _MARK_RE.match(text[index]):
        index -= 1
    return text[index] if index >= 0 else ""


def _continues_left(char: str) -> bool:
    """Whether a name that follows *char* is inside the word of *char*."""
    return _spaced_word_char(char) and not _JOINS_BEFORE_RE.match(char)


def _continues_right(char: str) -> bool:
    """Whether a name that precedes *char* is inside the word of *char*."""
    return _spaced_word_char(char) and not _JOINS_AFTER_RE.match(char)


def _names(text: str, needle: str) -> bool:
    """Whether folded *text* holds folded *needle* as whole words, where words are spaced."""
    bound_left, bound_right = _bounds(needle)
    start = text.find(needle)
    while start != -1:
        end = start + len(needle)
        inside_left = bound_left and _continues_left(_base_before(text, start))
        inside_right = bound_right and _continues_right(text[end : end + 1])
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

    def __init__(self, texts: list[str], *, indexed: bool) -> None:
        self._texts = texts
        self._index = _WordIndex(texts) if indexed else None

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


class SubjectMatcher:
    """Finds subject labels in a fixed set of chunks, and matches each label one time."""

    def __init__(self, chunks: list[SearchChunk], *, indexed: bool = True) -> None:
        self._chunks = chunks
        self._texts = _FoldedTexts([_fold(chunk.chunk) for chunk in chunks], indexed=indexed)
        self._naming: dict[str, dict[str, list[int]]] = {}
        self._grounded: dict[tuple[str, ...], ExtractedEntity | None] = {}

    def naming(self, label: str) -> dict[str, list[int]]:
        """The positions of the chunks that name *label*, for each source that has one."""
        needle = _fold(label)
        if needle not in self._naming:
            by_source: dict[str, list[int]] = {}
            for position in self._texts.naming(needle):
                by_source.setdefault(self._chunks[position].source, []).append(position)
            self._naming[needle] = by_source
        return self._naming[needle]

    def ground(self, labels: Iterable[str], *, source: str | None = None) -> list[ExtractedEntity]:
        """The *labels* that the chunks name, or that the chunks of *source* name."""
        return self._ground(_labels_by_slug(labels), source)

    def _ground(self, by_slug: dict[str, list[str]], source: str | None) -> list[ExtractedEntity]:
        grounded: list[ExtractedEntity] = []
        for slug, spellings in by_slug.items():
            if source is not None:
                entity = self._entity(slug, spellings, source)
            else:
                key = tuple(spellings)
                if key not in self._grounded:
                    self._grounded[key] = self._entity(slug, spellings, None)
                entity = self._grounded[key]
            if entity is not None:
                grounded.append(entity)
        return grounded

    def _entity(
        self, slug: str, spellings: list[str], source: str | None
    ) -> ExtractedEntity | None:
        """The entity of one slug, or None when no chunk in scope names a spelling."""
        hits = {label: self._positions(label, source) for label in spellings}
        found = sorted(set().union(*hits.values()))
        if not found:
            return None
        return ExtractedEntity(
            slug=slug,
            kind=EntityKind.ENTITY,
            label=next(label for label in spellings if hits[label]),
            type_hint=LLM_SUBJECT_TYPE,
            chunk_refs=tuple(
                ChunkRef(self._chunks[i].source, self._chunks[i].chunk_index) for i in found
            ),
        )

    def _positions(self, label: str, source: str | None) -> list[int]:
        by_source = self.naming(label)
        if source is not None:
            return by_source.get(source, [])
        return [position for positions in by_source.values() for position in positions]


def ground_subjects(labels: Iterable[str], chunks: list[SearchChunk]) -> list[ExtractedEntity]:
    """The *labels* that occur in *chunks*, as entities naming the chunks they occur in.

    Labels of one slug are one subject, named by the first spelling the text holds.
    A label the text does not name and one that fails the label sanity gate are
    dropped, so a declared subject is never a page the source cannot back.
    """
    by_slug = _labels_by_slug(labels)
    matcher = SubjectMatcher(chunks, indexed=len(by_slug) >= _INDEX_MIN_LABELS)
    return matcher._ground(by_slug, None)


class LlmTaggedExtractor:
    """Entities from the subjects the per-source wiki call declared and the store kept.

    ``extract`` makes no LLM call: it matches the kept subjects against the chunks it
    is given, so the subjects a sync lists never name text a document dropped. With
    *changed*, it matches only the subjects that a changed source names.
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

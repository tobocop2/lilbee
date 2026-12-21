"""Label sanity checks and slug formatting."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable

from lilbee.core.token_pattern import (
    CombiningSequence,
    combining_sequences,
    has_logographic_script,
    is_slug_base,
    visible_combining_marks,
)

_WHITESPACE_RE = re.compile(r"\s+")
# ECMA-48 escape sequences: CSI, string commands (OSC and the like) up to their terminator,
# and two-character escapes. A C1 byte stands for its ESC form.
_ESCAPE_SEQUENCE_RE = re.compile(
    r"(?:\x1b\[|\x9b)[0-?]*[ -/]*[@-~]"
    r"|(?:\x1b[\]PX^_]|[\x90\x98\x9d\x9e\x9f])[^\x07\x1b\x9c]*(?:\x07|\x1b\\|\x9c)?"
    r"|\x1b[ -~]"
)
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f-\x9f]")
# The same set without TAB (0x09) and LF (0x0a), for text that spans lines.
_CONTROL_KEEP_LINES_RE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")


def collapse_whitespace(text: str) -> str:
    """Fold every whitespace run to one space and strip the ends.

    The one place this is defined. A label reaches a heading, a slug and a
    single-line marker comment, so producers collapse the surface they got
    before anything downstream sees it.
    """
    return _WHITESPACE_RE.sub(" ", text).strip()


def strip_control_characters(text: str, *, keep_lines: bool = False) -> str:
    """*text* without terminal escape sequences or any other control character.

    A title or label is one line, so by default line breaks and tabs go too. With
    *keep_lines* the text may span lines: tabs and line feeds stay, and CRLF becomes LF.
    """
    stripped = _ESCAPE_SEQUENCE_RE.sub("", text)
    if keep_lines:
        return _CONTROL_KEEP_LINES_RE.sub("", stripped.replace("\r\n", "\n"))
    return _CONTROL_RE.sub("", stripped)


# Trailing possessive clitic on an entity surface: 's with a straight or
# curly (U+2019) apostrophe, or the bare apostrophe of a plural possessive
# (Voyagers'). Anchored to the end so a mid-label clitic (McDonald's
# Corporation) stays.
_POSSESSIVE_RE = re.compile("['\u2019]s?$")


def strip_possessive(label: str) -> str:
    """Drop a trailing possessive clitic from an entity surface form."""
    return _POSSESSIVE_RE.sub("", label)


# Characters that signal markdown-structural noise in a concept label.
# Single source of truth for both ``is_valid_label`` (membership check)
# and ``clean_label_for_display`` (regex strip).
_STRUCTURAL_CHARS = frozenset("|#>")
_DISPLAY_STRUCTURAL_RE = re.compile(f"[{re.escape(''.join(_STRUCTURAL_CHARS))}]+")

LABEL_SANITY_MIN_LEN = 3
# A word in these scripts is one or two characters.
LABEL_SANITY_MIN_LEN_LOGOGRAPHIC = 2
LABEL_SANITY_MIN_ALNUM_RATIO = 0.5
# A file name is at most 255 bytes on common file systems; the cap leaves room for ".md".
SLUG_MAX_BYTES = 200
_SLUG_HYPHEN = "-"
_SLUG_ENCODING = "utf-8"


def make_slug(label: str) -> str:
    """Turn a concept label into a filesystem-safe slug.

    Normalizes to NFC, lowercases, maps whitespace to single hyphens and
    slashes to double hyphens (path encoding), and keeps each combining
    character sequence whose base is a visible letter or digit of any script,
    with its non-enclosing visible marks, plus hyphens. The kept text is NFC
    again, trimmed of leading and trailing hyphens, and cut between sequences
    to ``SLUG_MAX_BYTES`` of UTF-8. Diacritics and vowel signs stay, so
    ``Müller`` and ``Mller`` are two slugs. Returns ``""`` when nothing remains;
    callers treat an empty slug as "skip this entity" so the generator never
    writes a file called ``.md``.

    Internal hyphen runs from the ``/`` path encoding are preserved;
    only leading and trailing hyphens (e.g. ``--body`` from a stripped
    ``| | Body``) are removed.
    """
    # ``--`` is the reserved encoding for ``/``, so collapse whitespace first:
    # a double space would produce it and collide two entities onto one page.
    slug = collapse_whitespace(unicodedata.normalize("NFC", label).lower())
    slug = slug.replace("/", "--").replace(" ", _SLUG_HYPHEN)
    kept = "".join(_kept_text(sequence) for sequence in combining_sequences(slug))
    kept = unicodedata.normalize("NFC", kept)
    return _cut_between_sequences(kept, SLUG_MAX_BYTES, _utf8_size)


def cut_slug(slug: str, max_chars: int) -> str:
    """*slug* cut between combining sequences to at most *max_chars*, without end hyphens."""
    return _cut_between_sequences(slug, max_chars, len)


def _kept_text(sequence: CombiningSequence) -> str:
    """What a slug keeps of *sequence*: a hyphen, a visible base with its marks, or nothing."""
    if sequence.base == _SLUG_HYPHEN:
        return _SLUG_HYPHEN
    if not is_slug_base(sequence.base):
        return ""
    return sequence.base + visible_combining_marks(sequence.marks)


def _utf8_size(text: str) -> int:
    """The length of *text* in UTF-8 bytes."""
    return len(text.encode(_SLUG_ENCODING))


def _cut_between_sequences(text: str, limit: int, size: Callable[[str], int]) -> str:
    """*text*'s leading sequences whose total *size* fits *limit*, without end hyphens."""
    kept: list[str] = []
    used = 0
    for sequence in combining_sequences(text):
        used += size(sequence.text)
        if used > limit:
            break
        kept.append(sequence.text)
    return "".join(kept).strip(_SLUG_HYPHEN)


def _min_label_length(text: str) -> int:
    """The shortest label *text* may be, by the scripts it is written in."""
    if has_logographic_script(text):
        return LABEL_SANITY_MIN_LEN_LOGOGRAPHIC
    return LABEL_SANITY_MIN_LEN


def is_valid_label(label: str) -> bool:
    """Reject structural-noise labels before aggregation.

    Catches the noise patterns observed in QA (bb-8b7s):

    - empty or sub-three-char fragments (two chars in Han, kana and Hangul),
    - markdown table delimiters (``| | designer``),
    - page-number-prefixed tokens (``158 vehicle``),
    - paren-prefixed numerics (``(7.0 l)``: would otherwise slug to
      ``70-l`` after punctuation cleanup),
    - hyphen-prefixed fragments (``-answers``: trailing text from
      markdown bracket-link extraction),
    - labels carrying a line break,
    - labels whose slug is empty (only default-ignorable letters or no letter
      or digit that renders).

    The line-break rule is defensive only: no current caller can trip it.
    Both extractors run :func:`collapse_whitespace` first, which folds every
    separator to a space rather than rejecting the label, because a spaCy span
    crossing a wrapped line is the same entity as its unwrapped form and
    dropping it would lose the mention. The third caller, the heading check in
    :mod:`lilbee.wiki.quality`, takes its heading out of ``splitlines`` and so
    cannot produce one either. The rule stays because this is a shared
    validator and a future caller may hand over raw text.

    Requires the first non-whitespace character to be a Unicode letter
    so any non-alpha prefix (digit, bracket, hyphen, punctuation) is
    rejected up front. Legitimate labels like ``E-mail`` or ``iPhone``
    pass. Still permissive on three-char fragments like ``cro`` /
    ``fus``; A3's entity-type filter and ``wiki_entity_min_mentions``
    catch those downstream.
    """
    stripped = label.strip()
    if len(stripped) < _min_label_length(stripped):
        return False
    if not stripped[0].isalpha():
        return False
    # A label is one line: it becomes a heading, a slug, and part of the
    # single-line marker comments the drafts surface classifies by. Tested with
    # splitlines because that is what those readers use, so the gate and they
    # agree on what counts as a second line. A non-breaking or thin space does
    # not, and PDF text is full of both.
    if len(stripped.splitlines()) > 1:
        return False
    if any(ch in _STRUCTURAL_CHARS for ch in stripped):
        return False
    alnum = sum(1 for ch in stripped if ch.isalnum())
    if alnum / len(stripped) < LABEL_SANITY_MIN_ALNUM_RATIO:
        return False
    return make_slug(stripped) != ""


def clean_label_for_display(label: str) -> str:
    """Return a prompt-safe version of *label* for the ``{topic}`` slot.

    Defense-in-depth behind :func:`is_valid_label`: a concept or entity
    label that reached this function already passed the sanity gate
    and should not contain ``|#>`` in practice. The structural-char
    strip here guards against a future code path that bypasses the
    gate (synthesis cluster labels sourced from ``concept_nodes``,
    user-supplied topics, tests). The always-useful work is whitespace
    normalization: spaCy surface forms can carry internal runs of
    whitespace that would reach the H1 verbatim.

    Preserves the original capitalization so proper nouns
    (``Chevrolet Caprice``, ``iPhone``) survive intact; the model
    title-cases lowercase common nouns on its own.
    """
    clean = _DISPLAY_STRUCTURAL_RE.sub("", label)
    return collapse_whitespace(clean)

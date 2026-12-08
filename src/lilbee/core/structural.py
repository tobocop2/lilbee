"""Detect document-structure chunks that dilute retrieval precision.

Flags three classes: tables of contents (generic), page-reference listings
(contents, indexes and running headers of paginated documents), and
classification-banner cover/title pages. All three carry a document's title
and section words but never *answer* a substantive question. A table of
numbers (prices, parts, measurements) is content. The detector is deliberately
conservative: it only flags chunks that are unambiguously structural, so a false negative
(some noise slips through) is preferred to a false positive (dropping real
content).
"""

from __future__ import annotations

import itertools
import re

# A TOC line ends in dot leaders followed by a page number: "Geographic Trends ....... 9".
_TOC_LINE = re.compile(r"\.{3,}\s*(\d{1,4})\s*$")

# Leader variants normalized to plain dots before matching: ellipsis and
# spaced dots (". . . .") are common PDF extractions of the same leaders.
_ELLIPSIS = "…"
_SPACED_DOTS = re.compile(r"\.(?:[ \t]+\.){2,}")

# A page number: "41", or a chapter-page number or a range such as "7-1" and "8-27-8-30".
_PAGE = r"\d{1,5}(?:[-\N{EN DASH}]\d{1,5})*"
# A page-reference line ends in a page number or a list of them, never in a decimal point or
# sentence punctuation: "Index term, 12, 14" and "Chapter 3 Title 41", not "It ended in 1999."
_PAGE_REFERENCE_TAIL = re.compile(rf"(?<![.!?])\s*\b{_PAGE}(?:\s*[,;]\s*{_PAGE})*\s*$")
_SENTENCE_END = re.compile(r"[.!?][\"')\]]?$")
# Two or more page numbers at the end of a line, each after a comma or semicolon and a space:
# an index entry. "wrench,4,12" (a CSV row) has no space and is not one.
_PAGE_LIST_TAIL = re.compile(rf"(?<!\w){_PAGE}(?:[,;][ \t]+{_PAGE})+\s*$")
_PAGE_LIST_SEPARATOR = re.compile(r"[,;]\s*")
# A leader, a tab or a wide gap before the final number: a contents line, not running prose.
_LEADER_BEFORE_NUMBER = re.compile(rf"(?:\.{{2,}}|\t|\s{{2,}})\s*{_PAGE}\s*$")
_DOT_LEADER_BEFORE_NUMBER = re.compile(rf"\.{{2,}}\s*{_PAGE}\s*$")
# A contents label without dot leaders is numbered: "3", "2.1" or "Kapitel 3" ("valve gasket"
# in a price list is not).
_NUMBERED_LABEL = re.compile(r"^\s*(?:[^\W\d_]+\.?\s+)?\d+(?:\.\d+)*[.):]?(?=\s)")
_LAST_PAGE = re.compile(rf"({_PAGE})\s*$")
# A label holds a word of three letters in any script; "2019  4500" is a data row.
_LABEL_WORD = re.compile(r"[^\W\d_]{3}")
# Share of a chunk's non-empty lines that must be page-reference lines.
_PAGE_LISTING_RATIO = 0.6
# Share of lines that must end in a page list for a chunk to be an index.
_PAGE_LIST_SHARE = 1 / 3

# Classification banners head cover/title pages and running headers alike, so the
# banner alone is not enough -- it is combined with low prose density below.
_CLASSIFICATION = re.compile(r"\b(UNCLASSIFIED|CONFIDENTIAL|SECRET|FOR OFFICIAL USE ONLY|FOUO)\b")

# A chunk needs at least this many non-empty lines before the TOC ratio means anything.
_MIN_TOC_LINES = 3
# And at least this many dot-leader lines, so a page with one stray "... 42" is not a TOC.
_MIN_TOC_HITS = 3
_TOC_RATIO = 0.30

# Cover/title-page gates: a title page is very short with essentially no prose.
# Deliberately tight -- looser gates fire on short banner-carrying body pages and
# drop content the answer needs, so a real body page's word count or its first
# full sentence must take it out of scope.
_COVER_MAX_WORDS = 60
_COVER_MAX_SENTENCES = 1
# Ratio of fully upper-case LINES, not words: acronym-dense prose ("NATO",
# "GDP") stays mixed-case at line level while cover banners are whole lines.
# Real covers mix caps org lines with title-case title lines, hence 0.4.
_COVER_CAPS_LINE_RATIO = 0.4


def _normalize_leaders(line: str) -> str:
    """Fold ellipsis and spaced-dot leaders into plain dots."""
    line = line.replace(_ELLIPSIS, "...")
    return _SPACED_DOTS.sub(lambda m: "." * (m.group().count(".")), line)


def _is_toc(nonempty: list[str]) -> bool:
    """A table of contents: several dot-leader lines with non-decreasing page numbers.

    The monotonic check separates a TOC from dot-leader data pages (price
    lists, log output), whose trailing numbers are not ordered.
    """
    if len(nonempty) < _MIN_TOC_LINES:
        return False
    pages = [
        int(m.group(1)) for line in nonempty if (m := _TOC_LINE.search(_normalize_leaders(line)))
    ]
    if len(pages) < _MIN_TOC_HITS or len(pages) / len(nonempty) < _TOC_RATIO:
        return False
    return all(a <= b for a, b in itertools.pairwise(pages))


def _is_page_reference(line: str) -> bool:
    """A line that ends in a page-number reference and not in sentence punctuation."""
    line = line.rstrip()
    return bool(_PAGE_REFERENCE_TAIL.search(line)) and not _SENTENCE_END.search(line)


def _words(text: str) -> set[str]:
    """The lower-case words of *text*, in any script."""
    return set(re.findall(r"\w+", text.casefold()))


def _is_running_header(nonempty: list[str], title: str | None) -> bool:
    """A chunk of one line that repeats the document's title and ends in a page number.

    The title is what tells a running header from any other short line that ends in a
    number ("Meeting moved to room 204"), so a chunk with no title is never a header.
    """
    if len(nonempty) != 1 or not title:
        return False
    if _LEADER_BEFORE_NUMBER.search(_normalize_leaders(nonempty[0])):
        return False
    wanted = _words(title)
    return bool(wanted) and wanted <= _words(nonempty[0])


def _page_key(page: str) -> tuple[int, ...]:
    """A page number as a sortable tuple: "7-1" is (7, 1), so chapter 7 sorts before chapter 18."""
    return tuple(int(part) for part in re.split(r"[-\N{EN DASH}]", page))


def _is_index_entry(line: str) -> bool:
    """A label and a list of page numbers that rise: "flange, 3, 40, 41"."""
    line = line.rstrip()
    tail = _PAGE_LIST_TAIL.search(line)
    if tail is None or not _LABEL_WORD.search(line[: tail.start()]):
        return False
    pages = [_page_key(page) for page in _PAGE_LIST_SEPARATOR.split(tail.group().strip())]
    return all(a < b for a, b in itertools.pairwise(pages))


def _is_index(nonempty: list[str]) -> bool:
    """An index: several lines, a third or more of them entries with a rising page list."""
    entries = sum(_is_index_entry(line) for line in nonempty)
    return len(nonempty) >= _MIN_TOC_LINES and entries / len(nonempty) >= _PAGE_LIST_SHARE


def _is_contents_line(line: str) -> bool:
    """A label, then a dot leader, or a tab or gap after a numbered label, then a page number."""
    if not (_LEADER_BEFORE_NUMBER.search(line) and _LABEL_WORD.search(line)):
        return False
    return bool(_DOT_LEADER_BEFORE_NUMBER.search(line) or _NUMBERED_LABEL.search(line))


def _is_ordered_contents(references: list[str]) -> bool:
    """Contents in any layout: labelled lines with a leader, a tab or a gap, pages that rise."""
    if len(references) < _MIN_TOC_LINES:
        return False
    lines = [_normalize_leaders(line.rstrip()) for line in references]
    if not all(_is_contents_line(line) for line in lines):
        return False
    pages = [_page_key(m.group(1)) for line in lines if (m := _LAST_PAGE.search(line))]
    return pages[0] < pages[-1] and all(a <= b for a, b in itertools.pairwise(pages))


def _is_page_listing(nonempty: list[str], title: str | None) -> bool:
    """A listing of page references, in any language. A table of numbers is content."""
    references = [line for line in nonempty if _is_page_reference(line)]
    if len(references) / len(nonempty) < _PAGE_LISTING_RATIO:
        return False
    return (
        _is_running_header(nonempty, title)
        or _is_index(nonempty)
        or _is_ordered_contents(references)
    )


def _is_cover_page(text: str) -> bool:
    """A cover/title page: short, almost no sentences, banner-line dominated,
    and carrying a classification banner."""
    if not _CLASSIFICATION.search(text):
        return False
    words = text.split()
    if not words or len(words) > _COVER_MAX_WORDS:
        return False
    sentences = text.count(".") + text.count("!") + text.count("?")
    if sentences > _COVER_MAX_SENTENCES:
        return False
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    # The banner satisfies its own gate; the caps ratio measures the title
    # lines beyond it, so one banner cannot tip a page with real content.
    content = [line for line in lines if not _CLASSIFICATION.search(line)]
    if not content:
        return True
    caps_lines = sum(1 for line in content if len(line) > 1 and line.isupper())
    return caps_lines / len(content) >= _COVER_CAPS_LINE_RATIO


def is_structural_chunk(text: str, title: str | None = None) -> bool:
    """True when *text* is a contents, index, running header or cover page, by shape.

    *title* is the title of the chunk's document; a running header repeats it, so a
    one-line chunk is a header only when it is given.
    """
    nonempty = [line for line in text.splitlines() if line.strip()]
    if not nonempty:
        return False
    return _is_toc(nonempty) or _is_page_listing(nonempty, title) or _is_cover_page(text)

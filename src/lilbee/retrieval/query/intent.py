"""Query intent detection: known-item lookups and corpus aggregates.

Top-k similarity retrieval answers topical questions. Two other question
shapes reach the same pipe and fail structurally:

- A known-item lookup ("summarize survey_214.pdf") names the thing it
  wants; the answer is a document, not a ranking.
- An aggregate ("how many documents mention the observatory") is a property
  of the whole corpus; the top 20 of 500k chunks cannot count anything.

Detection here is deterministic and deliberately conservative: a missed
route degrades to topical retrieval, which handles the query the way it
always has, while a false positive would hijack a topical question. Every
pattern therefore requires an explicit structural cue.

Language-specific patterns live in ``retrieval.language`` packs; the logic
here consumes the active pack, so another language is an added pack, not an
edited parser. Only language-neutral shapes (filenames, quoting, token
splitting) are defined in this module.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from itertools import groupby
from pathlib import Path

from lilbee.core.llm_json import first_json_object
from lilbee.retrieval.language import QueryLanguage, query_language
from lilbee.runtime.temporal import DateRange, parse_llm_date_range


class AggregateKind(Enum):
    """What a count-shaped question is asking to count."""

    TOTAL_SOURCES = "total_sources"
    TERM_MENTIONS = "term_mentions"
    DISTINCT_TYPE = "distinct_type"
    TYPE_ASSOCIATION = "type_association"
    UNSUPPORTED = "unsupported"


@dataclass(frozen=True)
class AggregateQuery:
    """A parsed aggregate question.

    ``noun`` carries the thing being counted for the typed kinds, and the
    words after "how many" up to the end of the clause for an unshaped count;
    ``group_noun`` the per-group dimension of an association question. Both
    are question words, resolved against the extraction schema by the caller
    (the parser stays schema-free and purely syntactic).
    """

    kind: AggregateKind
    term: str = ""
    noun: str = ""
    group_noun: str = ""


# Filename-shaped tokens: a path-ish word with a known document extension.
# No spaces: a name containing them arrives quoted and the quote pattern
# catches it; allowing spaces here would swallow leading sentence words.
# Language-neutral: filenames look the same in every language.
_FILENAME_RE = re.compile(
    r"[\w.-][\w./-]*\.(?:pdf|md|txt|docx?|rst|html?|epub|csv|py|rs|js|ts|java|go)\b",
    re.IGNORECASE,
)

# Quoted names: 'harbor survey 2002' / "harbor survey 2002". A quote only
# delimits when the pair matches and neither end touches a word from the
# outside, so contractions and possessives ("what's", "Alice's") never pair
# into a phantom name; double-quoted names may contain apostrophes.
_QUOTED_RE = re.compile(r"(?<!\w)\"([^\"]{2,80})\"(?!\w)|(?<!\w)'([^']{2,80})'(?!\w)")


def document_references(question: str, lang: QueryLanguage | None = None) -> list[str]:
    """Candidate document identifiers named in *question*, best-first.

    Filenames beat quoted names beat "document N" references; all are
    resolved against real source metadata by the caller, so a wrong
    candidate costs one lookup, not a wrong route.
    """
    lang = lang or query_language()
    candidates: list[str] = []
    for m in _FILENAME_RE.finditer(question):
        candidates.append(m.group(0).strip())
    for m in _QUOTED_RE.finditer(question):
        quoted = (m.group(1) or m.group(2)).strip()
        if quoted:
            candidates.append(quoted)
    for m in lang.doc_ref_pattern.finditer(question):
        ref = m.group(1).strip()
        if ref.lower() not in lang.ref_stopwords:
            candidates.append(ref)
    seen: set[str] = set()
    unique = []
    for c in candidates:
        key = c.lower()
        if key not in seen:
            seen.add(key)
            unique.append(c)
    return unique


def _fold(text: str) -> str:
    """Lowercase *text* and compose it, so one name has one spelling.

    A decomposed name (``e`` then U+0301, common from macOS) and the composed
    one compare equal after this.
    """
    return unicodedata.normalize("NFC", text.lower())


def _is_token_char(char: str) -> bool:
    """Whether *char* belongs inside a token: letter, digit or combining mark.

    The underscore is not alphanumeric, so it still separates tokens. Marks
    stay in so vowel signs (Devanagari, Thai) do not cut a word apart.
    """
    return char.isalnum() or unicodedata.category(char).startswith("M")


def matches_reference(ref: str, filename: str) -> bool:
    """Whether *filename* names the document *ref* refers to, token-exactly.

    Substring search cannot resolve a bare number against zero-padded ids:
    "482" is a substring of both "...00000482" and "...00010482". Tokens
    split on non-alphanumerics are compared whole; numeric tokens compare by
    value so leading zeros don't hide the match, and a longer number sharing
    a suffix stays a non-match.
    """
    ref_token = _fold(ref.strip())
    if ref_token in (_fold(filename), _fold(Path(filename).name)):
        return True
    for token in _tokens(Path(filename).stem):
        if token == ref_token:
            return True
        if _same_number(token, ref_token):
            return True
    return False


def _same_number(token: str, ref_token: str) -> bool:
    """Whether two tokens are the same number ignoring leading zeros.

    Compares zero-stripped decimal strings rather than calling ``int``:
    ``str.isdigit()`` is True for Unicode digits like the superscript two,
    which ``int`` rejects, and the reference pattern matches those.
    """
    if not (token.isdecimal() and ref_token.isdecimal()):
        return False
    return token.lstrip("0") == ref_token.lstrip("0")


# Shortest reference the loose arm accepts, counted over its alphanumerics.
# Below this a reference is a common word as often as a document name.
def _tokens(text: str) -> list[str]:
    """Folded tokens of *text*: runs of letters, digits and combining marks."""
    return ["".join(run) for keep, run in groupby(_fold(text), _is_token_char) if keep]


def contains_reference(ref: str, filename: str) -> bool:
    """Whether *filename*'s stem carries *ref* as a run of whole tokens.

    A quoted title never token-matches a hyphenated filename, so "harbor survey
    2010" still names harbor-survey-2010.pdf. Whole tokens keep "we" out of
    "Web".
    """
    ref_tokens = _tokens(ref)
    if not ref_tokens:
        return False
    stem_tokens = _tokens(Path(filename).stem)
    span = len(ref_tokens)
    return any(stem_tokens[i : i + span] == ref_tokens for i in range(len(stem_tokens) - span + 1))


def title_candidates(question: str, lang: QueryLanguage | None = None) -> list[str]:
    """Document-title candidates from known-item question shapes.

    "summarize Frankenstein" yields "Frankenstein"; a question with no
    known-item shape yields nothing, so topical questions that merely
    mention a title word never reach title resolution.
    """
    lang = lang or query_language()
    candidates = []
    for pattern in lang.known_item_patterns:
        m = pattern.match(question)
        if m:
            title = m.group(1).strip().strip("\"'")
            if title:
                candidates.append(title)
    return candidates


def _title_tokens(text: str, lang: QueryLanguage) -> list[str]:
    """Lowercased comparison tokens with the leading article stripped."""
    return _tokens(lang.leading_article_pattern.sub("", text.strip()))


def matches_title(title: str, filename: str, lang: QueryLanguage | None = None) -> bool:
    """Whether *filename*'s stem is the document *title* names, token-exactly.

    Leading articles are stripped from both sides so "the prince" matches
    "The Prince.txt" and "Prince.txt" alike; every remaining token must
    match, so "the report" never resolves "Annual Report 2020.txt".
    """
    lang = lang or query_language()
    title_tokens = _title_tokens(title, lang)
    return bool(title_tokens) and title_tokens == _title_tokens(Path(filename).stem, lang)


def matches_stored_title(title: str, stored: str | None, lang: QueryLanguage | None = None) -> bool:
    """Whether the stored document title is what *title* names, token-exactly.

    Covers documents whose ingested title (markdown H1, extraction metadata)
    differs from their filename, so "summarize Frankenstein Analysis" routes
    to notes-2024.md.
    """
    if not stored:
        return False
    lang = lang or query_language()
    title_tokens = _title_tokens(title, lang)
    return bool(title_tokens) and title_tokens == _title_tokens(stored, lang)


# A clause ends at ; ! ?, or at . or : followed by space or the end of the text.
_CLAUSE_END_RE = re.compile(r"[;!?]|[.:](?=\s|\Z)")
_NEXT_CHAR_RE = re.compile(r"\s*(\S)")
_WORD_RE = re.compile(r"\w+(?:['\N{RIGHT SINGLE QUOTATION MARK}-]\w+)*")


def _clause_start(text: str) -> str:
    """The words of *text* up to its first clause end.

    A period or a colon ends the clause unless the next word starts with a
    lower-case letter or a digit ("approx. 40", "e.g. year groups").
    """
    for end in _CLAUSE_END_RE.finditer(text):
        following = _NEXT_CHAR_RE.match(text, end.end())
        if end.group() in ";!?" or following is None:
            return text[: end.start()]
        if not (following.group(1).islower() or following.group(1).isdigit()):
            return text[: end.start()]
    return text


def parse_aggregate(question: str, lang: QueryLanguage | None = None) -> AggregateQuery | None:
    """Parse a count-shaped question, or ``None`` for anything else.

    Only "how many ..." questions qualify; of those, term-mention and
    corpus-total forms are answerable against today's schema. The rest
    (counts over typed records the store does not hold) come back as
    ``UNSUPPORTED`` so the caller can decline precisely instead of feeding
    the question to top-k retrieval that structurally cannot count.
    """
    lang = lang or query_language()
    opener = lang.how_many_pattern.search(question)
    if not opener:
        return None
    m = lang.association_pattern.search(question) or lang.per_pattern.search(question)
    if m:
        return AggregateQuery(
            AggregateKind.TYPE_ASSOCIATION,
            noun=m.group(1).strip(),
            group_noun=m.group(2).strip(),
        )
    m = lang.distinct_pattern.search(question)
    if m:
        return AggregateQuery(AggregateKind.DISTINCT_TYPE, noun=m.group(1).strip())
    m = lang.term_mention_pattern.search(question)
    if m:
        term = m.group(1).strip().strip("\"'")
        # Strip a leading article so 'mention the observatory' counts 'observatory'.
        term = lang.leading_article_pattern.sub("", term)
        if term:
            return AggregateQuery(AggregateKind.TERM_MENTIONS, term=term)
    if lang.total_pattern.search(question):
        return AggregateQuery(AggregateKind.TOTAL_SOURCES)
    clause = _clause_start(question[opener.end() :])
    return AggregateQuery(AggregateKind.UNSUPPORTED, noun=" ".join(_WORD_RE.findall(clause)))


# --- LLM-backed classification (config-gated; see Searcher.route_direct_answer) ---

# Answer budget for the classification call: one small JSON object.
INTENT_CLASSIFY_MAX_TOKENS = 96

# The classifier prompt is intentionally language-agnostic about the QUESTION
# (the model reads any language); only the label vocabulary is fixed.
_INTENT_CLASSIFY_HEAD = """Classify this question for a document-search engine.
Respond with ONLY a JSON object, no other text:
{{"kind": "...", "term": "", "noun": "", "group_noun": ""}}

kind must be exactly one of:
- "topical": an ordinary question answered by reading passages (the default)
- "total_sources": asks how many documents/files the collection holds
- "term_mentions": asks how many documents mention or contain a specific \
term; put that term in "term"
- "distinct_type": asks how many distinct entities of some type exist; put \
the type noun in "noun"
- "type_association": asks how many X each Y has; put X in "noun" and Y in \
"group_noun"

When unsure, use "topical".

"""

_INTENT_QUESTION_LINE = "Question: {question}\n"

INTENT_CLASSIFY_PROMPT = _INTENT_CLASSIFY_HEAD + _INTENT_QUESTION_LINE

# Added to the classifier prompt when the date filter is on.
INTENT_DATE_CLAUSE = """Also give the dates the question asks about. Today is \
{today} ({weekday}). Add "start" and "end" to the JSON object, each as \
YYYY-MM-DD. Use null for an end the question leaves open. Use null for both \
when the question names no period of time.

"""

INTENT_CLASSIFY_DATE_PROMPT = _INTENT_CLASSIFY_HEAD + INTENT_DATE_CLAUSE + _INTENT_QUESTION_LINE

# The reply carries two more fields when the date filter is on.
INTENT_CLASSIFY_DATE_MAX_TOKENS = 160

_WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")


@dataclass(frozen=True)
class QueryIntent:
    """What one classification reply says about a question."""

    aggregate: AggregateQuery | None = None
    date_range: DateRange | None = None


class RequestIntent:
    """One question's classification, asked on first use and held by the request that made it."""

    def __init__(self, classify: Callable[[], QueryIntent]) -> None:
        self._classify = classify
        self._intent: QueryIntent | None = None

    def get(self) -> QueryIntent:
        """The classification; the first call asks the model and later calls reuse it."""
        if self._intent is None:
            self._intent = self._classify()
        return self._intent


def intent_prompt(question: str, now: datetime | None) -> str:
    """The classifier prompt; it asks for a date range only when *now* is given."""
    if now is None:
        return INTENT_CLASSIFY_PROMPT.format(question=question)
    return INTENT_CLASSIFY_DATE_PROMPT.format(
        question=question, today=now.date().isoformat(), weekday=_WEEKDAYS[now.weekday()]
    )


def parse_llm_intent(text: str, now: datetime | None) -> QueryIntent:
    """Map the classifier's reply to a route and, when *now* is given, a date range."""
    date_range = None if now is None else parse_llm_date_range(text, now)
    return QueryIntent(aggregate=parse_llm_aggregate(text), date_range=date_range)


_LLM_KINDS = {
    "total_sources": AggregateKind.TOTAL_SOURCES,
    "term_mentions": AggregateKind.TERM_MENTIONS,
    "distinct_type": AggregateKind.DISTINCT_TYPE,
    "type_association": AggregateKind.TYPE_ASSOCIATION,
}


def parse_llm_aggregate(text: str) -> AggregateQuery | None:
    """Map the classifier's reply to a route, or ``None`` for no route.

    Conservative on every axis: anything malformed, unknown, "topical", or
    missing a required field yields ``None``, which sends the question to
    ordinary retrieval -- the same harmless degrade as a deterministic miss.
    ``UNSUPPORTED`` is never produced here; declining is reserved for the
    deterministic layer, whose patterns prove the question is count-shaped.
    """
    data = first_json_object(text)
    if data is None:
        return None
    raw_kind = data.get("kind", "")
    # A non-string kind (list, dict) is malformed, not a crash: an unhashable
    # value would raise TypeError inside dict.get.
    kind = _LLM_KINDS.get(raw_kind) if isinstance(raw_kind, str) else None
    if kind is None:
        return None
    term = str(data.get("term", "") or "").strip()
    noun = str(data.get("noun", "") or "").strip()
    group_noun = str(data.get("group_noun", "") or "").strip()
    required_ok = {
        AggregateKind.TOTAL_SOURCES: True,
        AggregateKind.TERM_MENTIONS: bool(term),
        AggregateKind.DISTINCT_TYPE: bool(noun),
        AggregateKind.TYPE_ASSOCIATION: bool(noun and group_noun),
    }[kind]
    if not required_ok:
        return None
    return AggregateQuery(kind, term=term, noun=noun, group_noun=group_noun)


# Fewer tokens than this cannot stand alone ("Why?", "how much?"). A script the
# ASCII splitter yields no tokens for lands here too and keeps the rewrite.
_STANDALONE_MIN_TOKENS = 3

# Splits on everything but ASCII alphanumerics: only ASCII words count toward
# the standalone threshold, so a question in another script is never judged
# standalone by word count alone.
_ASCII_WORD_SPLIT_RE = re.compile(r"[^0-9A-Za-z]+")


def refers_to_history(question: str, lang: QueryLanguage | None = None) -> bool:
    """Whether *question* needs earlier turns to be searchable on its own."""
    lang = lang or query_language()
    tokens = [t for t in _ASCII_WORD_SPLIT_RE.split(question) if t]
    if len(tokens) < _STANDALONE_MIN_TOKENS:
        return True
    return lang.follow_up_pattern.search(question) is not None

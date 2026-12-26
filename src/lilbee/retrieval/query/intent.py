"""Query intent: one model call that routes count and known-item questions in any language.

Top-k similarity retrieval answers topical questions. Two other question
shapes reach the same pipe and fail structurally:

- A known-item lookup ("summarize the harbor survey") names the thing it
  wants; the answer is a document, not a ranking.
- An aggregate ("how many documents mention the observatory") is a property
  of the whole corpus; the top 20 of 500k chunks cannot count anything.

The chat model reads the question and names the route, so no word list in
lilbee decides what a question means. A missed route degrades to topical
retrieval, which handles the query the way it always has. Only language-neutral
shapes (filenames, quoting, token splitting) are defined in this module.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

from lilbee.core.llm_json import first_json_object
from lilbee.core.token_pattern import TOKEN_RE, compile_token_pattern, no_token_after, token_unit
from lilbee.providers.base import ChatMessage
from lilbee.runtime.temporal import DateRange, parse_llm_date_range


class IntentKind(StrEnum):
    """The route the intent call names for a question."""

    TOPICAL = "topical"
    KNOWN_ITEM = "known_item"
    TOTAL_SOURCES = "total_sources"
    TERM_MENTIONS = "term_mentions"
    DISTINCT_TYPE = "distinct_type"
    TYPE_ASSOCIATION = "type_association"
    RECORD_COUNT = "record_count"


@dataclass(frozen=True)
class AggregateQuery:
    """A count question the intent call named.

    ``term`` is the counted phrase of a term-mention question. ``noun`` is the
    record type name the call took from the library's list, and ``group_noun``
    the per-group type of an association question.
    """

    kind: IntentKind
    term: str = ""
    noun: str = ""
    group_noun: str = ""


# Filename-shaped tokens: a path-ish word with a known document extension.
# No spaces: a name containing them arrives quoted and the quote pattern
# catches it; allowing spaces here would swallow leading sentence words.
# Language-neutral: filenames look the same in every language.
_FILENAME_RE = compile_token_pattern(
    token_unit(r"_.\-")
    + token_unit(r"_./\-")
    + r"*\.(?:pdf|md|txt|docx?|rst|html?|epub|csv|py|rs|js|ts|java|go)"
    + no_token_after("_")
)

# Quoted names: 'harbor survey 2002' / "harbor survey 2002". A quote only
# delimits when the pair matches and neither end touches a word from the
# outside, so contractions and possessives ("what's", "Alice's") never pair
# into a phantom name; double-quoted names may contain apostrophes.
_QUOTED_RE = re.compile(r"(?<!\w)\"([^\"]{2,80})\"(?!\w)|(?<!\w)'([^']{2,80})'(?!\w)")


def document_references(question: str) -> list[str]:
    """Filenames and quoted names in *question*, best-first.

    Filenames beat quoted names; both are resolved against real source
    metadata by the caller, so a wrong candidate costs one lookup, not a
    wrong route.
    """
    candidates: list[str] = []
    for m in _FILENAME_RE.finditer(question):
        candidates.append(m.group(0).strip())
    for m in _QUOTED_RE.finditer(question):
        quoted = (m.group(1) or m.group(2)).strip()
        if quoted:
            candidates.append(quoted)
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


def _tokens(text: str) -> list[str]:
    """Folded tokens of *text*: runs of letters, digits, marks and joined joiners."""
    tokens: list[str] = TOKEN_RE.findall(_fold(text))
    return tokens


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


def _same_title(left: list[str], right: list[str]) -> bool:
    """Whether two token lists are one title, give or take one leading word.

    The leading word is the article that one side writes and the other omits
    ("the prince" and "Prince"). It is dropped in any language, from one side
    only, so "report" never resolves "Annual Report 2020".
    """
    if not left or not right:
        return False
    return left == right or left[1:] == right or left == right[1:]


def matches_title(title: str, filename: str) -> bool:
    """Whether *filename*'s stem is the document *title* names, token-exactly."""
    return _same_title(_tokens(title), _tokens(Path(filename).stem))


def matches_stored_title(title: str, stored: str | None) -> bool:
    """Whether the stored document title is what *title* names, token-exactly.

    Covers documents whose ingested title (markdown H1, extraction metadata)
    differs from their filename, so a title that names a note's heading routes
    to the note.
    """
    return bool(stored) and _same_title(_tokens(title), _tokens(stored or ""))


# Answer budget for the classification call: one small JSON object.
INTENT_CLASSIFY_MAX_TOKENS = 96

# The question may be in any language; only the label vocabulary is fixed.
_INTENT_CLASSIFY_HEAD = """Classify this question for a document-search engine. \
The question may be in any language.
Reply with ONLY one JSON object:
{{"kind": "<kind>", "term": "", "type": "", "group_type": "", "title": ""}}

kind is one of:
- "topical": a question answered by reading passages, including a question \
about a number that a document states (for example how many seats a room \
has). This is the default.
- "total_sources": asks how many documents the whole collection holds, \
indexed or stored.
- "term_mentions": asks how many documents mention one named term; put the \
term in "term".
- "distinct_type": asks how many DIFFERENT (unique) values of one record \
type exist; put the type name in "type".
- "record_count": asks how many records of one record type are filed in \
total, with no word about different or unique values; put the type name in \
"type".
- "type_association": asks how many records of one type each value of \
another type has; put the counted type in "type" and the other in \
"group_type".
- "known_item": asks for a whole named document, as a question or as an \
order (summarize it, describe it, say what it is about); put the title, \
with no leading article, in "title". A question about one fact, person or \
event inside a named document is "topical", not "known_item".

Record types of this collection: {types}. Put the exact name from this list \
in "type" and "group_type", whatever language the question uses.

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

# What the prompt lists when the library holds no record types.
NO_RECORD_TYPES = "none"

# A small model names the whole-library count for questions about the content, so
# that route stands only when two yes/no calls agree. The examples cover several
# languages and give the model the shape of the answer.
_CONFIRM_TURNS_QUESTION = (
    "Does this question ask for the size of the library itself, counted in documents "
    "or files, and not for something written inside a document?"
)
_CONFIRM_MESSAGE_QUESTION = (
    "Does this question ask how many documents or files are kept, rather than about "
    "what one of them says?"
)

_CONFIRM_EXAMPLES = (
    ("How many files have I added here?", "yes"),
    ("How many eggs does the recipe need?", "no"),
    ("What is the total number of files in this library?", "yes"),
    ("Who signed the agreement?", "no"),
    ("¿Cuántos archivos tengo guardados?", "yes"),
    ("Wer hat den Mietvertrag unterschrieben?", "no"),
    ("Wie viele Dateien sind gespeichert?", "yes"),
    ("What colour is the door?", "no"),
    ("Combien de fichiers as-tu indexés ?", "yes"),
    ("Combien de chaises faut-il pour la salle ?", "no"),
    ("how many files", "yes"),
    ("frost", "no"),
    ("Summarize the lease.", "no"),
)

# The one-message check ends with this label, and a model can repeat it.
_ANSWER_LABEL = "Answer:"

_CONFIRM_REPLY_RE = re.compile(rf"\W*(?:{_ANSWER_LABEL}\W*)?yes\b", re.IGNORECASE)


@dataclass(frozen=True)
class QueryIntent:
    """What one classification reply says about a question."""

    aggregate: AggregateQuery | None = None
    date_range: DateRange | None = None
    title: str = ""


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


def intent_prompt(question: str, now: datetime | None, type_names: list[str]) -> str:
    """The classifier prompt; it asks for a date range only when *now* is given."""
    types = ", ".join(type_names) or NO_RECORD_TYPES
    if now is None:
        return INTENT_CLASSIFY_PROMPT.format(question=question, types=types)
    return INTENT_CLASSIFY_DATE_PROMPT.format(
        question=question,
        types=types,
        today=now.date().isoformat(),
        weekday=_WEEKDAYS[now.weekday()],
    )


def total_sources_checks(question: str) -> tuple[list[ChatMessage], list[ChatMessage]]:
    """The two yes/no conversations that must both confirm a whole-library count.

    The first gives the examples as chat turns, the second in one message, and each
    words the question its own way. A model that guesses in one rarely guesses the
    same way in the other.
    """
    ask = f"{_CONFIRM_TURNS_QUESTION} Answer yes or no."
    turns: list[ChatMessage] = []
    for index, (example, answer) in enumerate(_CONFIRM_EXAMPLES):
        head = f"{ask}\n" if index == 0 else ""
        turns.append({"role": "user", "content": f"{head}Question: {example}"})
        turns.append({"role": "assistant", "content": answer})
    turns.append({"role": "user", "content": f"Question: {question}"})
    examples = "\n".join(f"Question: {q}\n{_ANSWER_LABEL} {a}" for q, a in _CONFIRM_EXAMPLES)
    ask = f"{_CONFIRM_MESSAGE_QUESTION} Answer yes or no."
    single: list[ChatMessage] = [
        {
            "role": "user",
            "content": f"{ask}\n\n{examples}\nQuestion: {question}\n{_ANSWER_LABEL}",
        }
    ]
    return turns, single


def confirms(reply: str) -> bool:
    """Whether a yes/no reply says yes."""
    return _CONFIRM_REPLY_RE.match(reply) is not None


def parse_llm_intent(text: str, now: datetime | None) -> QueryIntent:
    """Map the classifier's reply to a route and, when *now* is given, a date range."""
    date_range = None if now is None else parse_llm_date_range(text, now)
    data = first_json_object(text)
    if data is None:
        return QueryIntent(date_range=date_range)
    try:
        kind = IntentKind(data.get("kind", ""))
    except ValueError:
        kind = None
    term = _field(data, "term")
    noun = _field(data, "type")
    group_noun = _field(data, "group_type")
    title = _field(data, "title")
    aggregate = _aggregate(kind, term, noun, group_noun)
    return QueryIntent(
        aggregate=aggregate,
        date_range=date_range,
        title=title if kind is IntentKind.KNOWN_ITEM else "",
    )


def _field(data: dict[str, Any], name: str) -> str:
    """The reply's text field *name*, stripped; empty for a missing or non-text value."""
    value = data.get(name)
    return value.strip() if isinstance(value, str) else ""


def _aggregate(
    kind: IntentKind | None, term: str, noun: str, group_noun: str
) -> AggregateQuery | None:
    """The count the reply names, or ``None`` when it names none or omits a required field."""
    if kind is None or kind in (IntentKind.TOPICAL, IntentKind.KNOWN_ITEM):
        return None
    required_ok = {
        IntentKind.TOTAL_SOURCES: True,
        IntentKind.TERM_MENTIONS: bool(term),
        IntentKind.DISTINCT_TYPE: bool(noun),
        IntentKind.RECORD_COUNT: bool(noun),
        IntentKind.TYPE_ASSOCIATION: bool(noun and group_noun),
    }[kind]
    if not required_ok:
        return None
    return AggregateQuery(kind, term=term, noun=noun, group_noun=group_noun)

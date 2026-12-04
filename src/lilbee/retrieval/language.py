"""Language packs for query understanding.

ALL language-specific patterns for intent detection and noun matching live
here, mirroring ``cli/tui/messages.py``: parsing logic consumes the active
pack instead of hardcoding English, so supporting another language means
adding a pack, not editing parsers. English is the only shipped pack; the
accessor grows config-driven selection when a second pack exists.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class RecordLanguage:
    """The language-specific shapes of a record count question and of a record's dates.

    A record is a multi-field fact (a flight: date, aircraft, route). The same
    date shapes find a record's date in a document and a date filter in a
    question, so both live here.
    """

    # Month names in calendar order; a month group of a date pattern is a name or a number.
    month_names: tuple[str, ...]
    # An embeddable regex (no named groups) for one full calendar date.
    date_fragment: str
    # Date shapes, most specific first, with the named groups year, month and day.
    date_patterns: tuple[re.Pattern[str], ...]
    # "between D1 and D2": an inclusive range, with the groups start and end.
    range_pattern: re.Pattern[str]
    # The first word after "how many [distinct]" is the thing counted.
    counted_word_pattern: re.Pattern[str]
    # Text right after the counted word that makes it a unit of measure ("flights of stairs").
    unit_of_pattern: re.Pattern[str]
    # A verb of flying: it turns "times" and "aircraft" into counts of flights.
    flight_verb_pattern: re.Pattern[str]
    # "each X" / "per X" names the group of a per-group count.
    group_pattern: re.Pattern[str]
    # Words just before an airport code that say it is the origin or the destination.
    origin_cue_pattern: re.Pattern[str]
    destination_cue_pattern: re.Pattern[str]
    # A time filter this pack cannot apply ("last month", "since", "before").
    unparsed_filter_pattern: re.Pattern[str]


@dataclass(frozen=True)
class QueryLanguage:
    """Everything language-specific the query-understanding layer consumes.

    The patterns encode question *shapes*, not vocabulary lists: a pack for
    another language supplies its own shapes (word order included), and the
    parsing logic in ``query.intent`` stays untouched.
    """

    code: str
    # "document 214", "doc #47": a document noun followed by a short identifier.
    doc_ref_pattern: re.Pattern[str]
    # Generic nouns that follow a document noun in topical questions ("the
    # documents mention...", "which document says..."); never identifiers.
    ref_stopwords: frozenset[str]
    # Count-question shapes; routing rules live in ``query.intent.parse_aggregate``.
    how_many_pattern: re.Pattern[str]
    total_pattern: re.Pattern[str]
    association_pattern: re.Pattern[str]
    per_pattern: re.Pattern[str]
    distinct_pattern: re.Pattern[str]
    term_mention_pattern: re.Pattern[str]
    # Leading article stripped from a counted term ("the observatory").
    leading_article_pattern: re.Pattern[str]
    # Known-item question shapes ("summarize X", "what is X about"): each
    # captures a candidate document title, resolved token-exactly against
    # source names by the caller. Shapes, not vocabulary: a wrong candidate
    # costs one lookup, never a wrong route.
    known_item_patterns: tuple[re.Pattern[str], ...]
    # A question that leans on earlier turns: a follow-up opener at the start
    # or a pronoun/reference word anywhere. A false positive costs one rewrite
    # call; a miss searches the question as typed.
    follow_up_pattern: re.Pattern[str]
    # Spelling variants of a noun phrase (singular/plural) for entity-type
    # matching; morphology is the most language-specific piece of all.
    noun_variants: Callable[[str], set[str]]
    records: RecordLanguage


# Plural forms the suffix rules below can't produce, mapped both ways.
_EN_IRREGULAR_PLURALS = {
    "person": "people",
    "man": "men",
    "woman": "women",
    "child": "children",
    "foot": "feet",
    "tooth": "teeth",
    "mouse": "mice",
    "goose": "geese",
}
_EN_IRREGULAR_SINGULARS = {plural: singular for singular, plural in _EN_IRREGULAR_PLURALS.items()}


def _english_noun_variants(noun: str) -> set[str]:
    """Normalized spelling variants of a noun phrase: itself plus
    singular/plural forms of its last word ("tail numbers" ~ "tail number",
    "people" ~ "person"). Over-generated junk forms match nothing; a missed
    form only fails to resolve, never resolves wrongly.
    """
    normalized = " ".join(noun.strip().lower().split())
    if not normalized:
        return set()
    head, _, last = normalized.rpartition(" ")
    prefix = head + " " if head else ""
    forms = {last}
    if last in _EN_IRREGULAR_PLURALS:
        forms.add(_EN_IRREGULAR_PLURALS[last])
    if last in _EN_IRREGULAR_SINGULARS:
        forms.add(_EN_IRREGULAR_SINGULARS[last])
    if last.endswith("ies") and len(last) > len("ies"):
        forms.add(last[:-3] + "y")
    if last.endswith("y"):
        forms.add(last[:-1] + "ies")
    if last.endswith(("ses", "xes", "zes", "ches", "shes")):
        forms.add(last[:-2])
    forms.add(last[:-1] if last.endswith("s") else last + "s")
    return {prefix + form for form in forms}


# Nouns that name the corpus's units rather than entities within them. A
# count over these is a document scan; a count over an entity noun (people,
# aircraft) needs extracted records and must NOT route to the scan, because
# the scan answers "N documents", a different question than the one asked.
_EN_CORPUS_NOUNS = (
    r"(?:documents|sources|files|pages|chunks|passages|books|novels|texts|works"
    r"|articles|papers|reports|letters|stories|entries|records|notes|emails"
    r"|posts|volumes|manuscripts)"
)
# "how many of these books ...", "how many of the stories ...".
_EN_OF_THESE = r"(?:of\s+(?:these|those|the|my|our)\s+)?"

_EN_MONTHS = (
    "january", "february", "march", "april", "may", "june", "july",
    "august", "september", "october", "november", "december",
)  # fmt: skip
_EN_MONTH_ALTERNATION = "|".join(_EN_MONTHS)
_EN_ORDINAL = r"(?:st|nd|rd|th)?"
_EN_DATE_SHAPES = (
    r"\b(?P<year>\d{4})-(?P<month>\d{2})-(?P<day>\d{2})\b",
    rf"\b(?P<day>\d{{1,2}}){_EN_ORDINAL}\s+(?P<month>{_EN_MONTH_ALTERNATION}),?\s+(?P<year>\d{{4}})\b",
    rf"\b(?P<month>{_EN_MONTH_ALTERNATION})\s+(?P<day>\d{{1,2}}){_EN_ORDINAL},?\s+(?P<year>\d{{4}})\b",
    rf"\b(?P<month>{_EN_MONTH_ALTERNATION}),?\s+(?P<year>\d{{4}})\b",
    rf"\b(?P<day>\d{{1,2}}){_EN_ORDINAL}\s+(?P<month>{_EN_MONTH_ALTERNATION})\b",
    rf"\b(?P<month>{_EN_MONTH_ALTERNATION})\s+(?P<day>\d{{1,2}}){_EN_ORDINAL}\b",
    rf"\b(?:in|during|of)\s+(?P<month>{_EN_MONTH_ALTERNATION})\b",
    r"\b(?P<year>(?:19|20)\d{2})\b",
)

ENGLISH_RECORDS: RecordLanguage = RecordLanguage(
    month_names=_EN_MONTHS,
    date_fragment=(
        r"(?i:\b(?:\d{4}-\d{2}-\d{2}"
        rf"|\d{{1,2}}{_EN_ORDINAL}\s+(?:{_EN_MONTH_ALTERNATION}),?\s+\d{{4}}"
        rf"|(?:{_EN_MONTH_ALTERNATION})\s+\d{{1,2}}{_EN_ORDINAL},?\s+\d{{4}})\b)"
    ),
    date_patterns=tuple(re.compile(shape, re.IGNORECASE) for shape in _EN_DATE_SHAPES),
    range_pattern=re.compile(
        r"\bbetween\s+(?P<start>.+?)\s+and\s+(?P<end>.+?)[?.!\s]*$", re.IGNORECASE
    ),
    counted_word_pattern=re.compile(
        r"^\s*(?:roughly\s+|approximately\s+|about\s+)?how\s+many\s+"
        r"(?:(?:distinct|unique|different)\s+)?(\w+)",
        re.IGNORECASE,
    ),
    unit_of_pattern=re.compile(r"^\s+of\b", re.IGNORECASE),
    flight_verb_pattern=re.compile(r"\b(?:fly|flies|flew|flown|flying)\b", re.IGNORECASE),
    group_pattern=re.compile(r"\b(?:each|per|every)\s+(\w+)", re.IGNORECASE),
    origin_cue_pattern=re.compile(
        r"\b(?:from|departed(?:\s+from)?|departing(?:\s+from)?|left|leaving)\s*$", re.IGNORECASE
    ),
    destination_cue_pattern=re.compile(
        r"\b(?:to|into|(?:landed|landing|arrived|arriving)(?:\s+(?:at|in))?)\s*$", re.IGNORECASE
    ),
    unparsed_filter_pattern=re.compile(
        r"\b(?:before|after|since|until|till|during|within|yesterday|today"
        r"|(?:last|past|this|next|previous)\s+(?:day|week|month|quarter|year)s?|weeks?|quarter)\b",
        re.IGNORECASE,
    ),
)

ENGLISH = QueryLanguage(
    code="en",
    doc_ref_pattern=re.compile(
        r"\b(?:document|doc|file|exhibit|attachment|report)\s+#?([\w][\w.-]{0,23})\b",
        re.IGNORECASE,
    ),
    ref_stopwords=frozenset(
        {"that", "which", "the", "this", "these", "those", "it", "them", "was", "is", "are"}
    ),
    how_many_pattern=re.compile(
        r"^\s*(?:roughly\s+|approximately\s+|about\s+)?how\s+many\b", re.IGNORECASE
    ),
    # "how many documents are there/indexed/do you have/have you got": totals.
    total_pattern=re.compile(
        r"how\s+many\s+" + _EN_OF_THESE + _EN_CORPUS_NOUNS + r"\s*"
        r"(?:are\s+(?:there|indexed|in\s+the\s+index)"
        r"|(?:do\s+(?:you|i|we)\s+have|have\s+(?:you|i|we)\s+got)"
        r"|do(?:es)?\s+.*\b(?:index|corpus|vault)\b.*)?[?\s]*$",
        re.IGNORECASE,
    ),
    # "how many X is each Y associated with" / "how many X per Y": typed
    # association counts over extracted entities.
    association_pattern=re.compile(
        r"how\s+many\s+(.+?)\s+(?:is|are)\s+each\s+(.+?)\s+"
        r"(?:associated\s+with|linked\s+to|recorded\s+(?:for|against))",
        re.IGNORECASE,
    ),
    per_pattern=re.compile(r"how\s+many\s+(.+?)\s+per\s+(.+?)[?.\s]*$", re.IGNORECASE),
    # "how many distinct/unique X ...": typed distinct counts.
    distinct_pattern=re.compile(
        r"how\s+many\s+(?:distinct|unique|different)\s+(.+?)"
        r"(?:\s+(?:are|were|is|exist)\b.*)?[?.\s]*$",
        re.IGNORECASE,
    ),
    # "how many <corpus noun> mention/contain/reference X": term-mention
    # counts, including "of these/those" phrasing ("how many of these books
    # mention blood"). Entity nouns deliberately fall through (see
    # _EN_CORPUS_NOUNS).
    term_mention_pattern=re.compile(
        r"how\s+many\s+" + _EN_OF_THESE + _EN_CORPUS_NOUNS + r"\s+"
        r"(?:mention|mentions|mentioning|contain|contains|containing|reference|references|referencing|discuss|discussing)\s+"
        r"(.+?)[?.\s]*$",
        re.IGNORECASE,
    ),
    leading_article_pattern=re.compile(r"^(?:the|a|an)\s+", re.IGNORECASE),
    known_item_patterns=(
        re.compile(r"^\s*(?:please\s+)?summari[sz]e\s+(.+?)[?.!\s]*$", re.IGNORECASE),
        re.compile(r"^\s*(?:please\s+)?describe\s+(.+?)[?.!\s]*$", re.IGNORECASE),
        re.compile(r"^\s*what\s+is\s+(.+?)\s+about[?.!\s]*$", re.IGNORECASE),
        re.compile(
            r"^\s*(?:give\s+me\s+)?(?:a\s+|an\s+)?(?:summary|overview)\s+of\s+(.+?)[?.!\s]*$",
            re.IGNORECASE,
        ),
    ),
    follow_up_pattern=re.compile(
        r"^\s*(?:and|but|so|or|also|then|what about|how about)\b"
        r"|\b(?:it|its|they|them|their|theirs|he|him|his|she|her|hers|this|that"
        r"|these|those|one|ones|same|there|again|above|earlier|previous|former"
        r"|latter|else|another|other)\b",
        re.IGNORECASE,
    ),
    noun_variants=_english_noun_variants,
    records=ENGLISH_RECORDS,
)

_PACKS = {ENGLISH.code: ENGLISH}


def query_language() -> QueryLanguage:
    """The active language pack.

    English is the only shipped pack; when more exist this resolves from
    the configured language instead of a constant.
    """
    return _PACKS["en"]


def noun_variants(noun: str) -> set[str]:
    """Spelling variants of *noun* under the active language pack."""
    return query_language().noun_variants(noun)

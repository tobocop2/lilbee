"""Cross-source synthesis pages and per-source batched generation.

Two related orchestrators live here:

- ``generate_synthesis_page`` and friends produce a single
  cross-source page from a concept cluster spanning 3+ documents.
- ``generate_source_batch`` issues one LLM call per source (one per group
  of sections when the source does not fit the prompt) that
  emits sections for every pre-extracted entity plus 3-5 LLM-curated
  concepts; the response is split into per-section bodies and each
  section is finalized via :func:`finalize_section`.

The shared output-parsing helpers (``_split_batched_output``,
``_prefix_heading``, ``match_label``) cover both paths.
"""

from __future__ import annotations

import functools
import json
import logging
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any, TypeGuard

import yaml

from lilbee.app.services import get_services
from lilbee.core.config import Config, WikiEntityMode
from lilbee.core.text import clean_label_for_display, make_slug
from lilbee.data.store import CitationRecord, SearchChunk, SourceType, Store
from lilbee.providers.base import LLMProvider, StructuredOutputRefusedError
from lilbee.wiki.batch import (
    finalize_section,
    hash_existing_sources,
    match_label,
)
from lilbee.wiki.citations import (
    ParsedCitation,
    parse_wiki_citations,
    resolve_multi_source_citations,
)
from lilbee.wiki.entity_extractor import EntityKind, ExtractedEntity
from lilbee.wiki.entity_extractor.base import mention_rows_by_source
from lilbee.wiki.entity_extractor.factory import effective_entity_mode
from lilbee.wiki.entity_extractor.llm_tagged import SubjectMatcher
from lilbee.wiki.grammar import CITATION_BLOCK_COMMENT, CITATION_BLOCK_SEP
from lilbee.wiki.page import (
    chunk_budget_tokens,
    chunks_fit_budget,
    chunks_to_text,
    generate_page,
    prompt_overhead_tokens,
    request_wiki_text,
    truncate_chunks_to_budget,
)
from lilbee.wiki.persistence import write_pending_marker
from lilbee.wiki.section_select import plan_section_groups
from lilbee.wiki.shared import (
    PENDING_PARSE_MARKER_PREFIX,
    PendingKind,
    WikiSubdir,
)
from lilbee.wiki.stats import BuildStats

log = logging.getLogger(__name__)

# Section headers the batch parser recognizes: H1 (``# Name``) or H2
# (``## Name``). The name capture is anchored to the rest of the line so
# labels like ``## Brake System (hydraulic)`` still parse. Bold lines are
# not headers: a mid-body ``**emphasis**`` would otherwise truncate its
# section and open a bogus one.
_SECTION_HEADER_RE = re.compile(r"^##?[ \t]+(?P<name>[^\n]+?)[ \t]*$", re.MULTILINE)

# Machine-readable concept declaration the batched prompt requires when
# concept curation is on. Only a declared name may open a concept section.
_CONCEPT_DECLARATION_LABEL = "CONCEPTS"
_CONCEPT_DECLARATION_PREFIX = f"{_CONCEPT_DECLARATION_LABEL}:"
_CONCEPT_DECLARATION_SEPARATOR = ";"

# The same contract for the subjects of an ``llm_tagged`` build.
_ENTITY_DECLARATION_LABEL = "ENTITIES"
_ENTITY_DECLARATION_PREFIX = f"{_ENTITY_DECLARATION_LABEL}:"

# Markdown decoration models wrap the declaration line in: blockquote and
# heading markers, bold/italic runs, inline code. Stripped from the line and
# from each parsed label. The labels stay on one line, so only spaces and tabs
# are tolerated around the colon.
_CONCEPT_LABEL_DECORATION = " \t*_`"
_CONCEPT_DECLARATION_RE = re.compile(
    rf"^[ \t>#*_`]*{_CONCEPT_DECLARATION_LABEL}[*_`]*[ \t]*:[ \t]*(?P<labels>[^\n]+)$",
    re.MULTILINE | re.IGNORECASE,
)
_ENTITY_DECLARATION_RE = re.compile(
    rf"^[ \t>#*_`]*{_ENTITY_DECLARATION_LABEL}[*_`]*[ \t]*:[ \t]*(?P<labels>[^\n]+)$",
    re.MULTILINE | re.IGNORECASE,
)
_DECLARATION_RES = (_CONCEPT_DECLARATION_RE, _ENTITY_DECLARATION_RE)

# Cap on the published concept names fed back into the batch prompt for reuse.
# The list is a nudge toward established names, not a complete index, and an
# uncapped one eats the whole chunk budget on a large wiki.
_MAX_REUSE_CONCEPT_LABELS = 50

# Most single-entity retries one source batch may spend on entities it lost.
_MAX_ENTITY_RETRIES = 8

_FORMAT_PLACEHOLDER = "{format_instruction}"
_STRUCTURED_SCHEMA_NAME = "wiki_batch"


class BatchFormat(StrEnum):
    """Answer format a batched wiki call asks the model for."""

    MARKDOWN = "markdown"
    JSON = "json"


def generate_synthesis_page(
    topic: str,
    source_names: list[str],
    chunks_by_source: dict[str, list[SearchChunk]],
    provider: LLMProvider,
    store: Store,
    config: Config,
    stats: BuildStats | None = None,
) -> Path | None:
    """Generate a single synthesis page for a concept cluster.
    Returns the path to the generated page, or None on failure.
    """
    all_chunks = [c for cs in chunks_by_source.values() for c in cs]
    if not all_chunks:
        log.warning("No chunks for synthesis topic %r, skipping", topic)
        return None

    source_list = "\n".join(f"- {name}" for name in sorted(source_names))
    template = config.wiki_synthesis_prompt
    display_topic = clean_label_for_display(topic)
    render = functools.partial(template.format, topic=display_topic, source_list=source_list)
    # Budget against the prompt as it renders: the source list is a per-call
    # substitution the raw template does not carry.
    all_chunks = truncate_chunks_to_budget(all_chunks, config, render(chunks_text=""))
    prompt = render(chunks_text=chunks_to_text(all_chunks))
    slug = make_slug(topic)

    source_hashes = hash_existing_sources(source_names)

    def resolver(parsed: list[ParsedCitation]) -> list[CitationRecord]:
        return resolve_multi_source_citations(parsed, source_names, source_hashes, chunks_by_source)

    return generate_page(
        label=topic,
        prompt=prompt,
        chunks=all_chunks,
        citation_resolver=resolver,
        page_type=WikiSubdir.SYNTHESIS,
        slug=slug,
        source_names=source_names,
        provider=provider,
        store=store,
        config=config,
        stats=stats,
    )


def _split_batched_output(
    text: str,
    expected_entity_labels: set[str],
    expected_concept_labels: set[str] | None = None,
) -> dict[str, tuple[EntityKind, str]]:
    """Parse the batched LLM response into per-label bodies.

    Splits on H1/H2 headers, then binds each header to an expected entity
    label or to a concept the response declared, via :func:`match_label`:
    entities win ties, but an exact match in either set beats any substring
    match. A header matching neither is dropped as noise. Labels whose section
    could not be recovered are simply absent from the result; the caller
    loops over the expected sets to write their PENDING markers.
    """
    # A ``## CONCEPTS: a; b`` declaration parses as an H2 header, and its text
    # substring-matches the labels it declares. Excised from the preamble only:
    # a body line starting with "concepts:" is section prose, not a declaration.
    preamble_end = _declaration_scope_end(text)
    preamble = text[:preamble_end]
    for declaration_re in _DECLARATION_RES:
        preamble = declaration_re.sub("", preamble)
    text = preamble + text[preamble_end:]
    concepts = expected_concept_labels or set()
    recovered: dict[str, tuple[EntityKind, str]] = {}
    matches = list(_SECTION_HEADER_RE.finditer(text))
    for i, match in enumerate(matches):
        name = match.group("name").strip()
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[start:end].strip()
        if not body:
            continue
        lowered = name.lower()
        kind_label = match_label(
            lowered,
            [(expected_entity_labels, EntityKind.ENTITY), (concepts, EntityKind.CONCEPT)],
        )
        if kind_label is None:
            log.info("Dropping section %r: matches no expected entity or declared concept", name)
            continue
        kind, label = kind_label
        if label in recovered:
            log.info("Dropping section %r: label %r already has a section", name, label)
            continue
        recovered[label] = (kind, _prefix_heading(label, body))
    return recovered


def _declaration_scope_end(text: str) -> int:
    """End of the preamble a CONCEPTS declaration may occupy.

    The prompt requires the declaration before any section, so the scope ends
    at the first section header. A declaration rendered as a header is itself
    part of the preamble and does not end the scope.
    """
    for match in _SECTION_HEADER_RE.finditer(text):
        if not any(declaration_re.search(match.group(0)) for declaration_re in _DECLARATION_RES):
            return match.start()
    return len(text)


def _parse_declaration(text: str, declaration_re: re.Pattern[str]) -> set[str]:
    """Read the labels of the declaration line *declaration_re* matches in the preamble.

    An absent declaration declares nothing, so every header outside the expected
    entities is noise. Only the preamble before the first section header is
    searched, per the prompt contract that a declaration comes before any
    section; body prose starting with "concepts:" is content.
    """
    match = declaration_re.search(text[: _declaration_scope_end(text)])
    if match is None:
        return set()
    parts = match.group("labels").split(_CONCEPT_DECLARATION_SEPARATOR)
    stripped = (part.strip(_CONCEPT_LABEL_DECORATION) for part in parts)
    return {part for part in stripped if part}


def _parse_declared_concepts(text: str) -> set[str]:
    """Read the ``CONCEPTS: a; b; c`` line the batched prompt requires."""
    return _parse_declaration(text, _CONCEPT_DECLARATION_RE)


def _prefix_heading(label: str, body: str) -> str:
    """Rebuild the section's ``# Label`` H1 from the label it was bound to.

    Splitting consumes the model's own header line. Rebuilding the heading
    from the matched label rather than the model's wording keeps the
    title/body coherence gate reading the label the page is filed under,
    including when the header matched only as a substring of it.
    """
    return f"# {clean_label_for_display(label)}\n\n{body}"


def _existing_concept_labels(wiki_root: Path) -> list[str]:
    """Published concept slugs as spaced names, so rebuilds reuse established names.

    Capped at :data:`_MAX_REUSE_CONCEPT_LABELS`, taken in slug order so the same
    wiki renders the same prompt on every run.
    """
    concepts_dir = wiki_root / WikiSubdir.CONCEPTS
    if not concepts_dir.is_dir():
        return []
    labels = sorted({path.stem.replace("-", " ") for path in concepts_dir.rglob("*.md")})
    return labels[:_MAX_REUSE_CONCEPT_LABELS]


def _concept_instruction(
    existing_concepts: list[str], fmt: BatchFormat = BatchFormat.MARKDOWN
) -> str:
    """Concept-curation paragraph, including the declaration-line contract.

    Lives in code rather than in the writable prompt template: the declaration
    line is what the parser enforces, so overriding the template from settings
    cannot silently break section recovery.
    """
    reuse = ""
    if existing_concepts:
        reuse = (
            "Reuse these existing concept names verbatim when they fit: "
            f"{', '.join(existing_concepts)}.\n\n"
        )
    separator = f"{_CONCEPT_DECLARATION_SEPARATOR} "
    if fmt is BatchFormat.JSON:
        declaration = "List them in the `concepts` array before writing any section. "
    else:
        declaration = (
            f"Declare them on a single line as `{_CONCEPT_DECLARATION_PREFIX} "
            f"first{separator}second{separator}third` before writing anything else. "
        )
    return (
        "First, identify 3-5 CONCEPTS: abstract topics or domain terms "
        "from the source that deserve a standalone wiki page. Do NOT include "
        "pronouns, articles, or generic nouns.\n\n"
        f"{reuse}"
        f"{declaration}"
        "A section whose heading is neither a declared concept nor a listed "
        "entity is discarded.\n\n"
        "Then write a wiki section for each of the concepts you identified, "
        "PLUS one section for each NER ENTITY listed below.\n\n"
    )


def _subject_instruction(fmt: BatchFormat) -> str:
    """Subject-declaration paragraph for an ``llm_tagged`` batch call."""
    if fmt is BatchFormat.JSON:
        declaration = "List them in the `entities` array before writing any section. "
    else:
        declaration = (
            f"Declare them on a single line as `{_ENTITY_DECLARATION_PREFIX} "
            f"first{_CONCEPT_DECLARATION_SEPARATOR} second` right after the concepts line. "
        )
    return (
        "Also name the SUBJECTS of the source: the people, organisations, places and "
        "other proper names it mentions, each written exactly as the source writes it, "
        "in the source's own language. "
        f"{declaration}"
        "Then write a wiki section for each subject.\n\n"
    )


def _format_instruction(fmt: BatchFormat) -> str:
    """Output-format and citation-block paragraph for the batch prompt."""
    if fmt is BatchFormat.JSON:
        return (
            "Reply with one JSON object and nothing else. Its `sections` array "
            "holds one object per section: `heading` is the exact entity or "
            "concept name, and `body` is the section text with [^src1]-style "
            "citations. Its `citations` array holds one object per footnote you "
            "cited: `key` is the footnote key such as `src1`, and `excerpt` is "
            "the exact quoted text from the source.\n\n"
        )
    return (
        "Format each section exactly as:\n"
        "## Name\n"
        "{content with [^src1]-style citations}\n\n"
        "End the response with a citation block in this format:\n\n"
        f"{CITATION_BLOCK_SEP}\n"
        f"{CITATION_BLOCK_COMMENT}\n"
        '[^src1]: {source_name}, excerpt: "exact quoted text"\n'
        '[^src2]: {source_name}, excerpt: "exact quoted text"\n\n'
    )


def _batch_response_format(extract_concepts: bool, extract_subjects: bool) -> dict[str, Any]:
    """The json_schema request option for a structured batch call."""
    string = {"type": "string"}
    properties: dict[str, Any] = {
        "sections": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"heading": string, "body": string},
                "required": ["heading", "body"],
                "additionalProperties": False,
            },
        },
        "citations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"key": string, "excerpt": string},
                "required": ["key", "excerpt"],
                "additionalProperties": False,
            },
        },
    }
    if extract_concepts:
        properties["concepts"] = {"type": "array", "items": string}
    if extract_subjects:
        properties["entities"] = {"type": "array", "items": string}
    return {
        "type": "json_schema",
        "json_schema": {
            "name": _STRUCTURED_SCHEMA_NAME,
            "strict": True,
            "schema": {
                "type": "object",
                "properties": properties,
                "required": list(properties),
                "additionalProperties": False,
            },
        },
    }


def _recompose_structured(text: str, source: str) -> str | None:
    """Rebuild the markdown a batched answer given as JSON, or None when it is malformed."""
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    sections, citations = data.get("sections"), data.get("citations")
    concepts = data.get("concepts", [])
    subjects = data.get("entities", [])
    if not (
        _is_object_list(sections, "heading", "body")
        and _is_object_list(citations, "key", "excerpt")
        and _is_string_list(concepts)
        and _is_string_list(subjects)
    ):
        return None
    parts: list[str] = []
    separator = f"{_CONCEPT_DECLARATION_SEPARATOR} "
    if concepts:
        parts.append(f"{_CONCEPT_DECLARATION_PREFIX} {separator.join(concepts)}")
    if subjects:
        parts.append(f"{_ENTITY_DECLARATION_PREFIX} {separator.join(subjects)}")
    parts.extend(f"## {s['heading']}\n\n{s['body']}" for s in sections)
    if citations:
        lines = [CITATION_BLOCK_SEP, CITATION_BLOCK_COMMENT]
        # A footnote is one line: fold the line breaks a multi-line quote carries.
        lines.extend(
            f'[^{c["key"]}]: {source}, excerpt: "{" ".join(c["excerpt"].split())}"'
            for c in citations
        )
        parts.append("\n".join(lines))
    return "\n\n".join(parts)


def _is_string_list(value: object) -> TypeGuard[list[str]]:
    """True for a list whose items are all strings."""
    return isinstance(value, list) and all(isinstance(item, str) for item in value)


def _is_object_list(value: object, *keys: str) -> TypeGuard[list[dict[str, str]]]:
    """True for a list of dicts whose *keys* all hold strings."""
    return isinstance(value, list) and all(
        isinstance(item, dict) and all(isinstance(item.get(k), str) for k in keys) for item in value
    )


def _build_batch_prompt(
    source: str,
    entities: list[ExtractedEntity],
    chunks_text: str,
    concept_instruction: str,
    config: Config,
    fmt: BatchFormat = BatchFormat.MARKDOWN,
) -> str:
    """Render :attr:`Config.wiki_entity_batch_prompt` for one source call.

    An empty ``concept_instruction`` (the incremental-ingest hook) leaves the
    LLM writing entity sections only. Keeps the per-source batched call the
    single entry point whether or not concepts are requested.
    """
    entity_labels = ", ".join(clean_label_for_display(e.label) for e in entities) or "(none)"
    return config.wiki_entity_batch_prompt.format(
        source=source,
        entity_list=entity_labels,
        chunks_text=chunks_text,
        concept_instruction=concept_instruction,
        format_instruction=_format_instruction(fmt),
    )


def group_entities_by_primary_source(
    entities: list[ExtractedEntity],
) -> dict[str, list[ExtractedEntity]]:
    """Group entities under the source that mentions them most.

    Primary source = source with the highest chunk-ref count;
    lexicographic tiebreak. An entity with no refs is dropped
    silently (defensive: extractor always attaches refs, but a
    future extractor might not).
    """
    grouped: dict[str, list[ExtractedEntity]] = {}
    for entity in entities:
        if not entity.chunk_refs:
            continue
        counts: dict[str, int] = {}
        for ref in entity.chunk_refs:
            counts[ref.source] = counts.get(ref.source, 0) + 1
        primary = min(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0]
        grouped.setdefault(primary, []).append(entity)
    return grouped


@dataclass(frozen=True)
class DeclaredSubjects:
    """The subjects one concept call declared: written by this call, or by another."""

    here: list[ExtractedEntity] = field(default_factory=list)
    elsewhere: set[str] = field(default_factory=set)


def _row_keys(rows: list[dict[str, Any]]) -> set[tuple]:
    """Mention *rows* as comparable tuples."""
    return {(r["slug"], r["label"], r["mention_count"], tuple(r["chunk_indices"])) for r in rows}


class SubjectLedger:
    """The declared subjects of one build and the source that writes each of them."""

    def __init__(self, store: Store, config: Config, taken: Iterable[str]) -> None:
        self._store = store
        self._config = config
        self._taken = set(taken)
        self._cleared = store.wiki_mentions_cleared_token()
        self._sources: set[str] = set()
        self._matcher: SubjectMatcher | None = None
        self._owed: dict[str, list[ExtractedEntity]] = {}
        self._declarers: set[str] = set()
        self._spellings: dict[str, None] = {}  # every declared label, in declaration order
        # Keyed by identity: the matcher gives one object for one set of spellings.
        self._found: dict[int, ExtractedEntity] = {}

    def owed_sources(self) -> list[str]:
        """The sources that still have a subject to write, in name order."""
        return sorted(self._owed)

    def owed_through(self, source: str) -> int:
        """How many writers up to *source* in name order wait for a late turn."""
        return sum(writer <= source for writer in self._owed)

    def take(self, source: str) -> list[ExtractedEntity]:
        """The subjects *source* still has to write; each is handed out once."""
        return self._owed.pop(source, [])

    def declare(self, source: str, labels: set[str], own: set[str]) -> DeclaredSubjects:
        """Note the *labels* that *source* declared and give each new subject a writer.

        *own* holds the slugs the call already writes. A subject needs the mention
        floor over all sources; its writer is the source that names it most.
        """
        if not labels:
            return DeclaredSubjects()
        found = self._match().ground(sorted(labels))
        if not found:
            return DeclaredSubjects()
        self._declarers.add(source)
        self._spellings.update(dict.fromkeys(sorted(labels)))
        self._found.update((id(subject), subject) for subject in found)
        here: list[ExtractedEntity] = []
        elsewhere: set[str] = set()
        for subject in found:
            floor = self._config.wiki_entity_min_mentions
            if subject.slug in own or len(subject.chunk_refs) < floor:
                continue
            if subject.slug not in self._taken:
                self._taken.add(subject.slug)
                writer = next(iter(group_entities_by_primary_source([subject])))
                if writer == source:
                    here.append(subject)
                    continue
                self._owed.setdefault(writer, []).append(subject)
            elsewhere.add(subject.label)
        return DeclaredSubjects(here, elsewhere)

    def _match(self) -> SubjectMatcher:
        """The matcher over the chunks of every source, read once for the build."""
        if self._matcher is None:
            chunks: list[SearchChunk] = []
            for record in self._store.get_sources():
                self._sources.add(record["filename"])
                chunks.extend(
                    chunk.model_copy(update={"vector": []})
                    for chunk in self._store.get_chunks_by_source(
                        record["filename"], SourceType.DOCUMENT
                    )
                )
            self._matcher = SubjectMatcher(chunks)
        return self._matcher

    def record(self) -> None:
        """Keep a row for each source that names a declared subject, in one write.

        A source keeps its stored subjects while its text names them.
        """
        if not self._found:
            return
        matcher = self._match()
        stored: dict[str, list[dict[str, Any]]] = {}
        for row in self._store.wiki_mention_rows():
            stored.setdefault(row["source"], []).append(row)
        naming = set(self._declarers)
        named_here: dict[str, list[str]] = {}
        # The label of each subject goes first. A source can hold only another spelling.
        first = (subject.label for subject in self._found.values())
        for label in dict.fromkeys([*first, *self._spellings]):
            for name in matcher.naming(label):
                named_here.setdefault(name, []).append(label)
        for subject in self._found.values():
            naming.update(ref.source for ref in subject.chunk_refs)
        cap = self._config.wiki_stub_max_chunk_refs
        changed: dict[str, list[dict[str, Any]]] = {}
        for name in sorted(naming & self._sources):
            old = stored.get(name, [])
            labels = [row["label"] for row in old] + named_here.get(name, [])
            entities = matcher.ground(labels, source=name)
            rows = mention_rows_by_source(entities, cap).get(name, [])
            if _row_keys(rows) != _row_keys(old):
                changed[name] = rows
        self._store.replace_wiki_mentions_for_sources(changed, since_cleared=self._cleared)


def generate_source_batch(
    source: str,
    entities: list[ExtractedEntity],
    chunks: list[SearchChunk],
    provider: LLMProvider,
    store: Store,
    config: Config,
    *,
    extract_concepts: bool,
    written_concept_slugs: dict[str, str],
    subjects: SubjectLedger,
    stats: BuildStats | None = None,
) -> list[Path]:
    """Write the pages of *source*, one LLM call when its chunks fit the prompt.

    Returns the list of page paths written (entities + concepts
    combined). Every expected entity that produced no page leaves a
    PENDING marker under ``wiki/drafts/`` so the next build can retry,
    whether the parser missed its section, a downstream gate rejected
    it, or the LLM call itself failed. Concept slugs already written by
    an earlier source produce a PENDING-COLLISION marker on the losing
    side (see :func:`divert_concept_collision`).

    A source whose chunks do not fit one prompt gets one call for each group
    of sections, each carrying the chunks chosen for its sections, plus one
    concept call over the leading chunks.

    ``written_concept_slugs`` is the per-build ledger of
    slug → first_source. Callers share one dict across the per-source
    loop. The second source to propose a slug is the one that gets
    diverted to a collision marker.
    """
    stats = BuildStats.ensure(stats)
    if not chunks:
        return []
    existing_concepts = _existing_concept_labels(_wiki_root(config)) if extract_concepts else []
    budget = _batch_budget_tokens(source, entities, config, existing_concepts, extract_concepts)

    def write(
        batch: list[ExtractedEntity], batch_chunks: list[SearchChunk], *, with_concepts: bool
    ) -> list[Path]:
        return _write_batch(
            source,
            batch,
            batch_chunks,
            provider,
            store,
            config,
            extract_concepts=with_concepts,
            source_entities=entities,
            written_concept_slugs=written_concept_slugs,
            subjects=subjects,
            stats=stats,
        )

    if not entities or chunks_fit_budget(chunks, budget):
        return write(entities, chunks, with_concepts=extract_concepts)
    queries = get_services().embedder.embed_batch([entity.label for entity in entities])
    groups = plan_section_groups(
        source,
        entities,
        chunks,
        queries,
        lambda batch: _batch_budget_tokens(source, batch, config, [], False),
    )
    log.info("Writing %s in %d calls for %d sections", source, len(groups), len(entities))
    pages = write([], chunks, with_concepts=True) if extract_concepts else []
    for group in groups:
        pages.extend(write(group.entities, group.chunks, with_concepts=False))
    return pages


def _wiki_root(config: Config) -> Path:
    return config.data_root / config.wiki_dir


def _render_batch(
    source: str,
    config: Config,
    existing_concepts: list[str],
    batch: list[ExtractedEntity],
    fmt: BatchFormat,
    chunks_text: str,
    *,
    with_concepts: bool,
) -> str:
    """Render the batch prompt for *batch*; a concept call also asks for subjects when declared."""
    instruction = _concept_instruction(existing_concepts, fmt) if with_concepts else ""
    if with_concepts and _subjects_declared(config):
        instruction += _subject_instruction(fmt)
    return _build_batch_prompt(source, batch, chunks_text, instruction, config, fmt)


def _batch_overhead_prompt(
    source: str,
    batch: list[ExtractedEntity],
    config: Config,
    existing_concepts: list[str],
    with_concepts: bool,
) -> str:
    """The costliest rendering of the batch prompt without chunks.

    The concept instruction and the entity list are per-call substitutions the raw
    template does not carry.
    """
    return max(
        (
            _render_batch(
                source, config, existing_concepts, batch, fmt, "", with_concepts=with_concepts
            )
            for fmt in BatchFormat
        ),
        key=lambda prompt: prompt_overhead_tokens(config, prompt),
    )


def _batch_budget_tokens(
    source: str,
    batch: list[ExtractedEntity],
    config: Config,
    existing_concepts: list[str],
    with_concepts: bool,
) -> int:
    """Chunk tokens one call for *batch* can carry."""
    overhead = _batch_overhead_prompt(source, batch, config, existing_concepts, with_concepts)
    return chunk_budget_tokens(config, overhead)


def _write_batch(
    source: str,
    entities: list[ExtractedEntity],
    chunks: list[SearchChunk],
    provider: LLMProvider,
    store: Store,
    config: Config,
    *,
    extract_concepts: bool,
    source_entities: list[ExtractedEntity],
    written_concept_slugs: dict[str, str],
    subjects: SubjectLedger,
    stats: BuildStats,
) -> list[Path]:
    """Issue one LLM call for *entities* over *chunks* and finalize every recovered section.

    *source_entities* holds every entity of the source, so subjects declared by a
    concept call skip the ones another call covers.
    """
    drafts_dir = _wiki_root(config) / WikiSubdir.DRAFTS
    existing_concepts = _existing_concept_labels(_wiki_root(config)) if extract_concepts else []
    with_subjects = extract_concepts and _subjects_declared(config)
    render_for = functools.partial(_render_batch, source, config, existing_concepts)
    overhead = _batch_overhead_prompt(source, entities, config, existing_concepts, extract_concepts)
    budgeted = truncate_chunks_to_budget(chunks, config, overhead)
    chunks_text = chunks_to_text(budgeted)
    text, structured = _request_batch_sections(
        source,
        functools.partial(render_for, entities, with_concepts=extract_concepts),
        chunks_text,
        extract_concepts,
        with_subjects,
        provider,
        config,
        stats,
    )
    if extract_concepts:
        stats.record_concept_call(failed=text is None)
    if text is None:
        stats.record_failed_pages(len(entities))
        _write_pending_markers(entities, set(), source, drafts_dir, stats)
        return []

    declared = _parse_declaration(text, _ENTITY_DECLARATION_RE) if with_subjects else set()
    declaration = subjects.declare(source, declared, {e.slug for e in source_entities})
    named = entities + declaration.here
    source_names = [source]
    finalize_for = functools.partial(
        _finalize_for_text,
        chunks=budgeted,
        citation_resolver=functools.partial(
            resolve_multi_source_citations,
            source_names=source_names,
            source_hashes=hash_existing_sources(source_names),
            chunks_by_source={source: budgeted},
        ),
        source_names=source_names,
        store=store,
        config=config,
        source=source,
        written_concept_slugs=written_concept_slugs,
        drafts_dir=drafts_dir,
        scoring_chunks_by_label=_entity_scoring_chunks(named, budgeted),
        stats=stats,
    )
    declared_concepts = _parse_declared_concepts(text) if extract_concepts else set()
    # A subject that another source writes keeps its section, so it binds to no other label.
    expected = {e.label for e in named} | declaration.elsewhere
    sections = _split_batched_output(text, expected, declared_concepts)
    parsed = {k: v for k, v in sections.items() if k not in declaration.elsewhere}
    pages, written_labels = _finalize_sections(parsed, finalize_for(text))
    missing = [e for e in entities if e.label not in written_labels]
    if missing:
        log.info(
            "Batch for %s yielded %d of %d entity pages (structured=%s)",
            source,
            len(entities) - len(missing),
            len(entities),
            structured,
        )
        retry_pages, retry_written = _retry_missing_entities(
            missing,
            source,
            lambda entity: request_wiki_text(
                source,
                render_for([entity], BatchFormat.MARKDOWN, chunks_text, with_concepts=False),
                provider,
                config,
                stats,
            ),
            finalize_for,
        )
        pages.extend(retry_pages)
        written_labels |= retry_written
    _write_pending_markers(entities, written_labels, source, drafts_dir, stats)
    return pages


def _retry_missing_entities(
    missing: list[ExtractedEntity],
    source: str,
    request_text: Callable[[ExtractedEntity], str | None],
    finalize_for: Callable[[str], Callable[..., Path | None]],
) -> tuple[list[Path], set[str]]:
    """Resend each entity the batch missed on its own, up to the retry cap."""
    pages: list[Path] = []
    written: set[str] = set()
    for entity in missing[:_MAX_ENTITY_RETRIES]:
        retry_text = request_text(entity)
        if retry_text is None:
            break
        sections = _split_batched_output(retry_text, {entity.label})
        retry_pages, retry_written = _finalize_sections(sections, finalize_for(retry_text))
        pages.extend(retry_pages)
        written |= retry_written
    if len(missing) > _MAX_ENTITY_RETRIES:
        log.warning(
            "Left %d entities of %s without a retry; the next build retries them",
            len(missing) - _MAX_ENTITY_RETRIES,
            source,
        )
    return pages, written


def _subjects_declared(config: Config) -> bool:
    """Whether the batched call asks the model to declare the subjects of its source."""
    return effective_entity_mode(config.wiki_entity_mode, config) is WikiEntityMode.LLM_TAGGED


def _finalize_for_text(text: str, **finalize_kwargs: Any) -> Callable[..., Path | None]:
    """A section finalizer that resolves footnotes from the trailing block of *text*.

    Citation definitions live in the trailing block of the WHOLE response, not
    inside any one section body. Parse once and replay for every section, so
    pages other than the last still resolve their footnotes.
    """
    return functools.partial(
        finalize_section,
        shared_parsed_citations=parse_wiki_citations(text),
        **finalize_kwargs,
    )


def _entity_scoring_chunks(
    entities: list[ExtractedEntity],
    chunks: list[SearchChunk],
) -> dict[str, list[SearchChunk]]:
    """Map each entity label to the budgeted chunks its extraction refs name.

    Labels whose refs all fell outside the budget are absent, so
    :func:`finalize_section` falls back to the whole-source pool.
    """
    by_ref = {(c.source, c.chunk_index): c for c in chunks}
    scoped: dict[str, list[SearchChunk]] = {}
    for entity in entities:
        selected = [
            by_ref[(ref.source, ref.chunk_index)]
            for ref in entity.chunk_refs
            if (ref.source, ref.chunk_index) in by_ref
        ]
        if selected:
            scoped[entity.label] = selected
    return scoped


def _request_batch_sections(
    source: str,
    render: Callable[[BatchFormat, str], str],
    chunks_text: str,
    extract_concepts: bool,
    extract_subjects: bool,
    provider: LLMProvider,
    config: Config,
    stats: BuildStats,
) -> tuple[str | None, bool]:
    """Issue the batched LLM call; return its markdown (None on failure) and the structured flag.

    Asks for JSON when the prompt template carries the format placeholder and
    the engine has not refused it in this run, then recomposes the JSON to the
    markdown the section parser reads. A refused request, an answer that does
    not parse against the schema (a backend that ignores the format answers in
    markdown) and an answer with no sections are each resent once as markdown.
    """
    if _FORMAT_PLACEHOLDER in config.wiki_entity_batch_prompt and not (
        stats.structured_output_refused
    ):
        try:
            raw = request_wiki_text(
                source,
                render(BatchFormat.JSON, chunks_text),
                provider,
                config,
                stats,
                _batch_response_format(extract_concepts, extract_subjects),
            )
        except StructuredOutputRefusedError:
            stats.structured_output_refused = True
        else:
            if raw is None:
                return None, True
            if markdown := _recompose_structured(raw, source):
                return markdown, True
    return request_wiki_text(
        source, render(BatchFormat.MARKDOWN, chunks_text), provider, config, stats
    ), False


def _finalize_sections(
    parsed: dict[str, tuple[EntityKind, str]],
    finalize: Callable[..., Path | None],
) -> tuple[list[Path], set[str]]:
    """Finalize each recovered section; return the pages written and labels covered.

    A label counts as covered only once ``finalize`` returns a path, so a
    section dropped by the citation or slug gate still earns a PENDING marker.
    """
    pages: list[Path] = []
    written: set[str] = set()
    for header_label, (kind, body) in parsed.items():
        page = finalize(header_label=header_label, kind=kind, body=body)
        if page is not None:
            pages.append(page)
            written.add(header_label)
    return pages, written


def _write_pending_markers(
    entities: list[ExtractedEntity],
    written_labels: set[str],
    source: str,
    drafts_dir: Path,
    stats: BuildStats,
) -> None:
    """Write a PENDING-PARSE marker for every expected entity that produced no page.

    An entity whose slug is occupied by a draft awaiting review keeps that
    draft, so no marker is written and none is counted.
    """
    for entity in entities:
        if entity.label in written_labels:
            continue
        marker = (
            f"{PENDING_PARSE_MARKER_PREFIX} for source {source}, "
            f"entity/concept {entity.label} - "
            "run wiki build again or manually accept via wiki drafts accept -->"
        )
        # Route through ``yaml.safe_dump`` so a label or source containing a
        # colon, quote, or newline does not produce a frontmatter block that
        # ``parse_frontmatter`` silently drops.
        frontmatter_body = yaml.safe_dump(
            {
                "pending_source": source,
                "pending_label": entity.label,
                "pending_kind": PendingKind.PARSE.value,
            },
            sort_keys=False,
        )
        path = write_pending_marker(
            drafts_dir, entity.slug, marker, f"---\n{frontmatter_body}---\n"
        )
        if path is None:
            continue
        stats.record_pending_marker()
        log.info("Wrote PENDING-PARSE marker for %s -> %s", entity.slug, path)

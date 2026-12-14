"""Disk-write side effects for wiki page generation.

Owns the orchestrator that lands a generated page on disk plus the
draft-routing helpers (drift redirects, PENDING markers for parse
failures, collision markers for duplicate concept slugs). Higher-level
code in :mod:`lilbee.wiki.page` calls into here for the publish step;
the actual ``write_page`` lives there to keep file-handling close to
content assembly.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Collection, Iterable, Mapping
from pathlib import Path

from lilbee.core.config import Config
from lilbee.data.store import CitationRecord, SourceType, Store
from lilbee.wiki.index import append_wiki_log, update_wiki_index
from lilbee.wiki.shared import (
    PENDING_COLLISION_MARKER_PREFIX,
    PageTarget,
    WikiLogAction,
    WikiSubdir,
    atomic_write_text,
    frontmatter_span,
    is_pending_marker_text,
    parse_frontmatter,
    rewrite_keeping_time,
)
from lilbee.wiki.stats import BuildStats

log = logging.getLogger(__name__)

# Leading comment on a drift-diverted draft. The drafts surface matches the
# same wording with a regex.
_DRIFT_MARKER_PREFIX = "<!-- DRIFT:"


def origin_marker(subdir: str) -> str:
    """Leading comment recording the page type a draft would have published as.

    Drift and collision drafts carry ``origin:`` inside their own markers. A
    draft held only by the faithfulness gate has no marker of its own, so
    without this one, accepting it with no published counterpart files it
    under ``summaries/`` instead of its own page type.
    """
    return f"<!-- origin: {subdir} -->"


# Once ``<wiki_dir>/`` is stripped, a well-formed source leaves at least
# ``<subdir>/<slug>.md``. Anything shorter has no subdir.
_WIKI_SOURCE_MIN_PARTS = 2

# Drift-marker field carrying the hash of the diverting page's sources, so a
# later divert can tell its own draft from another source's.
_DRIFT_SOURCE_FIELD = "source: "

# Frontmatter field listing the sources a generated page was written from.
_DRAFT_SOURCES_FIELD = "sources"

# Frontmatter field of a draft naming the id of each source path it was written with.
SOURCE_IDS_FIELD = "source_ids"


def with_source_ids(content: str, source_ids: Mapping[str, str]) -> str:
    """*content* with a frontmatter line naming the id of each source path it shows."""
    lines = content.split("\n")
    span = frontmatter_span(lines)
    if span is None:
        return content
    _start, end = span
    lines.insert(end, f"{SOURCE_IDS_FIELD}: {json.dumps(dict(sorted(source_ids.items())))}")
    return "\n".join(lines)


def without_source_ids(text: str) -> str:
    """*text* without the frontmatter line naming the ids of its sources."""
    lines = text.split("\n")
    span = frontmatter_span(lines)
    if span is None:
        return text
    start, end = span
    field = f"{SOURCE_IDS_FIELD}:"
    kept = [line for line in lines[start + 1 : end] if not line.startswith(field)]
    return "\n".join([*lines[: start + 1], *kept, *lines[end:]])


def recorded_source_ids(text: str) -> dict[str, str] | None:
    """The id of each source path a draft records, or None when it records none."""
    recorded = parse_frontmatter(text).get(SOURCE_IDS_FIELD)
    # Frontmatter is untyped YAML: a hand-edited draft can hold anything here.
    if not isinstance(recorded, dict):
        return None
    return {str(path): str(source_id) for path, source_id in recorded.items()}


def _read_draft(draft_path: Path) -> str | None:
    """Return the draft's text, or None when it is absent or unreadable."""
    if not draft_path.is_file():
        return None
    try:
        return draft_path.read_text(encoding="utf-8")
    except OSError:
        return None


# Asks the store which of the given source ids it still holds.
IdsHeld = Callable[[Iterable[str]], Collection[str]]


def _identities(names: Iterable[str], source_ids: Mapping[str, str]) -> list[str]:
    """Sorted identity of each of *names*: its source id, or the name when it has none.

    A moved or absorbed file keeps its id, so the identity of a page's sources
    does not change when their paths do.
    """
    return sorted(source_ids.get(name, name) for name in names)


def _read_utf8(path: Path) -> str | None:
    """The text of *path*, or None when it cannot be read as UTF-8."""
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None


def key_drafts(drafts_dir: Path, keyed_ids: Callable[[list[str]], dict[str, str]]) -> None:
    """Record the source ids in each draft under *drafts_dir* that lists sources and names no ids.

    *keyed_ids* gives the id of each cited name that a source row holds. A draft that
    gets no id stays as written, and none is deleted. Each write replaces the draft whole.
    """
    for draft in sorted(drafts_dir.rglob("*.md")):
        text = _read_utf8(draft)
        if text is None:
            continue
        fields = parse_frontmatter(text)
        listed = fields.get(_DRAFT_SOURCES_FIELD)
        if not isinstance(listed, list) or SOURCE_IDS_FIELD in fields:
            continue
        source_ids = keyed_ids([str(name) for name in listed])
        # No wiki lock: a build holds it while it waits for the open that runs this.
        if not source_ids or _read_utf8(draft) != text:
            continue
        try:
            rewrite_keeping_time(draft, with_source_ids(text, source_ids))
        except OSError as exc:
            log.warning("Cannot write the source ids of %s (%s): it stays as written", draft, exc)


def source_key(source_names: Iterable[str], source_ids: Mapping[str, str]) -> str:
    """8-char key of the identity of *source_names*; it names and marks a page's drafts."""
    # circular: persistence -> batch via short_source_hash (batch imports
    # persist_and_finalize / divert_concept_collision from persistence).
    from lilbee.wiki.batch import short_source_hash

    return short_source_hash(", ".join(_identities(source_names, source_ids)))


def _listed_sources(text: str) -> list[str] | None:
    """The sources a draft's frontmatter lists, or None when it lists none.

    A PENDING marker carries no ``sources`` field and so reads as unowned: it is
    a placeholder, not review content.
    """
    listed = parse_frontmatter(text).get(_DRAFT_SOURCES_FIELD)
    # Frontmatter is untyped YAML: a hand-edited draft can hold anything.
    return listed if isinstance(listed, list) else None


def _keyed_by_names(text: str, live_ids: IdsHeld | None) -> bool:
    """Whether the draft *text* is matched by source names, not ids.

    True for a draft written before ids, and for one whose recorded ids are all
    gone from the store (a rebuild gives every source a new id). A draft with
    any recorded id still in the store stays matched by id, so a new file at an
    old path never takes it.
    """
    recorded = recorded_source_ids(text)
    if recorded is None:
        return True
    return live_ids is not None and bool(recorded) and not live_ids(recorded.values())


def _draft_sources_differ(
    text: str,
    listed: list[str],
    source_names: list[str],
    source_ids: Mapping[str, str],
    live_ids: IdsHeld | None,
) -> bool:
    """Whether the draft *text*, listing *listed*, holds sources other than *source_names*."""
    if _keyed_by_names(text, live_ids):
        return sorted(listed) != sorted(source_names)
    return _identities(listed, recorded_source_ids(text) or {}) != _identities(
        source_names, source_ids
    )


def draft_held_by_other_sources(
    draft_path: Path,
    source_names: list[str],
    source_ids: Mapping[str, str],
    live_ids: IdsHeld | None = None,
) -> bool:
    """Whether the draft at *draft_path* lists sources other than *source_names*.

    False when there is no draft, or it lists no sources (a PENDING marker).
    """
    text = _read_draft(draft_path)
    listed = None if text is None else _listed_sources(text)
    if text is None or listed is None:
        return False
    return _draft_sources_differ(text, listed, source_names, source_ids, live_ids)


def _draft_belongs_to_other_source(
    draft_path: Path,
    source_names: list[str],
    source_ids: Mapping[str, str],
    live_ids: IdsHeld | None,
) -> bool:
    """Return whether an existing draft holds reviewable content from another source.

    A PENDING marker or an empty file is a placeholder, not review content, so
    neither blocks the write. A drift draft carries its source key in the
    marker (by id, or by name when written before ids); a quality-gate draft
    carries its sources in frontmatter, so a same-source draft of either kind
    is superseded in place rather than treated as a collision.
    """
    # circular: see source_key.
    from lilbee.wiki.batch import short_source_hash

    text = _read_draft(draft_path)
    if text is None or not text.strip() or is_pending_marker_text(text):
        return False
    first_line = text.splitlines()[0]
    keys = [source_key(source_names, source_ids)]
    if _keyed_by_names(text, live_ids):
        keys.append(short_source_hash(", ".join(sorted(source_names))))
    if any(f"{_DRIFT_SOURCE_FIELD}{key}" in first_line for key in keys):
        return False
    listed = _listed_sources(text)
    return listed is None or _draft_sources_differ(text, listed, source_names, source_ids, live_ids)


def divert_to_drafts(
    new_content: str,
    drafts_dir: Path,
    slug: str,
    change_ratio: float,
    diff_text: str,
    origin_subdir: str,
    source_names: list[str],
    *,
    source_ids: Mapping[str, str],
    live_ids: IdsHeld | None,
) -> Path:
    """Write new content to wiki/drafts/ with a drift note instead of overwriting.

    ``origin_subdir`` is the published subdir the page would have landed in
    (``concepts``, ``entities``, ...); it rides the drift marker so that
    accepting an unpaired draft restores it to its own page type instead of
    defaulting to ``summaries/``. The marker also carries a hash of
    ``source_names``: when ``drafts/<slug>.md`` already holds another source's
    diverted content, this one lands at a ``-collision-<hash>`` draft rather
    than overwriting a page awaiting review.
    """
    sources_label = ", ".join(sorted(source_names))
    note = (
        f"{_DRIFT_MARKER_PREFIX} {change_ratio:.0%} content changed; origin: {origin_subdir}; "
        f"{_DRIFT_SOURCE_FIELD}{source_key(source_names, source_ids)} "
        f"- flagged for human review -->\n\n"
    )
    log.warning(
        "Drift detected for %s (%.0f%% changed), diverted to drafts. Diff:\n%s",
        slug,
        change_ratio * 100,
        diff_text,
    )
    draft_path = drafts_dir / f"{slug}.md"
    if _draft_belongs_to_other_source(draft_path, source_names, source_ids, live_ids):
        return divert_concept_collision(
            slug=slug,
            source=sources_label,
            source_names=source_names,
            first_source=f"{WikiSubdir.DRAFTS}/{slug}.md",
            content=note + new_content,
            drafts_dir=drafts_dir,
            origin_subdir=origin_subdir,
            source_ids=source_ids,
        )
    atomic_write_text(draft_path, note + with_source_ids(new_content, source_ids))
    return draft_path


def subdir_from_wiki_source(wiki_source: str, wiki_dir: str) -> str | None:
    """Return the subdir component (``summaries``, ``concepts``, ...) of *wiki_source*.

    ``wiki_source`` is the ``<wiki_dir>/<subdir>/<slug>.md`` path stored in
    citations and chunks. ``wiki_dir`` is stripped as a prefix rather than
    split positionally, so a nested wiki_dir (``notes/wiki``) still resolves
    to its subdir. Returns None when the source is not under *wiki_dir* or
    carries no subdir.
    """
    relative = wiki_source.removeprefix(wiki_dir + "/")
    if relative == wiki_source:
        return None
    parts = relative.split("/")
    return parts[0] if len(parts) >= _WIKI_SOURCE_MIN_PARTS else None


def persist_and_finalize(
    content: str,
    target: PageTarget,
    verified: list[CitationRecord],
    source_names: list[str],
    store: Store,
    config: Config,
    *,
    stats: BuildStats | None = None,
) -> Path:
    """Write page to disk, persist citations, index body chunks, update index and log.

    Only a published page carries store state: a page routed to ``drafts/``
    (drift diversion or a failed quality gate) is written and logged, then
    returns. Its citations, chunks, and the raw sources it would supersede stay
    untouched until the draft is accepted. Every outcome is recorded on *stats*.
    """
    # circular: page -> persistence via persist_and_finalize
    from lilbee.wiki.page import index_wiki_page, write_page

    stats = BuildStats.ensure(stats)
    page_path = write_page(
        target.wiki_root,
        target.subdir,
        target.slug,
        content,
        config.wiki_drift_threshold,
        source_names,
        target.page_type,
        source_ids=store.source_ids(source_names, SourceType.DOCUMENT),
        live_ids=store.source_paths,
    )
    published_path = target.wiki_root / target.subdir / f"{target.slug}.md"
    if page_path != published_path:
        # A drafts-target collision writes a PENDING marker, not review content;
        # count it the same way the batch collision branch does.
        if is_pending_marker_text(_read_draft(page_path) or ""):
            stats.record_pending_marker()
        else:
            stats.record_drafted()
        append_wiki_log(
            WikiLogAction.GENERATED,
            f"{target.page_type} page for {target.label} diverted to draft "
            f"{page_path.name} (published page unchanged)",
            config,
        )
        return page_path

    if target.subdir == WikiSubdir.DRAFTS:
        stats.record_drafted()
        append_wiki_log(
            WikiLogAction.GENERATED,
            f"{target.page_type} page for {target.label} held in "
            f"{WikiSubdir.DRAFTS}/{page_path.name} pending review",
            config,
        )
        return page_path

    stats.record_published(target.wiki_source, len(verified))
    for rec in verified:
        rec["wiki_source"] = target.wiki_source
    store.replace_citations_for_wiki(target.wiki_source, verified)

    index_wiki_page(content, target.wiki_source, store, config)

    if config.wiki_prune_raw and target.supersedes_sources:
        for name in source_names:
            try:
                store.delete_by_source(name, SourceType.DOCUMENT)
            except Exception:
                # Best-effort pruning of raw sources the new page supersedes; one
                # failed delete must not abort the loop or fail the generated page.
                log.warning("Failed to prune raw source %s", name, exc_info=True)

    update_wiki_index(config)
    append_wiki_log(
        WikiLogAction.GENERATED,
        f"{target.page_type} page for {target.label} -> {target.subdir}/{target.slug}.md",
        config,
    )
    return page_path


def write_pending_marker(
    drafts_dir: Path,
    slug: str,
    marker_line: str,
    frontmatter: str = "",
) -> Path | None:
    """Write a PENDING marker page under ``drafts/<slug>.md``. None when withheld.

    ``marker_line`` is the leading HTML comment that both identifies
    the marker kind and carries the context (source, label). The
    optional ``frontmatter`` preserves minimal metadata for the
    drafts surface to round-trip (e.g. ``bad_title``-style fields).

    An existing draft that is not itself a marker is generated content
    awaiting review and is kept: the marker is not written over it, and
    the caller gets None so it does not count a marker that never landed.
    """
    draft_path = drafts_dir / f"{slug}.md"
    existing = _read_draft(draft_path)
    if existing is not None and not is_pending_marker_text(existing):
        log.warning(
            "Keeping the draft at %s: it holds content pending review, not a marker",
            draft_path,
        )
        return None
    body = marker_line + "\n"
    if frontmatter:
        body += "\n" + frontmatter
    atomic_write_text(draft_path, body)
    return draft_path


def delete_pending_marker_if_present(drafts_dir: Path, slug: str) -> bool:
    """Delete an existing PENDING marker for *slug*; return whether one was removed.

    Match is slug-equality (not fuzzy): an LLM that rephrases a
    label on retry (``brake system`` → ``braking system``) leaves
    the old marker behind for the user to drain via ``wiki drafts
    reject``. Documented limitation; follow-up if the pattern
    matters.
    """
    draft_path = drafts_dir / f"{slug}.md"
    body = _read_draft(draft_path)
    if body is None or not is_pending_marker_text(body):
        return False
    draft_path.unlink()
    return True


def delete_drift_draft_if_present(
    drafts_dir: Path,
    slug: str,
    source_names: list[str],
    *,
    source_ids: Mapping[str, str],
    live_ids: IdsHeld | None,
) -> bool:
    """Delete *slug*'s superseded drift draft; return whether one was removed.

    A regen that lands under the drift threshold supersedes the proposal an
    earlier regen of the same sources parked in ``drafts/``: accepting the
    older draft afterwards would overwrite the newer published body. The
    drafts namespace is flat, so a draft carrying another source's key (a
    concept and an entity can share a slug) is kept.
    """
    draft_path = drafts_dir / f"{slug}.md"
    text = _read_draft(draft_path)
    if text is None or not text.lstrip().startswith(_DRIFT_MARKER_PREFIX):
        return False
    if _draft_belongs_to_other_source(draft_path, source_names, source_ids, live_ids):
        log.info("Keeping drift draft %s: it holds another source's proposal", draft_path)
        return False
    draft_path.unlink()
    log.info("Removed superseded drift draft %s", draft_path)
    return True


def divert_concept_collision(
    *,
    slug: str,
    source: str,
    source_names: list[str],
    first_source: str,
    content: str,
    drafts_dir: Path,
    origin_subdir: str,
    source_ids: Mapping[str, str],
) -> Path:
    """Write the losing concept to ``drafts/<slug>-collision-<hash>.md``.

    The winning source's page is unchanged on disk. Hash is the
    first 8 hex of sha256 over the ids of *source_names* (their names
    where a source has no id); a move keeps the ids, so a
    retry on the same two sources lands at the same draft path,
    letting the user iterate without marker sprawl. ``origin_subdir``
    is the published subdir the losing page would have landed in; it
    rides the marker like the drift note's ``origin:`` field so that
    accepting a collision with no published counterpart restores it to
    its own page type instead of ``summaries/``.
    """
    collision_slug = f"{slug}-collision-{source_key(source_names, source_ids)}"
    marker = (
        f"{PENDING_COLLISION_MARKER_PREFIX} with source {first_source}, "
        f"content from {source} held for review; origin: {origin_subdir} -->\n\n"
    )
    path = drafts_dir / f"{collision_slug}.md"
    atomic_write_text(path, marker + with_source_ids(content, source_ids))
    log.warning(
        "Concept slug collision: %s already written by %s; diverted %s's version to %s",
        slug,
        first_source,
        source,
        path,
    )
    return path

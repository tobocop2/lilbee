"""Model picks: the most popular models of each parameter tier, from HuggingFace."""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field, replace

from lilbee.catalog import runnable
from lilbee.catalog.hf_client import HUB_READ_ERRORS, HfClient, repo_has_mmproj
from lilbee.catalog.models import CatalogModel, dedupe_models
from lilbee.catalog.refs import hf_repo_from_ref
from lilbee.catalog.types import CatalogSize, LoadAnswer, ModelCompat, ModelTask

log = logging.getLogger(__name__)

# The ranking behind huggingface.co's Trending tab. The API exposes no
# "downloads in the last 24 hours" field.
TRENDING_SORT = "trendingScore"

# Every role shows the same number of picks. Chat reaches it by taking an equal
# share from each parameter tier; the other roles have no tier spread.
_PICKS_PER_ROLE = 8
_CHAT_PICKS_PER_TIER = _PICKS_PER_ROLE // len(CatalogSize)

# Candidates kept behind each quota, to take the place of one the engine refuses.
_SPARES = 2

_UNTIERED_ROLES = (ModelTask.EMBEDDING, ModelTask.VISION, ModelTask.RERANK)

# Wide enough to populate every tier. A live trending fetch at 200 holds
# 34 / 59 / 64 / 42 candidates across the four tiers.
_CANDIDATE_WINDOW = 200

# Scanned past the quota because mistagged and unsupported entries get dropped;
# the scan short-circuits once the quota is met.
_UNTIERED_WINDOW = 100

# Minimum gap between resolution attempts after one comes back short, so a
# degraded network cannot turn every read into a fresh fan-out.
_RETRY_BACKOFF_S = 30.0


@dataclass
class _ProjectorReads:
    """The projector answers read so far, and the repos whose read failed in this resolution."""

    answers: dict[str, bool]
    unreadable: list[str] = field(default_factory=list)


def _has_projector(hf_repo: str, reads: _ProjectorReads) -> bool:
    """True when *hf_repo* ships a projector; a failed Hub read counts as no and is recorded."""
    if hf_repo in reads.answers:
        return reads.answers[hf_repo]
    try:
        answer = repo_has_mmproj(hf_repo)
    except HUB_READ_ERRORS as exc:
        log.debug("Left %s out of the vision picks, its read failed: %s", hf_repo, exc)
        reads.unreadable.append(hf_repo)
        return False
    reads.answers[hf_repo] = answer
    return answer


def _serves_role(model: CatalogModel, task: ModelTask, reads: _ProjectorReads) -> bool:
    """True when *model* serves *task*, ignoring its HF pipeline tag.

    Publishers mistag: a live fetch returned a Llama-2 chat model under
    ``text-classification`` and a 35B MoE chat model under ``feature-extraction``.
    Vision is settled by the mmproj sibling, which also catches VL repos no name
    pattern matches.
    """
    # circular: query -> picks via get_picks
    from lilbee.catalog.query import reclassify_by_name

    # circular: a module-level cfg import is circular via Config()'s
    # model-ref validator (config -> model_ref -> catalog -> here).
    from lilbee.core.config import cfg

    if model.compat is not ModelCompat.SUPPORTED or model.helper:
        # A pick is a recommendation. An architecture the engine cannot load, or a
        # helper that cannot answer alone, turns one click into a failure.
        return False
    if model.safety_stripped and not cfg.include_uncensored:
        # A pick is a recommendation. A stripped model stays in browse
        # unless the user opts in.
        return False
    if task == ModelTask.VISION:
        return _has_projector(model.hf_repo, reads)
    return reclassify_by_name(model.hf_repo, ModelTask.CHAT) == task


def _fetch_trending(
    task: ModelTask,
    limit: int,
    needed: int | None = None,
    *,
    hf_client: HfClient,
    reads: _ProjectorReads,
) -> list[CatalogModel]:
    """Trending models serving *task*, most popular first. Empty on fetch failure.

    Stops at *needed* so the vision probe costs one request per candidate
    examined, not per candidate fetched. Tag pages merge by trending score.
    A candidate whose projector read fails is left out and recorded in *reads*.
    """
    # circular: query -> picks via get_picks
    from lilbee.catalog.query import task_to_pipeline

    pipeline_tags, library = task_to_pipeline(task)
    models: list[CatalogModel] = []
    for tag in pipeline_tags:
        page = hf_client.fetch_models(
            pipeline_tag=tag,
            sort=TRENDING_SORT,
            limit=limit,
            library=library,
        )
        models.extend(page.models)
    merged = dedupe_models(models)
    merged.sort(key=lambda m: m.trending_score, reverse=True)
    host = runnable.session_host()
    engines = runnable.runnable_engines(host, runnable.default_offers())
    qualified: list[CatalogModel] = []
    for row in merged:
        model = runnable.judged(row, engines, host)
        if model.task != task or not _serves_role(model, task, reads):
            continue
        qualified.append(model)
        if needed is not None and len(qualified) >= needed:
            break
    return qualified


def _chat_picks(*, hf_client: HfClient, reads: _ProjectorReads) -> list[CatalogModel]:
    """The most popular chat models of each parameter tier, in tier order."""
    # circular: query -> picks via get_picks
    from lilbee.catalog.query import size_bucket

    candidates = _fetch_trending(
        ModelTask.CHAT, _CANDIDATE_WINDOW, hf_client=hf_client, reads=reads
    )
    by_tier: dict[CatalogSize, list[CatalogModel]] = {}
    for model in candidates:
        tier = size_bucket(model.params)  # None when the repo publishes no count
        if tier is not None:
            by_tier.setdefault(tier, []).append(model)

    picks: list[CatalogModel] = []
    for tier in CatalogSize:
        # A short tier contributes what it has; topping up from another tier
        # would defeat the spread.
        picks.extend(by_tier.get(tier, [])[: _CHAT_PICKS_PER_TIER + _SPARES])
    return picks


def _resolve_picks(*, hf_client: HfClient, reads: _ProjectorReads) -> tuple[CatalogModel, ...]:
    """One full set of picks across every role, flagged for the picks section.

    The repos left out because their read failed are recorded in *reads*.
    """
    picks = list(_chat_picks(hf_client=hf_client, reads=reads))
    for task in _UNTIERED_ROLES:
        picks.extend(
            _fetch_trending(
                task,
                _UNTIERED_WINDOW,
                needed=_PICKS_PER_ROLE + _SPARES,
                hf_client=hf_client,
                reads=reads,
            )
        )
    # The flag is what puts a row in the picks section and keeps the browse
    # list from duplicating it.
    return tuple(replace(m, featured=True) for m in picks)


def _is_complete(picks: tuple[CatalogModel, ...]) -> bool:
    """True when every role has at least one pick."""
    roles = {m.task for m in picks}
    return ModelTask.CHAT in roles and all(task in roles for task in _UNTIERED_ROLES)


def _offered(
    candidates: tuple[CatalogModel, ...], answers: dict[str, tuple[LoadAnswer, str]]
) -> tuple[CatalogModel, ...]:
    """The quota of each role and chat tier among *candidates* the engine has not refused.

    A model the engine could not answer for goes behind the others of its group.
    """
    # circular: query -> picks via get_picks
    from lilbee.catalog.query import size_bucket

    groups: dict[tuple[ModelTask, CatalogSize | None], list[CatalogModel]] = {}
    for model in candidates:
        tier = size_bucket(model.params) if model.task == ModelTask.CHAT else None
        groups.setdefault((model.task, tier), []).append(model)

    def answer_of(model: CatalogModel) -> LoadAnswer | None:
        return answers.get(model.hf_repo, (None, ""))[0]

    offered: list[CatalogModel] = []
    for (task, _), members in groups.items():
        quota = _CHAT_PICKS_PER_TIER if task == ModelTask.CHAT else _PICKS_PER_ROLE
        shown = [m for m in members if answer_of(m) is not LoadAnswer.REFUSED][:quota]
        offered.extend(sorted(shown, key=lambda m: answer_of(m) is LoadAnswer.NO_ANSWER))
    return tuple(offered)


class ModelPicks:
    """Process-lifetime memo of the resolved picks.

    Not a TTL cache: one draw serves the session so rows do not reshuffle while
    the user is reading them. Owns its state and lock like
    :class:`~lilbee.modelhub.model_manager.discovery.KnownModelCache`.
    """

    def __init__(self) -> None:
        self._picks: tuple[CatalogModel, ...] | None = None
        self._complete = False
        self._next_attempt_at = 0.0
        self._answers: dict[str, bool] = {}
        self._loads: dict[str, tuple[LoadAnswer, str]] = {}
        self._lock = threading.Lock()

    def _resolved(self, *, hf_client: HfClient) -> tuple[CatalogModel, ...]:
        """Every candidate across every role, read through *hf_client* when not memoized.

        A set missing a role, or missing a repo whose read failed, is served but
        not treated as final: each role is fetched independently, so one failure
        would otherwise leave that role or repo out for the process lifetime.
        Re-resolution is rate-limited by ``_RETRY_BACKOFF_S`` so a degraded
        network cannot turn every read into a fresh fan-out. Resolution runs off
        the lock, which would otherwise serialize every reader behind the
        slowest HTTP call. A retry asks the Hub again only for the repos whose
        read failed: the answers already read stay here, whatever the size of
        the probe cache.
        """
        with self._lock:
            if self._picks is not None and (
                self._complete or time.monotonic() < self._next_attempt_at
            ):
                return self._picks
            if self._picks is None and time.monotonic() < self._next_attempt_at:
                return ()

        reads = _ProjectorReads(self._answers)
        try:
            resolved = _resolve_picks(hf_client=hf_client, reads=reads)
        except HUB_READ_ERRORS:
            log.warning("Could not fetch model picks from HuggingFace", exc_info=True)
            resolved = ()

        with self._lock:
            if self._complete:  # another thread landed a full set while fetching
                return self._picks or ()
            if resolved:
                self._picks = resolved
                self._complete = _is_complete(resolved) and not reads.unreadable
            if not self._complete:
                self._next_attempt_at = time.monotonic() + _RETRY_BACKOFF_S
            return self._picks or ()

    def all(self, *, hf_client: HfClient) -> tuple[CatalogModel, ...]:
        """The offered picks of every role."""
        candidates = self._resolved(hf_client=hf_client)
        with self._lock:
            return _offered(candidates, self._loads)

    def record_load(self, hf_repo: str, answer: LoadAnswer, reason: str = "") -> None:
        """Keep what the engine says about the pick *hf_repo*."""
        with self._lock:
            self._loads[hf_repo] = (answer, reason)

    def load_answer(self, hf_repo: str) -> LoadAnswer | None:
        """What the engine said about the pick *hf_repo*; None when it was not asked."""
        with self._lock:
            return self._loads.get(hf_repo, (None, ""))[0]

    def unchecked(self) -> tuple[CatalogModel, ...]:
        """The offered picks with no load answer yet; none before the picks are read."""
        with self._lock:
            offered = _offered(self._picks or (), self._loads)
            return tuple(m for m in offered if m.hf_repo not in self._loads)

    def peek(self, ref: str) -> CatalogModel | None:
        """The candidate that *ref* names among the picks already read; never reads them."""
        wanted = hf_repo_from_ref(ref).lower()
        with self._lock:
            return next((m for m in self._picks or () if m.hf_repo.lower() == wanted), None)

    def reset(self) -> None:
        """Drop the memo so the next read resolves again."""
        with self._lock:
            self._picks = None
            self._complete = False
            self._next_attempt_at = 0.0
            self._answers.clear()
            self._loads.clear()


_PICKS = ModelPicks()


def get_picks(*, hf_client: HfClient) -> tuple[CatalogModel, ...]:
    """Every pick across every role, resolved once per process through *hf_client*."""
    return _PICKS.all(hf_client=hf_client)


def picks_for(task: ModelTask, *, hf_client: HfClient) -> tuple[CatalogModel, ...]:
    """Picks for a single role."""
    return tuple(m for m in get_picks(hf_client=hf_client) if m.task == task)


def find_pick(ref: str, *, hf_client: HfClient) -> CatalogModel | None:
    """The pick matching *ref* by repo id, or None. Case-insensitive."""
    if not ref:
        return None
    wanted = hf_repo_from_ref(ref).lower()
    return next((m for m in get_picks(hf_client=hf_client) if m.hf_repo.lower() == wanted), None)


def record_load_answer(hf_repo: str, answer: LoadAnswer, reason: str = "") -> None:
    """Keep what the engine says about the pick *hf_repo*."""
    _PICKS.record_load(hf_repo, answer, reason)


def load_answer(hf_repo: str) -> LoadAnswer | None:
    """What the engine said about the pick *hf_repo*; None when it was not asked."""
    return _PICKS.load_answer(hf_repo)


def unchecked_picks() -> tuple[CatalogModel, ...]:
    """The offered picks with no load answer yet."""
    return _PICKS.unchecked()


def peek_pick(ref: str) -> CatalogModel | None:
    """The pick candidate that *ref* names, without reading the picks."""
    return _PICKS.peek(ref)


def reset_picks() -> None:
    """Drop the memoized picks so the next read resolves again. For tests."""
    _PICKS.reset()

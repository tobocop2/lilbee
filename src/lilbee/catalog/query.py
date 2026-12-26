"""Catalog filtering, sorting, lookup, and ad-hoc HF resolution."""

import functools
import heapq
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import partial
from itertools import islice
from typing import Any

from huggingface_hub.utils import HFValidationError, validate_repo_id

from lilbee.catalog import runnable
from lilbee.catalog.compat import LAYOUT_PROBE_WORKERS
from lilbee.catalog.content import is_drafter_arch
from lilbee.catalog.formatting import search_key
from lilbee.catalog.hf_client import HfClient
from lilbee.catalog.models import (
    PARAMS_PER_BILLION,
    CatalogModel,
    CatalogResult,
    HiddenModel,
    ListsModels,
    page_window,
)
from lilbee.catalog.picks import get_picks
from lilbee.catalog.refs import (
    GGUF_GLOB,
    hub_spelling,
    installed_keys,
    parse_model_ref,
    repo_key,
)
from lilbee.catalog.runnable import (
    TASK_ROLE,
    EngineOffer,
    EngineState,
    default_offers,
    explain,
    runnable_formats,
)
from lilbee.catalog.types import (
    CatalogSize,
    CatalogSort,
    HubReadError,
    ModelCompat,
    ModelFormat,
    ModelTask,
    ReadFailure,
)
from lilbee.providers.fleet.host_caps import HostCaps


def _search_blob(m: CatalogModel) -> str:
    """The searchable fields of a catalog row, as a search compares them.

    Null char joins the fields so a search term never straddles them.
    """
    return search_key(f"{m.display_name}\0{m.hf_repo}\0{m.description}")


# Upper bound in billions of parameters for each bucket below HUGE, which takes
# everything above the last one. Keyed on parameters rather than on-disk bytes so
# a model keeps its bucket whichever quant is picked, and so buckets match how
# model sizes are actually talked about ("a 70B"). HUGE starts where consumer
# hardware stops.
_PARAM_TIER_CEILINGS: tuple[tuple[float, CatalogSize], ...] = (
    (4.0, CatalogSize.SMALL),
    (20.0, CatalogSize.MEDIUM),
    (70.0, CatalogSize.LARGE),
)

# Parallel HuggingFace reads for the rows of the installed models.
_HUB_LOOKUP_WORKERS = 8

# HuggingFace rows per listing request, and the requests a browse makes per
# pipeline tag: a filtered page scans at most 2000 rows of each tag.
_HF_SCAN_PAGE_SIZE = 200
_HF_SCAN_MAX_PAGES = 10


def size_bucket(params: int) -> CatalogSize | None:
    """Bucket a parameter count. None when the repo publishes no count."""
    if params <= 0:
        return None
    billions = params / PARAMS_PER_BILLION
    for ceiling, bucket in _PARAM_TIER_CEILINGS:
        if billions < ceiling:
            return bucket
    return CatalogSize.HUGE


def get_catalog(
    task: ModelTask | None = None,
    *,
    hf_client: HfClient,
    search: str = "",
    size: CatalogSize | None = None,
    installed: bool | None = None,
    featured: bool | None = None,
    listed: bool = True,
    fit_filter: Callable[[CatalogModel], bool] | None = None,
    warm_fit: Callable[[Sequence[CatalogModel]], None] | None = None,
    sort: CatalogSort = CatalogSort.FEATURED,
    limit: int = 20,
    offset: int = 0,
    model_manager: Any = None,
) -> CatalogResult:
    """One page of the rows that pass every filter: the picks lead, HuggingFace rows follow.

    With a *model_manager*, each installed model that is no pick and no engine-listed
    row gets a row: the HuggingFace one, or one from its local manifest when
    HuggingFace gives none.

    Filters apply before paging, so *offset* counts matching rows and
    ``has_more`` means another match exists. A page that ends inside the picks
    makes no HuggingFace listing request. The browse total is unknown because
    HuggingFace exposes no count, so it is None. *warm_fit* gets each batch of rows
    just before *fit_filter* checks them, so their layouts are read at once.
    *listed* False leaves out the rows of the engines' own model lists and of the
    installed models, for a caller that lists both itself.
    """
    all_picks = get_picks(hf_client=hf_client)
    host, offers = runnable.session_host(), default_offers()
    refused: list[tuple[CatalogModel, HiddenModel]] = []
    on_disk = _installed_rows(model_manager)
    entries = [] if model_manager is None else model_manager.installed_entries()
    held = {_row_key(m): m for m in entries}
    picks = [
        _with_local_facts(m, held[_row_key(m)]) if _row_key(m) in held else m
        for m in _runnable_rows(all_picks, host, offers, refused, on_disk)
    ]
    engine_rows: list[CatalogModel] = []
    if not featured and listed:
        published = _listed_rows(host, offers, hf_client)
        engine_rows = list(_runnable_rows(published, host, offers, refused, on_disk))
    listed_keys = {_row_key(m) for m in picks + engine_rows}
    local_rows = [m for m in entries if _row_key(m) not in listed_keys] if listed else []
    installed_rows = with_hub_data(local_rows, hf_client=hf_client)
    local = {_row_key(m) for m in installed_rows}
    keep = _row_filter(
        task=task,
        search=search,
        size=size,
        installed_filter=_installed_filter(installed, model_manager),
        featured=featured,
    )
    fit = partial(_fit_stage, fit_filter=fit_filter, warm_fit=warm_fit)
    leading = _sort_models(list(fit(m for m in picks + installed_rows if keep(m))), sort)
    leading += list(fit(m for m in engine_rows if keep(m)))
    wanted = offset + limit + 1 - len(leading)
    hf_matches: list[CatalogModel] = []
    scan = _HfScan(task, search, _scan_formats(offers, host, task), hf_client=hf_client)
    if not featured and wanted > 0:
        pick_repos = {m.hf_repo for m in all_picks}
        remote = _named_checked(
            (m for m in scan.rows() if _row_key(m) not in local),
            lambda m: scan.names(m) and _row_key(m) not in on_disk(),
            refused,
            hf_client=hf_client,
        )
        rows = (
            m
            for m in _runnable_rows(remote, host, offers, refused, on_disk)
            if m.hf_repo not in pick_repos
        )
        hf_matches = list(islice(fit(filter(keep, rows)), wanted))
    hidden_rows = [(m, h) for m, h in refused if keep(m) and _row_key(m) not in local]
    shown = {id(m) for m in fit(m for m, _ in hidden_rows)}
    window = page_window(len(leading), offset, limit)
    hf_page = hf_matches[window.rest_offset : window.rest_offset + window.rest_limit]
    return CatalogResult(
        total=len(leading) if featured else None,
        limit=limit,
        offset=offset,
        models=leading[offset : offset + limit] + _sort_models(hf_page, sort),
        has_more=len(leading) + len(hf_matches) > offset + limit,
        truncated=scan.truncated,
        read_failure=scan.failure,
        hidden=tuple({h.hf_repo: h for m, h in hidden_rows if id(m) in shown}.values()),
    )


def _scan_formats(
    offers: Sequence[EngineOffer], host: HostCaps, task: ModelTask | None
) -> list[ModelFormat]:
    """The formats the Hub scan asks for: those of an engine that serves *task* and is ready.

    An engine is ready when it is installed, or when this host can install it.
    """
    # circular: the engine modules import the catalog
    from lilbee.providers.fleet.engines.base import serves
    from lilbee.providers.fleet.engines.choice import install_offer

    role = TASK_ROLE[task or ModelTask.CHAT]
    ready = [
        o
        for o in offers
        if serves(o.adapter, role)
        and (
            o.state is EngineState.INSTALLED
            or (o.state is EngineState.INSTALLABLE and install_offer(o.adapter, host).ok)
        )
    ]
    wanted = {f for o in ready for f in o.adapter.formats}
    return sorted(runnable_formats(wanted, host, ready) - {ModelFormat.XDNA})


def listed_models(
    task: ModelTask, *, hf_client: HfClient, model_manager: Any = None
) -> list[CatalogModel]:
    """Every *task* row of the model lists whose engine runs on this host, in file order."""
    host = runnable.session_host()
    offers = default_offers()
    rows = _listed_rows(host, offers, hf_client)
    on_disk = _installed_rows(model_manager)
    return [m for m in _runnable_rows(rows, host, offers, [], on_disk) if m.task == task]


def _listed_rows(
    host: HostCaps, offers: Sequence[EngineOffer], hf_client: HfClient
) -> list[CatalogModel]:
    """The model-list rows of the engines that run on *host*; no other list is read."""
    listing = [o for o in offers if runnable.lists_models(o.adapter, host)]
    return _engine_rows(listing, hf_client=hf_client)


def _engine_rows(offers: Sequence[EngineOffer], *, hf_client: HfClient) -> list[CatalogModel]:
    """The rows of the model lists that the offered engines publish, in file order."""
    # isinstance: only some engines publish a model list, so the offers are narrowed by capability
    # circular: the engine modules import the catalog
    from lilbee.providers.fleet.engines.base import EngineName

    return [
        replace(m, listed_by=EngineName(o.adapter.name))
        for o in offers
        if isinstance(o.adapter, ListsModels) and o.state is not EngineState.UNAVAILABLE
        for m in hf_client.fetch_engine_models(o.adapter)
    ]


def _runnable_rows(
    rows: Iterable[CatalogModel],
    host: HostCaps,
    offers: Sequence[EngineOffer],
    refused: list[tuple[CatalogModel, HiddenModel]],
    on_disk: Callable[[], frozenset[tuple[str, ModelFormat]]],
) -> Iterator[CatalogModel]:
    """Rows an engine can run here, with their runnable formats; the others go to *refused*.

    A helper, or a row whose architecture no engine lists, stays when it is installed.
    """
    engines = runnable.runnable_engines(host, offers)
    for row in rows:
        model = runnable.judged(row, engines, host)
        why = explain(model.formats, host, offers) or _not_offered(model, on_disk)
        if why is None:
            yield replace(model, formats=runnable_formats(model.formats, host, offers))
        else:
            refused.append((model, HiddenModel(model.hf_repo, why.reason.value, why.text)))


def _not_offered(
    model: CatalogModel, on_disk: Callable[[], frozenset[tuple[str, ModelFormat]]]
) -> runnable.Hidden | None:
    """Why a runnable row is not offered for download, or None; an installed row is offered."""
    if model.helper:
        why = runnable.listed_helper(model.format)
    elif model.compat is ModelCompat.UNSUPPORTED:
        why = runnable.unsupported_arch()
    else:
        return None
    return None if _row_key(model) in on_disk() else why


def _named_checked(
    rows: Iterable[CatalogModel],
    named: Callable[[CatalogModel], bool],
    refused: list[tuple[CatalogModel, HiddenModel]],
    *,
    hf_client: HfClient,
) -> Iterator[CatalogModel]:
    """*rows*, where the file of a listed helper that is *named* decides in place of its record.

    A named row that is a helper, or whose file cannot be read, goes to *refused*.
    """
    for row in rows:
        if not (row.helper and row.format is ModelFormat.GGUF and named(row)):
            yield row
            continue
        try:
            arch = hf_client.weights_arch(row.hf_repo)
        except HubReadError as exc:
            why = runnable.unchecked_model(str(exc))
        else:
            if not is_drafter_arch(arch):
                yield replace(row, architecture=arch, helper=False)
                continue
            why = runnable.helper_model()
        refused.append((row, HiddenModel(row.hf_repo, why.reason.value, why.text)))


class _HfScan:
    """A lazy read of the HuggingFace rows for one browse, bounded per pipeline tag."""

    def __init__(
        self,
        task: ModelTask | None,
        search: str,
        formats: Sequence[ModelFormat],
        *,
        hf_client: HfClient,
    ) -> None:
        self._hf_client = hf_client
        self._task = task
        self._formats = formats
        self._search = search
        self.truncated = False
        self.failure: ReadFailure | None = None

    def rows(self) -> Iterator[CatalogModel]:
        """Rows across the task's pipeline tags, most downloaded first, deduped."""
        hf_tags, hf_library = task_to_pipeline(self._task)
        streams = [self._tag_rows(tag, hf_library, fmt) for tag in hf_tags for fmt in self._formats]
        seen: set[str] = set()
        for model in heapq.merge(*streams, key=_by_downloads_desc):
            if model.hf_repo not in seen:
                seen.add(model.hf_repo)
                yield model

    def names(self, row: CatalogModel) -> bool:
        """True when the search is the full name of *row*, or its repo name and no other owner's."""
        text, repo = repo_key(self._search), repo_key(row.hf_repo)
        if text == repo:
            return True
        suffix = f"/{text}"
        return repo.endswith(suffix) and not any(
            other.endswith(suffix) and other != repo
            for other in (repo_key(m.hf_repo) for m in self.rows())
        )

    def _tag_rows(
        self, pipeline_tag: str, library: str | None, fmt: ModelFormat
    ) -> Iterator[CatalogModel]:
        """Rows for one pipeline tag; sets ``truncated`` when the bound leaves pages unread."""
        cursor: str | None = None
        for _ in range(_HF_SCAN_MAX_PAGES):
            page = self._hf_client.fetch_models(
                pipeline_tag=pipeline_tag,
                limit=_HF_SCAN_PAGE_SIZE,
                library=library,
                search=self._search,
                cursor=cursor,
                fmt=fmt,
            )
            yield from page.models
            self.failure = self.failure or page.failure
            if page.next_cursor is None:
                return
            cursor = page.next_cursor
        self.truncated = True


def _by_downloads_desc(model: CatalogModel) -> int:
    """Merge key that orders rows by downloads, highest first."""
    return -model.downloads


def _installed_rows(model_manager: Any) -> Callable[[], frozenset[tuple[str, ModelFormat]]]:
    """The repo and format of each installed model, read on first use; empty with no manager."""

    @functools.cache
    def read() -> frozenset[tuple[str, ModelFormat]]:
        if model_manager is None:
            return frozenset()
        return installed_keys(set(model_manager.list_installed()))

    return read


def _row_key(model: CatalogModel) -> tuple[str, ModelFormat]:
    """The identity an installed row and a listed row share."""
    return repo_key(model.hf_repo), model.format


def _with_local_facts(hub: CatalogModel, local: CatalogModel) -> CatalogModel:
    """The Hub row of an installed model, with the local fact where the Hub states none.

    The two sizes come from one side, since the memory figure follows from the file size.
    """
    sized = hub if hub.size_gb else local
    return replace(
        hub,
        formats=hub.formats | {local.format},
        params=hub.params or local.params,
        size_gb=sized.size_gb,
        min_ram_gb=sized.min_ram_gb,
    )


def with_hub_data(rows: Sequence[CatalogModel], *, hf_client: HfClient) -> list[CatalogModel]:
    """Each installed row as HuggingFace has it; the local row where it gives none.

    The task stays the local one, and so does the repo id of a repo that HuggingFace renamed.
    """
    host, offers = runnable.session_host(), default_offers()
    engines = runnable.runnable_engines(host, offers)

    def _one(local: CatalogModel) -> CatalogModel:
        hub = hf_client.fetch_model(local.hf_repo, local.format)
        if hub is None:
            return local
        row = replace(
            hub,
            hf_repo=hub_spelling(local.hf_repo, hub.hf_repo),
            task=local.task,
            formats=runnable_formats(hub.formats, host, offers),
        )
        return _with_local_facts(runnable.judged(row, engines, host), local)

    with ThreadPoolExecutor(max_workers=_HUB_LOOKUP_WORKERS) as pool:
        return list(pool.map(_one, rows))


def _installed_filter(
    installed: bool | None, model_manager: Any
) -> Callable[[CatalogModel], bool] | None:
    """Row predicate for the installed filter, or None when it is off."""
    if installed is None or model_manager is None:
        return None
    # An unreadable registry raises: "none installed" would answer "unknown" with "no".
    refs = set(model_manager.list_installed())
    # A row is installed if its repo has a manifest in the row's own format.
    keys = installed_keys(refs)
    return lambda m: ((repo_key(m.hf_repo), m.format) in keys) == installed


def _fit_stage(
    rows: Iterable[CatalogModel],
    *,
    fit_filter: Callable[[CatalogModel], bool] | None,
    warm_fit: Callable[[Sequence[CatalogModel]], None] | None,
) -> Iterator[CatalogModel]:
    """Rows that pass *fit_filter*, with the layouts of each batch read at once by *warm_fit*."""
    if fit_filter is None:
        yield from rows
    elif warm_fit is None:
        yield from filter(fit_filter, rows)
    else:
        source = iter(rows)
        while batch := list(islice(source, LAYOUT_PROBE_WORKERS)):
            warm_fit(batch)
            yield from filter(fit_filter, batch)


def _row_filter(
    *,
    task: ModelTask | None,
    search: str,
    size: CatalogSize | None,
    installed_filter: Callable[[CatalogModel], bool] | None,
    featured: bool | None,
) -> Callable[[CatalogModel], bool]:
    """Row predicate that passes a row only when it passes every requested filter."""
    needle = search_key(search)
    checks: list[Callable[[CatalogModel], bool]] = [
        lambda m: task is None or m.task == task,
        lambda m: not needle or needle in _search_blob(m),
        lambda m: size is None or size_bucket(m.params) == size,
        lambda m: featured is None or m.featured == featured,
    ]
    if installed_filter is not None:
        checks.append(installed_filter)
    return lambda m: all(check(m) for check in checks)


def task_to_pipeline(task: ModelTask | None) -> tuple[tuple[str, ...], str | None]:
    """Map task name to HuggingFace pipeline tags and library filter."""
    mapping: dict[ModelTask, tuple[tuple[str, ...], str | None]] = {
        ModelTask.CHAT: (("text-generation",), None),
        ModelTask.EMBEDDING: (
            ("feature-extraction", "sentence-similarity"),
            "sentence-transformers",
        ),
        ModelTask.VISION: (("image-text-to-text", "image-to-text"), None),
        ModelTask.RERANK: (("text-classification", "text-ranking"), None),
    }
    return mapping.get(task or ModelTask.CHAT, (("text-generation",), None))


_PIPELINE_TO_TASK: dict[str, ModelTask] = {
    "text-generation": ModelTask.CHAT,
    "feature-extraction": ModelTask.EMBEDDING,
    "sentence-similarity": ModelTask.EMBEDDING,
    "image-text-to-text": ModelTask.VISION,
    "image-to-text": ModelTask.VISION,
    "text-classification": ModelTask.RERANK,
    "text-ranking": ModelTask.RERANK,
}


def pipeline_to_task(pipeline_tag: str) -> ModelTask:
    """Map HuggingFace pipeline tag to internal task name."""
    return _PIPELINE_TO_TASK.get(pipeline_tag, ModelTask.CHAT)


_SORT_KEYS: dict[CatalogSort, tuple] = {
    CatalogSort.DOWNLOADS: (lambda m: m.downloads, True),
    CatalogSort.NAME: (lambda m: m.display_name.lower(), False),
    CatalogSort.SIZE_ASC: (lambda m: m.size_gb, False),
    CatalogSort.SIZE_DESC: (lambda m: m.size_gb, True),
    CatalogSort.FEATURED: (lambda m: (not m.featured, -m.downloads), False),
}


def _sort_models(models: list[CatalogModel], sort: CatalogSort) -> list[CatalogModel]:
    """Sort models according to the specified sort order."""
    key_fn, reverse = _SORT_KEYS[sort]
    return sorted(models, key=key_fn, reverse=reverse)


def is_rerank_ref(model_ref: str) -> bool:
    """Return True iff *model_ref* names a reranker."""
    if not model_ref:
        return False
    return reclassify_by_name(model_ref, ModelTask.CHAT) == ModelTask.RERANK


def _is_hf_repo_id(value: str) -> bool:
    """True if *value* is a well-formed ``owner/name`` HuggingFace repo id."""
    if "/" not in value:
        return False
    try:
        validate_repo_id(value)
    except HFValidationError:
        return False
    return True


def build_adhoc_entry(
    hf_repo: str,
    *,
    gguf_filename: str = GGUF_GLOB,
    task: ModelTask = ModelTask.CHAT,
    fmt: ModelFormat = ModelFormat.GGUF,
) -> CatalogModel:
    """Minimal CatalogModel for a HuggingFace GGUF repo.

    *gguf_filename* defaults to the ``*.gguf`` glob (bare-repo pull picks the best
    quant); pass a concrete filename, which may include a repo subdirectory, to
    pin the exact file the user named.
    """
    return CatalogModel(
        hf_repo=hf_repo,
        gguf_filename=gguf_filename,
        size_gb=0.0,
        min_ram_gb=2.0,
        description="",
        featured=False,
        downloads=0,
        task=task,
        format=fmt,
    )


def _format_pull_target(
    hf_repo: str, fmt: ModelFormat, *, hf_client: HfClient
) -> CatalogModel | None:
    """The pullable entry for ``<repo>#<format>``, or None when the repo id is malformed."""
    if fmt is not ModelFormat.XDNA and not _is_hf_repo_id(hf_repo):
        return None
    if fmt is ModelFormat.XDNA:
        rows = _engine_rows(default_offers(), hf_client=hf_client)
        listed = next((m for m in rows if m.hf_repo == hf_repo), None)
        if listed is not None:
            return listed
    task = ModelTask(reclassify_by_name(hf_repo, ModelTask.CHAT))
    return build_adhoc_entry(hf_repo, task=task, fmt=fmt)


def resolve_pull_target(model: str, *, hf_client: HfClient) -> CatalogModel | None:
    """Resolve *model* to a pullable entry, HF-first.

    A ref naming a concrete ``.gguf`` file (flat or in a repo subdir) is honored
    exactly. A bare ``owner/name`` repo pulls through the ``*.gguf`` glob, which
    picks the best quant. Returns None when *model* is not a usable repo id.
    """
    # circular: modelhub.registry imports catalog.query at top
    from lilbee.modelhub.registry import parse_hf_ref

    try:
        parsed = parse_model_ref(model)
    except ValueError:
        return None
    if parsed.format is not ModelFormat.GGUF:
        return _format_pull_target(parsed.hf_repo, parsed.format, hf_client=hf_client)
    if parsed.filename:
        try:
            hf_repo, gguf_filename = parse_hf_ref(model)
        except ValueError:
            return None
        task = ModelTask(reclassify_by_name(model, ModelTask.CHAT))
        return build_adhoc_entry(hf_repo, gguf_filename=gguf_filename, task=task)
    if not _is_hf_repo_id(parsed.hf_repo):
        return None
    task = ModelTask(reclassify_by_name(parsed.hf_repo, ModelTask.CHAT))
    return build_adhoc_entry(parsed.hf_repo, task=task)


# Embedding detection by name, for servers (LM Studio) that report ids but no
# family. Trailing hyphens keep chat models that merely contain the letters out.
EMBEDDING_NAME_PATTERNS: frozenset[str] = frozenset({"embed", "bge-", "e5-", "gte-"})
VISION_NAME_PATTERNS: frozenset[str] = frozenset(
    {"llava", "vision", "moondream", "ocr", "minicpm-v", "smolvlm"}
)
# Reranker detection runs before embedding detection so ``bge-reranker-*`` is
# not misclassified as EMBEDDING.
RERANKER_NAME_PATTERNS: frozenset[str] = frozenset({"reranker", "rerank", "cross-encoder"})


def reclassify_by_name(ref: str, declared_task: str) -> str:
    """Override declared_task to RERANK / VISION / EMBEDDING when ref names a known role.

    Defends against manifests that stored ``task="chat"`` for models whose ref
    obviously identifies them as rerankers (e.g. ``bge-reranker-*``), vision
    loaders, or embedders. Embedders on a chat decoder arch (e.g.
    ``Qwen3-Embedding-*``, a qwen3 backbone + pooling head) classify as chat by
    architecture, so the name is the only signal short of probing the GGUF
    pooling type.

    Check order (rerank, embedding, vision) matches
    :func:`lilbee.modelhub.model_manager.discovery._classify_remote_task` so the
    manifest and remote-discovery paths never disagree. Reranker is checked first
    so ``bge-reranker`` (which also matches the ``bge-`` embedder pattern) stays a
    reranker; embedding is checked before vision so an image embedder like
    ``nomic-embed-vision`` (matching both ``embed`` and ``vision``) stays an
    embedder.
    """
    name_lower = ref.lower()
    if any(rp in name_lower for rp in RERANKER_NAME_PATTERNS):
        return ModelTask.RERANK
    if any(ep in name_lower for ep in EMBEDDING_NAME_PATTERNS):
        return ModelTask.EMBEDDING
    if any(vp in name_lower for vp in VISION_NAME_PATTERNS):
        return ModelTask.VISION
    return declared_task

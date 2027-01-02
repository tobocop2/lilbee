"""Model catalog, role assignment, install/delete, and external listing handlers."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncGenerator
from dataclasses import asdict
from typing import TYPE_CHECKING, Literal

from cachetools import TTLCache
from pydantic import BaseModel

from lilbee.app import engine_service
from lilbee.app.download_label import pull_wire_fields
from lilbee.app.fit import fit_judge
from lilbee.app.models import (
    ShowModelResult,
    adopted_pull,
    ensure_vision_projector,
    installed_by_pull,
    join_warnings,
    list_models_data,
    repeat_pull_result,
    show_model_data,
)
from lilbee.app.services import ServicesStoppingError, get_services
from lilbee.app.settings import apply_settings_update
from lilbee.catalog import (
    CatalogResult,
    ModelFamily,
    enrich_catalog,
    get_catalog,
    get_families,
    get_picks,
    page_window,
    picks_for,
)
from lilbee.catalog.refs import (
    canonical_ref,
    first_file_ref,
    installed_keys,
    is_bare_hf_repo,
    model_format,
    repo_key,
)
from lilbee.catalog.runnable import TASK_ROLE, hidden_summary
from lilbee.catalog.types import (
    CatalogSize,
    CatalogSort,
    HubReadError,
    KeyStatus,
    ModelFormat,
    ModelSource,
    ModelTask,
    read_failure_text,
)
from lilbee.core.client_text import client_text, client_words, for_client
from lilbee.core.config import cfg
from lilbee.core.config.enums import SettingCaller
from lilbee.modelhub.model_manager import (
    ModelNotFoundError,
    classify_all_remote_models,
    discover_api_models,
)
from lilbee.modelhub.model_manager.types import RemoteModel
from lilbee.modelhub.role_validator import MODEL_FIELD_TO_TASK, validate_model_task_assignment
from lilbee.providers.added_servers import added_server_ref, server_refusal
from lilbee.providers.fleet.engines.choice import NoEngineError
from lilbee.providers.key_check import provider_key_status
from lilbee.providers.local_servers import (
    LocalServerSpec,
    local_server_for_key,
    local_server_for_label,
)
from lilbee.providers.model_ref import (
    format_remote_ref,
    listing_contains,
    matching_listed_ref,
    parse_model_ref,
    sole_listed_ref,
)
from lilbee.providers.roles import WorkerRole
from lilbee.providers.sdk_backend import PROVIDER_KEYS
from lilbee.runtime.cancellation import TaskCancelledError
from lilbee.runtime.hardware import (
    FitLevel,
    SizeVariantInfo,
    family_size_variants,
    level_of,
    make_fit_filter,
)
from lilbee.runtime.progress import SseEvent
from lilbee.server.handlers.sse import SseStream, sse_done, sse_error, sse_event
from lilbee.server.models import (
    CatalogEntryResponse,
    EngineOptionResponse,
    ExternalModelsResponse,
    FormatEngineResponse,
    HiddenEntryResponse,
    ModelsCatalogResponse,
    ModelsDeleteResponse,
    ModelsInstalledResponse,
    ModelsShowResponse,
    SetModelResponse,
)

if TYPE_CHECKING:
    from lilbee.catalog import CatalogModel
    from lilbee.catalog.formatting import EnrichedModel

log = logging.getLogger(__name__)


class ModelCatalogEntry(BaseModel):
    """A single model in the catalog."""

    name: str
    size_gb: float
    min_ram_gb: float
    description: str
    installed: bool


class ModelCatalogSection(BaseModel):
    """A single-role catalog section with active model and installed list."""

    active: str
    catalog: list[ModelCatalogEntry]
    installed: list[str]


class ModelsResponse(BaseModel):
    """Response for GET /api/models: one catalog section per role."""

    chat: ModelCatalogSection
    embedding: ModelCatalogSection
    vision: ModelCatalogSection
    reranker: ModelCatalogSection


# ``ModelTask.RERANK.value`` is ``"rerank"`` but the route is ``/api/models/reranker``,
# so this mapping is needed to build correct redirect URLs in 422 responses.
TASK_ENDPOINT_PATH: dict[ModelTask, str] = {
    ModelTask.CHAT: "chat",
    ModelTask.EMBEDDING: "embedding",
    ModelTask.VISION: "vision",
    ModelTask.RERANK: "reranker",
}


def format_task_mismatch(ref: str, entry_task: ModelTask, expected_task: ModelTask) -> str:
    """Build the 422 body when a role slot is assigned a model of the wrong task."""
    endpoint = TASK_ENDPOINT_PATH[entry_task]
    return (
        f"Model '{ref}' is a {entry_task} model, not {expected_task}. "
        f"Set it via PUT /api/models/{endpoint} instead."
    )


def _catalog_section(
    featured: tuple[CatalogModel, ...],
    active: str,
    installed: set[str],
) -> ModelCatalogSection:
    """Build a ModelCatalogSection from a featured-catalog tuple.

    A featured row is "installed" when one of the *installed* refs names its
    ``hf_repo``, in any letter case, and its weight format. A bare
    ``hf_repo`` entry counts as a GGUF one.
    """
    held = installed_keys(installed)
    return ModelCatalogSection(
        active=active,
        catalog=[
            ModelCatalogEntry(
                name=m.display_name,
                size_gb=m.size_gb,
                min_ram_gb=m.min_ram_gb,
                description=m.description,
                installed=(repo_key(m.hf_repo), m.format) in held,
            )
            for m in featured
        ],
        installed=sorted(installed),
    )


async def list_models() -> ModelsResponse:
    """Return per-role catalogs (chat, embedding, vision, reranker) with active selections.

    Uses the unfiltered installed set so a single ref lights up in every
    catalog section it legitimately matches.
    """
    # list_installed walks the model filesystem; offload it like list_external_models.
    installed = set(await asyncio.to_thread(get_services().model_manager.list_installed))
    # Resolving the picks hits HuggingFace on the first call of the process, so
    # offload it too rather than stalling the event loop. The four picks_for
    # reads below are served from the memo this fills.
    await asyncio.to_thread(get_picks, hf_client=get_services().hf_client)

    return ModelsResponse(
        chat=_catalog_section(
            picks_for(ModelTask.CHAT, hf_client=get_services().hf_client), cfg.chat_model, installed
        ),
        embedding=_catalog_section(
            picks_for(ModelTask.EMBEDDING, hf_client=get_services().hf_client),
            cfg.embedding_model,
            installed,
        ),
        vision=_catalog_section(
            picks_for(ModelTask.VISION, hf_client=get_services().hf_client),
            cfg.vision_model,
            installed,
        ),
        reranker=_catalog_section(
            picks_for(ModelTask.RERANK, hf_client=get_services().hf_client),
            cfg.reranker_model,
            installed,
        ),
    )


async def _set_model(
    field: Literal["chat_model", "embedding_model", "vision_model", "reranker_model"],
    model: str,
) -> SetModelResponse:
    """Persist a model field through the shared write boundary."""
    result = await asyncio.to_thread(
        apply_settings_update, {field: model}, caller=SettingCaller.CLIENT
    )
    return SetModelResponse(model=model, warnings=list(result.warnings))


def _resolve_via_available_repo(model: str, available: set[str]) -> str | None:
    """Resolve a bare ``hf_repo`` to whichever quant of it *available* lists.

    The first quant by name, so the pick is deterministic when several are installed.
    """
    return first_file_ref(model, available) if is_bare_hf_repo(model) else None


def _resolve_via_parse(model: str, available: set[str]) -> str | None:
    """Resolve a hosted ref against *available*.

    The backend lists hosted models under bare names while selections carry the
    routing prefix. When the bare name is visible, return the prefixed ref so it
    keeps provider routing instead of falling through to the native check.
    """
    try:
        parsed = parse_model_ref(model)
    except ValueError:
        return None
    return model if listing_contains(parsed, available, fold=False) else None


def _local_server_of(model: str) -> LocalServerSpec | None:
    """The local server that *model* names, or None for any other model."""
    try:
        return local_server_for_key(parse_model_ref(model).provider)
    except ValueError:
        return None


def _resolve_on_server(model: str, server: LocalServerSpec) -> str | None:
    """The ref of *model* as *server* spells it, or None when it lists no such name."""
    names = get_services().provider.list_models(server=server)
    # A listed name can itself start with the prefix, so each one gets it.
    refs = {server.qualify(server.normalize_name(name)) for name in names}
    return matching_listed_ref(model, refs) or sole_listed_ref(parse_model_ref(model), refs)


def _resolve_native_or_hosted(model: str) -> str | None:
    """The installed or hosted form of *model*, or None when nothing holds it."""
    available = set(get_services().provider.list_models())
    return (
        matching_listed_ref(model, available)
        or _resolve_via_available_repo(model, available)
        or _resolve_via_parse(model, available)
        or _resolve_via_provider_key(model)
        or _resolve_other_spelling(model, available)
    )


def _resolve_other_spelling(model: str, available: set[str]) -> str | None:
    """The listed form of a remote ref that only one listed name spells in another way."""
    try:
        parsed = parse_model_ref(model)
    except ValueError:
        return None
    if not parsed.is_remote:
        return None
    prefix = model.partition("/")[0] + "/"
    refs = {name if name.startswith(prefix) else prefix + name for name in available}
    return sole_listed_ref(parsed, refs)


def _resolve_via_provider_key(model: str) -> str | None:
    """Accept an API-provider-prefixed ref when that provider's key is set and not rejected.

    Frontier models surface through ``discover_api_models``, not the default
    ``list_models()``, so they never appear in *available*. With a usable key,
    the SDK routes the ref (and validates the model name at call time).
    """
    try:
        parsed = parse_model_ref(model)
    except ValueError:
        return None
    if parsed.is_api and provider_key_status(parsed.provider) is KeyStatus.READY:
        return model
    return None


def _require_model_available(model: str, role: WorkerRole = WorkerRole.CHAT) -> str:
    """Return the installed-and-routable form of *model*, or raise."""
    not_available = for_client(
        ValueError(f"Model '{model}' is not available. Pull it first or check the name.")
    )
    if not model:
        raise not_available
    model = canonical_ref(model)
    server_ref = added_server_ref(model)
    if server_ref is not None:
        reason = server_refusal(server_ref, role)
        if reason is not None:
            raise for_client(ValueError(f"Model '{model}' is not available: {reason}."))
        return model
    server = _local_server_of(model)
    hit = _resolve_on_server(model, server) if server else _resolve_native_or_hosted(model)
    if hit is None:
        raise not_available
    return hit


def _build_task_to_field() -> dict[ModelTask, str]:
    """Invert ``MODEL_FIELD_TO_TASK`` so the two maps stay in sync."""
    return {ModelTask(task): field for field, task in MODEL_FIELD_TO_TASK.items()}


_TASK_TO_FIELD: dict[ModelTask, str] = _build_task_to_field()


def _require_model_for_task(model: str, expected: ModelTask, *, allow_empty: bool = False) -> str:
    """Validate *model* is installed locally AND passes the catalog task check.

    Empty string unsets the role when *allow_empty* is True. Catalog +
    task validation delegates to ``validate_model_task_assignment`` so
    the handler and config paths share a single implementation.
    """
    if allow_empty and not model.strip():
        return ""
    field = _TASK_TO_FIELD[expected]
    normalized = validate_model_task_assignment(
        field,
        _require_model_available(model, TASK_ROLE[expected]),
        allow_bypass=False,
        hf_client_for=lambda: get_services().hf_client,
    )
    stored = str(getattr(cfg, field))
    # A set of the stored name keeps its spelling, which the index records.
    return stored if canonical_ref(model) == stored else normalized


async def set_chat_model(model: str) -> SetModelResponse:
    """Switch active chat model. Validates installation and catalog task."""
    normalized = await asyncio.to_thread(_require_model_for_task, model, ModelTask.CHAT)
    return await _set_model("chat_model", normalized)


async def set_embedding_model(model: str) -> SetModelResponse:
    """Switch embedding model. Validates installation and catalog task.

    Returns ``reindex_required=True`` when the new model differs from the
    embedding model that built the persisted vector store. The caller is
    expected to trigger a rebuild (``lilbee rebuild`` or ``POST /api/sync``
    with ``force_rebuild=true``). Search and ingest will refuse to operate
    until that happens. The settings boundary pins legacy store meta to
    the OLD ref before the write and computes ``reindex_required`` after.
    """
    normalized = await asyncio.to_thread(_require_model_for_task, model, ModelTask.EMBEDDING)
    result = await asyncio.to_thread(
        apply_settings_update, {"embedding_model": normalized}, caller=SettingCaller.CLIENT
    )
    return SetModelResponse(
        model=normalized,
        reindex_required=result.reindex_required,
        warnings=list(result.warnings),
    )


async def set_vision_model(model: str) -> SetModelResponse:
    """Switch vision OCR model. Empty string unsets it (vision OCR disabled)."""
    normalized = await asyncio.to_thread(
        _require_model_for_task, model, ModelTask.VISION, allow_empty=True
    )
    return await _set_model("vision_model", normalized)


async def set_reranker_model(model: str) -> SetModelResponse:
    """Switch reranker model. Empty string unsets it (reranking disabled)."""
    normalized = await asyncio.to_thread(
        _require_model_for_task, model, ModelTask.RERANK, allow_empty=True
    )
    return await _set_model("reranker_model", normalized)


# Seconds a model show waits for the Hub and a model server before it answers without facts.
_FACTS_DEADLINE_S = 25.0


async def _shown_facts(model: str, description_part: int | None) -> ShowModelResult | None:
    """The facts of *model*; None when it is unknown or its sources are too slow."""
    read = asyncio.to_thread(show_model_data, model, description_part)
    try:
        return await asyncio.wait_for(read, _FACTS_DEADLINE_S)
    except ModelNotFoundError:
        return None
    except TimeoutError:
        log.warning("No facts for %s within %.0f s", model, _FACTS_DEADLINE_S)
        return None


async def models_show(model: str, description_part: int | None = None) -> ModelsShowResponse:
    """Return the model's facts and metadata; an unknown model has no facts."""
    provider = get_services().provider
    # show_model dispatches to the SDK backend, which does a network call to the
    # local server; offload so a hung backend doesn't block the event loop.
    result = await asyncio.to_thread(provider.show_model, model)
    shown = await _shown_facts(model, description_part)
    if shown is None:
        return ModelsShowResponse(**(result or {}))
    return ModelsShowResponse(**(result or {}), facts=shown.facts, description=shown.description)


def _parse_source(source: str) -> ModelSource:
    """Convert a source string to ModelSource enum."""
    return ModelSource(source)


def _families_by_repo() -> dict[str, ModelFamily]:
    """Index featured ModelFamilies by every variant's ``hf_repo`` for size-variant lookup."""
    index: dict[str, ModelFamily] = {}
    for family in get_families(hf_client=get_services().hf_client):
        for variant in family.variants:
            index[variant.hf_repo] = family
    return index


def _row_size_variants(
    enriched: EnrichedModel, families_by_repo: dict[str, ModelFamily]
) -> list[SizeVariantInfo]:
    """Size-variant strip for *enriched*; empty when the row isn't part of a family."""
    family = families_by_repo.get(enriched.hf_repo)
    if family is None:
        return []
    return family_size_variants(family)


def _format_engine_rows(entries: list[EnrichedModel]) -> list[list[FormatEngineResponse]]:
    """The engine of each format of each native row, from one read of the engines on disk.

    Blocking; call via to_thread.
    """
    reads = engine_service.read_engines()
    return [
        [
            FormatEngineResponse(
                format=found.format.value,
                engine=found.engine,
                missing=(
                    EngineOptionResponse.model_validate(asdict(found.missing))
                    if found.missing is not None
                    else None
                ),
            )
            for found in engine_service.format_engines(entry.hf_repo, entry.formats, reads)
        ]
        for entry in entries
    ]


def _build_catalog_entry(
    enriched: EnrichedModel,
    *,
    fit: FitLevel | None,
    families_by_repo: dict[str, ModelFamily],
    format_engines: list[FormatEngineResponse] | None = None,
) -> CatalogEntryResponse:
    """Translate one enriched catalog model into its HTTP response row."""
    return CatalogEntryResponse(
        hf_repo=enriched.hf_repo,
        gguf_filename=enriched.gguf_filename,
        task=enriched.task,
        display_name=enriched.display_name,
        param_count=enriched.param_count,
        size_gb=enriched.size_gb,
        min_ram_gb=enriched.min_ram_gb,
        description=enriched.description,
        quality_tier=enriched.quality_tier,
        featured=enriched.featured,
        downloads=enriched.downloads,
        installed=enriched.installed,
        source=enriched.source,
        fit=fit,
        size_variants=_row_size_variants(enriched, families_by_repo),
        architecture=enriched.architecture,
        compat=enriched.compat,
        safety_stripped=enriched.safety_stripped,
        formats=sorted(f.value for f in enriched.formats),
        format_engines=format_engines or [],
        listed_by=enriched.listed_by,
    )


def _build_native_entries(
    enriched: list[EnrichedModel],
    *,
    fits: list[FitLevel | None],
    families_by_repo: dict[str, ModelFamily],
) -> list[CatalogEntryResponse]:
    """The response rows for *enriched*; reads the engines on disk, so run it off-loop."""
    engines_by_row = _format_engine_rows(enriched)
    return [
        _build_catalog_entry(
            e,
            fit=fit,
            families_by_repo=families_by_repo,
            format_engines=engines,
        )
        for e, fit, engines in zip(enriched, fits, engines_by_row, strict=True)
    ]


def _hosted_entry(rm: RemoteModel, source: ModelSource) -> CatalogEntryResponse:
    """Build a selectable, no-download catalog row for a discovered hosted model."""
    return CatalogEntryResponse(
        hf_repo=format_remote_ref(rm.name, rm.provider),
        gguf_filename="",
        task=rm.task,
        display_name=rm.name,
        param_count=rm.parameter_size,
        size_gb=0,
        min_ram_gb=0,
        description="",
        quality_tier="",
        featured=False,
        downloads=0,
        installed=True,
        source=source,
        fit=None,
        size_variants=[],
        provider=rm.provider,
        key_status=KeyStatus.READY if source is ModelSource.FRONTIER else None,
    )


_HOSTED_MODELS_TTL = 60


# Single-entry TTL caches keyed on the config tuple that produced the value:
# maxsize=1 means a lookup under a new key evicts the old one.
_hosted_cache: TTLCache[str, list[CatalogEntryResponse]] = TTLCache(
    maxsize=1, ttl=_HOSTED_MODELS_TTL
)


def _discover_hosted_sync() -> list[CatalogEntryResponse]:
    """All hosted rows (frontier + the configured local server), unfiltered.

    Blocking; call via to_thread. Local rows take the detected server's source
    (Ollama or LM Studio). Both discovery calls fail soft when no keys are set
    or the endpoint is unreachable, so the catalog degrades to native-only.
    """
    rows: list[CatalogEntryResponse] = []
    for models in discover_api_models().values():
        rows.extend(_hosted_entry(rm, ModelSource.FRONTIER) for rm in models)
    for rm in classify_all_remote_models():
        spec = local_server_for_label(rm.provider)
        source = ModelSource(spec.key) if spec is not None else ModelSource.REMOTE
        rows.append(_hosted_entry(rm, source))
    return rows


def _hosted_cache_key() -> str:
    """Cache key over the inputs that change discovery output.

    Enumerates configured provider-key fields generically from
    ``PROVIDER_KEYS`` so adding a provider does not silently reuse a
    stale cache entry.
    """
    keys = ":".join(getattr(cfg, field) or "" for _, field, *_ in PROVIDER_KEYS)
    return f"{cfg.ollama_base_url}:{cfg.lm_studio_base_url}:{keys}"


async def _collect_hosted_entries(
    *, task: ModelTask | None, search: str, source: ModelSource | None = None
) -> list[CatalogEntryResponse]:
    """Hosted catalog rows filtered by task/search/source, off the event loop + TTL-cached."""
    key = _hosted_cache_key()
    rows = _hosted_cache.get(key)
    if rows is None:
        rows = await asyncio.to_thread(_discover_hosted_sync)
        _hosted_cache[key] = rows
    if task is not None:
        rows = [r for r in rows if r.task == task]
    if source is not None:
        rows = [r for r in rows if r.source == source]
    if search:
        needle = search.lower()
        rows = [r for r in rows if needle in r.display_name.lower()]
    return rows


async def models_catalog(
    task: str | None = None,
    search: str = "",
    size: str | None = None,
    installed: bool | None = None,
    featured: bool | None = None,
    max_fit: str | None = None,
    sort: str = "featured",
    limit: int = 20,
    offset: int = 0,
    source: str | None = None,
) -> ModelsCatalogResponse:
    """One page of the catalog rows that pass every filter, hosted rows first."""
    # Validate every closed-set param at the HTTP boundary instead of
    # letting unknown values silently short-circuit the filter inside.
    parsed_task = ModelTask(task) if task else None
    parsed_size = CatalogSize(size) if size else None
    parsed_sort = CatalogSort(sort)
    parsed_max_fit = FitLevel(max_fit) if max_fit else None
    parsed_source = ModelSource.parse(source)

    # Hosted rows (frontier + ollama) lead the listing; none for featured-only,
    # installed=False, or source=native.
    hosted: list[CatalogEntryResponse] = []
    if not featured and installed is not False and parsed_source is not ModelSource.NATIVE:
        hosted = await _collect_hosted_entries(
            task=parsed_task, search=search, source=parsed_source
        )
    window = page_window(len(hosted), offset, limit)

    kept = await asyncio.to_thread(fit_judge().kept)
    registry = get_services().registry
    installed_refs = {m.ref for m in await asyncio.to_thread(registry.list_installed)}
    # A listing filtered to one hosted source has no native part.
    result = CatalogResult(total=0, limit=0, offset=0, models=[])
    if parsed_source in (None, ModelSource.NATIVE):
        # get_catalog resolves the picks, which is HTTP on the first call.
        result = await asyncio.to_thread(
            get_catalog,
            hf_client=get_services().hf_client,
            task=parsed_task,
            search=search,
            size=parsed_size,
            installed=installed,
            featured=featured,
            fit_filter=make_fit_filter(parsed_max_fit, lambda m: kept.of_row(m, installed_refs)),
            sort=parsed_sort,
            limit=window.rest_limit,
            offset=window.rest_offset,
            model_manager=get_services().model_manager,
        )

    enriched = enrich_catalog(result, installed_refs)

    families_by_repo = _families_by_repo()

    native_rows = await asyncio.to_thread(
        _build_native_entries,
        enriched,
        fits=[level_of(kept.of_row(m, installed_refs)) for m in result.models],
        families_by_repo=families_by_repo,
    )
    if result.read_failure and not (hosted or native_rows):
        raise HubReadError(read_failure_text(result.read_failure))
    has_more = len(hosted) > offset + limit or result.has_more
    return ModelsCatalogResponse(
        total=None if result.total is None else len(hosted) + result.total,
        limit=limit,
        offset=offset,
        has_more=has_more,
        next_offset=offset + limit if has_more else None,
        truncated=result.truncated,
        hidden=[HiddenEntryResponse(**asdict(h)) for h in result.hidden],
        hidden_summary=hidden_summary([h.text for h in result.hidden]),
        models=hosted[offset : offset + limit] + native_rows,
    )


async def models_installed(task: ModelTask | None = None) -> ModelsInstalledResponse:
    """Installed models across every source, only those of *task* when given."""
    # Walks the model filesystem and queries the local servers over HTTP.
    result = await asyncio.to_thread(list_models_data, task=task)
    return ModelsInstalledResponse(models=result.models)


async def enforce_pull_arch_compat(
    model: str, *, source: str = "native", allow_unsupported: bool = False
) -> None:
    """Raise HTTP 409 for a model with no engine or an unsupported architecture, before the stream.

    A GGUF also needs an installed engine, with or without the override.

    The route must await this BEFORE returning ``Stream(models_pull(...))``: a raise
    inside the ``models_pull`` async generator fires only on first iteration, after
    Litestar has already flushed the 200 SSE headers, so it can no longer set the
    status. (``manager.pull`` re-enforces compatibility during the pull itself.)
    """
    from litestar.exceptions import HTTPException

    from lilbee.catalog.compat import UnsupportedArchError

    if _parse_source(source) is not ModelSource.NATIVE:
        return
    model = canonical_ref(model)
    manager = get_services().model_manager
    if model_format(model) is ModelFormat.GGUF:
        try:
            manager.require_engine(model)
        except NoEngineError as exc:
            raise HTTPException(status_code=409, detail=client_text(exc)) from exc
    if allow_unsupported:
        return
    try:
        await asyncio.to_thread(manager.enforce_arch_compat, model)
    except NoEngineError as exc:
        raise HTTPException(status_code=409, detail=client_text(exc)) from exc
    except UnsupportedArchError as exc:
        raise HTTPException(
            status_code=409,
            detail="unsupported_arch",
            extra={
                "code": "unsupported_arch",
                "arch": exc.architecture,
                "ref": exc.ref,
                "supported_examples": sorted(exc.supported)[:5],
                "total_supported": len(exc.supported),
            },
        ) from exc


async def models_pull(
    model: str, *, source: str = "native", allow_unsupported: bool = False
) -> AsyncGenerator[str, None]:
    """Yield SSE progress events while pulling a model in real time.
    Sets a cancel event on client disconnect so the pull stops.

    Architecture compatibility is enforced by the route via
    :func:`enforce_pull_arch_compat` before this stream opens; ``manager.pull``
    re-enforces it during the pull.
    """
    manager = get_services().model_manager
    src = _parse_source(source)

    sse = SseStream()
    wire: dict[str, str | None] = {}

    def _pull_blocking() -> None:
        def _on_bytes(downloaded: int, total: int) -> None:
            # Raise, not return: the pull runs in a worker thread asyncio
            # cannot interrupt, so returning left a multi-GB download running
            # for a client that had gone.
            if sse.cancel.is_set():
                raise TaskCancelledError
            payload = sse_event(SseEvent.PROGRESS, {"current": downloaded, "total": total, **wire})
            sse.loop.call_soon_threadsafe(sse.queue.put_event_nowait, payload, SseEvent.PROGRESS)

        try:
            wire.update(pull_wire_fields(model, src))
            installed = repeat_pull_result(
                manager,
                model,
                src,
                allow_unsupported=allow_unsupported,
                on_bytes=_on_bytes,
                cancel=sse.cancel,
            )
            pulled = model
            if installed is not None:
                warning = installed.warning
            else:
                notices: list[str] = []
                swaps: list[str] = []
                manager.pull(
                    model,
                    src,
                    on_bytes=_on_bytes,
                    on_notice=notices.append,
                    allow_unsupported=allow_unsupported,
                    report_no_engine=False,
                    cancel=sse.cancel,
                    on_swap=swaps.append,
                )
                pulled = installed_by_pull(model, swaps)
                warning = join_warnings(
                    *notices,
                    ensure_vision_projector(pulled, warn_unreadable=True, cancel=sse.cancel),
                )
            adopted = adopted_pull(pulled, src, warning)
            done: dict[str, str | None] = {**wire}
            if adopted.role_set is not None:
                done["role_set"] = adopted.role_set
            if adopted.notice is not None:
                done["warning"] = adopted.notice
            sse.loop.call_soon_threadsafe(sse.queue.put_nowait, sse_done(done))
        except TaskCancelledError:
            log.info("Model pull for %s aborted: client disconnected", model)
        except Exception as exc:
            sse.loop.call_soon_threadsafe(sse.queue.put_nowait, sse_error(client_text(exc)))
        finally:
            sse.loop.call_soon_threadsafe(sse.queue.put_nowait, None)

    task = asyncio.ensure_future(asyncio.to_thread(_pull_blocking))
    try:
        async for event in sse.drain(task, "Model pull stream"):
            yield event
    finally:
        # Closing this generator means the client is gone. Set it here, not in
        # drain's cleanup, which runs only once that generator is collected;
        # until then the worker thread keeps downloading.
        sse.cancel.set()


async def models_delete(model: str, *, source: str = "native") -> ModelsDeleteResponse:
    """Delete a model. Returns deletion status, model name, and freed space.

    lilbee removes only native models it downloaded; removing a read-only
    local-server model (Ollama, LM Studio) is refused with a 409.
    """
    from litestar.exceptions import HTTPException

    from lilbee.app.models import remove_model_data

    src = _parse_source(source)
    try:
        # Delegate to the shared remove path so REST reports the same freed size
        # (full multi-shard total) as the CLI and MCP, not a hardcoded 0.
        result = await asyncio.to_thread(remove_model_data, model, src)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=client_text(exc)) from exc
    return ModelsDeleteResponse(
        deleted=result.deleted,
        model=result.model,
        freed_gb=result.freed_gb,
        kept_files=result.kept_files,
    )


_EXTERNAL_MODELS_TTL = 60


_external_cache: TTLCache[str, ExternalModelsResponse] = TTLCache(
    maxsize=1, ttl=_EXTERNAL_MODELS_TTL
)


async def list_external_models() -> ExternalModelsResponse:
    """Query the provider for available models via its list_models() API."""
    key = f"{cfg.ollama_base_url}:{cfg.lm_studio_base_url}:{cfg.llm_api_key or ''}"
    # ``is not None``, not truthiness: an empty model list is a real answer.
    cached = _external_cache.get(key)
    if cached is not None:
        return cached

    try:
        models = await asyncio.to_thread(get_services().provider.list_models)
        result = ExternalModelsResponse(models=models)
        _external_cache[key] = result
        return result
    except ServicesStoppingError:
        raise
    except Exception as exc:
        log.warning("Failed to list external models: %s", exc)
        return ExternalModelsResponse(models=[], error=client_words(exc))

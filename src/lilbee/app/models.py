"""Surface-agnostic model lifecycle use-cases (list / show / pull / remove)."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import StrEnum
from functools import partial
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, Field, SkipValidation

from lilbee.app.download_label import pull_wire_fields
from lilbee.app.model_description import (
    ModelDescription,
    description_part,
    hub_repo,
    read_description,
)
from lilbee.app.model_facts import ModelFacts, model_facts
from lilbee.app.services import get_services
from lilbee.catalog.card_text import clean_line
from lilbee.catalog.content import helper_refusal
from lilbee.catalog.refs import canonical_ref, is_bare_hf_repo, model_format, repo_key
from lilbee.catalog.types import (
    DescriptionState,
    ModelCompat,
    ModelFormat,
    ModelSource,
    ModelTask,
)
from lilbee.core.client_text import TwoSided, for_client, joined, recorded
from lilbee.core.config import cfg
from lilbee.core.config.enums import SettingCaller, SettingSource
from lilbee.core.config.resolve import SettingLayers, read_layers, resolve
from lilbee.core.remedy import Step, remedy
from lilbee.modelhub.cache_delete import removal_refusal
from lilbee.modelhub.model_manager.discovery import ask_server_models
from lilbee.modelhub.registry import ModelRegistry
from lilbee.modelhub.role_validator import is_registry_ref
from lilbee.providers.config_rules import model_field_refusal
from lilbee.providers.fleet.engines.choice import loadable_refs
from lilbee.providers.key_check import provider_key_set
from lilbee.providers.local_servers import LocalServerSpec, local_server_for_key
from lilbee.providers.local_servers.config_urls import base_url_for
from lilbee.providers.model_ref import (
    format_remote_ref,
    listing_contains,
    matching_listed_ref,
    parse_model_ref,
)
from lilbee.providers.roles import WorkerRole
from lilbee.providers.server_registry import ConfigReadError

log = logging.getLogger(__name__)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from lilbee.catalog import CatalogModel, DownloadProgress
    from lilbee.modelhub.model_manager import ModelManager, RemoteModel
    from lilbee.modelhub.registry import ModelManifest
    from lilbee.runtime.cancellation import CancelSignal


_BYTES_PER_GB = 1024**3  # Model sizes are reported to users in GiB.
_BACKEND_LIST_TIMEOUT_S = 2.0  # Keep `model list` snappy when backend is down.
_REBUILD_NOTICE = (
    "The index was built with another embedding model. Run "
    + remedy(Step.REBUILD, "lilbee rebuild")
    + "."
)


def _bytes_to_gb(n: int) -> float:
    """Convert bytes to GiB rounded to 2 decimals for user display."""
    return round(n / _BYTES_PER_GB, 2)


class ModelCommand(StrEnum):
    """Command field values for model sub-app JSON output."""

    LIST = "model list"
    SHOW = "model show"
    PULL = "model pull"
    RM = "model rm"


class PullStatus(StrEnum):
    OK = "ok"
    ALREADY_INSTALLED = "already_installed"


class AdoptStatus(StrEnum):
    ADOPTED = "adopted"
    ALREADY_ACTIVE = "already_active"


class PullEvent(StrEnum):
    PROGRESS = "progress"
    DONE = "done"


class ModelEntry(BaseModel):
    """One installed model, as `lilbee model list`, MCP and the installed route report it."""

    name: str
    source: ModelSource
    task: ModelTask | None = None
    size_gb: float | None = None
    display_name: str = ""

    @classmethod
    def from_native(cls, ref: str, manifest: ModelManifest | None) -> ModelEntry:
        # heavy: lilbee.catalog (>50ms; huggingface_hub) + lilbee.modelhub.model_manager (>50ms)
        from lilbee.catalog import clean_display_name

        has_job = manifest and manifest.task in tuple(ModelTask)
        return cls(
            name=ref,
            source=ModelSource.NATIVE,
            # A drafter, or a task only a newer writer knows, lists with no task.
            task=manifest.task if manifest and has_job else None,
            size_gb=_bytes_to_gb(manifest.disk_size_bytes) if manifest else None,
            display_name=clean_display_name(manifest.hf_repo) if manifest else "",
        )

    @classmethod
    def from_backend(cls, ref: str, remote: RemoteModel | None, source: ModelSource) -> ModelEntry:
        from lilbee.providers.local_servers import canonical_local_ref

        return cls(
            name=canonical_local_ref(ref, source.value),
            source=source,
            task=remote.task if remote else None,
            size_gb=None,
            display_name=ref,
        )


class ListModelsResult(BaseModel):
    command: str = ModelCommand.LIST
    models: list[ModelEntry]
    total: int


class CatalogEntryData(BaseModel):
    ref: str
    display_name: str
    hf_repo: str
    gguf_filename: str
    size_gb: float
    min_ram_gb: float
    description: str
    task: ModelTask
    featured: bool
    architecture: str = ""
    compat: ModelCompat = ModelCompat.UNKNOWN
    safety_stripped: bool = False

    @classmethod
    def from_catalog_model(cls, entry: CatalogModel) -> CatalogEntryData:
        return cls(
            ref=entry.ref,
            display_name=entry.display_name,
            hf_repo=entry.hf_repo,
            gguf_filename=entry.gguf_filename,
            size_gb=entry.size_gb,
            min_ram_gb=entry.min_ram_gb,
            description=clean_line(entry.description),
            task=entry.task,
            featured=entry.featured,
            architecture=entry.architecture,
            compat=entry.compat,
            safety_stripped=entry.safety_stripped,
        )


class ManifestData(BaseModel):
    ref: str
    display_name: str
    task: ModelTask | None
    size_gb: float
    size_bytes: int
    hf_repo: str
    gguf_filename: str
    downloaded_at: str

    @classmethod
    def from_manifest(cls, manifest: ModelManifest) -> ManifestData:
        from lilbee.catalog import clean_display_name

        return cls(
            ref=manifest.ref,
            display_name=clean_display_name(manifest.hf_repo),
            task=manifest.task,
            size_gb=_bytes_to_gb(manifest.disk_size_bytes),
            size_bytes=manifest.disk_size_bytes,
            hf_repo=manifest.hf_repo,
            gguf_filename=manifest.gguf_filename,
            downloaded_at=manifest.downloaded_at,
        )


class ShowModelResult(BaseModel):
    command: str = ModelCommand.SHOW
    model: str
    catalog: CatalogEntryData | None = None
    installed: bool | None = False
    source: str | None = None
    path: str | None = None
    manifest: ManifestData | None = None
    facts: ModelFacts | None = None
    description: ModelDescription | None = None


class PullResult(BaseModel):
    command: str = ModelCommand.PULL
    model: str
    source: str
    status: PullStatus
    path: str | None = None
    warning: TwoSided | None = None
    format: ModelFormat | None = None
    engine: str | None = None
    role_set: str | None = None


class PullProgressEvent(BaseModel):
    command: str = ModelCommand.PULL
    event: str = PullEvent.PROGRESS
    model: str
    percent: float
    detail: SkipValidation[str]
    cache_hit: bool


class RemoveResult(BaseModel):
    command: str = ModelCommand.RM
    model: str
    deleted: bool
    freed_gb: float = Field(default=0.0)
    kept_files: list[str] = Field(default_factory=list)


class AdoptResult(BaseModel):
    """Outcome of adopting a downloaded index's embedder."""

    model: str
    status: AdoptStatus
    reindex_required: bool = False
    warning: TwoSided | None = None


def _adopt_server_embedder(ref: str) -> AdoptResult:
    """Switch to an embedder that a server or a provider holds; nothing is downloaded."""
    from lilbee.app.settings import apply_settings_update

    before = cfg.embedding_model
    result = apply_settings_update({"embedding_model": ref}, caller=SettingCaller.AGENT)
    stored = cfg.embedding_model
    return AdoptResult(
        model=stored,
        status=AdoptStatus.ALREADY_ACTIVE if stored == before else AdoptStatus.ADOPTED,
        reindex_required=result.reindex_required,
        warning=join_warnings(*result.warnings),
    )


def adopt_embedder(ref: str) -> AdoptResult:
    """Switch lilbee to embedder *ref*, downloading it first if missing.

    Makes a downloaded index searchable under its own embedder without a
    rebuild: the persisted vectors already match *ref*, so the switch routes
    through the settings boundary, which normally reports ``reindex_required``
    false. The result carries the boundary's verdict as is: true when the index
    still does not match *ref*, and the CLI then shows the rebuild hint. It
    also carries the warning of the download and the notices of the settings
    update, such as an embedder that no installed engine loads.
    """
    from lilbee.app.settings import apply_settings_update
    from lilbee.catalog.types import ModelSource

    ref = canonical_ref(ref)
    # Refuse before the download: an embedder the engine cannot run is not worth a pull.
    refusal = model_field_refusal("embedding_model", ref)
    if refusal is not None:
        raise for_client(ValueError(refusal))
    if ref.strip() and not is_registry_ref(ref):
        return _adopt_server_embedder(ref)
    ref = ModelRegistry(cfg.models_dir).installed_ref(ref)
    manager = get_services().model_manager
    installed = manager.is_installed(ref, ModelSource.NATIVE)
    already_active = cfg.embedding_model == ref and installed
    # The settings update reports the no-engine notice of the role; the pull stays silent on it.
    pulled = None
    if not installed:
        result_of_pull = pull_model_data(ref, ModelSource.NATIVE, report_no_engine=False)
        ref, pulled = result_of_pull.model, result_of_pull.warning
    result = apply_settings_update({"embedding_model": ref}, caller=SettingCaller.AGENT)
    return AdoptResult(
        model=ref,
        status=AdoptStatus.ALREADY_ACTIVE if already_active else AdoptStatus.ADOPTED,
        reindex_required=result.reindex_required,
        warning=join_warnings(pulled, *result.warnings),
    )


def installed_chat_model_refs() -> list[str]:
    """Return sorted refs for every chat model whose format an installed engine loads."""
    registry = get_services().registry
    chat_refs = (m.ref for m in registry.list_installed() if m.task == ModelTask.CHAT)
    return sorted(loadable_refs(chat_refs, WorkerRole.CHAT))


def with_configured_chat(refs: list[str], configured: str) -> list[str]:
    """Return *refs* with *configured* first when this server serves it but *refs* omit it.

    A remote-configured model (``ollama/...``, ``openai/...``) and a model set by
    the path of a GGUF file have no registry entry. The chat routes serve both
    through the known-model lookup, so the lookup decides, and every listing
    that advertises models to a client agrees with the routes. An empty
    *configured* means the role is unconfigured.
    """
    if not configured or matching_listed_ref(configured, refs) is not None:
        return list(refs)
    if parse_model_ref(configured).is_remote or (
        get_services().known_models.resolve(configured) is not None
    ):
        return [configured, *refs]
    return list(refs)


def _native_manifest_index() -> dict[str, ModelManifest]:
    """Map ref string ('hf_repo/filename') to manifest for every installed native model."""
    registry = ModelRegistry(cfg.models_dir)
    return {m.ref: m for m in registry.list_installed()}


def _resolve_native_path(ref: str) -> str | None:
    """Return the on-disk path of an installed native model, if resolvable.

    Swallows ``KeyError`` (manifest present but blob missing) and
    ``ValueError`` (malformed ref) so callers can treat the path as
    optional metadata.
    """
    try:
        return str(ModelRegistry(cfg.models_dir).resolve(ref))
    except (KeyError, ValueError):
        return None


def _collect_native_entries() -> list[ModelEntry]:
    manifests = _native_manifest_index()
    refs = get_services().model_manager.list_installed(source=ModelSource.NATIVE)
    return [ModelEntry.from_native(ref, manifests.get(ref)) for ref in refs]


def _collect_backend_entries() -> list[ModelEntry]:
    # heavy: lilbee.modelhub.model_manager (>50ms; huggingface_hub fanout)
    from lilbee.modelhub.model_manager import classify_all_remote_models
    from lilbee.providers.local_servers import local_server_for_label

    def _source(remote: RemoteModel) -> ModelSource:
        spec = local_server_for_label(remote.provider)
        return ModelSource(spec.key) if spec is not None else ModelSource.REMOTE

    # Two servers can hold the same name.
    held = {
        (rm.name, rm.provider): rm
        for rm in classify_all_remote_models(timeout=_BACKEND_LIST_TIMEOUT_S)
    }
    return [ModelEntry.from_backend(rm.name, rm, _source(rm)) for _, rm in sorted(held.items())]


def list_models_data(
    source: ModelSource | None = None,
    task: ModelTask | None = None,
) -> ListModelsResult:
    """Build the list of installed models with source and task metadata.

    Discovers remote models via a single HTTP call with a short timeout
    so the listing stays responsive when the backend is down.
    """
    entries: list[ModelEntry] = []
    if source is None or source is ModelSource.NATIVE:
        entries.extend(_collect_native_entries())
    if source is not ModelSource.NATIVE:
        backend = _collect_backend_entries()
        # A specific local-server source (ollama/lm_studio/frontier) narrows the
        # backend list; REMOTE and None keep every backend entry.
        if source is not None and source is not ModelSource.REMOTE:
            backend = [e for e in backend if e.source is source]
        entries.extend(backend)
    if task:
        entries = [e for e in entries if e.task == task]
    return ListModelsResult(models=entries, total=len(entries))


def show_model_data(ref: str, part: int | None = None) -> ShowModelResult:
    """Return the facts, catalog and install metadata for *ref*.

    With *part*, the result also holds that part of the publisher's description.

    Raises :class:`~lilbee.modelhub.model_manager.ModelNotFoundError` if the ref
    is unknown to both the catalog and the installed set. A HuggingFace repo whose
    listing cannot be read still has facts when its description can be read.
    """
    # heavy: lilbee.catalog (>50ms; huggingface_hub) + lilbee.modelhub.model_manager (>50ms)
    from lilbee.catalog import find_pick
    from lilbee.modelhub.model_manager import ModelNotFoundError

    registry = ModelRegistry(cfg.models_dir)
    ref = registry.installed_ref(canonical_ref(ref))
    if registry.has_unreadable_ticket(ref):
        raise ModelNotFoundError(
            f"model not found: {ref}. Its ticket is unreadable. Pull it again."
        )
    entry = find_pick(ref, hf_client=get_services().hf_client)
    source = get_services().model_manager.get_source(ref)
    known = entry or _hub_listing(ref) or _installed_listing(ref)
    unlisted = known is None and source is None
    description = read_description(ref) if unlisted or part is not None else None
    if unlisted and (description is None or description.state != DescriptionState.AVAILABLE):
        raise ModelNotFoundError(f"model not found: {ref}")
    manifest = _native_manifest_index().get(ref)
    held = _held_model(ref, source)
    facts = model_facts(ref, known=known, remote=held.remote, installed_elsewhere=held.installed)
    return ShowModelResult(
        facts=facts,
        description=(
            None if description is None or part is None else description_part(description, part)
        ),
        model=ref,
        catalog=CatalogEntryData.from_catalog_model(entry) if entry else None,
        installed=facts.installed,
        source=source.value if source else None,
        manifest=ManifestData.from_manifest(manifest) if manifest else None,
        path=_resolve_native_path(ref) if manifest is not None else None,
    )


def _hub_listing(ref: str) -> CatalogModel | None:
    """The listing row of a HuggingFace ref that is not one of the picks."""
    repo = hub_repo(ref)
    if repo is None:
        return None
    return get_services().hf_client.fetch_model(repo, model_format(ref))


def _installed_listing(ref: str) -> CatalogModel | None:
    """The catalog row of an installed model, as its manifest has it."""
    repo = hub_repo(ref)
    if repo is None:
        return None
    wanted = (repo_key(repo), model_format(ref))
    installed = get_services().model_manager.installed_entries()
    return next((m for m in installed if (repo_key(m.hf_repo), m.format) == wanted), None)


@dataclass(frozen=True)
class _Held:
    """Where a model is held: *installed* is None when that cannot be asked."""

    installed: bool | None
    remote: RemoteModel | None = None


def _held_model(ref: str, source: ModelSource | None) -> _Held:
    """Ask the holder of *ref* whether it has it, and for the row it lists."""
    if source is None:
        return _Held(False)
    if source is ModelSource.NATIVE:
        return _Held(True)
    if source is ModelSource.FRONTIER:
        # A hosted model has no install. Without a key the provider cannot be asked.
        return _Held(True if provider_key_set(parse_model_ref(ref).provider) else None)
    spec = local_server_for_key(source.value)
    if spec is None:
        return _Held(True, _listed_remote(ref))
    return _held_on_server(ref, spec)


def _held_on_server(ref: str, spec: LocalServerSpec) -> _Held:
    """What the local server of *spec* says about *ref*."""
    listed = ask_server_models(base_url_for(spec.key), spec, timeout=_BACKEND_LIST_TIMEOUT_S)
    if listed is None:
        return _Held(None)
    parsed = parse_model_ref(ref)
    row = next((m for m in listed if listing_contains(parsed, [m.name], fold=False)), None)
    return _Held(row is not None, row)


def _listed_remote(ref: str) -> RemoteModel | None:
    """The row the model server lists for *ref*, or None when it lists none."""
    from lilbee.modelhub.model_manager import classify_all_remote_models

    listed = classify_all_remote_models(timeout=_BACKEND_LIST_TIMEOUT_S)
    return next((m for m in listed if format_remote_ref(m.name, m.provider) == ref), None)


def _vision_projector_missing(ref: str) -> bool:
    """True when *ref* is a GGUF whose mmproj projector does not resolve on disk."""
    from lilbee.providers.base import ProviderError
    from lilbee.providers.engine_params import resolve_model_path
    from lilbee.providers.gguf_meta import find_mmproj_for_model, needs_sidecar_projector

    try:
        path = resolve_model_path(ref)
        if needs_sidecar_projector(path):
            find_mmproj_for_model(path)
    except (ProviderError, OSError, ValueError, KeyError):
        return True
    return False


def _no_projector_warning(ref: str) -> str:
    return f"{ref} is named as a vision model, but its repo lists no projector file."


def _unchecked_projector_warning(ref: str) -> str:
    return (
        f"Could not check {ref} for a vision projector: the model listing is unreadable. "
        "Run the pull again when the network is back."
    )


def ensure_vision_projector(
    ref: str, *, warn_unreadable: bool, cancel: CancelSignal | None = None
) -> str | None:
    """Fetch the projector a GGUF lacks when its repo lists one; return a warning if unsure.

    Runs after a fresh pull and for an installed model. A complete install never
    touches the network. An unreadable listing never fails, so an offline pull
    of a cached model still succeeds; it warns only when *warn_unreadable* is
    set, which a pull that just fetched the model sets. A projector fetched but
    not found by the engine launch judge raises. A set *cancel* ends the fetch.
    """
    from lilbee.catalog import download_mmproj, resolve_pull_target
    from lilbee.catalog.download import ProjectorListingError

    # The projector goes into the cache folder of the installed model.
    ref = ModelRegistry(cfg.models_dir).installed_ref(ref)
    entry = resolve_pull_target(ref, hf_client=get_services().hf_client)
    if entry is None or not _vision_projector_missing(ref):
        return None
    try:
        fetched = download_mmproj(entry, cancel=cancel)
    except ProjectorListingError as exc:
        log.info("Could not check %s for a missing projector: %s", ref, exc)
        return _unchecked_projector_warning(ref) if warn_unreadable else None
    if fetched is None:
        return _no_projector_warning(ref) if entry.task is ModelTask.VISION else None
    if _vision_projector_missing(ref):
        raise for_client(
            RuntimeError(
                f"Fetched the projector {fetched.name} for {ref}, "
                "but the engine does not find it beside the model."
            )
        )
    return None


def join_warnings(*parts: str | None) -> str | None:
    """The notices in *parts* as one warning text, or ``None`` when there are none."""
    texts = [part for part in parts if part]
    return joined(*texts, separator=" ") if texts else None


def is_repeat_pull(manager: ModelManager, ref: str, source: ModelSource) -> bool:
    """True when *ref* is already installed, so a pull of it adds nothing new.

    A GGUF found only in the HF cache is not listed until a manifest records it.
    Pulling again registers it, or fails with the reason it cannot, so it is no repeat.
    """
    return manager.is_installed(ref, source) and (
        source is not ModelSource.NATIVE or manager.is_registered(ref)
    )


def refreshes_safetensors_files(manager: ModelManager, ref: str, source: ModelSource) -> bool:
    """True when a repeat pull of *ref* only checks an installed safetensors model for files."""
    return (
        source is ModelSource.NATIVE
        and model_format(ref) is ModelFormat.SAFETENSORS
        and is_repeat_pull(manager, ref, source)
    )


def repeat_pull_result(
    manager: ModelManager,
    ref: str,
    source: ModelSource,
    *,
    allow_unsupported: bool,
    on_bytes: Callable[[int, int], None] | None = None,
    cancel: CancelSignal | None = None,
) -> PullResult | None:
    """The already-installed result of a repeat pull of *ref*, or None when the pull is new.

    A repeat pull downloads nothing, so an unreachable Hub leaves the install as
    it is. Only a safetensors model asks the Hub, for module files that a pull
    made before they were selected lacks; *on_bytes* receives that progress.
    That pull is refused like a new one unless *allow_unsupported* is True.
    """
    from lilbee.catalog.download import ListingOfflineError

    if not is_repeat_pull(manager, ref, source):
        return None
    if refreshes_safetensors_files(manager, ref, source):
        # The pull fetches only the files the cache does not hold. Any fault
        # other than an unreachable Hub reaches the caller.
        try:
            manager.pull(
                ref,
                source,
                on_bytes=on_bytes,
                allow_unsupported=allow_unsupported,
                cancel=cancel,
            )
        except ListingOfflineError as exc:
            log.info("Could not check %s for missing module files: %s", ref, exc)
    # A cached install may carry the main GGUF but not the projector its
    # repo lists; without it llama-server can't serve OCR, so ensure it
    # before reporting already-installed.
    warning = (
        ensure_vision_projector(ref, warn_unreadable=False, cancel=cancel)
        if source is ModelSource.NATIVE
        else None
    )
    return PullResult(
        model=ref, source=source.value, status=PullStatus.ALREADY_INSTALLED, warning=warning
    )


def installed_by_pull(ref: str, swaps: list[str]) -> str:
    """The ref a pull of *ref* installed, given what :meth:`ModelManager.pull` swapped."""
    return swaps[-1] if swaps else ref


def pull_model_data(
    ref: str,
    source: ModelSource,
    *,
    on_update: Callable[[DownloadProgress], None] | None = None,
    on_retry: Callable[[str], None] | None = None,
    allow_unsupported: bool = False,
    report_no_engine: bool = True,
    cancel: CancelSignal | None = None,
) -> PullResult:
    """Pull *ref* from *source* and return a typed result.

    *report_no_engine* False leaves the no-engine notice out of the warning, for a
    caller whose settings update reports it.

    Only native models are downloadable; a non-native *source* is refused by
    :meth:`ModelManager.pull`. Progress updates are throttled by
    :func:`~lilbee.catalog.make_download_callback`, so callers see at most
    roughly 10 Hz of progress events. *on_retry* hears the sentence for each
    failed attempt while the download runs. A *cancel* signal makes the
    download cancellable mid-transfer; see :func:`~lilbee.catalog.download_model`.
    """
    # heavy: lilbee.catalog (>50ms; huggingface_hub fanout)
    from lilbee.catalog import make_download_callback
    from lilbee.catalog.download import retry_reporter

    ref = canonical_ref(ref)
    manager = get_services().model_manager

    wire = pull_wire_fields(ref, source)
    installed = repeat_pull_result(
        manager, ref, source, allow_unsupported=allow_unsupported, cancel=cancel
    )
    if installed is not None:
        return installed.model_copy(update=wire)

    bytes_cb = make_download_callback(on_update) if on_update is not None else None
    notices: list[str] = []
    swaps: list[str] = []
    path = manager.pull(
        ref,
        source,
        on_bytes=bytes_cb,
        on_notice=notices.append,
        on_retry=retry_reporter(on_retry),
        allow_unsupported=allow_unsupported,
        report_no_engine=report_no_engine,
        cancel=cancel,
        on_swap=swaps.append,
    )
    ref = installed_by_pull(ref, swaps)
    result = PullResult(
        model=ref,
        source=source.value,
        status=PullStatus.OK,
        path=str(path) if path is not None else None,
        warning=join_warnings(
            *notices, ensure_vision_projector(ref, warn_unreadable=True, cancel=cancel)
        ),
    )
    return result.model_copy(update=wire)


@dataclass(frozen=True)
class RoleAdoption:
    """The model field a pulled model filled, and what the user must know about it."""

    role_set: str | None = None
    notice: str | None = None


def empty_model_field(task: ModelTask) -> str | None:
    """The model field of *task* when nothing sets it, else None.

    A value in cfg, in config.toml or in the environment counts as set, a role
    turned off there too.
    """
    from lilbee.modelhub.role_validator import MODEL_FIELD_TO_TASK

    field = next(name for name, of_field in MODEL_FIELD_TO_TASK.items() if of_field == task)
    if getattr(cfg, field) or _is_set(field, read_layers(cfg.data_root)):
        return None
    return field


def _is_set(field: str, layers: SettingLayers) -> bool:
    """True when the environment, config.toml or a profile sets *field*."""
    return resolve(field, layers).source is not SettingSource.BUILT_IN


def _refuse_filled(field: str, persisted: Mapping[str, Any]) -> None:
    """Refuse the write when *persisted*, the config.toml being replaced, sets *field*."""
    if _is_set(field, read_layers(cfg.data_root, persisted)):
        raise for_client(ValueError(f"{field} is already set"))


def _installed_model(ref: str) -> ModelManifest | None:
    """The installed manifest that *ref* names, or None when its job is unknown or absent."""
    registry = ModelRegistry(cfg.models_dir)
    ref = registry.installed_ref(canonical_ref(ref))
    if is_bare_hf_repo(ref):
        ref = registry.installed_ref_for_repo(ref) or ref
    manifest = registry.get_manifest(ref)
    if manifest is None or manifest.task not in (None, *ModelTask):
        return None
    return manifest


def adopt_pulled_model(ref: str) -> RoleAdoption:
    """Set the pulled model *ref* as the model of its role when that role has none.

    A settings write that fails does not fail the pull: the notice says why.
    """
    from lilbee.app.settings import apply_settings_update

    installed = _installed_model(ref)
    if installed is None:
        return RoleAdoption()
    ref = installed.ref
    if installed.task is None:
        return RoleAdoption(notice=helper_refusal(ref))
    field = empty_model_field(ModelTask(installed.task))
    if field is None:
        return RoleAdoption()
    try:
        result = apply_settings_update(
            {field: ref}, check=partial(_refuse_filled, field), caller=SettingCaller.AGENT
        )
    except (ValueError, OSError, RuntimeError, ConfigReadError) as exc:
        return RoleAdoption(notice=joined(f"{ref} is not set as {field}: ", recorded(exc)))
    rebuild = _REBUILD_NOTICE if result.reindex_required else None
    return RoleAdoption(role_set=field, notice=join_warnings(*result.warnings, rebuild))


def with_role_adopted(result: PullResult) -> PullResult:
    """*result* with the role its model filled, for a surface that reports a pull.

    The pull itself leaves the no-engine notice out: a filled role saves the engine its
    model needs and reports what is still missing, so only an unfilled one needs it here.
    """
    adopted = adopted_pull(result.model, ModelSource(result.source), result.warning)
    return result.model_copy(update={"role_set": adopted.role_set, "warning": adopted.notice})


def adopted_pull(ref: str, source: ModelSource, warning: str | None) -> RoleAdoption:
    """The role the pulled model *ref* fills, with every notice of the pull as one text."""
    adopted = adopt_pulled_model(ref)
    native = source is ModelSource.NATIVE
    unfilled = _no_engine_notice(ref) if native and not adopted.role_set else None
    return RoleAdoption(
        role_set=adopted.role_set, notice=join_warnings(unfilled, warning, adopted.notice)
    )


def _no_engine_notice(ref: str) -> str | None:
    """Why no engine runs the model *ref*, or ``None`` when one does."""
    # heavy: the engine rule pulls the fleet adapters.
    from lilbee.providers.fleet.engines.choice import NoEngineError

    try:
        get_services().model_manager.require_engine(ref)
    except NoEngineError as exc:
        return recorded(exc)
    return None


def remove_model_data(
    ref: str,
    source: ModelSource | None = None,
) -> RemoveResult:
    """Remove *ref* and return a typed result with the space it freed."""
    try:
        ref = ModelRegistry(cfg.models_dir).installed_removal_ref(ref)
    except OSError as exc:
        raise removal_refusal(ref, exc.filename, exc.strerror or str(exc)) from exc
    removed = get_services().model_manager.remove(ref, source=source)
    return RemoveResult(
        model=ref,
        deleted=removed is not None,
        freed_gb=_bytes_to_gb(removed.freed_bytes) if removed is not None else 0.0,
        kept_files=list(removed.kept_files) if removed is not None else [],
    )

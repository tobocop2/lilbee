"""ModelManager: native and SDK-backed model lifecycle operations."""

import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

from cachetools import TTLCache

from lilbee.catalog.compat import UnsupportedQuantError
from lilbee.catalog.formatting import clean_display_name, parse_param_count
from lilbee.catalog.models import (
    BYTES_PER_GB,
    CatalogModel,
    estimate_min_ram_gb,
)
from lilbee.catalog.query import reclassify_by_name
from lilbee.catalog.refs import (
    REPO_ID_HINT,
    WILDCARD,
    canonical_ref,
    format_native_gguf_ref,
    hub_spelling,
    model_format,
    repo_key,
)
from lilbee.catalog.refs import parse_model_ref as parse_catalog_ref
from lilbee.catalog.types import DeclaredArch, ModelCompat, ModelFormat, ModelSource, ModelTask
from lilbee.core.client_text import for_client, recorded
from lilbee.core.config import DEFAULT_HTTP_TIMEOUT
from lilbee.modelhub.model_manager.types import ModelNotFoundError, ReadOnlySourceError
from lilbee.modelhub.registry import ModelManifest, ModelRegistry, RemovedModel
from lilbee.providers.local_servers import LOCAL_SERVERS, local_server_for_key
from lilbee.providers.model_ref import parse_model_ref
from lilbee.runtime.cancellation import CancelSignal

if TYPE_CHECKING:
    from lilbee.catalog.download import RetryCallback
    from lilbee.catalog.hf_client import HfClient
    from lilbee.core.config import Config
    from lilbee.providers.fleet.engines.base import EngineAdapter
    from lilbee.providers.fleet.host_caps import HostCaps

log = logging.getLogger(__name__)

_INSTALLED_CACHE_TTL_SECONDS = 60.0
_NATIVE_IDENTITIES_CACHE_KEY = "native-identities"


@dataclass(frozen=True)
class _NativeSnapshot:
    """One read of the registry: the installed manifests and their identities."""

    manifests: tuple[ModelManifest, ...]
    identities: frozenset[str]


def _installed_entry(manifest: ModelManifest) -> CatalogModel:
    """The catalog row of an installed model, built from its manifest alone."""
    size_gb = manifest.disk_size_bytes / BYTES_PER_GB
    return CatalogModel(
        hf_repo=manifest.hf_repo,
        gguf_filename=manifest.gguf_filename,
        size_gb=size_gb,
        min_ram_gb=estimate_min_ram_gb(size_gb),
        description="",
        featured=False,
        downloads=0,
        # A drafter has no job; its row sits with the chat models.
        task=ModelTask(manifest.task or ModelTask.CHAT),
        # A manifest records no parameter count, so the name is its only source.
        params=parse_param_count(clean_display_name(manifest.hf_repo)),
        compat=ModelCompat.SUPPORTED,
        format=manifest.format,
        formats=frozenset({manifest.format}),
    )


def _prefixed_source(model: str) -> ModelSource | None:
    """Map a provider-prefixed ref to its source, or ``None`` for a bare ref.

    Local-server prefixes (``ollama/``, ``lm_studio/``) map to that server's
    source; API-provider prefixes are FRONTIER. A bare name returns ``None``
    so the caller falls back to backend membership.
    """
    for spec in LOCAL_SERVERS:
        if model.startswith(spec.wire_prefix):
            return ModelSource(spec.key)
    try:
        ref = parse_model_ref(model)
    except ValueError:
        return None
    return ModelSource.FRONTIER if ref.is_api else None


def _pull_refusal(model: str) -> ModelNotFoundError:
    """The refusal for a *model* that names no pullable repo: the format error, else the hint."""
    try:
        parse_catalog_ref(model)
    except ValueError as exc:
        return ModelNotFoundError(str(exc))
    return ModelNotFoundError(
        f"Model '{model}' not recognized. {REPO_ID_HINT} Or give a featured model name."
    )


class ModelManager:
    """Manages model lifecycle with distinct sources."""

    def __init__(self, models_dir: Path, config: "Config", *, hf_client: "HfClient") -> None:
        self._models_dir = models_dir
        self._config = config
        self._hf_client = hf_client
        self._registry = ModelRegistry(self._models_dir)
        # Memoize list_installed results to avoid walking the registry
        # filesystem and hitting the backend HTTP endpoint on every call.
        # The catalog filter path fires this per request. Time-based TTL
        # plus explicit invalidation on pull/remove keeps freshness.
        self._installed_cache: TTLCache[ModelSource | None, list[str]] = TTLCache(
            maxsize=8, ttl=_INSTALLED_CACHE_TTL_SECONDS
        )
        # Identity cache: refs + hf_repos of installed natives. The catalog
        # screen reads this to mark rows as installed without re-walking
        # the registry on every screen mount (~150-300 ms saved).
        self._native_identities_cache: TTLCache[str, _NativeSnapshot] = TTLCache(
            maxsize=1, ttl=_INSTALLED_CACHE_TTL_SECONDS
        )
        # TTLCache splices an internal link list without a lock; every access holds this one.
        self._cache_lock = threading.Lock()

    def list_installed(self, source: ModelSource | None = None) -> list[str]:
        """List installed model names. ``source=None`` lists all sources.

        Memoized with a ``_INSTALLED_CACHE_TTL_SECONDS`` TTL and
        invalidated eagerly by ``pull``/``remove``.
        """
        with self._cache_lock:
            cached = self._installed_cache.get(source)
        if cached is not None:
            return cached

        if source is None:
            native = set(self._list_native())
            remote = set(self._list_remote())
            result = sorted(native | remote)
        elif source is ModelSource.NATIVE:
            result = self._list_native()
        else:
            result = self._list_remote()

        with self._cache_lock:
            self._installed_cache[source] = result
        return result

    def list_native_identities(self) -> frozenset[str]:
        """Return refs + hf_repos of installed native models.

        Same TTL as ``list_installed``. The catalog screen reads this to
        mark catalog rows as installed without re-walking the registry
        on every screen mount.

        Raises ``OSError`` when the registry cannot be read, so an
        unreadable tree is never cached as nothing installed.
        """
        return self._native_snapshot().identities

    def installed_entries(self) -> list[CatalogModel]:
        """One catalog row per installed native repo and format, from the manifests alone.

        A manifest whose task this version does not know gets no row. Raises
        ``OSError`` when the registry cannot be read.
        """
        rows: dict[tuple[str, ModelFormat], ModelManifest] = {}
        for manifest in self._native_snapshot().manifests:
            if manifest.task in (None, *ModelTask):
                rows.setdefault((repo_key(manifest.hf_repo), manifest.format), manifest)
        return [_installed_entry(m) for m in rows.values()]

    def _native_snapshot(self) -> _NativeSnapshot:
        """The cached registry read behind the identities and the installed rows."""
        with self._cache_lock:
            cached = self._native_identities_cache.get(_NATIVE_IDENTITIES_CACHE_KEY)
        if cached is not None:
            return cached
        manifests = tuple(self._registry.list_installed())
        identities = {m.ref for m in manifests} | {m.hf_repo for m in manifests}
        snapshot = _NativeSnapshot(manifests, frozenset(identities))
        with self._cache_lock:
            self._native_identities_cache[_NATIVE_IDENTITIES_CACHE_KEY] = snapshot
        return snapshot

    def _invalidate_installed_cache(self) -> None:
        """Drop all cached list_installed results and the route-layer cache."""
        with self._cache_lock:
            self._installed_cache.clear()
            self._native_identities_cache.clear()
        from lilbee.app.services import peek_services

        # peek_services is None for a standalone ModelManager (test setup);
        # the route isn't running so there's nothing to invalidate.
        services = peek_services()
        if services is not None:
            services.known_models.invalidate()

    def _list_native(self) -> list[str]:
        """List native models from the registry only."""
        return sorted(m.ref for m in self._registry.list_installed())

    def _list_remote(self) -> list[str]:
        """List model names across every configured local server (Ollama, LM Studio).

        Reuses the discovery dispatch so each listing endpoint matches its
        server (Ollama ``/api/tags`` vs LM Studio ``/v1/models``). Returns
        ``[]`` when the backends are unreachable.
        """
        # circular: discovery -> app.services -> model_manager.__init__ -> core
        from lilbee.modelhub.model_manager.discovery import classify_all_remote_models

        models = classify_all_remote_models(timeout=DEFAULT_HTTP_TIMEOUT)
        return [m.name for m in models]

    def is_installed(self, model: str, source: ModelSource | None = None) -> bool:
        """Check if model exists in specified source."""
        if source is None:
            return self._is_native(model) or self._is_remote(model)
        if source is ModelSource.NATIVE:
            return self._is_native(model)
        return self._is_remote(model)

    def _is_native(self, model: str) -> bool:
        """True when the manifest registry holds *model*."""
        return self._registry.is_installed(model)

    def is_registered(self, model: str) -> bool:
        """True when a manifest records *model*, so the model list shows it."""
        return self._registry.has_manifest(model)

    def _is_remote(self, model: str) -> bool:
        return model in self.list_installed(ModelSource.REMOTE)

    def get_source(self, model: str) -> ModelSource | None:
        """Return the granular source a model lives in. Native takes precedence.

        A provider-prefixed ref classifies without a network call; a bare name
        that a backend reports installed is ``REMOTE`` (the prefix is what names
        the specific server). ``None`` when the model is in no known source.
        """
        if self._is_native(model):
            return ModelSource.NATIVE
        prefixed = _prefixed_source(model)
        if prefixed is not None:
            return prefixed
        if self._is_remote(model):
            return ModelSource.REMOTE
        return None

    def pull(
        self,
        model: str,
        source: ModelSource,
        *,
        on_bytes: Callable[[int, int], None] | None = None,
        on_notice: Callable[[str], None] | None = None,
        on_retry: "RetryCallback | None" = None,
        allow_unsupported: bool = False,
        report_no_engine: bool = True,
        cancel: CancelSignal | None = None,
        on_swap: Callable[[str], None] | None = None,
    ) -> Path | None:
        """Download a native GGUF model and return its path.

        lilbee pulls native models only. Local servers (Ollama, LM Studio)
        are read-only: their models are managed in their own app and surface
        here once present, so a non-native *source* is refused.

        Native pulls of architectures no engine here lists
        are refused with ``UnsupportedArchError``, and files whose tensors it
        cannot decode with ``UnsupportedQuantError``, unless *allow_unsupported*
        is True. *on_bytes* receives (downloaded_bytes, total_bytes) progress.
        *on_notice* receives the sentence that says the model's size is unknown,
        and after the download the sentence that says no engine loads the model,
        unless *report_no_engine* is False.
        *on_swap* receives the ref the pull installs when that is not the file *model* names.
        *on_retry* hears each failed attempt while the download runs. A *cancel*
        signal makes the download cancellable mid-transfer; see
        :func:`~lilbee.catalog.download_model`.
        """
        if source is not ModelSource.NATIVE:
            spec = local_server_for_key(source.value)
            where = spec.display_name if spec is not None else "the configured server"
            raise ReadOnlySourceError(
                f"lilbee runs {where} models but doesn't download them. "
                f"Add the model in {where}, then pick it here."
            )
        model = canonical_ref(model)
        engine, no_engine = self._pull_engine(model)
        if not allow_unsupported:
            self.enforce_arch_compat(model)
        try:
            path = self._pull_native(
                model,
                engine,
                on_bytes=on_bytes,
                on_notice=on_notice,
                on_retry=on_retry,
                cancel=cancel,
                allow_unsupported=allow_unsupported,
                on_swap=on_swap,
            )
        finally:
            self._invalidate_installed_cache()
        if report_no_engine and no_engine is not None and on_notice is not None:
            on_notice(no_engine)
        return path

    def require_engine(self, ref: str) -> "EngineAdapter":
        """The engine that loads the format of *ref*; raises ``NoEngineError`` when none does."""
        from lilbee.app.engine_choice import engine_for_ref

        return engine_for_ref(ref, self._config)

    def _pull_engine(self, ref: str) -> tuple["EngineAdapter | None", str | None]:
        """The engine a pull of *ref* reads, or ``None`` and the notice that no engine loads it.

        A GGUF pull reads the engine to pick the file, so it raises
        ``NoEngineError``. Other formats download without one.
        """
        from lilbee.providers.fleet.engines.choice import NoEngineError

        try:
            return self.require_engine(ref), None
        except NoEngineError as exc:
            if model_format(ref) is ModelFormat.GGUF:
                raise
            return None, recorded(exc)

    def enforce_arch_compat(self, ref: str) -> None:
        """Refuse a pull of *ref* that this computer cannot run.

        Raises ``NoEngineError`` when it can run no engine of the format of *ref*, and
        ``UnsupportedArchError`` when no engine lists its architecture.

        Public because the pull preflight on the HTTP surface runs the same
        check before starting a download, so a caller learns the model is
        unsupported before any bytes move. A malformed format qualifier has no
        architecture to read; the pull refuses it when it resolves the target.
        A GGUF ref also raises ``NoEngineError`` when no installed engine loads it.
        """
        try:
            parsed = parse_catalog_ref(ref)
        except ValueError:
            return
        from lilbee.catalog import runnable
        from lilbee.catalog.compat import (
            ModelCompat,
            UnsupportedArchError,
            classify,
            listed_names,
        )
        from lilbee.catalog.download import repo_role

        host = runnable.session_host()
        if parsed.format is ModelFormat.GGUF:
            ref = parsed.canonical
            engine = self.require_engine(ref)
        self._require_runnable_format(parsed.format, host)
        if parsed.format is ModelFormat.XDNA:
            return
        role = repo_role(parsed.hf_repo)
        if parsed.format is ModelFormat.GGUF:
            declared = self._header_arch(ref, parsed.filename, engine)
            engines = runnable.verdict_engines(host, engine)
        else:
            declared = self._config_arch(parsed.hf_repo, parsed.format)
            engines = runnable.runnable_engines(host, runnable.default_offers())
        if classify(declared, role, engines, host) is ModelCompat.UNSUPPORTED:
            supported = listed_names(declared, role, engines, host)
            raise UnsupportedArchError(ref, declared.label, supported)

    @staticmethod
    def _require_runnable_format(fmt: ModelFormat, host: "HostCaps") -> None:
        """Raise ``NoEngineError`` when this computer can run no engine that loads *fmt*.

        A format that no engine in this build names still downloads, with the notice.
        """
        from lilbee.catalog import runnable
        from lilbee.providers.base import ProviderErrorKind
        from lilbee.providers.fleet.engines.choice import NoEngineError

        hidden = runnable.explain([fmt], host, runnable.default_offers())
        if hidden is not None and hidden.reason is runnable.HiddenReason.HOST_UNSUPPORTED:
            reason = hidden.text.rstrip(".")
            raise NoEngineError(
                f"{reason}. Pass --allow-unsupported to download it anyway.",
                kind=ProviderErrorKind.BAD_REQUEST,
            )

    def _header_arch(self, ref: str, filename: str, engine: "EngineAdapter") -> DeclaredArch:
        """The architecture in the GGUF header of the file a pull of *ref* fetches."""
        from lilbee.catalog.compat import resolve_arch_for_pull

        arch_ref = ref if filename else self._resolved_file_ref(ref, engine)
        return DeclaredArch(gguf=resolve_arch_for_pull(arch_ref, self._hf_client))

    def _config_arch(self, hf_repo: str, fmt: ModelFormat) -> DeclaredArch:
        """The architecture in the ``config.json`` of a model folder on the Hub."""
        from lilbee.catalog.hf_client import config_identifiers, read_model_config

        model_type, classes = config_identifiers(read_model_config(hf_repo))
        return DeclaredArch(fmt, model_type=model_type, classes=classes)

    def _resolved_file_ref(self, repo_ref: str, engine: "EngineAdapter") -> str:
        """The ref of the file a pull of bare *repo_ref* fetches, else *repo_ref*."""
        # heavy: lilbee.catalog (>50ms)
        from lilbee.catalog import resolve_pull_target

        entry = resolve_pull_target(repo_ref, hf_client=self._hf_client)
        if entry is None:
            return repo_ref
        entry = self._resolved_entry(entry, engine, verify=False)
        if WILDCARD in entry.gguf_filename:
            return repo_ref
        return f"{entry.hf_repo}/{entry.gguf_filename}"

    def _hub_entry(self, entry: CatalogModel) -> CatalogModel:
        """*entry* as a pull writes it: the installed or Hub spelling, and the job the Hub gives."""
        if entry.format is ModelFormat.XDNA:
            return entry
        repo = self._registry.repo_spelling(entry.hf_repo)
        # The header of an installed GGUF repo states its job, so the Hub is not asked.
        ask = repo is None or entry.format is ModelFormat.SAFETENSORS
        hub = self._hf_client.fetch_model(entry.hf_repo, entry.format) if ask else None
        if repo is None:
            repo = entry.hf_repo if hub is None else hub_spelling(entry.hf_repo, hub.hf_repo)
        # An embedder or reranker cannot chat. A vision repo can, so its projector decides.
        if hub is not None and hub.task in (ModelTask.EMBEDDING, ModelTask.RERANK):
            return replace(entry, hf_repo=repo, task=ModelTask(reclassify_by_name(repo, hub.task)))
        return replace(entry, hf_repo=repo)

    def _pull_native(
        self,
        model: str,
        engine: "EngineAdapter | None",
        *,
        on_bytes: Callable[[int, int], None] | None = None,
        on_notice: Callable[[str], None] | None = None,
        on_retry: "RetryCallback | None" = None,
        cancel: CancelSignal | None = None,
        allow_unsupported: bool = False,
        on_swap: Callable[[str], None] | None = None,
    ) -> Path:
        """Download a featured or ad-hoc HuggingFace model to the native GGUF directory."""
        # heavy: lilbee.catalog (>50ms; huggingface_hub fanout)
        from lilbee.catalog import download_model, resolve_pull_target
        from lilbee.modelhub.registry import register_downloaded_model

        entry = resolve_pull_target(model, hf_client=self._hf_client)
        if entry is None:
            raise _pull_refusal(model)
        entry = self._hub_entry(entry)
        named = entry.gguf_filename
        entry = self._resolved_entry(entry, engine, verify=not allow_unsupported)
        swapped = WILDCARD not in named and entry.gguf_filename != named
        if swapped and on_notice is not None:
            on_notice(
                f"{named} is not a full model. lilbee pulls {entry.gguf_filename} "
                f"from {entry.hf_repo} instead."
            )
        if swapped and on_swap is not None:
            on_swap(format_native_gguf_ref(entry.hf_repo, entry.gguf_filename))
        if not allow_unsupported:
            self._require_loadable(entry, on_notice)
        notice = self._log_memory_need(entry, engine)
        if notice is not None and on_notice is not None:
            on_notice(notice)
        path = download_model(
            entry,
            engine,
            on_progress=on_bytes,
            on_complete=register_downloaded_model,
            on_retry=on_retry,
            cancel=cancel,
        )
        log.info("Downloaded %s to %s", model, path)
        return path

    def _require_loadable(
        self, entry: CatalogModel, on_notice: Callable[[str], None] | None
    ) -> None:
        """Refuse a pick that the engine cannot load, before its weights download."""
        # heavy: lilbee.catalog (>50ms; huggingface_hub fanout)
        from lilbee.app.fit import fit_judge
        from lilbee.modelhub.pick_check import require_loadable

        require_loadable(entry, fit_judge(), on_notice, hf_client=self._hf_client)

    @staticmethod
    def _log_memory_need(entry: CatalogModel, engine: "EngineAdapter | None") -> str | None:
        """Log the memory a safetensors chat model needs, before its weights download.

        Returns the sentence that says the size is unknown, or ``None`` when it is known.
        With no engine the launch context is unknown, so no figure is worked out.
        """
        if engine is None or entry.format not in (ModelFormat.SAFETENSORS, ModelFormat.MLX):
            return None
        if entry.task is not ModelTask.CHAT:
            return None
        # heavy: lilbee.catalog and lilbee.providers.fleet (>50ms)
        from lilbee.catalog.hf_client import hf_token
        from lilbee.catalog.pull_fit import chat_pull_fit

        fit = chat_pull_fit(entry.hf_repo, engine, token=hf_token())
        log.info("%s: %s", entry.hf_repo, fit.text())
        return None if fit.size_known else fit.text()

    def _resolved_entry(
        self, entry: CatalogModel, engine: "EngineAdapter | None", *, verify: bool
    ) -> CatalogModel:
        """*entry* carrying the file the pull will fetch.

        Resolution happens here because the engine's verdict is part of choosing
        the file, not a check on the file already chosen. A repo can publish the
        same weights in several packings, only some of which this build reads,
        and the resolver walks its ranking until one of them answers. Passing the
        resolved name down means the download does not work it out again.

        A repo that will not resolve is not this check's verdict to deliver. The
        download reports the gated repo or the missing file properly, so a
        resolution failure here is left to it.
        """
        if entry.format is not ModelFormat.GGUF or engine is None:
            return entry
        # heavy: lilbee.catalog (>50ms; huggingface_hub fanout)
        from lilbee.catalog.download import engine_load_check, resolve_filename
        from lilbee.catalog.hf_client import hf_token

        can_load = engine_load_check(engine, hf_token()) if verify else None
        try:
            filename = resolve_filename(entry, engine, can_load=can_load)
        except (PermissionError, RuntimeError) as exc:
            if isinstance(exc, UnsupportedQuantError):
                raise
            log.debug("Cannot name a file to fetch for %s: %s", entry.hf_repo, exc)
            return entry
        return replace(entry, gguf_filename=filename)

    def remove(self, model: str, source: ModelSource | None = None) -> RemovedModel | None:
        """Remove an installed native model; None when nothing installed has that name.

        lilbee removes only native GGUF models it downloaded. Local servers
        (Ollama, LM Studio) are read-only: a model that lives on one is refused
        (mirrors ``pull``), since its lifecycle is managed in that app. A bare
        ``source`` is resolved so a local-server ref is caught either way.
        """
        effective = source if source is not None else self.get_source(model)
        if effective is not None and effective is not ModelSource.NATIVE:
            spec = local_server_for_key(effective.value)
            where = spec.display_name if spec is not None else "the configured server"
            raise for_client(
                ValueError(
                    f"lilbee runs {where} models but doesn't remove them. "
                    f"Manage them in {where} instead."
                )
            )
        try:
            return self._registry.remove(model)
        finally:
            self._invalidate_installed_cache()

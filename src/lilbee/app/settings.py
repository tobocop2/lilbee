"""Canonical write boundary for lilbee configuration."""

from __future__ import annotations

import errno
import logging
import os
import threading
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, replace
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import ValidationError

from lilbee.app.engine_choice import (
    CHOICES_KEY,
    add_pick_choices,
    choices_with,
    engine_a_pick_saves,
    resolve_engines,
)
from lilbee.app.settings_map import CHUNK_LIMIT_KEY, SETTINGS_MAP, SettingDef, SettingGroup
from lilbee.catalog.hf_client import is_hf_token_sendable
from lilbee.catalog.refs import canonical_ref
from lilbee.config_meta import (
    MODEL_ROLE_FIELDS,
    PUBLIC_CONFIG_FIELDS,
    REINDEX_FIELDS,
    SERVICE_ONLY_FIELDS,
    SETTABLE_FROM,
    WRITABLE_CONFIG_FIELDS,
)
from lilbee.core import settings as persistent_settings
from lilbee.core.client_text import ClientFacing, client_text, for_client
from lilbee.core.config import CONFIG_FILE_NAME, Config, cfg
from lilbee.core.config.defaults import SKIP_TOML_ENV
from lilbee.core.config.enums import OcrMode, SettingCaller, SettingSource
from lilbee.core.config.keys import (
    LOAD_AFFECTING_KEYS,
    PROVIDER_SWITCHING_KEYS,
)
from lilbee.core.config.login_host import refuse_unless_host
from lilbee.core.config.model import (
    checked_write,
    commit_config,
    default_refusal,
    refusal_sentence,
    root_folders,
    shown_value,
)
from lilbee.core.config.resolve import (
    PROFILE_FIELDS,
    Resolved,
    SettingLayers,
    builtin_value,
    read_layers,
    resolve,
    resolve_all,
)
from lilbee.core.config.schema import field_type_name
from lilbee.core.crawl_patterns import exclude_patterns_refusal
from lilbee.core.health_warnings import HealthWarning, WarningCode
from lilbee.core.project_state import dismiss_tip
from lilbee.core.remedy import Step, remedy
from lilbee.core.security import FileLockUnavailableError
from lilbee.data.extract.chunk import chunk_tokens
from lilbee.providers.base import is_header_safe
from lilbee.providers.config_rules import model_field_refusal
from lilbee.providers.model_ref import canonical_model_ref, parse_model_ref
from lilbee.providers.reload_keys import FLEET_RELOAD_KEYS
from lilbee.providers.roles import (
    MODEL_FIELD_TO_ROLE,
    ROLE_GATE_FIELD_TO_ROLE,
    WorkerRole,
)
from lilbee.providers.sdk_backend import PROVIDER_API_KEY_FIELD
from lilbee.runtime.progress import OcrBackendUsed

if TYPE_CHECKING:
    from lilbee.catalog.types import ModelTask
    from lilbee.modelhub.registry import ModelRegistry

log = logging.getLogger(__name__)

_MIN_CHUNK_SIZE = 64

# Keys that decide whether scanned pages are read, and by which engine.
OCR_SETTING_KEYS = frozenset({"ocr", "vision_model"})
SCANNED_PAGES_LABEL = "Scanned pages"
_SCANNED_PAGES_OFF = "skipped (ocr = off)"
_SCANNED_PAGES_READ = "read by {engine}"
_SCANNED_PAGES_ALL = "every page read by {engine} (ocr = all)"
_TESSERACT_ENGINE = "Tesseract ({languages})"
OCR_OFF_VISION_NOTICE = (
    "Scanned pages stay skipped because ocr is off. Set ocr to auto to read them with {model}."
)

# Path-typed writable fields whose pydantic "default" is the unresolved
# sentinel ``Path()`` (a literal "."). The actual default is computed by
# the model_validator at process start (data_root/documents, vault_base
# stays as None). Resetting these via the boundary would corrupt the
# install, so they are refused at the reset gate.
_NO_RESET_FIELDS: frozenset[str] = frozenset({"documents_dir"})

# Serializes a whole settings update (apply, save, rollback, settle) across
# threads. Held only inside _settings_transaction, so a plain lock (not
# reentrant) is enough.
_settings_write_lock = threading.Lock()


class _LayerChange(StrEnum):
    """A change to the setting layers whose resolved values are checked before it is written."""

    RESET = "reset"
    APPLY = "apply"


@dataclass(frozen=True)
class SettingInfo:
    """Externally-facing description of a single writable setting."""

    key: str
    value: Any
    default: Any
    type: str
    nullable: bool
    group: SettingGroup
    help_text: str
    choices: tuple[str, ...] | None
    reindex_required: bool
    source: SettingSource
    advanced: bool


@dataclass(frozen=True)
class SettingsSnapshot:
    """The values cfg held for some keys, and the embedding dimension derived from the embedder."""

    values: dict[str, Any]
    embedding_dim: int


@dataclass(frozen=True)
class UpdateReceipt:
    """What one update changed: cfg before and after it, and the entries it left in config.toml."""

    before: SettingsSnapshot
    applied: SettingsSnapshot
    written: persistent_settings.WriteReceipt


@dataclass(frozen=True)
class SettingsUpdateResult:
    """Outcome of an ``apply_settings_update`` call."""

    updated: list[str]
    reindex_required: bool
    warnings: tuple[str, ...] = ()
    receipt: UpdateReceipt | None = None


def scanned_pages_state() -> str:
    """What happens to scanned pages under the current ocr and vision_model settings."""
    backend = OcrBackendUsed.chosen(cfg.ocr, cfg.vision_model)
    if backend is OcrBackendUsed.NONE:
        return _SCANNED_PAGES_OFF
    engine = (
        cfg.vision_model
        if backend is OcrBackendUsed.VISION
        else _TESSERACT_ENGINE.format(languages="+".join(cfg.ocr_language))
    )
    template = _SCANNED_PAGES_ALL if cfg.ocr is OcrMode.ALL else _SCANNED_PAGES_READ
    return template.format(engine=engine)


def scanned_pages_line() -> str:
    """The one status line for scanned pages, shown on every surface."""
    return f"{SCANNED_PAGES_LABEL}: {scanned_pages_state()}"


def ocr_off_vision_notice() -> tuple[str, ...]:
    """The notice for a vision model that ocr = off keeps unused; empty otherwise."""
    if cfg.vision_model and cfg.ocr is OcrMode.OFF:
        return (OCR_OFF_VISION_NOTICE.format(model=cfg.vision_model),)
    return ()


def list_setting_value(raw: str) -> list[str]:
    """The items of a list setting typed as text: one per line, trimmed, blank lines dropped.

    The CLI and both Settings views use this parse. A comma stays in the item; a
    field validator that accepts commas splits it on write.
    """
    return [line.strip() for line in raw.split("\n") if line.strip()]


def _no_engine_notices(changed_keys: set[str]) -> tuple[str, ...]:
    """The engine notice of each changed local model that no installed engine loads."""
    fields = [key for key in MODEL_FIELD_TO_ROLE if key in changed_keys]
    if not fields:
        return ()
    choices = resolve_engines(cfg).choices
    notices = []
    for key in fields:
        ref = str(getattr(cfg, key))
        choice = choices[MODEL_FIELD_TO_ROLE[key]]
        if ref and choice.name is None and not parse_model_ref(ref).is_remote:
            notices.append(choice.notice or "")
    return tuple(notices)


def _update_warnings(changed_keys: set[str]) -> tuple[str, ...]:
    """The notices for a vision model picked while ocr = off, and for a model with no engine."""
    ocr = ocr_off_vision_notice() if "vision_model" in changed_keys else ()
    return ocr + _no_engine_notices(changed_keys)


def _field_flag(key: str, flag: str) -> bool:
    """Return True when the declaration of *key* carries the marker *flag*."""
    extra = Config.model_fields[key].json_schema_extra
    if isinstance(extra, dict):
        return bool(extra.get(flag, False))
    return False


def _is_write_only(key: str) -> bool:
    """Return True for fields persisted but never read back (API keys, hf_token)."""
    return _field_flag(key, "write_only")


def _secret_refusal(key: str, error: ValidationError) -> str:
    """What the field's validation says about a secret value, without the value itself."""
    reasons = "; ".join(detail["msg"] for detail in error.errors(include_input=False))
    return f"Setting '{key}' is refused: {reasons}"


def _public_writable_keys() -> list[str]:
    """Names of every writable config field minus write-only secrets and non-public fields."""
    keys = set(WRITABLE_CONFIG_FIELDS) | set(MODEL_ROLE_FIELDS)
    return sorted(
        k for k in keys - SERVICE_ONLY_FIELDS if k in PUBLIC_CONFIG_FIELDS and not _is_write_only(k)
    )


def _setting_help(key: str, definition: SettingDef | None) -> str:
    """The one documented description for *key*.

    ``SettingDef.help_text`` wins because it is what the TUI already shows;
    a field with no settings-map entry falls back to its own description.
    """
    if definition is not None and definition.help_text:
        return definition.help_text
    return Config.model_fields[key].description or ""


def setting_sources() -> dict[str, SettingSource]:
    """The source of every Config field's effective value, from one read of config.toml."""
    return _sources(persistent_settings.session_layers(cfg.data_root), cfg)


def _sources(layers: SettingLayers, live: Config) -> dict[str, SettingSource]:
    """The source of every Config field's effective value under *layers* and the *live* config."""
    return {
        key: _true_source(entry, getattr(live, key)) for key, entry in resolve_all(layers).items()
    }


def _true_source(entry: Resolved, live_value: Any) -> SettingSource:
    """The source of *entry*; a live value that differs from the built-in is not a built-in."""
    if entry.source is SettingSource.BUILT_IN and live_value != entry.value:
        return SettingSource.AUTO
    return entry.source


def _reset_target(key: str, layers: SettingLayers) -> Any:
    """The value a reset falls back to without an env var: the profile's, else the built-in."""
    return layers.profile[key] if key in layers.profile else builtin_value(key)


def profile_defaults() -> dict[str, Any]:
    """The value the active profile sets for each setting it names.

    A reset falls back to it instead of the built-in, so it is the default every surface shows.
    """
    return dict(read_layers(cfg.data_root).profile)


def _setting_info(key: str, layers: SettingLayers, source: SettingSource) -> SettingInfo:
    definition = SETTINGS_MAP.get(key)
    nullable = _is_nullable(key)
    group = definition.group if definition else SettingGroup.MODELS
    help_text = _setting_help(key, definition)
    choices = definition.choices if definition else None
    advanced = definition.advanced if definition else False
    return SettingInfo(
        key=key,
        value=getattr(cfg, key),
        default=_reset_target(key, layers),
        type=field_type_name(key),
        nullable=nullable,
        group=group,
        help_text=help_text,
        choices=choices,
        reindex_required=key in REINDEX_FIELDS,
        source=source,
        advanced=advanced,
    )


def _parse_group(group: SettingGroup | str) -> SettingGroup:
    """Resolve a group value or label to a ``SettingGroup``. Case-insensitive on the value."""
    if isinstance(group, SettingGroup):
        return group
    normalized = group.strip().lower()
    for candidate in SettingGroup:
        if candidate.value.lower() == normalized:
            return candidate
    raise for_client(
        ValueError(
            f"Unknown setting group: {group!r}. Valid groups: "
            f"{', '.join(g.value for g in SettingGroup)}"
        )
    )


def list_settings(group: SettingGroup | str | None = None) -> list[SettingInfo]:
    """List every writable non-secret setting, optionally filtered by group (case-insensitive)."""
    layers = persistent_settings.session_layers(cfg.data_root)
    sources = _sources(layers, cfg)
    infos = [_setting_info(key, layers, sources[key]) for key in _public_writable_keys()]
    if group is not None:
        wanted = _parse_group(group)
        infos = [info for info in infos if info.group == wanted]
    return sorted(infos, key=lambda info: (info.group.value, info.key))


def get_setting(key: str) -> SettingInfo:
    """Return the ``SettingInfo`` for one writable non-secret key."""
    if not _is_settable(key):
        raise for_client(ValueError(f"Unknown or read-only setting: {key}"))
    if _is_write_only(key):
        raise for_client(ValueError(f"Setting '{key}' is write-only and cannot be read back"))
    layers = persistent_settings.session_layers(cfg.data_root)
    return _setting_info(key, layers, _sources(layers, cfg)[key])


def _is_settable(key: str) -> bool:
    if key in SERVICE_ONLY_FIELDS:
        return False
    return key in WRITABLE_CONFIG_FIELDS or key in MODEL_ROLE_FIELDS


def _refuse_unsettable(key: str) -> None:
    """Raise ValueError for a key no writer accepts."""
    if not _is_settable(key):
        raise for_client(ValueError(f"Unknown or read-only setting: {key}"))


def _is_nullable(key: str) -> bool:
    """Return True if ``key`` accepts ``None`` to clear the persisted entry."""
    if key in WRITABLE_CONFIG_FIELDS:
        return WRITABLE_CONFIG_FIELDS[key]
    return False


def _as_int_setting(value: Any) -> int | None:
    """Coerce a settings value to int the way pydantic will, or None if not numeric.

    MCP settings_set forwards raw JSON, so a numeric setting can arrive as a
    string (``{"chunk_overlap": "1000"}``). The cross-field guards must compare
    the coerced int, not skip on the string and let pydantic accept an
    unvalidated value downstream. ``bool`` is excluded (it is not a meaningful
    chunk size) and non-numeric strings fall through to pydantic's type error.
    """
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        try:
            return int(value.strip())
        except ValueError:
            return None
    return None


_CRAWL_LOGIN_KEYS = {
    "crawl_authorization": "authorization",
    "crawl_username": "username",
    "crawl_password": "password",
    "crawl_cookie": "cookie",
}


def _validate_crawl_login(updates: dict[str, Any]) -> None:
    """Reject a stored crawl login that CrawlLogin refuses once *updates* apply."""
    from lilbee.crawler.models import CrawlLogin

    host = updates.get("crawl_login_host")
    if isinstance(host, str):
        refuse_unless_host(host)
    # A value that is not text is left to the field's own type check, as for any string setting.
    if not _CRAWL_LOGIN_KEYS.keys() & updates.keys() or not all(
        isinstance(updates[key], str) for key in _CRAWL_LOGIN_KEYS if key in updates
    ):
        return
    CrawlLogin(
        **{
            field: updates[key] if key in updates else getattr(cfg, key)
            for key, field in _CRAWL_LOGIN_KEYS.items()
        }
    )


def _validate_header_values(updates: dict[str, Any]) -> None:
    """Reject a secret that a header cannot carry; the field declaration names such secrets."""
    for key, value in updates.items():
        if not isinstance(value, str) or not _field_flag(key, "header_value"):
            continue
        if not is_header_safe(value):
            raise for_client(
                ValueError(f"{key} holds a character that cannot be sent. Copy it again.")
            )


def _validate(updates: dict[str, Any]) -> None:
    """Reject unknown keys, null on non-nullable, and out-of-range chunk sizes."""
    for key, value in updates.items():
        _refuse_unsettable(key)
        if value is None and not _is_nullable(key):
            raise for_client(ValueError(f"Setting '{key}' does not accept null"))
    refusal = exclude_patterns_refusal(updates.get("crawl_exclude_patterns"))
    if refusal is not None:
        raise for_client(ValueError(refusal))
    _validate_crawl_login(updates)
    _validate_header_values(updates)
    hf_token = updates.get("hf_token")
    if isinstance(hf_token, str) and not is_hf_token_sendable(hf_token):
        raise for_client(
            ValueError("hf_token holds a character that cannot be sent. Copy it again.")
        )
    new_chunk_size = _as_int_setting(updates.get("chunk_size"))
    if new_chunk_size is not None and new_chunk_size < _MIN_CHUNK_SIZE:
        raise for_client(ValueError(f"chunk_size must be >= {_MIN_CHUNK_SIZE}"))
    effective_chunk_size = new_chunk_size if new_chunk_size is not None else cfg.chunk_size
    new_overlap = _as_int_setting(updates.get("chunk_overlap"))
    # Compare the effective overlap against the effective chunk_size so that
    # lowering chunk_size alone (below the already-persisted overlap) is caught,
    # not just an explicit new overlap.
    effective_overlap = new_overlap if new_overlap is not None else cfg.chunk_overlap
    if effective_overlap >= effective_chunk_size:
        raise for_client(
            ValueError(
                f"chunk_overlap ({effective_overlap}) must be < chunk_size ({effective_chunk_size})"
            )
        )


def _coerce_value(key: str, value: Any) -> Any:
    """Canonicalize value before cfg assignment; model-role slots run task validation."""
    if key in MODEL_ROLE_FIELDS and isinstance(value, str):
        # heavy: role_validator pulls catalog + modelhub transitively (~300 ms)
        from lilbee.app.services import get_services
        from lilbee.modelhub.role_validator import validate_model_task_assignment

        return validate_model_task_assignment(
            key, value, hf_client_for=lambda: get_services().hf_client
        )
    return checked_write(key, value)


class ListedRef(str):
    """A model ref that its server has answered for, so a write asks no more."""


def asks_a_server(key: str, value: object) -> bool:
    """Whether a write of *value* to *key* must first ask a model server or a provider."""
    # a value of a settings write is untyped; a ListedRef has its answer already
    if key not in MODEL_FIELD_TO_ROLE or not isinstance(value, str) or isinstance(value, ListedRef):
        return False
    # heavy: role_validator pulls catalog + modelhub transitively (~300 ms)
    from lilbee.modelhub.role_validator import needs_server_check

    if not needs_server_check(value):
        return False
    # A set of the stored name asks nothing; a refused engine has its own text.
    return canonical_ref(value) != getattr(cfg, key) and not model_field_refusal(key, value)


def _brings_its_api_key(ref: str, updates: Mapping[str, Any]) -> bool:
    """Whether *updates* also writes the API key of the provider of *ref*."""
    field = PROVIDER_API_KEY_FIELD.get(parse_model_ref(ref).provider)
    return field is not None and bool(updates.get(field))


def listed_model_refs(updates: Mapping[str, Any]) -> dict[str, Any]:
    """*updates* with each new server model checked and spelled as its server lists it.

    Asks the server, so it runs before the settings lock is taken. A model that comes
    with its API key cannot be checked before the key is written, so it stays as typed.
    """
    # heavy: see asks_a_server
    from lilbee.app.services import get_services
    from lilbee.modelhub.model_availability import require_available_model

    listed = dict(updates)
    for key, ref in updates.items():
        if asks_a_server(key, ref) and not _brings_its_api_key(ref, updates):
            role = MODEL_FIELD_TO_ROLE[key]
            name = require_available_model(ref, role, get_services().provider)
            listed[key] = ListedRef(name)
    return listed


def _set_each(config: Config, values: Mapping[str, Any]) -> None:
    for key in values:
        setattr(config, key, values[key])


def _restore_values(values: Mapping[str, Any]) -> None:
    """Put *values* back on cfg in one step."""
    commit_config(lambda draft: _set_each(draft, values))
    persistent_settings.forget_reset_fields(values)


def _restore_in_memory(snapshot: SettingsSnapshot) -> None:
    """Put the values and the embedding dimension of *snapshot* back on cfg; config.toml stays."""
    _restore_values({**snapshot.values, "embedding_dim": snapshot.embedding_dim})


def _apply_updates(config: Config, updates: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Set each key on *config*; raise on the first refusal. Returns (persist, delete)."""
    to_persist: dict[str, Any] = {}
    to_delete: list[str] = []
    for key, raw in updates.items():
        if raw is None:
            setattr(config, key, None)
            to_delete.append(key)
            continue
        try:
            setattr(config, key, _coerce_value(key, raw))
        except ValidationError as exc:
            if _is_write_only(key):
                raise for_client(ValueError(_secret_refusal(key, exc))) from None
            raise for_client(ValueError(refusal_sentence(key, raw))) from None
        normalized = getattr(config, key)
        if isinstance(normalized, list):
            to_persist[key] = "\n".join(str(x) for x in normalized)
        else:
            # Hand the scalar over with its type intact so config.toml holds
            # `true` and `2560`, not `"True"` and `"2560"`.
            to_persist[key] = normalized
    return to_persist, to_delete


def _pick_engines(config: Config, fields: Collection[str]) -> dict[str, str]:
    """Set on *config* the engine each model that *fields* picks needs; returns them by ref."""
    picks: dict[str, str] = {}
    for field in sorted(fields):
        ref = str(getattr(config, field) or "")
        engine = engine_a_pick_saves(config, ref, MODEL_FIELD_TO_ROLE[field])
        if engine is not None:
            picks[ref] = str(engine)
            config.engine_choices = choices_with(config.engine_choices, ref, picks[ref])
    return picks


def _reload_changed_roles(changed_keys: set[str]) -> None:
    """Re-plan the fleet off-thread, so only the servers whose launch changed restart.

    A model-role change (chat_model/embedding_model/reranker_model/vision_model) or
    a setting that gates a role (ocr) names its role. A role-agnostic load key
    (num_ctx, kv_cache_type, chunk_size) names none, and the same re-plan finds the
    roles it moves. The reload applies current cfg, so one write needs one reload.
    It runs off the caller's thread: the write never blocks on a slow respawn.
    """
    from lilbee.app.services import peek_services

    services = peek_services()
    if services is None:
        return
    field_to_role = MODEL_FIELD_TO_ROLE | ROLE_GATE_FIELD_TO_ROLE
    reloaded = {field_to_role[field] for field in changed_keys & field_to_role.keys()}
    for role in sorted(reloaded):
        services.reload_role(role)
    role_agnostic = (changed_keys & LOAD_AFFECTING_KEYS) - MODEL_ROLE_FIELDS
    if role_agnostic and not reloaded:
        services.provider.replan_fleet()


def requires_services_reset(updates: Iterable[str]) -> bool:
    """True if applying *updates* would tear down and rebuild the Services singleton.

    A provider switch reconstructs the provider via ``create_provider``, which
    only runs at services init, so it forces a full ``reset_services()``. Callers
    on the shared HTTP daemon use this to refuse the swap rather than tear the
    singleton down under concurrent in-flight handlers.
    """
    return bool(set(updates) & PROVIDER_SWITCHING_KEYS)


def provider_reset_refused_message(action: str) -> str:
    """Shared user-facing refusal for a provider *action* on the HTTP server.

    *action* is the verb shown to the user, e.g. ``"Switching"`` or
    ``"Resetting"``. Kept in one place so the daemon entry points (MCP
    settings_set / settings_reset, REST config) cannot drift apart.
    """
    return (
        f"{action} the model provider is unavailable on the HTTP server: it rebuilds "
        "the shared engine for every connected client. Change it from the CLI."
    )


def config_write_failure_message(exc: OSError) -> str:
    """User-facing text for a failed config write; names the fix when the file is locked."""
    return _config_failure_message(exc, "write")


def config_read_failure_message(exc: OSError) -> str:
    """User-facing text for a failed config read; names the fix when the file is locked."""
    return _config_failure_message(exc, "read")


def client_config_failure_message(exc: OSError) -> str:
    """The words of a failed config write that a client may get; the log keeps the rest."""
    if isinstance(exc, ClientFacing) and not isinstance(exc, FileLockUnavailableError):
        return client_text(exc)
    log.warning("A config write failed", exc_info=exc)
    if isinstance(exc, FileLockUnavailableError):
        reason = f": {exc.client_message}"
    else:
        reason = "" if exc.errno is None else f": {os.strerror(exc.errno)}"
    return _with_advice(f"Could not write {CONFIG_FILE_NAME}{reason}.", exc)


def _config_failure_message(exc: OSError, verb: str) -> str:
    if isinstance(exc, persistent_settings.ReadOnlyConfigError):
        # The error text already names the file by its full path.
        return f"{exc}."
    if isinstance(exc, persistent_settings.ConfigReadFailedError):
        verb = "read"
    return _with_advice(f"Could not {verb} {CONFIG_FILE_NAME}: {exc}.", exc)


def _with_advice(detail: str, exc: OSError) -> str:
    """*detail* with the step that clears the failure of *exc*."""
    if isinstance(exc, FileLockUnavailableError):
        return f"{detail} Nothing was changed. Close any other lilbee process and try again."
    if exc.errno in (errno.EACCES, errno.EPERM):
        detail += f" Close the program that holds {CONFIG_FILE_NAME} open and try again."
    return detail


def _invalidate_caches(changed_keys: set[str]) -> None:
    """Drop every read-side cache whose freshness depends on a changed setting."""
    if not changed_keys:
        return
    if changed_keys & FLEET_RELOAD_KEYS:
        # heavy: app.services pulls the provider stack + lancedb (~70 ms)
        _reload_changed_roles(changed_keys)
    if "mcp_tool_threads" in changed_keys:
        # Resize the running server's thread pool now instead of only at startup.
        from lilbee.server.app import reapply_thread_pool_ceiling

        reapply_thread_pool_ceiling()
    if "include_uncensored" in changed_keys:
        # The picks memoize per process; drop them so the toggle takes
        # effect on the next read instead of the next restart.
        from lilbee.catalog.picks import reset_picks

        reset_picks()


def _run_deferred_provider_reset(needed: bool, *, after_failure: bool = False) -> None:
    """Tear down the Services singleton for a provider switch, once the lock has released.

    Blocks on the whole fleet stopping (each engine's stop-then-reap can
    take a few seconds), which is why ``_settings_transaction`` defers it
    until after ``_settings_write_lock`` releases.
    """
    if not needed:
        return
    from lilbee.app.services import reset_services

    if not after_failure:
        reset_services()
        return
    try:
        reset_services()
    except Exception:
        log.exception("Provider reset failed while handling another exception")


@dataclass
class _SettingsTransaction:
    """State one locked settings update carries to its exit-time provider reset."""

    needs_provider_reset: bool = False


@contextmanager
def _settings_transaction() -> Iterator[_SettingsTransaction]:
    """Hold ``_settings_write_lock`` for one settings update.

    The body sets ``needs_provider_reset`` on the yielded transaction before
    returning. The reset then runs after the lock releases: if the body
    raised, a reset failure is logged and swallowed so the body's exception
    reaches the caller unchanged; otherwise a reset failure propagates
    normally.
    """
    txn = _SettingsTransaction()
    try:
        with _settings_write_lock:
            yield txn
    except Exception:
        _run_deferred_provider_reset(txn.needs_provider_reset, after_failure=True)
        raise
    else:
        _run_deferred_provider_reset(txn.needs_provider_reset)


def apply_settings_update(
    updates: dict[str, Any],
    *,
    allow_model_roles: bool = True,
    check: Callable[[Mapping[str, Any]], None] | None = None,
    caller: SettingCaller,
) -> SettingsUpdateResult:
    """Validate, apply, persist, and invalidate caches for a batch of updates.

    Atomic on validation: the batch validates on a copy of cfg, so a
    rejection leaves cfg untouched and writes nothing. Atomic on disk
    failure: an ``OSError`` from the TOML write, or a parse error
    reloading a corrupt config.toml, restores the in-memory snapshot
    before re-raising. Cache invalidation runs only after a
    successful persist.

    Pass ``allow_model_roles=False`` to reject ``chat_model`` /
    ``embedding_model`` / ``vision_model`` / ``reranker_model`` at the
    boundary; the HTTP PATCH /api/config surface uses this to route role
    writes through PUT /api/models/<role>.

    ``check`` sees config.toml inside its write lock and raises to refuse the update.
    ``caller`` is who asks; one setting that it cannot change refuses the whole batch.

    Runs inside ``_settings_transaction``, which holds the lock and owns
    the provider-reset exception contract.
    """
    updates = listed_model_refs(updates) if allow_model_roles else updates
    with _settings_transaction() as txn:
        if not allow_model_roles:
            _refuse_model_roles(updates)
        _refuse_caller(updates, caller)
        _validate(updates)
        null_keys = [key for key, value in updates.items() if value is None]
        if null_keys:
            _refuse_invalid_fallbacks(_values_after_reset(null_keys), _LayerChange.APPLY)
        embed_in_batch = "embedding_model" in updates
        if embed_in_batch:
            # Pin the OLD ref into store meta before mutation, otherwise the
            # next read lazy-initializes meta from the NEW cfg and silently
            # hides the dimension drift. Runs even when the value is unchanged
            # so a legacy meta row is always canonicalized on the first swap
            # attempt.
            _pin_legacy_store_meta()
        _pin_chunk_settings(updates.keys())
        picked_fields = MODEL_FIELD_TO_ROLE.keys() & updates.keys()
        # A model pick can also move the engine choices, so a failed write puts them back.
        snapshot_keys = [*updates, CHOICES_KEY] if picked_fields else list(updates)
        before = snapshot_settings(snapshot_keys)

        picks: dict[str, str] = {}

        def change(draft: Config) -> tuple[dict[str, Any], list[str]]:
            # The embedder, its engine and its dim publish together, before config.toml.
            to_persist, to_delete = _apply_updates(draft, updates)
            picks.update(_pick_engines(draft, picked_fields))
            _rederive_from_resolved(draft, set(updates))
            return to_persist, to_delete

        to_persist, to_delete = commit_config(change)
        applied = snapshot_settings(snapshot_keys)
        written = persistent_settings.WriteReceipt()
        try:
            # A write can fail part way: the update lands and the delete raises.
            if to_persist:
                written = persistent_settings.update_values(cfg.data_root, to_persist, check=check)
            if to_delete:
                written = written.merged(
                    persistent_settings.delete_values(cfg.data_root, to_delete)
                )
            if picks:
                written = written.merged(add_pick_choices(cfg, picks))
                applied = snapshot_settings(snapshot_keys)
        except Exception:
            # No cache saw the new values yet, so none is dropped.
            _undo_update(UpdateReceipt(before, applied, written), invalidate_caches=False)
            raise
        receipt = UpdateReceipt(before, applied, written)
        # Decide the reset now, before settle's other steps can raise.
        txn.needs_provider_reset = bool(set(updates) & PROVIDER_SWITCHING_KEYS)
        try:
            file_unread_values = _values_when_file_unread(updates)
            result = _settle(set(updates), embed_in_batch=embed_in_batch, values=file_unread_values)
        except Exception:
            # A store error at the verdict comes after the write, so config.toml must go back too.
            _undo_update(receipt, invalidate_caches=True)
            raise
    return _with_chat_load_notice(replace(result, receipt=receipt))


def _with_chat_load_notice(result: SettingsUpdateResult) -> SettingsUpdateResult:
    """Add why a chat model set during a chat model switch is not the one served.

    The engine answers once that switch ends, so the caller holds no settings lock.
    """
    if "chat_model" not in result.updated:
        return result
    # heavy: app.services pulls the provider stack (~70 ms)
    from lilbee.app.services import peek_services

    services = peek_services()
    notice = None if services is None else services.provider.chat_write_refusal()
    if notice is None:
        return result
    return replace(result, warnings=(*result.warnings, notice))


def adopt_chat_model(ref: str, still_wanted: Callable[[], bool]) -> bool:
    """Name *ref*, a chat model a request loaded, on the config of this run; config.toml stays.

    The check and the write are one hold of the settings lock, so they come wholly
    before or wholly after each settings update. Returns False, with nothing
    written, when *still_wanted* answers false.
    """
    with _settings_transaction():
        if not still_wanted():
            return False
        cfg.chat_model = ref
        return True


def _values_when_file_unread(updates: dict[str, Any]) -> dict[str, Any] | None:
    """The values to settle on under ``LILBEE_SKIP_TOML_CONFIG=1``; None when the file is read.

    The resolver does not read config.toml under the switch, so it cannot see the value just
    written. cfg holds the update, except where a variable names the setting (it still wins)
    or the update clears it (the resolver gives the default).
    """
    if os.environ.get(SKIP_TOML_ENV) != "1":
        return None
    resolved = resolve_all(read_layers(cfg.data_root))
    return {
        key: resolved[key].value
        if raw is None or resolved[key].source is SettingSource.ENV
        else getattr(cfg, key)
        for key, raw in updates.items()
    }


def _undo_update(receipt: UpdateReceipt, *, invalidate_caches: bool) -> None:
    """Put a failed update back; cfg goes back even when config.toml refuses the undo."""
    try:
        _put_back(receipt, invalidate_caches=invalidate_caches)
    except Exception:
        # The caller sees the update fail, so no field may keep its new value.
        log.exception("Could not put the settings back after a failed update")
        _restore_in_memory(receipt.before)


def snapshot_settings(keys: Collection[str]) -> SettingsSnapshot:
    """The values cfg holds for *keys*, and the embedding dimension."""
    return SettingsSnapshot(
        values={key: getattr(cfg, key) for key in keys}, embedding_dim=cfg.embedding_dim
    )


def restore_settings(receipt: UpdateReceipt) -> None:
    """Put back what the update of *receipt* changed, key by key where it still holds.

    A key whose config.toml entry or cfg value another writer changed since keeps that value.
    Raises ``OSError`` or ``ValueError`` when config.toml refuses the write, with cfg
    left alone so that it still agrees with the file.
    """
    with _settings_transaction() as txn:
        txn.needs_provider_reset = bool(receipt.before.values.keys() & PROVIDER_SWITCHING_KEYS)
        _put_back(receipt)


def _restore_unchanged(before: SettingsSnapshot, applied: SettingsSnapshot) -> None:
    """Put each key of *before* back on cfg where cfg still holds the value of *applied*."""
    values = {k: v for k, v in before.values.items() if getattr(cfg, k) == applied.values[k]}
    embedder_stays = "embedding_model" in values or "embedding_model" not in before.values
    if embedder_stays and cfg.embedding_dim == applied.embedding_dim:
        values["embedding_dim"] = before.embedding_dim
    _restore_values(values)


def _put_back(receipt: UpdateReceipt, *, invalidate_caches: bool = True) -> None:
    """The body of ``restore_settings``. Caller holds ``_settings_write_lock``."""
    persistent_settings.revert_values(cfg.data_root, receipt.written)
    _restore_unchanged(receipt.before, receipt.applied)
    if invalidate_caches:
        _invalidate_caches(set(receipt.before.values))


def role_command(role: WorkerRole) -> str:
    """The command line that sets the model of *role*."""
    if role is WorkerRole.EMBED:
        return remedy(Step.USE_ROLE_MODEL, "lilbee use-embedder <ref>")
    return remedy(Step.USE_ROLE_MODEL, f"lilbee model use {role.value} <ref>")


def task_command(task: ModelTask) -> str:
    """The command line that sets the role that models of *task* belong to."""
    # heavy: role_validator pulls catalog + modelhub transitively (~300 ms)
    from lilbee.modelhub.role_validator import MODEL_FIELD_TO_TASK

    field = next(name for name, field_task in MODEL_FIELD_TO_TASK.items() if field_task == task)
    return role_command(MODEL_FIELD_TO_ROLE[field])


def _refuse_model_roles(keys: Iterable[str]) -> None:
    """Refuse model-role keys, which the dedicated model route owns."""
    rejected = MODEL_ROLE_FIELDS & set(keys)
    if rejected:
        offender = sorted(rejected)[0]
        raise for_client(
            ValueError(
                f"'{offender}' must be set through the dedicated model route "
                "(on the command line, "
                + role_command(MODEL_FIELD_TO_ROLE[offender])
                + "), not the general settings update."
            )
        )


def _person_way(key: str) -> str:
    """The command line with which a person changes *key*."""
    return "lilbee add" if key == "linked_roots" else "lilbee settings set <setting>"


def ignored_settings_warning(folder: Path, keys: Collection[str]) -> str | None:
    """What to tell an agent whose session leaves out *keys* of the config.toml in *folder*."""
    if not keys:
        return None
    ways = " and ".join(f"'{way}'" for way in sorted({_person_way(key) for key in keys}))
    return (
        f"This session ignores these settings of {folder / CONFIG_FILE_NAME}, because an agent "
        f"cannot change them: {', '.join(sorted(keys))}. A person sets them with {ways} in "
        f"{folder}, and starts the MCP server in that folder."
    )


def _refuse_caller(keys: Iterable[str], caller: SettingCaller) -> None:
    """Refuse a setting that *caller* cannot change, and name where a person changes it."""
    for key in keys:
        # An unknown key has no mark; the validation refuses it by name.
        if caller >= SETTABLE_FROM.get(key, SettingCaller.AGENT):
            continue
        way = (
            "with 'lilbee add' and 'lilbee remove'"
            if key == "linked_roots"
            else f"with 'lilbee settings set {key}' or in {CONFIG_FILE_NAME}"
        )
        raise for_client(
            ValueError(
                f"'{key}' cannot be changed from here. A person changes it {way}, "
                "on the computer that runs lilbee."
            )
        )


def _settle(
    keys: set[str],
    *,
    embed_in_batch: bool,
    changed: set[str] | None = None,
    reindex_changed: set[str] | None = None,
    values: Mapping[str, Any] | None = None,
) -> SettingsUpdateResult:
    """Set *keys* on cfg; rederive, invalidate and report.

    The values come from the resolver, or from *values* when the caller has read them.
    *changed* (default *keys*) is the keys that differ in cfg; *reindex_changed*
    (default *changed*) is the keys that differ in config.toml.
    """
    effective = keys if changed is None else changed
    reindex_effective = effective if reindex_changed is None else reindex_changed
    _pin_chunk_settings(reindex_effective)

    def change(draft: Config) -> None:
        if values is None:
            persistent_settings.sync_from_resolver(draft, keys)
        else:
            _set_each(draft, {key: values[key] for key in keys})
        _rederive_from_resolved(draft, effective)

    try:
        commit_config(change)
        persistent_settings.forget_reset_fields(keys)
    finally:
        _invalidate_caches(effective)
    reindex_required = bool((REINDEX_FIELDS - inert_reindex_keys()) & reindex_effective)
    if reindex_required or embed_in_batch:
        if not index_has_chunks():
            reindex_required = False
        elif not reindex_required:
            reindex_required = _embed_reindex_required()
    return SettingsUpdateResult(
        updated=sorted(keys),
        reindex_required=reindex_required,
        warnings=_update_warnings(effective),
    )


def apply_ephemeral_model_swap(field: str, ref: str) -> None:
    """Apply a chat/embedding model swap to cfg for this process only.

    Performs the same embedding side effects as the persisted path (legacy
    store meta pinned under the OLD ref first, then embedding_dim re-derived
    for the new one) so the mismatch gate and table width stay correct, but
    never writes config.toml.
    """
    if field == "embedding_model":
        _pin_legacy_store_meta()
        dim = _embedder_dim(ref)
        setattr(cfg, field, ref)
        if dim is not None:
            cfg.embedding_dim = dim
        return
    setattr(cfg, field, ref)


def use_installed_models_for_this_run(
    *, chat_overridden: bool, fill_empty_chat_only: bool = False
) -> list[str]:
    """Swap an empty or stale chat/embedding ref to a usable model for this process.

    A chat ref is filled with the first cloud model that has an accepted API key, or else
    the first installed local model. An embedding ref is filled with an installed local model.

    Every process that answers a question runs this before it builds its services,
    so the CLI and the server resolve the same model. The config file is never
    rewritten. An explicit --model override is kept as given. Returns one notice
    per swap, for the caller to show.

    With *fill_empty_chat_only* (for a long-running process), the only swap is a usable chat model
    (cloud first, then installed) for an empty chat ref. A chat ref that is set stays as
    set, even when it is not reachable yet, and the embedding ref is never swapped.
    """
    from lilbee.modelhub.model_manager import (
        ValidationResult,
        canonicalize_chat_model,
        canonicalize_embedding_model,
    )

    checks = []
    if not chat_overridden and not (fill_empty_chat_only and cfg.chat_model):
        checks.append((canonicalize_chat_model(), "chat_model", "Chat"))
    if not fill_empty_chat_only:
        checks.append((canonicalize_embedding_model(), "embedding_model", "Embedding"))
    notices: list[str] = []
    for canon, model_key, label in checks:
        if canon.status == ValidationResult.OK or canon.effective == canon.original:
            continue
        apply_ephemeral_model_swap(model_key, canon.effective)
        chosen = (
            f"installed '{canon.effective}'"
            if parse_model_ref(canon.effective).is_local
            else f"cloud model '{canon.effective}'"
        )
        if canon.original:
            notices.append(
                f"{label} model '{canon.original}' is unavailable ({canon.reason}); "
                f"using {chosen} for this run."
            )
        else:
            notices.append(f"No {label.lower()} model configured; using {chosen}.")
    return notices


def fill_empty_chat_model() -> list[str]:
    """Fill an empty chat ref and keep a set one; one notice per fill."""
    return use_installed_models_for_this_run(chat_overridden=False, fill_empty_chat_only=True)


def _pin_legacy_store_meta() -> None:
    """Pin the current embedding ref into store meta before swapping it."""
    # heavy: ~100ms (lance + store init); only paid when embedding_model is in the batch.
    from lilbee.app.services import get_services

    get_services().store.initialize_meta_if_legacy()


def _concatenates_pooling(ref: str, config: Config) -> bool:
    """Whether the engine that serves *ref* gives one vector block per pooling mode.

    False when no installed engine loads the model: one block is the width
    that the engines which serve a single mode give.
    """
    from lilbee.app.engine_choice import engine_for_ref
    from lilbee.providers.fleet.engines.choice import NoEngineError

    try:
        return engine_for_ref(ref, config).concatenates_pooling
    except NoEngineError:
        return False


def _embedder_dim(
    ref: str,
    registry: ModelRegistry | None = None,
    config: Config | None = None,
    *,
    install: bool = True,
) -> int | None:
    """The embedder's output width, read from the model itself.

    A model folder gives it from its config files; a GGUF file from its header.
    None when the model can't be resolved or carries no width. Cheap: no load.
    *registry* is forwarded to resolve the model without ``get_services()``
    (callers running inside its construction). With *install* False a missing
    header parser is not downloaded, and a header not read before gives None.
    """
    from lilbee.providers.base import ProviderError
    from lilbee.providers.engine_params import resolve_model_path
    from lilbee.providers.folder_embed_width import folder_embedding_width
    from lilbee.providers.gguf_meta import gguf_embedding_width, read_gguf_metadata

    try:
        # resolve_model_path raises ProviderError for a non-native (ollama/SDK) ref,
        # which has no local model -- those embedders carry no width to derive here.
        path = resolve_model_path(ref, registry)
        if path.is_dir():
            two_modes = _concatenates_pooling(ref, config or cfg)
            return folder_embedding_width(path, concatenates_pooling=two_modes)
        return gguf_embedding_width(read_gguf_metadata(path, install=install))
    except (ProviderError, ValueError, OSError, RuntimeError, TypeError):
        return None


def reconcile_embedding_dim(
    registry: ModelRegistry | None = None,
    config: Config | None = None,
    *,
    install: bool = True,
) -> None:
    """Pin the embedding dim of *config* (default cfg) to the width of its embedder.

    The width comes from the model itself; a model that gives none (a non-native ref) takes
    the width of an index that the same model built. No-op when neither names a width.
    With *install* False a missing header parser is not downloaded.
    """
    from lilbee.data.store.lance_helpers import persisted_embedding_width

    target = cfg if config is None else config
    dim = _embedder_dim(target.embedding_model, registry, target, install=install)
    if dim is None:
        dim = persisted_embedding_width(target.lancedb_dir, target.embedding_model)
    if dim is not None and dim != target.embedding_dim:
        target.embedding_dim = dim


def _rederive_from_resolved(config: Config, keys: set[str]) -> None:
    """Recompute on *config* each setting derived from one of *keys*."""
    if "embedding_model" in keys:
        reconcile_embedding_dim(config=config)


def inert_reindex_keys() -> set[str]:
    """Reindex keys that change no extraction output under the effective config.

    ``table_model`` is read only inside layout detection, and ``topic_threshold``
    only inside semantic chunking, so a change to either while its gating flag is
    off is not worth a rebuild.
    """
    inert: set[str] = set()
    if not cfg.layout_detection:
        inert.add("table_model")
    if not cfg.semantic_chunking:
        inert.add("topic_threshold")
    return inert


def reindex_values(config: Config | None = None) -> dict[str, Any]:
    """The value in *config* (default cfg) of each setting that changes what the index holds.

    That is each of ``REINDEX_FIELDS`` and the chunk limit, which holds files out.
    """
    source = cfg if config is None else config
    values = {key: getattr(source, key) for key in REINDEX_FIELDS | {CHUNK_LIMIT_KEY}}
    # The index records the size its chunks have, which an unset chunk_size fits to the model.
    values["chunk_size"] = chunk_tokens(source)
    return values


def _pin_chunk_settings(keys: Iterable[str]) -> None:
    """Before a change to *keys*, let an index with no chunk-settings record record cfg's.

    The check records the values in force, so call it before cfg changes: the change
    then shows as drift. An index that holds a record, or no chunks, is left as it is.
    """
    if REINDEX_FIELDS.isdisjoint(keys):
        return
    from lilbee.app.services import chunk_drift_in_store

    chunk_drift_in_store(reindex_values())


def chunk_drift(config: Config | None = None) -> list[str]:
    """The settings in force that differ from the ones the index's chunks were cut with.

    The index records the settings of the sync that wrote its first chunks, so a change
    that lands while that sync runs shows here once its write lands. A setting that is
    inert under the effective config does not count, as for a single save.
    """
    from lilbee.app.services import chunk_drift_in_store

    live = REINDEX_FIELDS - inert_reindex_keys()
    return [key for key in chunk_drift_in_store(reindex_values(config)) if key in live]


def index_drift_warning() -> HealthWarning | None:
    """The rebuild notice for settings that drifted from the index, or None when none did."""
    drifted = chunk_drift()
    if not drifted:
        return None
    return HealthWarning(
        code=WarningCode.INDEX_SETTINGS_DRIFT,
        message=(
            f"The index was built with other values of {', '.join(drifted)} than the ones "
            "now in force, so its chunks differ from the ones a sync would write."
        ),
        remedy="Run " + remedy(Step.REBUILD, "`lilbee rebuild`") + ".",
    )


def chunk_limit_loosened(before: Mapping[str, Any]) -> bool:
    """Whether the chunk limit now in force admits more chunks than the one in *before*."""
    old, new = before.get(CHUNK_LIMIT_KEY), cfg.max_chunks_per_file
    return old is not None and old != 0 and (new == 0 or new > old)


def reindex_values_differ(before: Mapping[str, Any]) -> bool:
    """Whether the index, built with *before*, needs a rebuild for the values now in force.

    The same rule as a single save: a changed setting counts unless it is inert under the
    effective config, and an index with no chunks has nothing to rebuild.
    """
    changed = {key for key, value in reindex_values().items() if before.get(key) != value}
    return bool((REINDEX_FIELDS - inert_reindex_keys()) & changed) and index_has_chunks()


def index_has_chunks() -> bool:
    """True when the index holds at least one chunk; a rebuild has nothing to change otherwise.

    The store answers without opening the library when the library has no folder,
    and no provider is built to ask.
    """
    from lilbee.app.services import chunks_in_store

    return chunks_in_store()


def _embed_reindex_required() -> bool:
    """True when the persisted index was built with another embedder than cfg now names.

    Runs after the swap is applied, so the store compares its meta row against
    the new ref and the new model's width: the same verdict search refuses on.
    """
    from lilbee.app.services import get_services

    store = get_services().store
    store.canonicalize_meta_if_legacy()
    return store.index_mismatch() is not None


def embed_pick_needs_rebuild(ref: str) -> bool:
    """True when picking *ref* as the embedder leaves the index unsearchable.

    The verdict ``_embed_reindex_required`` reads after a swap, asked before it:
    the store's meta row against *ref* and its width, with cfg left alone.
    """
    from lilbee.app.services import get_services

    store = get_services().store
    store.initialize_meta_if_legacy()
    try:
        canonical = canonical_model_ref(_coerce_value("embedding_model", ref))
    except ValueError:  # the write refuses this ref on its own
        canonical = ref
    dim = _embedder_dim(canonical) or cfg.embedding_dim
    return store.index_mismatch(model=canonical, dim=dim) is not None


def reset_settings(
    keys: list[str],
    *,
    skip_unresettable: bool = False,
    allow_model_roles: bool = True,
    caller: SettingCaller,
) -> SettingsUpdateResult:
    """Remove each key from config.toml and set cfg to the value the resolver then gives.

    ``documents_dir`` has no default to fall back to, so it is refused; pass
    ``skip_unresettable=True`` for bulk gestures that skip it instead.
    ``caller`` is who asks, with the rule of ``apply_settings_update``.

    Runs inside ``_settings_transaction``, which holds the lock and owns
    the provider-reset exception contract.
    """
    with _settings_transaction() as txn:
        if not allow_model_roles:
            _refuse_model_roles(keys)
        _refuse_caller(keys, caller)
        for key in keys:
            _refuse_unsettable(key)
            if key in _NO_RESET_FIELDS and not skip_unresettable:
                raise for_client(
                    ValueError(f"'{key}' has no default to reset to; set a folder path instead.")
                )
        targets = [key for key in keys if key not in _NO_RESET_FIELDS]
        before = _values_before_reset(targets)
        fallbacks = _values_after_reset(targets)
        coerced = _refuse_invalid_fallbacks(fallbacks, _LayerChange.RESET)
        _validate({key: entry.value for key, entry in fallbacks.items()})
        # compared in cfg's own terms
        changed = {key for key in targets if getattr(cfg, key) != coerced[key]}
        # compared on the file's resolved value
        reindex_changed = {key for key in targets if before[key].value != fallbacks[key].value}
        if "embedding_model" in changed:
            _pin_legacy_store_meta()
        persistent_settings.delete_values(cfg.data_root, targets)
        # Decide the reset now, before settle's other steps can raise.
        txn.needs_provider_reset = bool(changed & PROVIDER_SWITCHING_KEYS)
        result = _settle(
            set(targets),
            embed_in_batch="embedding_model" in reindex_changed,
            changed=changed,
            reindex_changed=reindex_changed,
        )
    return _with_chat_load_notice(result)


def _values_before_reset(keys: list[str]) -> dict[str, Resolved]:
    """The value and source each of *keys* currently resolves to, saved value included."""
    layers = read_layers(cfg.data_root)
    return {key: resolve(key, layers) for key in keys}


def _values_after_reset(keys: list[str]) -> dict[str, Resolved]:
    """The value and source each of *keys* resolves to once its user entry is gone."""
    layers = read_layers(cfg.data_root)
    remaining = replace(
        layers, user={key: value for key, value in layers.user.items() if key not in keys}
    )
    return {key: resolve(key, remaining) for key in keys}


def _refuse_invalid_fallbacks(
    fallbacks: dict[str, Resolved], action: _LayerChange
) -> dict[str, Any]:
    """Refuse an *action* when a key would resolve to a value its field rejects.

    Returns each key's value after the same coercion a cfg assignment applies
    (e.g. an env var's raw string cast to int), so a caller can compare it
    against cfg's current value in the same terms.
    """
    trial = cfg.model_copy()
    for key, entry in fallbacks.items():
        value = builtin_value(key) if default_refusal(key, entry.value) else entry.value
        try:
            setattr(trial, key, value)
        except ValueError:
            # No cause is chained: the validation error holds the raw value.
            shown = shown_value(key, entry.value)
            raise for_client(
                ValueError(
                    f"Cannot {action.value} '{key}': its {entry.source.value} value {shown} is "
                    "invalid. Fix or remove that value first."
                )
            ) from None
    return {key: getattr(trial, key) for key in fallbacks}


def apply_profile_layer(
    name: str,
    values: Mapping[str, Any],
    *,
    absorb: Collection[str] = (),
    write_first: Callable[[], object] | None = None,
) -> SettingsUpdateResult:
    """Record *name* and *values* as the project's profile and set cfg from the new layers.

    Every key the old or new profile holds is validated at the value it resolves to
    under the new profile before anything is written; user and env values keep winning.
    Each *absorb* key, which *values* must hold, leaves config.toml in the same write.
    Applying a profile hides the analyze tip.
    *write_first* runs once validation passes, before config.toml changes.

    Runs inside ``_settings_transaction``, which holds the lock and owns
    the provider-reset exception contract.
    """
    with _settings_transaction() as txn:
        refused = sorted(set(values) - set(PROFILE_FIELDS))
        if refused:
            raise for_client(ValueError(f"Profiles cannot set {refused[0]}"))
        stray = sorted(set(absorb) - set(values))
        if stray:
            raise for_client(
                ValueError(f"The profile does not hold {stray[0]}, so it cannot take it over")
            )
        layers = read_layers(cfg.data_root)
        user = {key: value for key, value in layers.user.items() if key not in absorb}
        after = replace(layers, user=user, profile=dict(values))
        keys = set(layers.profile) | set(values)
        resolved = {key: resolve(key, after) for key in sorted(keys)}
        checked = _refuse_invalid_fallbacks(resolved, _LayerChange.APPLY)
        _validate({key: entry.value for key, entry in resolved.items()})
        if write_first is not None:
            write_first()
        persistent_settings.write_profile_table(cfg.data_root, name, values, drop=absorb)
        _hide_analyze_tip()
        # Decide the reset now, before settle's other steps can raise.
        txn.needs_provider_reset = bool(keys & PROVIDER_SWITCHING_KEYS)
        # Under LILBEE_SKIP_TOML_CONFIG=1 the resolver cannot read the profile just written,
        # so settle on the checked values resolved from the layers built above.
        file_unread = os.environ.get(SKIP_TOML_ENV) == "1"
        settled = checked if file_unread else None
        return replace(
            _settle(keys, embed_in_batch=False, values=settled),
            warnings=ocr_off_vision_notice(),
        )


@dataclass(frozen=True)
class ConfigReading:
    """What config.toml set when this process last read it.

    ``values`` is what the startup overlay sets from the file, by key. ``held`` is the
    value a held key takes when the file stops setting it, as at startup: a folder
    derived from the data root, or the model cfg held when the TUI started. ``library``
    is the data root of the file and the caller whose rights the read had.
    """

    stamp: tuple[int, int, int] | None
    values: persistent_settings.PersistedValues
    held: Mapping[str, Any]
    library: tuple[Path, SettingCaller]


# The source registry has its own reader, which a running sync's hold on it stops.
_RELOADED_KEYS = (set(WRITABLE_CONFIG_FIELDS) | MODEL_ROLE_FIELDS) - {"linked_roots"}
_ABSENT = object()
# Keys whose use depends on whether a layer sets them, not only on their value.
_SET_MARK_KEYS = frozenset({"chunk_size"})


def _open_library() -> tuple[Path, SettingCaller]:
    """The data root cfg has now and the caller whose rights a read of its file has."""
    return cfg.data_root, persistent_settings.root_caller(cfg.data_root)


def read_config_state() -> ConfigReading:
    """Read config.toml under cfg's data root the way startup does, in one locked read."""
    stamp, values = persistent_settings.read_persisted(cfg.data_root)
    if values is None:
        values = persistent_settings.PersistedValues({}, ())
    return ConfigReading(stamp, values, _held_values(), _open_library())


def start_config_reading() -> ConfigReading:
    """The reading a follower starts from: the one the settings were loaded from.

    A write that lands after the CLI loaded config.toml and before the follower starts
    is then a change the follower takes. Without a load of cfg's data root, the file is
    read now.
    """
    loaded = persistent_settings.last_overlay(cfg.data_root)
    if loaded is None:
        return read_config_state()
    return ConfigReading(loaded.stamp, loaded.values, _held_values(), _open_library())


def _held_values() -> dict[str, Any]:
    """The value each held key takes when the file stops setting it, as cfg holds it now."""
    folders = root_folders(cfg.data_root)
    return {
        key: folders[key] if key in folders else getattr(cfg, key)
        for key in persistent_settings.HELD_AT_BUILT_IN & _RELOADED_KEYS
    }


def _registry_refreshed() -> bool:
    """Read the source registry again unless a running sync holds it; whether it changed."""
    before = cfg.linked_roots
    persistent_settings.refresh_registry(cfg)
    return cfg.linked_roots != before


def adopt_external_changes(
    last: ConfigReading,
    *,
    hold: frozenset[str] = frozenset(),
    reset_providers: bool = True,
) -> tuple[ConfigReading, SettingsUpdateResult | None]:
    """Set on cfg each key another process changed in config.toml since *last*.

    Costs two stat() calls when the file is unchanged. The new values come from the
    same function startup uses, from one read under the lock a writer takes. A key is
    taken only when its value moved since *last* and cfg does not hold it yet, so a
    value this process set for itself alone (a one-off command-line flag) stays unless
    the file changed that key. A key in ``_SET_MARK_KEYS`` is also taken when the file
    starts or stops setting it, at an equal value too. A held key the file stops
    setting goes back to its startup value. The source registry is read by
    ``refresh_registry``: while a sync holds it, it keeps its folders, and a later check
    takes the change. The keys go through the same settle step as an update made here.
    A file that does not parse changes nothing and keeps *last*, as at startup. A file
    that an in-place write changed under a second ago is left for the next check (see
    ``read_settled``).
    A key in *hold* is never taken: a
    warning says the process takes it at its next start. With *reset_providers* False a
    provider switch leaves the fleet running: the caller stops it with
    ``reset_for_provider_switch`` once the lock it holds around this call is free.
    A *last* of another library is replaced by the reading cfg was loaded from.
    Returns the new reading and the update result, or None when no key changed.
    """
    if last.library != _open_library():
        last = start_config_reading()
    roots_changed = _registry_refreshed()
    if persistent_settings.overlay_stamp(cfg.data_root) == last.stamp and not roots_changed:
        return last, None
    with _settings_transaction() as txn:
        stamp, values = persistent_settings.read_settled(cfg.data_root, last.stamp)
        now = last if values is None else replace(last, stamp=stamp, values=values)
        remarked = _remarked_keys(last.values, now.values)
        targets: dict[str, Any] = {}
        for key in _RELOADED_KEYS:
            value = now.values.get(key, _ABSENT)
            if value == last.values.get(key, _ABSENT) and key not in remarked:
                continue
            if value is _ABSENT:
                value = last.held.get(key, _ABSENT)
            if value is not _ABSENT and (value != getattr(cfg, key) or key in remarked):
                targets[key] = value
        for key in sorted(targets.keys() & hold):
            del targets[key]
            log.warning("config.toml now sets %s; restart this process to use it.", key)
        if not targets and not roots_changed:
            return now, None
        txn.needs_provider_reset = reset_providers and requires_services_reset(targets)
        result = _settle_taken(targets, remarked)
        if roots_changed:
            result = replace(result, updated=sorted({*result.updated, "linked_roots"}))
        return now, result


def _remarked_keys(
    last: persistent_settings.PersistedValues, now: persistent_settings.PersistedValues
) -> set[str]:
    """The keys the file started or stopped setting whose mark on cfg now disagrees."""
    moved = (last.set_keys ^ now.set_keys) & _SET_MARK_KEYS
    return {key for key in moved if (key in now.set_keys) != (key in cfg.model_fields_set)}


def _settle_taken(targets: Mapping[str, Any], remarked: set[str]) -> SettingsUpdateResult:
    """Settle *targets* from the file; a key that only changed its mark asks for a rebuild
    only when a value the index was built with moves.
    """
    mark_only = {key for key in remarked & targets.keys() if targets[key] == getattr(cfg, key)}
    before = reindex_values() if mark_only else {}
    _pin_chunk_settings(mark_only)
    result = _settle(
        set(targets),
        embed_in_batch=False,
        values=targets,
        reindex_changed=set(targets) - mark_only,
    )
    if mark_only and reindex_values_differ(before):
        result = replace(result, reindex_required=True)
    return result


def reset_for_provider_switch(result: SettingsUpdateResult | None) -> None:
    """Stop the fleet when *result*, a take that left the reset to its caller, switched provider."""
    _run_deferred_provider_reset(result is not None and requires_services_reset(result.updated))


def _hide_analyze_tip() -> None:
    """Hide the analyze tip once a profile is applied; a failed write must not fail the apply."""
    try:
        dismiss_tip(cfg.data_root)
    except OSError as exc:
        log.warning("Could not record that the analyze tip is hidden: %s", exc)

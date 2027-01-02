"""Collect the engine choice for every role from the config."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, TypeVar

from lilbee.catalog import runnable
from lilbee.catalog.compat import candidates, lists
from lilbee.catalog.hf_client import config_identifiers
from lilbee.catalog.refs import model_format
from lilbee.catalog.runnable import TASK_ROLE
from lilbee.catalog.types import DeclaredArch, ModelFormat
from lilbee.core import settings
from lilbee.core.client_text import joined
from lilbee.core.remedy import engine_command
from lilbee.modelhub.registry import ModelRegistry
from lilbee.providers.base import ProviderError
from lilbee.providers.engine_params import resolve_model_path
from lilbee.providers.fleet.engines.base import EngineAdapter
from lilbee.providers.fleet.engines.choice import (
    ADAPTERS,
    AUTO,
    INSTALL_DEPENDENT_FORMATS,
    EngineAssignment,
    EngineChoice,
    EngineName,
    InstalledEngines,
    NoEngineError,
    RoleEngine,
    choose_engine,
    host_answer,
    installed_engines,
    listing_advice,
    outdated_engines,
    serving_engines,
)
from lilbee.providers.folder_embed_width import read_folder_config
from lilbee.providers.gguf_meta import read_gguf_metadata
from lilbee.providers.model_ref import routes_to_native_model
from lilbee.providers.roles import ROLE_REGISTRY, WorkerRole

CHOICES_KEY = "engine_choices"
_Name = TypeVar("_Name", bound=str)
_UNREADABLE_CHOICES = (
    "The saved engine choices cannot be read. Using the default engine for each role. "
    "Run " + engine_command("use") + " to choose again."
)

if TYPE_CHECKING:
    from lilbee.core.config import Config


def _parse_choices(raw: str | None) -> dict[str, str] | None:
    """The per-model engine names in the stored text, or ``None`` when the text is unreadable."""
    if raw is None:
        return {}
    try:
        data = json.loads(raw)
    except ValueError:
        return None
    if not isinstance(data, dict) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in data.items()
    ):
        return None
    return data


def stored_choices(raw: str | None) -> dict[str, str]:
    """The per-model engine names in the stored text; unreadable text reads as none."""
    return _parse_choices(raw) or {}


_A_CHOICE = 2


def _installed_arch(config: Config, ref: str) -> DeclaredArch | None:
    """What the installed model *ref* declares; ``None`` when it is not installed."""
    fmt = model_format(ref)
    if not ref or fmt is ModelFormat.XDNA:
        return None
    try:
        path = resolve_model_path(ref, ModelRegistry(config.models_dir))
    except ProviderError:
        return None
    if fmt is ModelFormat.GGUF:
        meta = read_gguf_metadata(path) or {}
        return DeclaredArch(gguf=meta.get("architecture", ""))
    model_type, classes = config_identifiers(read_folder_config(path))
    return DeclaredArch(fmt, model_type=model_type, classes=classes)


def _installed_role(config: Config, ref: str) -> WorkerRole | None:
    """The role the installed model *ref* has, for a format whose default depends on it."""
    if model_format(ref) not in INSTALL_DEPENDENT_FORMATS:
        return None
    manifest = ModelRegistry(config.models_dir).get_manifest(ref)
    task = manifest.task if manifest else None
    return TASK_ROLE.get(task) if task else None


def _listing_engines(
    config: Config,
    ref: str,
    installed: InstalledEngines,
    role: WorkerRole | None,
    declared: DeclaredArch | None = None,
) -> frozenset[EngineName] | None:
    """The engines that run here and list the architecture of *ref*; ``None`` if not known.

    *declared* is what a catalog row states. An install-dependent format also counts an
    engine with no install, and the result is empty when none of them lists the model.
    Another format counts installed engines only, and is not known when none lists it.
    """
    fmt = model_format(ref)
    every = fmt in INSTALL_DEPENDENT_FORMATS
    # One engine leaves no default to choose between, unless a missing engine may list the model.
    if len(installed) < _A_CHOICE and not every:
        return None
    if declared is None or not declared.stated:
        declared = _installed_arch(config, ref)
    if declared is None or not declared.stated:
        return None
    host = runnable.session_host()
    adapters = [adapter for name, adapter in ADAPTERS.items() if every or name in installed]
    able = [a for a in candidates(adapters, declared.format, role) if a.host_gate(host).ok]
    names = frozenset(EngineName(a.name) for a in able if lists(a, declared, role, host))
    names = _with_custom_build(config, names)
    # With no able engine the cause is the role or the host, not the architecture.
    return names if names or (every and able) else None


def _with_custom_build(config: Config, names: frozenset[EngineName]) -> frozenset[EngineName]:
    """*names* plus llama.cpp when a set binary runs it, whose architectures are not known.

    A model that no engine lists stays listed by none: its choice is not restricted.
    """
    if names and config.llama_server_path:
        return names | {EngineName.LLAMA}
    return names


def refusal_for(
    config: Config,
    ref: str,
    name: EngineName,
    role: WorkerRole | None,
    installed: InstalledEngines,
    declared: DeclaredArch | None = None,
) -> str:
    """Why ``use`` refuses engine *name* for the model *ref*; empty when it does not."""
    role = role or _installed_role(config, ref)
    # A gated role is proven by a canary on the model file, not by the listed architectures.
    if role is not None and role not in ADAPTERS[name].served_roles:
        return ""
    listed = _listing_engines(config, ref, installed, role, declared)
    if listed is None or name in listed:
        return ""
    host = runnable.session_host()
    answer = host_answer(name, lambda: host)
    if not answer.ok:
        return joined(f"Engine {name} cannot run on this computer. ", answer.reason)
    advice = listing_advice(listed, installed, host, role)
    return joined(f"Engine {name} does not support the architecture of {ref}. ", advice)


def choosable_names(
    config: Config,
    ref: str,
    names: list[_Name],
    role: WorkerRole | None,
    installed: InstalledEngines,
    declared: DeclaredArch | None = None,
) -> list[_Name]:
    """The engines of *names* that ``use`` accepts, now or after their install."""
    if declared is None or not declared.stated:
        declared = _installed_arch(config, ref)
    if declared is None or not declared.stated:
        return names
    listed = listing_names(config, ref, names, role, declared)

    def accepted(name: _Name) -> bool:
        engine = EngineName(name)
        if engine not in installed:
            return name in listed
        return not refusal_for(config, ref, engine, role, installed, declared)

    return [name for name in names if accepted(name)]


def listing_names(
    config: Config,
    ref: str,
    names: list[_Name],
    role: WorkerRole | None,
    declared: DeclaredArch | None = None,
) -> list[_Name]:
    """The engines of *names* that list the architecture of *ref*; every name if not known.

    *declared* is what a catalog row states, for a model that is not on disk. When none
    lists it, an install-dependent format gives no name and another format gives every name.
    """
    if declared is None or not declared.stated:
        declared = _installed_arch(config, ref)
    if declared is None or not declared.stated:
        return names
    host = runnable.session_host()
    listed = [name for name in names if lists(ADAPTERS[EngineName(name)], declared, role, host)]
    if listed:
        custom = _with_custom_build(config, frozenset(EngineName(name) for name in listed))
        listed = [name for name in names if EngineName(name) in custom]
    return listed if listed or model_format(ref) in INSTALL_DEPENDENT_FORMATS else names


def _choice_for(
    config: Config,
    ref: str,
    installed: InstalledEngines,
    role: WorkerRole | None = None,
    declared: DeclaredArch | None = None,
) -> EngineChoice:
    """The one rule for the engine of the model *ref* under *config*, for a run or a pull."""
    stored = _parse_choices(config.engine_choices)
    chosen = choose_engine(
        fmt=model_format(ref),
        host=runnable.session_host,
        installed=installed,
        preferred=str(config.preferred_engine),
        override=(stored or {}).get(ref),
        role=role,
        model=ref,
        listed=_listing_engines(config, ref, installed, role, declared),
        outdated=outdated_engines(installed),
    )
    if stored is None and role is not None:
        notices = filter(None, (_UNREADABLE_CHOICES, chosen.notice))
        return replace(chosen, notice=joined(*notices, separator=" "))
    return chosen


def has_engine(config: Config, ref: str, role: WorkerRole) -> bool:
    """True when a run of the model *ref* for *role* has an engine under *config*."""
    return _choice_for(config, ref, installed_engines(), role).name is not None


def choices_with(raw: str | None, ref: str, name: str) -> str | None:
    """The stored choices text with engine *name* for *ref*; ``auto`` removes the entry."""
    chosen = stored_choices(raw)
    if name == AUTO:
        chosen.pop(ref, None)
    else:
        chosen[ref] = name
    return json.dumps(chosen, sort_keys=True) if chosen else None


def default_engine(
    config: Config,
    ref: str,
    role: WorkerRole | None,
    installed: InstalledEngines,
    declared: DeclaredArch | None = None,
) -> EngineName | None:
    """The engine ``auto`` gives the model *ref*, whatever choice is stored for it."""
    unchosen = config.model_copy(update={"engine_choices": None})
    role = role or _installed_role(config, ref)
    return _choice_for(unchosen, ref, installed, role, declared).name


def engine_a_pick_saves(
    config: Config, ref: str, role: WorkerRole, declared: DeclaredArch | None = None
) -> EngineName | None:
    """The engine a pick of *ref* for *role* stores, so a later install cannot move it.

    ``None`` when the model is not local, no installed engine runs it here, its default does
    not depend on what is installed, or the default is the preferred engine. A stored choice
    is not read here: ``add_pick_choices`` does.
    """
    if not ref or not routes_to_native_model(ref):
        return None
    installed = installed_engines()
    # Only config.toml says whether a choice is stored, so the loaded entry does not count.
    default = default_engine(config, ref, role, installed, declared)
    fmt = model_format(ref)
    if fmt in INSTALL_DEPENDENT_FORMATS:
        return None if str(default) == str(config.preferred_engine) else default
    if default is not None:
        return None
    serving = [
        name for name in serving_engines(fmt, role) if host_answer(name, runnable.session_host).ok
    ]
    able = listing_names(config, ref, serving, role, declared)
    return next((name for name in able if fmt in installed.get(name, ())), None)


def add_pick_choices(config: Config, picks: Mapping[str, str]) -> settings.WriteReceipt:
    """Store each engine of *picks* (model ref to name) unless config.toml holds a choice.

    One locked read, merge and write; *config* takes the choices the file holds after it.
    Unreadable stored choices stay as they are. Raises ``OSError`` when the file refuses.
    """

    def merge(raw: object) -> tuple[object, tuple[object, object]]:
        # An untyped TOML value.
        if raw is not None and not isinstance(raw, str):
            return raw, (raw, raw)
        stored = _parse_choices(raw)
        merged = raw
        if stored is not None:
            for ref, name in picks.items():
                if ref not in stored:
                    merged = choices_with(merged, ref, name)
        return merged, (raw, merged)

    def commit(result: tuple[object, object]) -> None:
        _before, after = result
        # An untyped TOML value.
        if after is None or isinstance(after, str):
            config.engine_choices = after

    before, after = settings.mutate_value(
        config.data_root, CHOICES_KEY, merge, commit, skip_unchanged=True
    )
    if before == after:
        return settings.WriteReceipt()
    return settings.WriteReceipt(
        frozenset({CHOICES_KEY}),
        {} if before is None else {CHOICES_KEY: before},
        {CHOICES_KEY: after},
    )


def resolve_engines(
    config: Config, roles: Iterable[WorkerRole] = tuple(ROLE_REGISTRY)
) -> EngineAssignment:
    """Ask the rule once for each of *roles*, from one read of the installed engines."""
    installed = installed_engines()
    return EngineAssignment(
        {
            role: _choice_for(
                config, str(getattr(config, ROLE_REGISTRY[role].config_field)), installed, role
            )
            for role in roles
        }
    )


def engine_for_format(
    fmt: ModelFormat, config: Config, installed: InstalledEngines | None = None
) -> EngineAdapter:
    """The adapter that loads *fmt* under *config*; raises ``NoEngineError`` when none does.

    A caller that answers for many models reads the installed engines once and passes them.
    """
    installed = installed_engines() if installed is None else installed
    choice = choose_engine(
        fmt=fmt,
        host=runnable.session_host,
        installed=installed,
        preferred=str(config.preferred_engine),
        override=None,
        outdated=outdated_engines(installed),
    )
    return ADAPTERS[choice.require()]


def engine_for_ref(ref: str, config: Config) -> EngineAdapter:
    """The adapter for the model *ref* under *config*: the same choice a run makes."""
    installed = installed_engines()
    return ADAPTERS[_choice_for(config, ref, installed, _installed_role(config, ref)).require()]


def engine_for_role(role: WorkerRole, ref: str, config: Config) -> EngineAdapter:
    """The adapter a run picks for the model *ref* in *role*; raises ``NoEngineError``.

    An empty *ref* reads as a GGUF file.
    """
    return ADAPTERS[_choice_for(config, ref, installed_engines(), role).require()]


def engine_once_installed(
    role: WorkerRole, ref: str, engine: EngineName, config: Config
) -> EngineName | None:
    """The engine a run picks for *ref* in *role* when *engine* is installed, or ``None``."""
    installed = {**installed_engines(), engine: ADAPTERS[engine].formats}
    return _choice_for(config, ref, installed, role).name


@dataclass(frozen=True)
class BookReading:
    """One read of the book: the adapter of each role with an engine, the notice of each without."""

    adapters: dict[WorkerRole, EngineAdapter]
    notices: dict[WorkerRole, str]


class EngineBook:
    """The engine of each role, read from the config on every call so it is never stale."""

    def __init__(self, cfg: Config) -> None:
        self._cfg = cfg

    def for_role(self, role: WorkerRole) -> RoleEngine:
        """The engine for *role* now; raises ``NoEngineError`` when none loads its model."""
        return resolve_engines(self._cfg, (role,)).for_role(role)

    def read(self) -> BookReading:
        """Every role's adapter now, and the notice of each role that has no engine."""
        assignment = resolve_engines(self._cfg)
        adapters: dict[WorkerRole, EngineAdapter] = {}
        notices: dict[WorkerRole, str] = {}
        for role, choice in assignment.choices.items():
            try:
                adapters[role] = assignment.for_role(role).adapter
            except NoEngineError:
                notices[role] = choice.notice or ""
        return BookReading(adapters, notices)

    def adapters(self) -> dict[WorkerRole, EngineAdapter]:
        """The adapter of every role that has an engine now; a role with none is left out."""
        return self.read().adapters

    def for_ref(self, ref: str) -> EngineAdapter:
        """The adapter for a pull of *ref*, by the rule a run uses."""
        return engine_for_ref(ref, self._cfg)

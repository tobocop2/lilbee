"""The pure rule that picks the engine for one model format on one host."""

from __future__ import annotations

import importlib
import logging
import pkgutil
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

from lilbee.catalog.refs import model_format
from lilbee.catalog.types import ModelFormat
from lilbee.core.client_text import for_client, joined, recorded, sentence
from lilbee.core.config import active_config
from lilbee.core.remedy import engine_command
from lilbee.providers.base import ProviderError, ProviderErrorKind
from lilbee.providers.fleet import engines as engines_package
from lilbee.providers.fleet.binary import packs_supply_server
from lilbee.providers.fleet.engine_manifest import (
    UnsupportedOsError,
    host_cell,
    unread_host_refusal,
)
from lilbee.providers.fleet.engine_store import (
    EngineConflictError,
    EngineFolderError,
    EngineStore,
    PinLock,
    PlatformAsset,
    UnsupportedPlatformError,
    engines_root,
)
from lilbee.providers.fleet.engines.base import (
    EngineAdapter,
    EngineName,
    RoleFormatChecked,
    SeparatePack,
    UserInstalled,
    gates,
)
from lilbee.providers.fleet.engines.host_gate import PASS, HostGate
from lilbee.providers.fleet.engines.proof import is_proven
from lilbee.providers.fleet.host_caps import HostArch, HostCaps, HostOS
from lilbee.providers.roles import WorkerRole

log = logging.getLogger(__name__)

AUTO = "auto"
# The formats whose default engine depends on which engines are installed.
INSTALL_DEPENDENT_FORMATS = frozenset(
    {ModelFormat.SAFETENSORS, ModelFormat.OPENVINO, ModelFormat.XDNA}
)
# The command that shows the installed engines.
LIST_HINT = "Run " + engine_command("list") + " to see the installed engines."

# The module attribute through which a module of the engines package exports its adapter.
_ADAPTER_ATTR = "ADAPTER"


def discover_adapters() -> dict[EngineName, EngineAdapter]:
    """The adapter that each module of the engines package exports, by engine name.

    The order is the order of ``EngineName``; it fixes how engines list in a hint.
    """
    found: dict[EngineName, EngineAdapter] = {}
    for info in pkgutil.iter_modules(engines_package.__path__):
        module = importlib.import_module(f"{engines_package.__name__}.{info.name}")
        adapter = vars(module).get(_ADAPTER_ATTR)
        if adapter is None:
            continue
        name = EngineName(adapter.name)
        if name in found:
            raise for_client(ValueError(f"The engine {name} is exported by more than one module."))
        found[name] = adapter
    return {name: found[name] for name in EngineName if name in found}


# The adapters this build ships, by engine name.
ADAPTERS: Mapping[EngineName, EngineAdapter] = discover_adapters()

# What each installed engine loads: the ``formats`` of its adapter.
InstalledEngines = Mapping[EngineName, Collection[str]]

# The reader of the host, called only when a gate needs its answer.
HostSource = Callable[[], HostCaps]


class NoticeKind(StrEnum):
    """Why the rule did not use the engine that was asked for."""

    OVERRIDE_UNUSABLE = "override-unusable"
    PREFERRED_UNUSABLE = "preferred-unusable"


class NoEngineError(ProviderError):
    """No installed engine loads the model format."""

    written_for_client = True


@dataclass(frozen=True)
class EngineChoice:
    """The engine picked for one model, or no engine and the notice that says why."""

    name: EngineName | None
    notice: str | None

    def require(self) -> EngineName:
        """The engine name, or ``NoEngineError`` when no engine can load the format."""
        if self.name is None:
            raise NoEngineError(self.notice or "", kind=ProviderErrorKind.BAD_REQUEST)
        return self.name


def shipped_adapter(name: str) -> EngineAdapter | None:
    """The shipped adapter called *name*, or ``None`` when this build ships none."""
    return next((a for n, a in ADAPTERS.items() if n == name), None)


def refuses_format_for_role(name: str, role: WorkerRole, fmt: str) -> bool:
    """True when a shipped adapter serves *role* but cannot load *fmt* for it."""
    adapter = shipped_adapter(name)
    return isinstance(adapter, RoleFormatChecked) and fmt in adapter.refused_role_formats.get(
        role, ()
    )


def offers_role(name: str, role: WorkerRole, fmt: str) -> bool:
    """True when a user can choose *name* to serve *role* with a model of *fmt*.

    A gated role counts: an explicit choice can enable it after its canary passes.
    """
    return (_serves(name, role) or gates(name, role)) and not refuses_format_for_role(
        name, role, fmt
    )


def _serves(name: str, role: WorkerRole | None) -> bool:
    """False only for a shipped adapter that does not serve *role*."""
    adapter = shipped_adapter(name)
    return role is None or adapter is None or role in adapter.served_roles


def _accepts(name: str, role: WorkerRole | None, fmt: str) -> bool:
    """``_serves``, and no refusal of *fmt* for *role* by the adapter."""
    return _serves(name, role) and (role is None or not refuses_format_for_role(name, role, fmt))


def host_answer(name: str, host: HostSource) -> HostGate:
    """What the host says about *name*; a bundled engine reads nothing."""
    adapter = shipped_adapter(name)
    return PASS if adapter is None or adapter.bundled else adapter.host_gate(host())


def install_pin(adapter: EngineAdapter) -> Mapping[str, Any]:
    """The pin that an install of *adapter* fetches on this host."""
    # The engine in the package records no digest; its pack does.
    if isinstance(adapter, SeparatePack):
        return adapter.pack_pin()
    return adapter.pin_record()


def install_answer(adapter: EngineAdapter, host: HostCaps) -> HostGate:
    """What the host says about installing *adapter*.

    A pin that needs a cell to find its wheel cannot install on a host whose OS or CPU is
    unknown. That refusal is unknown, not known, and its reason is the whole sentence.
    """
    gate = adapter.host_gate(host)
    if not gate.ok or (host.os is not None and host.arch is not None):
        return gate
    pin = install_pin(adapter)
    if pin["platforms"] or pin["sha256"] is None:
        return HostGate(False, unread_host_refusal(adapter.name, host), False)
    return gate


def install_offer(adapter: EngineAdapter, host: HostCaps) -> HostGate:
    """Whether a list or an advice offers to install *adapter*: the host answer, then the OS floor.

    The install itself checks the floor when it takes the cell, so it refuses in its own words.
    """
    gate = install_answer(adapter, host)
    if not gate.ok or host.os is None or host.arch is None:
        return gate
    floor = floor_gate(install_pin(adapter), host)
    return gate if floor.ok else floor


def floor_gate(pin: Mapping[str, Any], host: HostCaps) -> HostGate:
    """The OS floor refusal of the install of *pin* on *host*, from the install's own check.

    An unusable pin or a host with no cell is not a floor; the install names those itself.
    """
    try:
        host_cell(pin_lock(pin), host)
    except UnsupportedOsError as exc:
        return HostGate(False, recorded(exc))
    except (PinError, UnsupportedPlatformError):
        return PASS
    return PASS


def _is_apple_silicon(caps: HostCaps) -> bool:
    return caps.os is HostOS.MACOS and caps.arch is HostArch.ARM64


def _default(
    fmt: ModelFormat, host: HostSource, installed: InstalledEngines, role: WorkerRole | None
) -> EngineName | None:
    """The default engine of *fmt* for *role* among *installed*, or ``None``.

    An install-dependent format takes the first fitting engine in ``EngineName`` order.
    Another format takes the host's order, where only llama.cpp may be experimental.
    """
    if fmt in INSTALL_DEPENDENT_FORMATS:
        fitting = _candidates(fmt, installed, role, host)
        return next((e for e in EngineName if e in fitting), None)
    order: list[EngineName] = []
    if EngineName.MLX in installed and _is_apple_silicon(host()):
        order.append(EngineName.MLX)
    order.append(EngineName.LLAMA)
    return next(
        (
            e
            for e in order
            if e in installed
            and fmt in installed[e]
            and _serves(e, role)
            and (e is EngineName.LLAMA or is_proven(e))
            and host_answer(e, host).auto_selectable
        ),
        None,
    )


def _request(preferred: str, override: str | None) -> tuple[str, NoticeKind] | None:
    for value, kind in (
        (override, NoticeKind.OVERRIDE_UNUSABLE),
        (preferred, NoticeKind.PREFERRED_UNUSABLE),
    ):
        if value is not None and not value.strip():
            raise for_client(ValueError(f"The engine name must not be empty (got {value!r})."))
        if value is not None and value != AUTO:
            return value, kind
    return None


def _eligible(
    installed: InstalledEngines, listed: frozenset[EngineName] | None
) -> InstalledEngines:
    """The installed engines that may be a default: those in *listed*, or all for ``None``."""
    if listed is None:
        return installed
    return {name: formats for name, formats in installed.items() if name in listed}


def _skips_preference(
    request: tuple[str, NoticeKind], installed: InstalledEngines, eligible: InstalledEngines
) -> bool:
    """True when the preference does not list the model and another installed engine does."""
    name, kind = request
    skips = kind is NoticeKind.PREFERRED_UNUSABLE and name in installed and name not in eligible
    return skips and bool(eligible)


def _telling_the_skip(
    request: tuple[str, NoticeKind] | None, chosen: EngineChoice, of_model: str
) -> EngineChoice:
    """The default *chosen*, with the reason when a preference was skipped for it."""
    if request is None or chosen.name is None:
        return chosen
    reason = f"Engine {request[0]} does not support the architecture{of_model}."
    return EngineChoice(chosen.name, f"{reason} Using {chosen.name}.")


def engines_loading(fmt: str, installed: InstalledEngines) -> list[EngineName]:
    """The installed engines whose adapter loads *fmt*."""
    return [name for name, formats in installed.items() if fmt in formats]


def loadable_refs(refs: Iterable[str], role: WorkerRole | None = None) -> list[str]:
    """The refs in *refs* whose format an installed engine loads for *role*, in order.

    With no *role*, an engine that loads the format counts whatever it serves.
    """
    installed = installed_engines()

    def loadable(ref: str) -> bool:
        fmt = model_format(ref)
        return any(_accepts(name, role, fmt) for name in engines_loading(fmt, installed))

    return [ref for ref in refs if loadable(ref)]


def serving_engines(fmt: str, role: WorkerRole) -> list[EngineName]:
    """The shipped engines whose adapter loads *fmt* and serves *role*, installed or not."""
    return [
        name
        for name, adapter in ADAPTERS.items()
        if fmt in adapter.formats and _accepts(name, role, fmt)
    ]


def _candidates(
    fmt: str, installed: InstalledEngines, role: WorkerRole | None, host: HostSource
) -> list[EngineName]:
    """The installed engines that load *fmt*, serve *role* and can run on the host."""
    return [
        name
        for name in engines_loading(fmt, installed)
        if _accepts(name, role, fmt) and host_answer(name, host).ok
    ]


def _refused(
    fmt: str, installed: InstalledEngines, role: WorkerRole | None, host: HostSource
) -> list[tuple[EngineName, HostGate]]:
    """The installed engines that load *fmt*, serve *role* and fail the host check, with answers."""
    answers = [
        (name, host_answer(name, host))
        for name in engines_loading(fmt, installed)
        if _accepts(name, role, fmt)
    ]
    return [(name, answer) for name, answer in answers if not answer.ok]


def _choose_hint(names: list[EngineName], role: WorkerRole | None, model: str | None) -> str:
    """The commands that fix the choice; ``use`` works only once a role holds the model."""
    which = " or ".join(names)
    if role is None:
        return (
            f"Choose {which} with "
            + engine_command("prefer")
            + ". It applies to every model without its own choice."
        )
    return (
        f"Choose {which} with "
        + engine_command(f"use {role} {model or 'MODEL'} {names[0]}")
        + ", or with "
        + engine_command("prefer")
        + " for every model without its own choice."
    )


def _servers_to_install(
    fmt: ModelFormat, installed: InstalledEngines, role: WorkerRole
) -> list[EngineName]:
    """The shipped engines to install so that *role* has one for *fmt*.

    Empty when no installed engine loads *fmt* (the message then says no engine loads it),
    and empty when an installed engine already serves *role* (the host refuses it, not the role).
    """
    if not engines_loading(fmt, installed):
        return []
    servers = serving_engines(fmt, role)
    return [] if any(name in installed for name in servers) else servers


def _unlisted_notice(
    listed: frozenset[EngineName] | None,
    eligible: InstalledEngines,
    request: tuple[str, NoticeKind] | None,
    of_model: str,
    host: HostSource,
    role: WorkerRole | None,
) -> str:
    """Why no installed engine lists the architecture; empty when one does or nothing is known.

    A requested engine that lists the architecture comes first.
    """
    if listed is None or eligible:
        return ""
    if not listed:
        # Another role can have an engine that lists it.
        for_role = f" for {role.value}" if role else ""
        return (
            "No engine that can run on this computer supports the "
            f"architecture{of_model}{for_role}."
        )
    asked = request[0] if request else AUTO
    missing = sorted((n for n in EngineName if n in listed), key=lambda name: name != asked)
    return joined(
        f"No installed engine loads the architecture{of_model}. {_loaded_by(missing)} ",
        server_advice(missing, host()),
    )


def _loaded_by(names: Sequence[EngineName]) -> str:
    """The sentence that names the engines that load a model."""
    return f"{' or '.join(names)} loads it."


def listing_advice(
    listed: frozenset[EngineName],
    installed: InstalledEngines,
    host: HostCaps,
    role: WorkerRole | None,
) -> str:
    """The engines that list an architecture and, when none is installed, how to get one."""
    if not listed:
        # Another role can have an engine that lists it.
        for_role = f" for {role.value}" if role else ""
        return f"No engine that can run on this computer supports it{for_role}."
    loaders = [name for name in EngineName if name in listed]
    here = [name for name in loaders if name in installed]
    if here:
        return _loaded_by(here)
    return joined(_loaded_by(loaders), " ", server_advice(loaders, host))


def _format_advice(
    fmt: ModelFormat,
    installed: InstalledEngines,
    role: WorkerRole | None,
    outdated: Collection[EngineName],
    host: HostSource,
) -> str:
    """How to get an engine for *fmt* when no installed engine can take the model."""
    old = [name for name in sorted(outdated) if fmt in ADAPTERS[name].formats]
    if old:
        return joined(*(outdated_advice(name, host()) for name in old), separator=" ")
    loaders = (
        serving_engines(fmt, role)
        if role
        else [name for name, adapter in ADAPTERS.items() if fmt in adapter.formats]
    )
    if engines_loading(fmt, installed) or not loaders:
        return LIST_HINT
    return joined(_loaded_by(loaders), " ", server_advice(loaders, host()))


def _by_default(
    fmt: ModelFormat,
    host: HostSource,
    installed: InstalledEngines,
    role: WorkerRole | None,
    model: str | None,
    of_model: str,
    outdated: Collection[EngineName],
    unlisted: str = "",
) -> EngineChoice:
    """The host default with no notice, or no engine and the notice that says why.

    *unlisted* is the notice for an architecture that no installed engine lists, else empty.
    """
    default = _default(fmt, host, installed, role)
    if default is not None:
        return EngineChoice(default, None)
    candidates = _candidates(fmt, installed, role, host)
    if candidates:
        text = f"No engine is chosen by default for the {fmt} format{of_model}. "
        text += _choose_hint(candidates, role, model)
    elif unlisted:
        text = unlisted
    elif role is not None and (missing := _servers_to_install(fmt, installed, role)):
        text = joined(
            f"No installed engine serves the {fmt} format{of_model} for {role.value}. "
            f"{' or '.join(missing)} serves it. ",
            install_advice(ADAPTERS[missing[0]], host()),
        )
    elif refused := _refused(fmt, installed, role, host):
        text = joined(
            *(
                joined(
                    f"Engine {name} loads the {fmt} format{of_model} but cannot run on this "
                    "computer. ",
                    answer.reason,
                )
                for name, answer in refused
            ),
            separator=" ",
        )
    else:
        advice = _format_advice(fmt, installed, role, outdated, host)
        text = joined(f"No installed engine loads the {fmt} format{of_model}. ", advice)
    return EngineChoice(None, joined(f"For {role.value}: ", text) if role else text)


def _last_cause(
    subject: str, of_model: str, answer: HostGate, unsupported: bool
) -> tuple[str, str]:
    """Why an engine that loads and serves is not used, and what none of the others does."""
    if unsupported:
        reason = f"{subject} does not support the architecture{of_model}."
        return reason, "loads this architecture"
    reason = joined(f"{subject} cannot run on this computer. ", answer.reason)
    return reason, "that loads this model can run on this computer"


def choose_engine(
    *,
    fmt: ModelFormat,
    host: HostSource,
    installed: InstalledEngines,
    preferred: str,
    override: str | None,
    role: WorkerRole | None = None,
    model: str | None = None,
    listed: frozenset[EngineName] | None = None,
    outdated: Collection[EngineName] = frozenset(),
) -> EngineChoice:
    """Pick the engine for *fmt*: the override, else the preference, else the host default.

    The result never names an engine that cannot load *fmt* or that the host
    refuses. A request that is unusable gives the default, with a notice
    that holds the reason. An override that is installed but cannot load *fmt*
    gives no engine. A notice names *model* when given. It names *role* only when the
    cause is specific to that role. *listed* holds the engines that list the model's
    architecture; only the installed ones are defaults, and a request for another
    installed one is not used. Empty means that no engine for this computer lists it, so
    there is no default. ``None`` means that nothing is known, so every installed one stays
    eligible.
    *outdated* holds the engines with a build that is not the pin; a notice names the
    install command for them.
    """
    request = _request(preferred, override)
    of_model = f" of {model}" if model else ""
    eligible = _eligible(installed, listed)
    unlisted = _unlisted_notice(listed, eligible, request, of_model, host, role)
    if request is None or _skips_preference(request, installed, eligible):
        by_default = _by_default(fmt, host, eligible, role, model, of_model, outdated, unlisted)
        return _telling_the_skip(request, by_default, of_model)
    name, kind = request
    loads = name in engines_loading(fmt, installed)
    # A gated role is served only for a choice made for that role; a preference skips it.
    serves = _accepts(name, role, fmt) or (
        kind is NoticeKind.OVERRIDE_UNUSABLE and role is not None and gates(name, role)
    )
    answer = host_answer(name, host) if loads and serves else PASS
    # A gated role is proven by a canary on the model file, not by the listed architectures.
    unsupported = loads and answer.ok and name not in eligible and _accepts(name, role, fmt)
    if loads and serves and answer.ok and not unsupported:
        return EngineChoice(EngineName(name), None)
    # A cause that holds for every role names no role, so one engine gives one notice text.
    subject = f"Engine {name}"
    role_subject = f"{subject} for {role.value}" if role else subject
    hint = ""
    left = f"loads the {fmt} format"
    if name not in installed:
        reason = f"{subject} is not installed."
        advice = outdated_advice(EngineName(name), host()) if name in outdated else LIST_HINT
        hint = joined(" ", advice)
    elif not loads:
        reason = f"{role_subject} cannot load the {fmt} format{of_model}."
        if kind is NoticeKind.OVERRIDE_UNUSABLE:
            return EngineChoice(None, f"{reason} Choose an engine that loads {fmt}.")
    elif role is not None and refuses_format_for_role(name, role, fmt):
        reason = f"{role_subject} cannot load the {fmt} format{of_model}."
        left = f"loads the {fmt} format for {role}"
    elif not serves:
        reason = f"{role_subject} does not serve this role."
        left = "serves this role"
    else:
        reason, left = _last_cause(subject, of_model, answer, unsupported)
    default = _default(fmt, host, eligible, role)
    if default is None:
        candidates = _candidates(fmt, eligible, role, host)
        tail = (
            "No engine is chosen by default. " + _choose_hint(candidates, role, model)
            if candidates
            else f"No installed engine {left}."
        )
        advice = hint if name in outdated else ""
        return EngineChoice(None, joined(reason, " ", unlisted or joined(tail, advice)))
    if loads and not serves and kind is NoticeKind.PREFERRED_UNUSABLE:
        # A preference that skips a role leaves it on the next engine without a notice.
        return EngineChoice(default, None)
    return EngineChoice(default, joined(reason, f" Using {default}.", hint))


def installed_engines() -> InstalledEngines:
    """The formats of each adapter that ships in the package or has a complete store build."""
    store = EngineStore(engines_root(active_config().models_dir))
    return {
        name: adapter.formats
        for name, adapter in ADAPTERS.items()
        if _is_installed(name, adapter, store)
    }


def outdated_engines(installed: InstalledEngines) -> frozenset[EngineName]:
    """The engines that hold a build in the store and are not in *installed*."""
    store = EngineStore(engines_root(active_config().models_dir))
    held = {b.engine for b in store.installed()}
    return frozenset(name for name in ADAPTERS if name in held and name not in installed)


class PinError(Exception):
    """An adapter's pin record cannot name a build."""


class NoPublishedPackError(PinError):
    """The adapter records no pack digest: no pack of the engine is published yet."""


def pin_lock(pin: Mapping[str, Any]) -> PinLock:
    """The lock for *pin*; raises ``PinError`` for a missing field or an unusable name.

    A pin whose ``sha256`` is ``None`` raises ``NoPublishedPackError``; an adapter
    with no published pack sets its pack digest to ``None`` and holds no made-up digest.
    """
    if "sha256" in pin and pin["sha256"] is None:
        raise for_client(
            NoPublishedPackError(
                f"No pack of {pin.get('engine')} is published yet. {EngineName.LLAMA} stays in use."
            )
        )
    try:
        licences = tuple(pin["licenses"])
        cells = {
            key: PlatformAsset(row["url"], row["sha256"], row["size"], row["min_os"])
            for key, row in pin["platforms"].items()
        }
        return PinLock(
            pin["engine"],
            pin["version"],
            pin["backend"],
            cells,
            licences,
            pin["sha256"],
            pin["tool"],
            tuple(pin.get("libraries", ())),
        )
    except (KeyError, ValueError, TypeError) as exc:
        raise PinError(f"the pin record is not usable ({exc!r})") from exc


def install_advice(adapter: EngineAdapter, host: HostCaps) -> str:
    """The advice to get *adapter* on *host*: the install command, or the reason install refuses."""
    pin = install_pin(adapter)
    gate = install_answer(adapter, host)
    if not gate.ok:
        return gate.reason
    try:
        pin_lock(pin)
    except NoPublishedPackError:
        return f"No pack of {adapter.name} is published yet, so there is nothing to install."
    except PinError as exc:
        return joined(f"Engine {adapter.name} cannot be installed: ", sentence(recorded(exc)))
    floor = floor_gate(pin, host)
    if not floor.ok:
        return floor.reason
    return "Run " + engine_command(f"install {adapter.name}") + "."


def server_advice(servers: Sequence[EngineName], host: HostCaps) -> str:
    """The install command of the first of *servers* that installs here, else why none does."""
    offered = next((name for name in servers if install_offered(name, host)), None)
    if offered is not None:
        return install_advice(ADAPTERS[offered], host)
    reasons = joined(*(install_advice(ADAPTERS[name], host) for name in servers), separator=" ")
    return joined("No engine for this model can be installed on this computer. ", reasons)


def outdated_advice(name: EngineName, host: HostCaps) -> str:
    """The advice for an engine whose installed build is not the one this lilbee uses."""
    return joined(
        f"The installed {name} build is not the one this lilbee uses. ",
        install_advice(ADAPTERS[name], host),
    )


def install_offered(name: str, host: HostCaps) -> bool:
    """True when a shipped engine *name* serves *host*, meets its OS floor and has a pack."""
    adapter = shipped_adapter(name)
    if adapter is None or not install_offer(adapter, host).ok:
        return False
    try:
        pin_lock(install_pin(adapter))
    except PinError:
        return False
    return True


def install_acts(name: str, host: HostCaps) -> bool:
    """True when ``lilbee engine install`` of *name* gives this computer a build that runs."""
    adapter = shipped_adapter(name)
    if adapter is not None and adapter.bundled and not packs_supply_server():
        return False
    return install_offered(name, host)


def install_any_advice(host: HostCaps) -> str:
    """The install command of every engine outside the package with a pack for *host*.

    Falls back to the list command when no engine qualifies.
    """
    commands = [
        engine_command(f"install {name}")
        for name, adapter in ADAPTERS.items()
        if not adapter.bundled and install_offered(name, host)
    ]
    return "Run " + joined(*commands, separator=" or ") + "." if commands else LIST_HINT


BUILD_UNREADABLE = (
    OSError,
    EngineConflictError,
    PinError,
    UnsupportedPlatformError,
    UnsupportedOsError,
)
"""The errors that leave an engine's installed build unreadable on this host."""


def host_lock(pin: Mapping[str, Any], host: HostCaps) -> PinLock:
    """The lock for *pin* with the digest of the cell of *host*, as an install records it."""
    lock = pin_lock(pin)
    return lock.for_cell(host_cell(lock, host))


def store_tool(pin: Mapping[str, Any], tool: str, host: HostCaps) -> Path | None:
    """The executable *tool* of the complete build that *pin* names, or ``None`` when absent.

    Raises ``ProviderError`` when the store holds two builds for the pin.
    """
    store = EngineStore(engines_root(active_config().models_dir))
    try:
        build = store.complete_build(host_lock(pin, host))
    except EngineConflictError as exc:
        raise for_client(ProviderError(str(exc))) from exc
    except BUILD_UNREADABLE:
        return None
    if build is None:
        return None
    return next((p for p in sorted(build.glob("bin/*")) if p.name in (tool, f"{tool}.exe")), None)


def _pin_build_complete(pin: Mapping[str, Any], store: EngineStore) -> bool:
    """True when the store holds the complete build of *pin* for this host."""
    from lilbee.catalog.runnable import session_host

    return store.complete_build(host_lock(pin, session_host())) is not None


def differs_from_listed_pack(pin: Mapping[str, Any], store: EngineStore, host: HostCaps) -> bool:
    """True when the store holds the build of *pin* from another pack than the pin names."""
    try:
        store.complete_build(host_lock(pin, host))
    except EngineConflictError:
        return True
    except BUILD_UNREADABLE:
        return False
    return False


def release_pins(
    builds: Sequence[tuple[str, str, str, Path]], store: EngineStore
) -> set[tuple[str, str, str]]:
    """The builds to keep, as (engine, version, backend), for the installed *builds*.

    Every build of an engine stays while the build of its pin is not installed, and every
    build of an engine that ships in the package stays. Otherwise the builds of the pin
    version stay, in every backend when the pin names none. The pin itself is always in
    the set.
    """
    keep: set[tuple[str, str, str]] = set()
    for adapter in ADAPTERS.values():
        if adapter.bundled:
            keep.update((e, v, b) for e, v, b, _ in builds if e == adapter.name)
            continue
        pin = adapter.pin_record()
        named = isinstance(pin["backend"], str)
        keep.add((pin["engine"], pin["version"], pin["backend"] if named else ""))
        held = [(e, v, b) for e, v, b, _ in builds if e == pin["engine"]]
        if not held:
            continue
        try:
            replaced = _pin_build_complete(pin, store)
        except BUILD_UNREADABLE:
            replaced = False
        keep.update(b for b in held if not (replaced and named) or b[1] == pin["version"])
    return keep


def _is_installed(name: EngineName, adapter: EngineAdapter, store: EngineStore) -> bool:
    """True for the engine in the package, or an adapter with a build or a user install.

    A read that fails (unreadable folder, a build of another wheel) leaves that
    engine not installed and is logged; it never touches the engine in the package.
    """
    if adapter.bundled:
        return True
    if isinstance(adapter, UserInstalled) and adapter.user_binary() is not None:
        return True
    return has_store_build(name, adapter, store)


def has_store_build(name: EngineName, adapter: EngineAdapter, store: EngineStore) -> bool:
    """True when *store* holds the complete pinned build of *adapter*; an unreadable one is not."""
    try:
        if not (store.root / name).is_dir():
            return False
        return _pin_build_complete(adapter.pin_record(), store)
    except NoPublishedPackError:
        return False
    except BUILD_UNREADABLE as exc:
        # The engine list shows the fix of a damaged folder.
        cause = f"cannot read {exc.folder}" if isinstance(exc, EngineFolderError) else exc
        log.warning("Engine %s counts as not installed: %s", name, cause)
        return False


@dataclass(frozen=True)
class RoleEngine:
    """The engine one role runs on, with the notice that says why it is not the one asked for."""

    name: EngineName
    notice: str | None

    @property
    def adapter(self) -> EngineAdapter:
        """The adapter of the engine."""
        return ADAPTERS[self.name]


@dataclass(frozen=True)
class EngineAssignment:
    """The choice for each role, so two roles can run on two engines."""

    choices: Mapping[WorkerRole, EngineChoice]

    def for_role(self, role: WorkerRole) -> RoleEngine:
        """The engine for *role*; raises ``NoEngineError`` when none loads its model."""
        choice = self.choices[role]
        return RoleEngine(choice.require(), choice.notice)

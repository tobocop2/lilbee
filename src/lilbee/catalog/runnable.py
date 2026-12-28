"""Which catalog rows this host can run, and why a row is hidden."""

from __future__ import annotations

import functools
import logging
from collections.abc import Collection, Sequence
from dataclasses import dataclass, replace
from enum import StrEnum
from typing import TYPE_CHECKING

from lilbee.catalog.compat import classify
from lilbee.catalog.models import CatalogModel
from lilbee.catalog.types import ModelFormat, ModelTask
from lilbee.providers.fleet.host_caps import HostCaps, collect, detect
from lilbee.providers.roles import WorkerRole

log = logging.getLogger(__name__)

if TYPE_CHECKING:
    from lilbee.providers.fleet.engines.base import EngineAdapter


# The engine role that runs a model of each task.
TASK_ROLE = {
    ModelTask.CHAT: WorkerRole.CHAT,
    ModelTask.EMBEDDING: WorkerRole.EMBED,
    ModelTask.VISION: WorkerRole.VISION,
    ModelTask.RERANK: WorkerRole.RERANK,
}


class EngineState(StrEnum):
    """Whether an engine is ready, can be fetched, or cannot be had on this host."""

    INSTALLED = "installed"
    INSTALLABLE = "installable"
    UNAVAILABLE = "unavailable"


class HiddenReason(StrEnum):
    """Why a catalog row is hidden."""

    NO_ENGINE = "no_engine"
    HOST_UNSUPPORTED = "host_unsupported"
    UNSUPPORTED_ARCH = "unsupported_arch"
    HELPER_MODEL = "helper_model"
    UNCHECKED_MODEL = "unchecked_model"


@dataclass(frozen=True)
class EngineOffer:
    """One engine and whether it can run here."""

    adapter: EngineAdapter
    state: EngineState


@dataclass(frozen=True)
class Hidden:
    """A hidden row's reason and the text every surface shows for it."""

    reason: HiddenReason
    text: str


def default_offers() -> list[EngineOffer]:
    """Every engine that this build ships, as the fleet planner reads them."""
    # circular: the engine modules import the catalog
    from lilbee.providers.fleet.engines.choice import ADAPTERS, installed_engines

    here = installed_engines()
    return [
        EngineOffer(a, EngineState.INSTALLED if name in here else EngineState.INSTALLABLE)
        for name, a in ADAPTERS.items()
    ]


@functools.cache
def _read_host() -> HostCaps:
    """Read the live host; a failed read raises, so the cache keeps no answer for it."""
    return detect()


def session_host() -> HostCaps:
    """The host answer, read once for the session; a read that fails leaves every field unknown.

    A failed read is not kept: the next call reads the host again. The gates treat an unknown
    field as a pass, so a failed read never closes the catalog.
    """
    try:
        return _read_host()
    except Exception as exc:
        log.warning("Host detection failed, the catalog lists every row: %s", exc)
        unreadable = {"cuda_driver": None, "gpus": None}
        return collect(system="", machine="", cpu_info={}, nvidia=unreadable)


def refresh_session_host() -> HostCaps:
    """Read the host now and make it the session host; an engine install calls this."""
    _read_host.cache_clear()
    return session_host()


def _names(adapter: EngineAdapter, formats: Collection[str]) -> bool:
    return bool(adapter.formats & set(formats))


def lists_models(adapter: EngineAdapter, host: HostCaps) -> bool:
    """True when *adapter* runs on *host* and its models do too."""
    gate = adapter.host_gate(host)
    return gate.ok and gate.lists_models


def runnable_engines(host: HostCaps, offers: Sequence[EngineOffer]) -> list[EngineAdapter]:
    """The engines that can run on *host*: installed, or installable with a pack."""
    # circular: the engine modules import the catalog
    from lilbee.providers.fleet.engines.choice import install_offered

    return [
        o.adapter
        for o in offers
        if lists_models(o.adapter, host)
        and (
            o.state is EngineState.INSTALLED
            or (o.state is EngineState.INSTALLABLE and install_offered(o.adapter.name, host))
        )
    ]


def verdict_engines(host: HostCaps, selected: EngineAdapter) -> list[EngineAdapter]:
    """The runnable engines of *host*, with the *selected* engine of a run among them."""
    engines = runnable_engines(host, default_offers())
    return engines if selected in engines else [*engines, selected]


def runnable_formats(
    formats: Collection[str], host: HostCaps, offers: Sequence[EngineOffer]
) -> frozenset[ModelFormat]:
    """The formats of a model that an engine can run on *host*."""
    return frozenset(
        ModelFormat(fmt)
        for fmt in formats
        if any(
            o.state is not EngineState.UNAVAILABLE
            and fmt in o.adapter.formats
            and lists_models(o.adapter, host)
            for o in offers
        )
    )


def explain(
    formats: Collection[str], host: HostCaps, offers: Sequence[EngineOffer]
) -> Hidden | None:
    """Why a model with *formats* is hidden on *host*, or ``None`` when it shows."""
    naming = [
        o for o in offers if o.state is not EngineState.UNAVAILABLE and _names(o.adapter, formats)
    ]
    if not naming:
        wanted = ", ".join(sorted(formats))
        return Hidden(HiddenReason.NO_ENGINE, f"no engine for {wanted}")
    gates = [o.adapter.host_gate(host) for o in naming]
    if any(g.ok and g.lists_models for g in gates):
        return None
    reasons = " ".join(dict.fromkeys(g.hidden_text or g.reason for g in gates if g.reason))
    return Hidden(HiddenReason.HOST_UNSUPPORTED, f"This computer cannot run it. {reasons}")


def judged(model: CatalogModel, engines: Sequence[EngineAdapter], host: HostCaps) -> CatalogModel:
    """*model* with the verdict of *engines* on its architecture."""
    compat = classify(model.declared, TASK_ROLE[model.task], engines, host)
    return replace(model, compat=compat)


def unsupported_arch() -> Hidden:
    """Why a row whose architecture no engine here lists is hidden."""
    return Hidden(HiddenReason.UNSUPPORTED_ARCH, "No engine here supports the architecture.")


def listed_helper(fmt: ModelFormat) -> Hidden:
    """Why a row that HuggingFace lists as a helper is hidden; only a GGUF can be checked."""
    text = "HuggingFace lists it as a helper."
    if fmt is ModelFormat.GGUF:
        text += " Search its full name to check it."
    return Hidden(HiddenReason.HELPER_MODEL, text)


def helper_model() -> Hidden:
    """Why a model whose own file says that it is a helper is hidden."""
    return Hidden(
        HiddenReason.HELPER_MODEL, "It only speeds up another model and cannot answer alone."
    )


def unchecked_model(reason: str) -> Hidden:
    """Why a model that HuggingFace lists as a helper is hidden when its file cannot be read."""
    text = f"lilbee cannot tell whether it answers alone. {reason}"
    return Hidden(HiddenReason.UNCHECKED_MODEL, text)


def hidden_summary(texts: Collection[str]) -> str:
    """One line for the hidden rows: the count and each distinct reason; empty when none."""
    if not texts:
        return ""
    return f"{len(texts)} hidden ({'; '.join(sorted(set(texts)))})"

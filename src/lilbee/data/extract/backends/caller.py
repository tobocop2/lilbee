"""Binds a backend callback to the Config and Services of the instance that registers it.

xberg calls a plugin backend on its own threads, which inherit no context.
"""

from __future__ import annotations

import weakref
from contextlib import nullcontext
from typing import TYPE_CHECKING, NamedTuple, ParamSpec, TypeVar

from lilbee.core.config import config_scope
from lilbee.core.config.context import library_config

if TYPE_CHECKING:
    from collections.abc import Callable

    from lilbee.app.services import Services

_P = ParamSpec("_P")
_R = TypeVar("_R")


class CallerKey(NamedTuple):
    """A library instance: its Services serial, if one is bound, and its Config id."""

    services: int | None
    config: int


def caller_services() -> Services | None:
    """The Services of the calling library instance, or None."""
    if library_config() is None:
        return None
    # circular: app.services -> data.extract.backends via sync_xberg_backends
    from lilbee.app.services import scoped_services

    return scoped_services()


def caller_key() -> CallerKey | None:
    """Tells apart the backends of library instances; None outside a library call."""
    config = library_config()
    if config is None:
        return None
    services = caller_services()
    # A bound callback holds its Config, so no live backend shares an id.
    return CallerKey(None if services is None else services.serial, id(config))


def bind_caller(fn: Callable[_P, _R]) -> Callable[_P, _R]:
    """*fn* under the calling library instance on any thread; *fn* itself outside one."""
    config = library_config()
    if config is None:
        return fn
    # circular: app.services -> data.extract.backends via sync_xberg_backends
    from lilbee.app.services import services_scope

    services = caller_services()
    # Weak: the Services hold the provider, whose collection releases the backend.
    held = None if services is None else weakref.ref(services)

    def bound(*args: _P.args, **kwargs: _P.kwargs) -> _R:
        live = None if held is None else held()
        with config_scope(config), nullcontext() if live is None else services_scope(live):
            return fn(*args, **kwargs)

    return bound

"""Binds a backend callback to the Config and Services of the instance that registers it.

xberg calls a plugin backend on its own threads, which inherit no context.
"""

from __future__ import annotations

import weakref
from contextlib import nullcontext
from typing import TYPE_CHECKING, NamedTuple, ParamSpec, TypeVar

from lilbee.app.services import scoped_services, services_scope
from lilbee.core.client_text import for_client
from lilbee.core.config import config_scope
from lilbee.core.config.context import library_config

if TYPE_CHECKING:
    from collections.abc import Callable
    from contextlib import AbstractContextManager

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
    """*fn* under the calling library instance on any thread; *fn* itself outside one.

    A call made after that instance is gone raises, so it never reaches the
    provider of the process.
    """
    config = library_config()
    if config is None:
        return fn
    services = caller_services()
    # Weak: the Services hold the provider, whose collection releases the backend.
    held = None if services is None else weakref.ref(services)

    def bound(*args: _P.args, **kwargs: _P.kwargs) -> _R:
        scope: AbstractContextManager[None] = nullcontext()
        if held is not None:
            live = held()
            if live is None:
                gone = "The lilbee instance that made this request is gone."
                raise for_client(RuntimeError(gone), f"{gone} Send the request again.")
            scope = services_scope(live)
        with config_scope(config), scope:
            return fn(*args, **kwargs)

    return bound

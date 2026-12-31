"""Loads the Hugging Face library when one of its settings holds a value it refuses."""

from __future__ import annotations

import importlib
import os
import re
import sys
import threading
from collections.abc import Iterable, Mapping, MutableMapping
from typing import Any

from lilbee.core.client_text import ClientFacing

_LIBRARY = "huggingface_hub"
# Importing this reads every setting that the library converts when it loads.
_LOADED_AT_START = f"{_LIBRARY}.utils._http"
_ENDPOINT = "HF_ENDPOINT"
_WEB_ADDRESS = "a web address such as https://huggingface.co"
_SECONDS = "a whole number of seconds, such as 10"
_WEB_SCHEMES = ("http", "https")
_EXPECTED = {
    _ENDPOINT: _WEB_ADDRESS,
    "HF_HUB_ETAG_TIMEOUT": _SECONDS,
    "HF_HUB_DOWNLOAD_TIMEOUT": _SECONDS,
}
# A scheme that no client can connect to, so no request leaves for another server.
_REFUSED_SCHEME = "refused-hub"
REFUSED_ENDPOINT = f"{_REFUSED_SCHEME}://hub"
_ADDRESS_HEAD_RE = re.compile(r"\s*(?:[a-z][a-z0-9+.-]*:)?//", re.IGNORECASE)
_AUTHORITY_END_RE = re.compile(r"[/?#]")
_HOST_RE = re.compile(r"\[[^\]]*\]|\[[0-9a-fA-F:.]*|[^:]*")
# Trailing space is part of the value that the message shows back.
_PORT_RE = re.compile(r"(?::0*(?P<port>[0-9]{0,5}))?\s*")
_MAX_PORT = 65535
_HIDDEN = "***"


class HubSettingError(ClientFacing, ValueError):
    """A request to the Hub that cannot be made because a setting is refused."""


class _HubLoad:
    """What was refused at the load of the library, and how requests answer for it."""

    def __init__(self) -> None:
        self.refusal = ""
        self.refused_names: frozenset[str] = frozenset()

    def load(self) -> None:
        """Import the library, with stand-ins for the settings it refuses when there are any."""
        present = [name for name in _EXPECTED if name in os.environ]
        if not present or _loads_with({}):
            return
        _forget()
        bad = tuple(n for n in present if not _trial(_stand_ins(o for o in present if o != n)))
        # The address is replaced also for a refused timeout, so that no request can leave.
        if not bad or not _loads_with({**_stand_ins(bad), _ENDPOINT: REFUSED_ENDPOINT}):
            _forget()
            importlib.import_module(_LOADED_AT_START)  # not one of these settings: raise as is
            return
        name = bad[0]
        value = os.environ[name]
        shown = _shown_address(value) if name == _ENDPOINT and value.strip() else value
        self.refusal = f"{name} is set to {shown!r}. Set it to {_EXPECTED[name]}, or unset it."
        self.refused_names = frozenset(bad)
        self._refuse_requests()

    def apply_to(self, env: MutableMapping[str, str]) -> None:
        """Give a child process *env* no refused value, and no other address for a refused one."""
        for name in self.refused_names:
            if name == _ENDPOINT:
                env[name] = REFUSED_ENDPOINT
            else:
                env.pop(name, None)

    def _refuse_requests(self) -> None:
        """Name the setting on each request the library makes to the refused address."""
        from huggingface_hub.utils import set_client_factory

        set_client_factory(self._client)

    def _client(self) -> Any:
        """The library's own HTTP client, with the refusal ahead of its request hooks."""
        from huggingface_hub.utils._http import default_client_factory

        client = default_client_factory()
        client.event_hooks = {"request": [self._refuse, *client.event_hooks["request"]]}
        return client

    def _refuse(self, request: Any) -> None:
        if request.url.scheme == _REFUSED_SCHEME:
            raise HubSettingError(self.refusal)


def _shown_address(value: str) -> str:
    """The scheme, host and port of *value*; the rest of an address can hold a secret."""
    head = _ADDRESS_HEAD_RE.match(value)
    if head is None:
        return _HIDDEN
    rest = value[head.end() :]
    authority = _AUTHORITY_END_RE.split(rest, maxsplit=1)[0]
    # An '@' further on can end a login that holds '/', '?' or '#': no part is safe to show.
    if "@" in rest[len(authority) :]:
        return head.group() + _HIDDEN
    return head.group() + _shown_host(authority.rpartition("@")[2])


def _shown_host(host_port: str) -> str:
    """*host_port*, with anything that is no port number hidden: a password can stand there."""
    name = _HOST_RE.findall(host_port)[0]
    tail = _PORT_RE.fullmatch(host_port, len(name))
    if tail and int(tail["port"] or 0) <= _MAX_PORT:
        return host_port
    return f"{name}:{_HIDDEN}"


def _stand_ins(names: Iterable[str]) -> dict[str, str | None]:
    """What the environment holds for *names* during an import; None means unset."""
    return {name: REFUSED_ENDPOINT if name == _ENDPOINT else None for name in names}


def _forget() -> None:
    """Drop the library's modules, so the next import reads the settings again."""
    for module in [m for m in sys.modules if m.split(".")[0] == _LIBRARY]:
        del sys.modules[module]


def _trial(overrides: Mapping[str, str | None]) -> bool:
    """Whether the library loads under *overrides*, leaving it unloaded."""
    loaded = _loads_with(overrides)
    _forget()
    return loaded


def _loads_with(overrides: Mapping[str, str | None]) -> bool:
    """Whether the library loads under *overrides* and can use what it loaded.

    The environment is as before on return.
    """
    before = {name: os.environ[name] for name in overrides if name in os.environ}
    # Set before unset, so that no other thread sees the address as unset.
    os.environ.update({name: value for name, value in overrides.items() if value is not None})
    for name in [name for name, value in overrides.items() if value is None]:
        os.environ.pop(name, None)
    try:
        importlib.import_module(_LOADED_AT_START)
        return _can_use_settings()
    except ValueError:
        return False
    finally:
        os.environ.update(before)
        for name in overrides.keys() - before.keys():
            os.environ.pop(name, None)


def _can_use_settings() -> bool:
    """Whether a request can be made with the address and the timeouts the library loaded."""
    # heavy: loaded only when a setting is present, after the library that needs it
    import httpx2
    from huggingface_hub import constants

    try:
        address = httpx2.URL(constants.ENDPOINT)
    except httpx2.InvalidURL:
        return False
    timeouts = (constants.HF_HUB_ETAG_TIMEOUT, constants.HF_HUB_DOWNLOAD_TIMEOUT)
    if not all(0 < seconds <= threading.TIMEOUT_MAX for seconds in timeouts):
        return False
    return address.scheme in (*_WEB_SCHEMES, _REFUSED_SCHEME) and bool(address.host)


hub_load = _HubLoad()

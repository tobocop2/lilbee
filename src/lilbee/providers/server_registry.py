"""The stored server presets and the prefixes that route a model ref to a server."""

from __future__ import annotations

import ipaddress
import json
import logging
import re
import socket
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING, Annotated, Any, assert_never
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, SecretStr, ValidationError, field_validator

from lilbee.core.client_text import CONFIG_UNREAD_MESSAGE, for_client
from lilbee.providers.base import ProviderError, ProviderErrorKind, is_header_safe
from lilbee.providers.local_servers import LOCAL_SERVER_KEYS
from lilbee.providers.roles import WorkerRole

if TYPE_CHECKING:
    from lilbee.providers.model_ref import ProviderModelRef

log = logging.getLogger(__name__)

PRESETS_KEY = "server_presets"
MAX_MEMORY_RESERVE_GB = 64.0
_BYTES_PER_GIB = 1024**3
_NUMERIC_HOST = re.compile(r"[0-9a-fA-Fx.]+")
API_PROVIDERS = frozenset({"openrouter", "gemini", "anthropic", "openai", "mistral", "deepseek"})
# Prefixes that route a ref away from the local registry; a constant at run time.
BUILTIN_PREFIXES: frozenset[str] = frozenset(API_PROVIDERS | LOCAL_SERVER_KEYS)
# Provider value for refs served from the local registry (native GGUF).
LOCAL_PROVIDER = "local"
# Names a preset cannot take: a ref with one of them as its prefix never routes to a preset.
RESERVED_NAMES = BUILTIN_PREFIXES | {LOCAL_PROVIDER}

_UNPARSED_STORE = (
    "The stored server presets do not parse. Fix or remove server_presets in config.toml."
)


class ConfigReadError(Exception):
    """config.toml cannot be read; the text is for the user. Not a ValueError: no ref is refused."""


class RerankWire(StrEnum):
    """The request shape a preset's rerank endpoint reads."""

    V1 = "v1"  # documents: Jina, Cohere, llama-server, Lemonade
    TEI = "tei"  # texts: Hugging Face text-embeddings-inference

    @property
    def route(self) -> str:
        """The route a rerank request of this wire posts to."""
        match self:
            case RerankWire.V1:
                return "/v1/rerank"
            case RerankWire.TEI:
                return "/rerank"
        assert_never(self)  # pragma: no cover


def checked_key(api_key: str) -> SecretStr:
    """*api_key* as a secret; ValueError that does not repeat it when it cannot be stored."""
    # A check and no caught exception: its object would keep the key on the chain.
    if not is_header_safe(api_key):
        raise for_client(ValueError("The API key holds a character that cannot be stored."))
    return SecretStr(api_key)


class StoredPreset(BaseModel):
    """One preset as config.toml holds it; the key and the URL credentials stay out of its repr."""

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    name: str
    url: str = Field(repr=False)
    roles: Annotated[tuple[WorkerRole, ...], Field(min_length=1)]
    api_key: SecretStr | None = None
    rerank_wire: RerankWire = RerankWire.V1
    memory_reserve_gb: Annotated[float, Field(ge=0, le=MAX_MEMORY_RESERVE_GB)] | None = None

    @field_validator("api_key")
    @classmethod
    def _key_can_be_stored(cls, value: SecretStr | None) -> SecretStr | None:
        return value and checked_key(value.get_secret_value())

    @property
    def has_key(self) -> bool:
        return bool(self.api_key)


@dataclass(frozen=True)
class UnreadableEntry:
    """A stored row that is no valid preset; a write puts it back as it came."""

    raw: Any = field(repr=False)
    roles: tuple[WorkerRole, ...] = ()

    @property
    def name(self) -> str | None:
        name = self.raw.get("name") if isinstance(self.raw, dict) else None
        return name if isinstance(name, str) else None

    @property
    def has_key(self) -> bool:
        return isinstance(self.raw, dict) and bool(self.raw.get("api_key"))


Entry = StoredPreset | UnreadableEntry


def _decoded_row(row: Any) -> Entry:
    try:
        return StoredPreset.model_validate(row)
    except ValidationError:
        return UnreadableEntry(row)


def decode_entries(raw: Any) -> list[Entry]:
    """The entries of a stored value; a refusal and a log line that repeat none of it."""
    if raw is None:
        return []
    rows: Any = None
    if isinstance(raw, str):  # a hand-edited config.toml can hold any TOML type here
        try:
            rows = json.loads(raw)
        except (ValueError, RecursionError):
            rows = None
    if not isinstance(rows, list):
        log.warning(_UNPARSED_STORE)
        raise for_client(ValueError(_UNPARSED_STORE))
    return [_decoded_row(row) for row in rows]


def stored_entries() -> list[Entry]:
    """Every stored entry, read from config.toml now; a value that is no list is refused."""
    # Deferred: the config imports model_ref, which imports this module, before cfg exists.
    from lilbee.core import settings
    from lilbee.core.config import active_config

    return decode_entries(settings.load(active_config().data_root).get(PRESETS_KEY))


def _readable_entries() -> list[Entry]:
    """The stored entries; a config.toml that cannot be read raises ConfigReadError."""
    try:
        return stored_entries()
    except OSError as exc:
        # Deferred: lilbee.app.settings imports the config, which imports this module.
        from lilbee.app.settings import config_read_failure_message

        raise for_client(
            ConfigReadError(config_read_failure_message(exc)),
            CONFIG_UNREAD_MESSAGE,
        ) from exc


def is_loopback_url(url: str) -> bool:
    """Whether *url* names this host: localhost, a loopback or the any address; LAN is remote."""
    try:
        host = urlsplit(url).hostname
    except ValueError:
        return False
    if host is None:
        return False
    if host.lower().rstrip(".") == "localhost":
        return True
    address = _ip_address(host)
    return address is not None and (address.is_loopback or address.is_unspecified)


def _ip_address(host: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    """The address *host* names, with the short and number forms the OS also accepts."""
    try:
        return ipaddress.ip_address(host)
    except ValueError:
        pass
    if not _NUMERIC_HOST.fullmatch(host):
        return None
    try:
        return ipaddress.IPv4Address(socket.inet_aton(host))
    except OSError:
        return None


def loopback_reserve_bytes() -> int:
    """Bytes of RAM the loopback presets reserve for their servers; 0 when none is set.

    A store that does not parse reserves nothing; the read has logged the fault.
    A config.toml that cannot be read raises ConfigReadError with the text for the user.
    """
    try:
        entries = _readable_entries()
    except ValueError:
        return 0
    gib = sum(
        entry.memory_reserve_gb or 0.0
        for entry in entries
        if isinstance(entry, StoredPreset) and is_loopback_url(entry.url)
    )
    return int(gib * _BYTES_PER_GIB)


@dataclass(frozen=True)
class ServerRoute:
    """Where a preset ref goes: the server, the key it sends, the roles it serves."""

    name: str
    base_url: str = field(repr=False)
    api_key: str | None = field(repr=False)
    roles: tuple[WorkerRole, ...]
    rerank_wire: RerankWire


def route_for(prefix: str) -> ServerRoute | None:
    """The route of the stored preset named *prefix*; None for a reserved name or no preset.

    The store is read on each call, so a preset another process changes is seen at once.
    A store that does not parse routes nothing; the read has logged the fault.
    A config.toml that cannot be read raises ConfigReadError with the text for the user.
    """
    if prefix in RESERVED_NAMES:
        return None
    try:
        entries = _readable_entries()
    except ValueError:
        return None
    for entry in entries:
        if isinstance(entry, StoredPreset) and entry.name == prefix:
            key = entry.api_key.get_secret_value() if entry.api_key else None
            return ServerRoute(entry.name, entry.url, key, entry.roles, entry.rerank_wire)
    return None


def check_role(ref: ProviderModelRef, role: WorkerRole) -> ServerRoute:
    """The route of the preset *ref* names; ProviderError when it serves no *role*."""
    route = route_for(ref.provider)
    if route is None:
        raise for_client(
            ProviderError(
                f"No server preset is named {ref.provider!r}. Add the preset or change the model.",
                kind=ProviderErrorKind.NOT_FOUND,
            )
        )
    if role not in route.roles:
        raise for_client(
            ProviderError(
                f"The server preset {route.name!r} does not serve the {role.value} role. "
                "Add the role to the preset or choose another model.",
                kind=ProviderErrorKind.BAD_REQUEST,
            )
        )
    return route

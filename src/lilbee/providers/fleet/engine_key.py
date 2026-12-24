"""The key that lilbee makes for each router start and sends to the engines that it starts."""

from __future__ import annotations

import re
import secrets
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

_KEY_BYTES = 32
# The alphabet of ``secrets.token_urlsafe``: safe in a header, a file line and an env value.
_KEY_SHAPE = re.compile(r"[A-Za-z0-9_-]+")


@dataclass(frozen=True)
class KeyOption:
    """How the server of an engine reads the key; a server that checks none has neither."""

    flag: str | None = None
    """The flag that names a file with the key."""
    env: str | None = None
    """The environment variable that holds the key."""

    def argv(self, key_file: Path) -> list[str]:
        """The arguments that give the server *key_file*, the file that holds the key."""
        return [] if self.flag is None else [self.flag, str(key_file)]

    def environ(self, key: str) -> dict[str, str]:
        """The environment that gives the server *key*."""
        return {} if self.env is None else {self.env: key}


NO_KEY_OPTION = KeyOption()
"""The option of a server that cannot check a key."""


@dataclass(frozen=True)
class EngineKey:
    """The key of one router start, its file, and the key option of each member by model id."""

    value: str = field(repr=False)
    file: Path
    options: Mapping[str, KeyOption]


def new_key() -> str:
    """A random key."""
    return secrets.token_urlsafe(_KEY_BYTES)


def read_key(raw: object) -> str | None:
    """*raw* from a state record when it has the shape of a key, else None."""
    # isinstance: the record is JSON of any shape.
    return raw if isinstance(raw, str) and _KEY_SHAPE.fullmatch(raw) else None


def auth_headers(key: str | None) -> dict[str, str]:
    """The request headers that carry *key*; none for an engine that has no key."""
    return {} if key is None else {"Authorization": f"Bearer {key}"}

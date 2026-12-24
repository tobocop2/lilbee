"""Start a server of the mlx pack that answers only requests with lilbee's key.

Run by path in the pack's own interpreter, on the standard library and the pack only:
``python3 -I mlx_guard.py chat|embed <server arguments>``.
"""

from __future__ import annotations

import hmac
import importlib
import os
import sys
from collections.abc import Callable
from http import HTTPStatus
from pathlib import Path
from typing import Any

KEY_ENV = "LILBEE_ENGINE_KEY"
"""The environment variable that holds the key."""
CHAT = "chat"
"""Start mlx-lm's server."""
EMBED = "embed"
"""Start lilbee's embed and rerank server of the pack."""

_CHAT_MODULE = "mlx_lm.server"
_EMBED_MODULE = "mlx_embed_server"
_HEALTH_PATH = "/health"
_LOADED_MODEL = "default_model"
"""The model name that mlx-lm reads as the model it loaded at start."""


class GuardError(Exception):
    """The server cannot be started with the key check in place."""


def _named(owner: Any, name: str) -> Any:
    """The attribute *name* of a module or class of the pack; an absent one stops the start."""
    try:
        return getattr(owner, name)
    except AttributeError:
        raise GuardError(f"{owner.__name__} of the mlx pack has no {name}") from None


def _module(name: str) -> Any:
    """The module *name* of the pack; an absent one stops the start."""
    try:
        return importlib.import_module(name)
    except ImportError as exc:
        raise GuardError(f"{name} of the mlx pack does not load: {exc}") from exc


def require_key(handler: Any, key: str) -> None:
    """Make the request handler class *handler* answer 401 to a request without *key*.

    ``parse_request`` runs before the method is looked up, so the check covers every
    method. ``GET /health`` needs no key.
    """
    parse = _named(handler, "parse_request")
    wanted = f"Bearer {key}".encode()

    def parse_request(self: Any) -> bool:
        if not parse(self):
            return False
        if self.command == "GET" and self.path == _HEALTH_PATH:
            return True
        if hmac.compare_digest(self.headers.get("Authorization", "").encode(), wanted):
            return True
        # The connection closes, because the body was not read.
        self.send_error(HTTPStatus.UNAUTHORIZED)
        return False

    handler.parse_request = parse_request


def serve_loaded_model_only(handler: Any) -> None:
    """Make mlx-lm's handler class refuse a request that names a model it did not load."""
    validate = _named(handler, "validate_model_parameters")

    def validate_model_parameters(self: Any) -> None:
        loaded = self.response_generator.cli_args
        if self.requested_model not in (_LOADED_MODEL, loaded.model):
            raise ValueError("model must name the loaded model")
        if self.requested_draft_model not in (_LOADED_MODEL, loaded.draft_model):
            raise ValueError("draft_model must name the loaded draft model")
        if self.adapter not in (None, loaded.adapter_path):
            raise ValueError("adapters must name the loaded adapters")
        validate(self)

    handler.validate_model_parameters = validate_model_parameters


def _chat_server(key: str) -> Callable[[], object]:
    """The start function of mlx-lm's server, with its handler checked."""
    server = _module(_CHAT_MODULE)
    handler = _named(server, "APIHandler")
    start: Callable[[], object] = _named(server, "main")
    require_key(handler, key)
    serve_loaded_model_only(handler)
    return start


def _embed_server(key: str) -> Callable[[], object]:
    """The start function of the embed and rerank server, with each handler it makes checked."""
    # The pack root holds the server beside the folder of this interpreter.
    sys.path.insert(0, str(Path(sys.executable).resolve().parents[2]))
    server = _module(_EMBED_MODULE)
    make = _named(server, "handler_for")
    start: Callable[[], object] = _named(server, "main")

    def handler_for(service: Any) -> Any:
        handler = make(service)
        require_key(handler, key)
        return handler

    server.handler_for = handler_for
    return start


_SERVERS = {CHAT: _chat_server, EMBED: _embed_server}


def main(argv: list[str]) -> int:
    """Start the server that the first word of *argv* names, with the rest as its arguments."""
    name, *arguments = argv or [""]
    if name not in _SERVERS:
        print(f"usage: mlx_guard.py {CHAT}|{EMBED} <server arguments>", file=sys.stderr)
        return 2
    # Taken out of the environment, so no process that the server starts gets it.
    key = os.environ.pop(KEY_ENV, "")
    if not key:
        print(f"{KEY_ENV} is not set, so the server does not start.", file=sys.stderr)
        return 1
    # Both servers read their arguments from sys.argv.
    sys.argv = [sys.argv[0], *arguments]
    try:
        _SERVERS[name](key)()
    except GuardError as exc:
        print(f"The server does not start: {exc}.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover - process entry glue; the subprocess tests run it
    sys.exit(main(sys.argv[1:]))

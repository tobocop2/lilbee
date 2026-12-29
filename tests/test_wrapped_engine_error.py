"""An error that wraps an engine error gives a client no more than its cause does."""

from __future__ import annotations

import contextlib
import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler
from pathlib import Path

import pytest

from lilbee.app.services import build_services, set_services
from lilbee.core.client_text import for_client
from lilbee.core.config import cfg
from lilbee.providers.base import ProviderError, ProviderErrorKind
from lilbee.providers.fleet.client import LlamaServerClient
from lilbee.providers.fleet.engines import mlx
from lilbee.providers.fleet.engines.lemonade import _PROFILES as NPU_PROFILES
from lilbee.providers.fleet.engines.ovms import OVMS
from lilbee.providers.fleet.provider import load_role
from lilbee.providers.roles import WorkerRole
from tests._chat_turn_rig import OneEngineProvider, stream_frame
from tests._quiet_http_server import QuietHTTPServer
from tests.test_added_server_chat import _turn

CHAT = WorkerRole.CHAT
_PATH = "/opt/engine/secret.gguf"
_TEXT = f"PLANTEDOUTPUT at {_PATH}"
_NO_NPU = {"recipes": {"flm": {"backends": {"npu": {"state": "unsupported", "message": "none"}}}}}
_RUNNING = {"running": [{"model": "m", "state": "ready"}]}
_MESSAGE = {"role": "assistant", "content": "Bed 4."}
_REPLY = {
    "id": "a",
    "object": "chat.completion",
    "created": 1,
    "model": "m",
    "choices": [{"index": 0, "finish_reason": "stop", "message": _MESSAGE}],
}


class _Handler(BaseHTTPRequestHandler):
    """An engine whose side routes and chat route answer as the server says."""

    protocol_version = "HTTP/1.1"
    server: _Server

    def log_message(self, *_args: object) -> None:
        pass

    def do_GET(self) -> None:
        if self.path.endswith("/running"):
            self._send(200, json.dumps(_RUNNING))
        elif self.path.endswith("/system-info"):
            self._send(200, json.dumps(_NO_NPU))
        else:
            self._send(*self.server.health)

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        if self.path.endswith("/tokenize"):
            self._send(*self.server.count)
        elif body.get("stream") and self.server.chat[0] == 200:
            frames = stream_frame({"content": "Bed 4."}, "stop") + "data: [DONE]\n\n"
            self._send(200, frames, "text/event-stream")
        else:
            self._send(*self.server.chat)

    def _send(self, status: int, text: str, content_type: str = "application/json") -> None:
        data = text.encode()
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


class _Server(QuietHTTPServer):
    health: tuple[int, str]
    count: tuple[int, str]
    chat: tuple[int, str]


@contextlib.contextmanager
def _engine(**answers: tuple[int, str]) -> Iterator[str]:
    server = _Server(("127.0.0.1", 0), _Handler)
    server.health = answers.get("health", (200, "{}"))
    server.count = answers.get("count", (200, '{"tokens": [0]}'))
    server.chat = answers.get("chat", (200, json.dumps(_REPLY)))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(10)


_OVMS = OVMS.request_profile(CHAT)
_LEMONADE = NPU_PROFILES[CHAT]


@pytest.mark.parametrize("surface", ["api-ask", "api-chat-stream", "mcp-ask"])
@pytest.mark.parametrize(
    ("profile", "answers", "lead"),
    [
        pytest.param(
            _OVMS, {"count": (400, _TEXT)}, "could not count the tokens", id="window-count"
        ),
        pytest.param(
            _LEMONADE, {"health": (400, _TEXT)}, "did not report the device", id="device-check"
        ),
        pytest.param(
            _LEMONADE, {"health": (404, _TEXT)}, "did not report the device", id="no-route"
        ),
        pytest.param(_LEMONADE, {"chat": (500, _TEXT)}, "failed on the request", id="load-reason"),
    ],
)
async def test_a_wrapped_engine_error_puts_no_engine_text_in_a_response(
    turn_env, tmp_path: Path, surface: str, profile, answers, lead: str
) -> None:
    with _engine(**answers) as url:
        client = LlamaServerClient(url, "m", lift_reasoning=True, profile=profile)
        client._needs_alternation = False
        if profile is _OVMS:
            client._chat_ctx = 8
        else:
            client._load = lambda one: load_role(CHAT, one)
        client.engine_log = tmp_path / "planted-engine.log"
        client.engine_log.write_text("PLANTEDOUTPUT", encoding="utf-8")
        provider = OneEngineProvider(url)
        provider._clients = {CHAT: [client]}
        set_services(build_services(cfg, provider=provider))

        shown = await _turn(surface)

    assert lead in shown, shown
    assert "PLANTEDOUTPUT" not in shown and _PATH not in shown, shown
    assert "planted-engine.log" not in shown, shown


def _wrapped(cause: Exception, text: str) -> ProviderError:
    try:
        raise for_client(ProviderError(text)) from cause
    except ProviderError as exc:
        return exc


def test_a_wrapper_keeps_its_own_words_around_the_client_words_of_its_cause() -> None:
    cause = ProviderError(f"Log: {_PATH}.", public_message="The engine stopped.")

    outer = _wrapped(cause, f"No count: {cause} Try again.")
    twice = _wrapped(outer, f"Failed: {outer}")

    assert outer.client_message == "No count: The engine stopped. Try again."
    assert twice.client_message == "Failed: No count: The engine stopped. Try again."
    assert _PATH in str(twice)


def test_a_wrapper_that_does_not_quote_its_cause_gives_the_words_of_the_cause() -> None:
    cause = ProviderError(f"Log: {_PATH}", kind=ProviderErrorKind.SERVER)

    assert _wrapped(cause, "Reworded: a log").client_message == cause.client_message


def test_a_wrapper_of_safe_words_keeps_its_text() -> None:
    assert _wrapped(ProviderError("No model."), "Sorry: No model.").public_message is None
    assert _wrapped(OSError("disk"), "Sorry: disk").public_message is None


def test_a_failed_mlx_device_read_keeps_the_runtime_output_from_a_client() -> None:
    failure = mlx._device_error(f"unreadable answer '{_TEXT}'")

    assert _TEXT in str(failure)
    assert failure.public_message is not None and _TEXT not in failure.public_message

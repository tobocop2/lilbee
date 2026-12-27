"""A stopped request to a remote model, seen from a real server: when its client leaves."""

from __future__ import annotations

import json
import socket
import threading
from collections.abc import Iterator
from enum import StrEnum

import liter_llm  # noqa: F401
import pytest

from lilbee.core.config import cfg
from lilbee.providers.backends.liter_llm.backend import LiterLlmBackend
from lilbee.providers.sdk_llm_provider import SdkLLMProvider
from lilbee.runtime.cancellation import TaskCancelledError

_WAIT_S = 20.0
_LEAVE_S = 5.0
_MODEL = "lm_studio/m"
_MESSAGES = [{"role": "user", "content": "Where are the seedlings?"}]
_HEAD = b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n"
_WORD = {
    "id": "c",
    "object": "chat.completion.chunk",
    "created": 1,
    "model": "m",
    "choices": [{"index": 0, "delta": {"content": "first "}, "finish_reason": None}],
}


class Ask(StrEnum):
    """What the client asks for, and how far the server gets."""

    WHOLE = "whole answer, server silent"
    STREAM_SPEAKING = "stream, after its first word"
    STREAM_SILENT = "stream, server silent"


class _StillHeld(AssertionError):
    """The server still holds the stopped request."""


class _Server:
    """Takes one chat request, sends at most one word, and notes when the client leaves."""

    def __init__(self, *, speaks: bool) -> None:
        self.speaks = speaks
        self.asked = threading.Event()
        self.left = threading.Event()
        self._listener = socket.create_server(("127.0.0.1", 0))
        self.url = f"http://127.0.0.1:{self._listener.getsockname()[1]}/v1"
        threading.Thread(target=self._serve, daemon=True).start()

    def _serve(self) -> None:
        connection, _ = self._listener.accept()
        with connection:
            connection.settimeout(_WAIT_S)
            self._read_request(connection)
            if self.speaks:
                connection.sendall(_HEAD + b"data: " + json.dumps(_WORD).encode() + b"\n\n")
            self.asked.set()
            try:
                gone = connection.recv(1) == b""
            except ConnectionError:
                gone = True
            except TimeoutError:
                gone = False
            if gone:
                self.left.set()

    @staticmethod
    def _read_request(connection: socket.socket) -> None:
        data = b""
        while b"\r\n\r\n" not in data:
            data += connection.recv(65536)
        head, _, body = data.partition(b"\r\n\r\n")
        lengths = [row for row in head.lower().split(b"\r\n") if row.startswith(b"content-length:")]
        size = int(lengths[0].partition(b":")[2])
        while len(body) < size:
            body += connection.recv(65536)

    def close(self) -> None:
        self._listener.close()


@pytest.fixture
def lm_studio_url() -> Iterator[None]:
    before = cfg.lm_studio_base_url
    yield
    cfg.lm_studio_base_url = before


_SDK_KEEPS_IT = pytest.mark.xfail(
    raises=_StillHeld,
    strict=True,
    reason="https://github.com/xberg-io/liter-llm/issues/685: a silent stream cannot be cancelled",
)


@pytest.mark.parametrize(
    "ask",
    [
        pytest.param(Ask.WHOLE, id="whole"),
        pytest.param(Ask.STREAM_SPEAKING, id="stream-speaking"),
        pytest.param(Ask.STREAM_SILENT, id="stream-silent", marks=_SDK_KEEPS_IT),
    ],
)
def test_a_remote_server_sees_a_stopped_request_leave(ask: Ask, lm_studio_url: None) -> None:
    server = _Server(speaks=ask is Ask.STREAM_SPEAKING)
    cfg.lm_studio_base_url = server.url
    provider = SdkLLMProvider(LiterLlmBackend())
    stop = threading.Event()
    ended: list[BaseException | None] = []

    def turn() -> None:
        try:
            if ask is Ask.WHOLE:
                provider.chat(_MESSAGES, model=_MODEL, cancel=stop)
            else:
                list(provider.chat(_MESSAGES, stream=True, model=_MODEL, cancel=stop))
            ended.append(None)
        except BaseException as exc:
            ended.append(exc)

    caller = threading.Thread(target=turn, daemon=True)
    try:
        caller.start()
        assert server.asked.wait(_WAIT_S), f"no request reached the server: {ended}"
        assert not server.left.is_set()
        stop.set()
        caller.join(_WAIT_S)
        assert [type(end) for end in ended] == [TaskCancelledError]
        if not server.left.wait(_LEAVE_S):
            raise _StillHeld
    finally:
        server.close()

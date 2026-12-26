"""A loopback chat engine, and a chat turn from each surface against it."""

from __future__ import annotations

import asyncio
import contextlib
import json
import socket
import threading
import time
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler
from typing import Any

import acp.schema
import uvicorn

from lilbee.acp_server import LilbeeAgent
from lilbee.providers.fleet.client import LlamaServerClient
from lilbee.providers.fleet.engines import LLAMA
from lilbee.providers.fleet.provider import FleetProvider
from lilbee.providers.fleet.swap_manager import SwapGroup
from lilbee.providers.roles import WorkerRole
from lilbee.server.auth import session_manager
from tests._quiet_http_server import QuietHTTPServer
from tests.test_fleet_provider import _FakeSwap

MODEL = "acme/garden-GGUF/garden.gguf"
HISTORY = [
    {"role": "user", "content": "Good morning."},
    {"role": "assistant", "content": "Good morning."},
]


def stream_frame(delta: dict[str, Any], finish: str | None = None) -> str:
    """One SSE data line of a chat stream."""
    return f"data: {json.dumps({'choices': [{'delta': delta, 'finish_reason': finish}]})}\n\n"


class _Handler(BaseHTTPRequestHandler):
    """Renders and counts every prompt; a chat ends with the server's frames and no more.

    A stream closes cleanly after the frames. A whole answer never comes: the
    connection shuts, as when the engine process dies.
    """

    protocol_version = "HTTP/1.1"
    server: _Server

    def log_message(self, *_args: object) -> None:
        pass

    def do_GET(self) -> None:
        self.send_error(404)

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        if self.path.endswith("/apply-template"):
            self._json({"prompt": json.dumps(body["messages"])})
        elif self.path.endswith("/tokenize"):
            self._json({"tokens": [0] * 50})
        elif self.path.endswith("/chat/completions") and body.get("stream"):
            self._stream()
        else:
            self.close_connection = True
            self.connection.shutdown(socket.SHUT_RDWR)

    def _json(self, body: dict[str, Any]) -> None:
        data = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _stream(self) -> None:
        data = "".join(self.server.frames).encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


class _Server(QuietHTTPServer):
    frames: tuple[str, ...]


@contextlib.contextmanager
def engine(*frames: str) -> Iterator[str]:
    """The URL of a loopback engine whose chat streams hold only *frames*."""
    server = _Server(("127.0.0.1", 0), _Handler)
    server.frames = frames
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(10)


def chat_client(url: str) -> LlamaServerClient:
    """A llama-server chat client on *url* that sends messages as they are."""
    client = LlamaServerClient(
        url, "m", lift_reasoning=True, profile=LLAMA.request_profile(WorkerRole.CHAT)
    )
    client._needs_alternation = False
    return client


class OneEngineProvider(FleetProvider):
    """The fleet provider with one chat client on the loopback engine."""

    def __init__(self, url: str) -> None:
        super().__init__()
        group = SwapGroup(WorkerRole.CHAT.value)
        self._role_group = {WorkerRole.CHAT: group}
        self._swaps = {group: _FakeSwap()}
        self._clients = {WorkerRole.CHAT: [chat_client(url)]}
        self._chat_ctx = 4096
        self._chat_slots = 4

    def _replace_lost_fleet(self, *_args: Any, **_kwargs: Any) -> None:
        """The rig has one engine, so a lost connection is asked again on it."""


class HttpTurn:
    """A chat turn over a real connection to the server."""

    def __init__(self, path: str, stream: bool) -> None:
        self._path = path
        self._stream = stream
        self._sock: socket.socket | None = None

    @contextlib.asynccontextmanager
    async def ready(self) -> Any:
        from lilbee.server.app import create_app

        listener = socket.socket()
        listener.bind(("127.0.0.1", 0))
        self._address = listener.getsockname()
        server = uvicorn.Server(uvicorn.Config(create_app(), log_level="warning"))
        thread = threading.Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
        thread.start()
        try:
            assert await _until(lambda: server.started)
            yield
        finally:
            if self._sock is not None:
                self._sock.close()
            server.should_exit = True
            await asyncio.to_thread(thread.join, 15)
            listener.close()

    def _body(self, text: str) -> dict[str, Any]:
        if self._path.startswith("/v1/"):
            messages = [*HISTORY, {"role": "user", "content": text}]
            return {"model": MODEL, "messages": messages, "max_tokens": 64, "stream": self._stream}
        return {"question": text, "history": HISTORY}

    async def start(self, text: str) -> None:
        data = json.dumps(self._body(text)).encode()
        head = (
            f"POST {self._path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
            f"Authorization: Bearer {session_manager.token}\r\nConnection: close\r\n"
            f"Content-Length: {len(data)}\r\n\r\n"
        )
        self._sock = socket.create_connection(self._address, timeout=30)
        await asyncio.to_thread(self._sock.sendall, head.encode() + data)

    async def answer(self) -> str:
        return await asyncio.to_thread(self._read)

    def _read(self) -> str:
        assert self._sock is not None
        parts = []
        while data := self._sock.recv(65536):
            parts.append(data)
        return b"".join(parts).decode()


class TaskTurn:
    """A chat turn that a protocol library runs as a task."""

    _task: asyncio.Task[Any]

    async def answer(self) -> str:
        done, _ = await asyncio.wait({self._task}, timeout=30)
        assert done, "the turn never ended"
        error = self._task.exception()
        return f"error: {error}" if error else self._text()

    def _text(self) -> str:
        return str(self._task.result())


class McpTurn(TaskTurn):
    @contextlib.asynccontextmanager
    async def ready(self) -> Any:
        yield

    async def start(self, text: str) -> None:
        from lilbee.mcp_server import ask

        self._task = asyncio.create_task(ask(text))


class AcpTurn(TaskTurn):
    class _Client:
        def __init__(self) -> None:
            self.texts: list[str] = []

        async def session_update(self, _session: str, update: Any, **_kwargs: Any) -> None:
            self.texts.append(update.content.text)

    class _Follower:
        async def take(self) -> None:
            return None

    @contextlib.asynccontextmanager
    async def ready(self) -> Any:
        self._client = self._Client()
        self._agent = LilbeeAgent(self._Follower())  # type: ignore[arg-type]
        self._agent.on_connect(self._client)  # type: ignore[arg-type]
        self._session = (await self._agent.new_session()).session_id
        self._agent._conversations[self._session].history = list(HISTORY)
        yield

    async def start(self, text: str) -> None:
        block = acp.schema.TextContentBlock(type="text", text=text)
        self._task = asyncio.create_task(self._agent.prompt([block], self._session))

    def _text(self) -> str:
        return "".join(self._client.texts)


class TuiTurn:
    """A chat turn in the terminal app."""

    @contextlib.asynccontextmanager
    async def ready(self) -> Any:
        from tests.test_tui_screens import ChatTestApp

        app = ChatTestApp()
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            self._screen = app.screen
            yield

    async def start(self, text: str) -> None:
        self._screen._history = list(HISTORY)
        self._screen._send_message(text)
        self._turn = self._screen._turn

    async def answer(self) -> str:
        assert await _until(lambda: self._screen._turn is None), "the turn never ended"
        return "".join(self._turn.widget._content_parts)


SURFACES: dict[str, Callable[[], Any]] = {
    "tui": TuiTurn,
    "acp": AcpTurn,
    "mcp-ask": McpTurn,
    "api-chat-stream": lambda: HttpTurn("/api/chat/stream", True),
    "api-ask-stream": lambda: HttpTurn("/api/ask/stream", True),
    "completions-stream": lambda: HttpTurn("/v1/chat/completions", True),
    "messages-stream": lambda: HttpTurn("/v1/messages", True),
    "api-chat": lambda: HttpTurn("/api/chat", False),
    "api-ask": lambda: HttpTurn("/api/ask", False),
    "completions": lambda: HttpTurn("/v1/chat/completions", False),
    "messages": lambda: HttpTurn("/v1/messages", False),
}


async def _until(ready: Callable[[], Any], limit: float = 30.0) -> bool:
    """Whether *ready* holds within *limit* seconds."""
    end = time.monotonic() + limit
    while not ready():
        if time.monotonic() > end:
            return False
        await asyncio.sleep(0.01)
    return True

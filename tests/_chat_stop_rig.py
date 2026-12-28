"""A loopback chat engine that parks each request in one phase of its turn."""

from __future__ import annotations

import asyncio
import contextlib
import json
import select
import socket
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterator
from enum import StrEnum
from http.server import BaseHTTPRequestHandler
from typing import Any

from lilbee.core.config import cfg
from lilbee.providers.base import ProviderError
from lilbee.providers.fleet.client import LlamaServerClient
from lilbee.providers.fleet.count_gate import ChatCountGate
from lilbee.providers.fleet.engines import LLAMA
from lilbee.providers.roles import WorkerRole
from tests._chat_turn_rig import HISTORY, MODEL, OneEngineProvider
from tests._quiet_http_server import QuietHTTPServer

CTX = 4096
TURN, BESIDE = "seedlings", "kettle"
"""The words that tell the stopped turn and the request beside it apart on the wire."""
ANSWER = "first last"
_PARK_S = 30.0
_PEEK_S = 0.02
OPENER = "lilbee-chat-open"
_LONG_TEXT = "的一是在不了有和人这中大为上个国" * 300


class Phase(StrEnum):
    """Where the engine side parks each request."""

    ENGINE = "engine not ready"
    HISTORY = "token count of the history"
    COUNT = "token count of the prompt"
    REFUSED = "refused, before the second send"
    CRASHED = "wait after an engine crash"
    FIRST_WORD = "wait for the first word"
    TOKENS = "tokens stream"
    NONE = "no hold"


ON_THE_WIRE = {Phase.HISTORY, Phase.COUNT, Phase.FIRST_WORD, Phase.TOKENS}
"""Phases in which the engine holds the open request, so it sees the connection drop."""


def _is_dropped(connection: socket.socket) -> bool:
    """Whether the client closed *connection*; with bytes left unread, it resets it."""
    readable, _, _ = select.select([connection], [], [], 0)
    try:
        return bool(readable) and not connection.recv(1, socket.MSG_PEEK)
    except ConnectionError:
        return True


class Rig:
    """What the engine and the provider saw, by request."""

    def __init__(self, phase: Phase) -> None:
        self.phase = phase
        self.release = threading.Event()
        self.stopped = threading.Event()
        self.sends: list[tuple[str, float]] = []
        self.calls: list[str] = []
        self.ended: dict[str, float] = {}
        self.failures: list[tuple[str, str]] = []
        self.dropped: set[str] = set()
        self._parked: set[str] = set()
        self._refused: Counter[str] = Counter()

    def next_turn(self, phase: Phase) -> None:
        """Park the requests from now on in *phase*; those parked before are forgotten."""
        self.phase = phase
        self.release.clear()
        self._parked.clear()
        self.dropped.clear()

    def label(self, value: Any) -> str:
        text = json.dumps(value)
        return next((word for word in (TURN, BESIDE) if word in text), "")

    def park(self, label: str, connection: socket.socket) -> None:
        """Hold the request until its release, or until its client drops the connection."""
        self._parked.add(label)
        end = time.monotonic() + _PARK_S
        while time.monotonic() < end and not self.release.wait(_PEEK_S):
            if _is_dropped(connection):
                self.dropped.add(label)
                return

    def note_parked(self, label: str) -> None:
        self._parked.add(label)

    def refuses(self, label: str) -> bool:
        """Whether this is the first send of *label*, which the engine finds too long."""
        self._refused[label] += 1
        return self.phase is Phase.REFUSED and self._refused[label] == 1

    def is_parked(self, label: str) -> bool:
        if self.phase is Phase.ENGINE:
            return label in self.calls
        if self.phase is Phase.COUNT and label == BESIDE:
            # A turn that names its model holds the model through its count, so this one waits.
            return label in self.calls
        return label in self._parked

    def note_failure(self, label: str, error: BaseException) -> None:
        """Keep a provider error: a surface shows it as the reason of a failed turn."""
        if isinstance(error, ProviderError):
            self.failures.append((label, str(error)))

    def sends_after(self, label: str, at: float) -> int:
        return sum(1 for who, when in self.sends if who == label and when > at)


def _chunk(text: str) -> bytes:
    data = text.encode()
    return f"{len(data):x}\r\n".encode() + data + b"\r\n"


def _frame(delta: dict[str, Any], finish: str | None = None) -> bytes:
    return _chunk(
        f"data: {json.dumps({'choices': [{'delta': delta, 'finish_reason': finish}]})}\n\n"
    )


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: _Server

    def log_message(self, *_args: object) -> None:
        pass

    def do_GET(self) -> None:
        self.send_error(404)

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        rig = self.server.rig
        label = rig.label(body)
        if self.path.endswith(("/apply-template", "/tokenize")):
            self._count(rig, label, body)
        elif self.path.endswith("/chat/completions"):
            self._chat(rig, label, bool(body.get("stream")))
        else:
            self.send_error(404)

    def _count(self, rig: Rig, label: str, body: dict[str, Any]) -> None:
        tokenizes = self.path.endswith("/tokenize")
        if rig.phase is (Phase.HISTORY if tokenizes else Phase.COUNT):
            rig.park(label, self.connection)
        if tokenizes:
            self._json(200, {"tokens": [0] * 50})
        else:
            self._json(200, {"prompt": json.dumps(body["messages"])})

    def _chat(self, rig: Rig, label: str, stream: bool) -> None:
        rig.sends.append((label, time.monotonic()))
        if rig.phase is Phase.CRASHED and not rig.release.is_set():
            self._json(502, {"error": "bad gateway"})
            rig.note_parked(label)
            return
        if rig.refuses(label):
            error = {"code": 400, "message": "too long", "type": "exceed_context_size_error"}
            self._json(400, {"error": {**error, "message": "exceeds the available context size"}})
            return
        if rig.phase is Phase.FIRST_WORD:
            rig.park(label, self.connection)
        if stream:
            self._stream(rig, label)
        else:
            message = {"message": {"content": ANSWER}, "finish_reason": "stop"}
            self._json(200, {"choices": [message]})

    def _json(self, status: int, body: dict[str, Any]) -> None:
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _stream(self, rig: Rig, label: str) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        self.wfile.write(_frame({"content": "first"}))
        self.wfile.flush()
        if rig.phase is Phase.TOKENS:
            rig.park(label, self.connection)
        self.wfile.write(_frame({"content": " last"}) + _frame({}, "stop"))
        self.wfile.write(_chunk("data: [DONE]\n\n"))
        self.wfile.write(b"0\r\n\r\n")


class _Server(QuietHTTPServer):
    rig: Rig


class _WatchedStream:
    """A chat stream that notes when it ends, fails or closes."""

    def __init__(
        self,
        stream: Any,
        done: Callable[[], None],
        failed: Callable[[BaseException], None],
    ) -> None:
        self._stream = stream
        self._done = done
        self._failed = failed

    def __iter__(self) -> _WatchedStream:
        return self

    def __next__(self) -> Any:
        try:
            return next(self._stream)
        except BaseException as exc:
            self._failed(exc)
            self._done()
            raise

    def close(self) -> None:
        self._stream.close()
        self._done()


class WatchedProvider(OneEngineProvider):
    """The fleet provider with one chat client on the rig's engine; it notes each call's end."""

    def __init__(self, rig: Rig, url: str) -> None:
        super().__init__(url)
        self.rig = rig
        client = LlamaServerClient(
            url,
            "m",
            chat_ctx=CTX,
            lift_reasoning=True,
            profile=LLAMA.request_profile(WorkerRole.CHAT),
            count_gate=ChatCountGate(lambda: True),
        )
        client._needs_alternation = False
        self.client = client
        self._clients = {WorkerRole.CHAT: [client]}
        if rig.phase is Phase.ENGINE:
            self._clients = {}
            self._reload_owed = {WorkerRole.CHAT}

    def engine_comes(self) -> None:
        """Give the chat role its client, as the end of a reload does."""
        with self._lock:
            self._clients = {WorkerRole.CHAT: [self.client]}
            self._reload_owed = set()
            self._reload_done.notify_all()

    def chat(self, messages: Any, **kwargs: Any) -> Any:  # type: ignore[override]
        label = self.rig.label(messages)

        def done() -> None:
            self.rig.ended.setdefault(label, time.monotonic())

        def failed(error: BaseException) -> None:
            self.rig.note_failure(label, error)

        self.rig.calls.append(label)
        try:
            answer = super().chat(messages, **kwargs)
        except BaseException as exc:
            failed(exc)
            done()
            raise
        if kwargs.get("stream"):
            return _WatchedStream(answer, done, failed)
        done()
        return answer

    def _cut_refused(self, sent: Any, *args: Any, **kwargs: Any) -> Any:
        shorter = super()._cut_refused(sent, *args, **kwargs)
        if self.rig.phase is Phase.REFUSED:
            self.rig.note_parked(self.rig.label(sent))
            self.rig.stopped.wait(_PARK_S)
        return shorter


@contextlib.contextmanager
def engine(rig: Rig) -> Iterator[str]:
    """The loopback engine of *rig*; its port and its parked requests end with the block."""
    server = _Server(("127.0.0.1", 0), _Handler)
    server.rig = rig
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        rig.release.set()
        rig.stopped.set()
        server.shutdown()
        server.server_close()
        thread.join(10)


def question(word: str, phase: Phase) -> str:
    """A question that holds *word*; long enough to be counted in the count phase."""
    return f"Where are the {word}? " + (_LONG_TEXT if phase in (Phase.COUNT, Phase.HISTORY) else "")


ONE_SHOT = {"mcp-ask", "api-chat", "api-ask", "completions", "messages"}
"""Surfaces that ask the engine for the whole answer at once, so no token streams."""
NO_HISTORY = {"mcp-ask", "api-ask", "api-ask-stream"}
"""Surfaces with one question and nothing to drop, so a refused prompt is not sent again."""


def openers_gone() -> bool:
    """Whether no thread that opens a stoppable request still runs, so none can send."""
    return all(thread.name != OPENER for thread in threading.enumerate())


class Beside:
    """A second request, sent straight to the provider on a thread of its own."""

    def __init__(self, provider: WatchedProvider) -> None:
        self._provider = provider
        self.outcome = ""
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        messages = [
            *HISTORY,
            {"role": "user", "content": question(BESIDE, self._provider.rig.phase)},
        ]
        try:
            stream = self._provider.chat(messages, stream=True, options={"num_predict": 64})
            self.outcome = "".join(item for item in stream if isinstance(item, str))
        except Exception as exc:
            self.outcome = f"{type(exc).__name__}: {exc}"

    async def ended(self) -> str:
        await asyncio.to_thread(self._thread.join, 30)
        return self.outcome or "never ended"


def use_chat_only() -> None:
    """A chat-only library, so a turn is one chat request."""
    cfg.chat_mode = "chat"
    cfg.chat_model = MODEL
    cfg.sessions_enabled = False
    cfg.memory_enabled = False

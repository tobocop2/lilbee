"""Requests to the engines on this computer never go through a proxy."""

from __future__ import annotations

import asyncio
import subprocess
import sys
import threading
from collections.abc import Iterator
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import httpx
import pytest

from lilbee.cli.launchers import server as launcher
from lilbee.cli.launchers.warm_render import render_warm
from lilbee.providers.base import WorkerRole
from lilbee.providers.fleet.client import LlamaServerClient, _fetch_log_tail
from lilbee.providers.fleet.engines import canary_serve
from lilbee.providers.fleet.engines.llama import LLAMA

_DEAD_PROXY = "http://127.0.0.1:1"
_PROXY_VARS = ("http_proxy", "https_proxy", "all_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY")
_REPLY = b'{"ok": true}'
_HEALTH_CHECK = (
    "import sys; from lilbee.providers.fleet.launch_gate import engine_is_healthy; "
    "sys.exit(not engine_is_healthy(int(sys.argv[1]), '/health'))"
)


@dataclass
class _Engine:
    url: str
    port: int
    paths: list[str] = field(default_factory=list)


@pytest.fixture
def engine(monkeypatch: pytest.MonkeyPatch) -> Iterator[_Engine]:
    """A loopback server, with every proxy variable set to a closed port."""
    paths: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        def _reply(self) -> None:
            paths.append(self.path)
            self.rfile.read(int(self.headers.get("content-length") or 0))
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(_REPLY)))
            self.end_headers()
            self.wfile.write(_REPLY)

        def do_GET(self) -> None:
            self._reply()

        def do_POST(self) -> None:
            self._reply()

        def log_message(self, format: str, *args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    for name in _PROXY_VARS:
        monkeypatch.setenv(name, _DEAD_PROXY)
    for name in ("no_proxy", "NO_PROXY"):
        monkeypatch.delenv(name, raising=False)
    port = server.server_address[1]
    url = f"http://127.0.0.1:{port}"
    # Control: a client that reads the environment cannot reach the server.
    with pytest.raises(httpx.ConnectError):
        httpx.get(url, timeout=5)
    yield _Engine(url=url, port=port, paths=paths)
    server.shutdown()
    server.server_close()
    thread.join()


def test_an_abortable_engine_request_skips_the_proxy(engine: _Engine) -> None:
    client = LlamaServerClient(engine.url, "m", profile=LLAMA.request_profile(WorkerRole.CHAT))

    async def get() -> int:
        async with client._async_http() as http:
            return (await http.get("/health")).status_code

    try:
        assert asyncio.run(get()) == 200
    finally:
        client.close()
    assert engine.paths == ["/health"]


def test_the_engine_log_read_skips_the_proxy(engine: _Engine) -> None:
    assert _fetch_log_tail(f"{engine.url}/logs/stream/m", {}) == _REPLY.decode()


def test_the_canary_health_wait_skips_the_proxy(
    engine: _Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(canary_serve, "_READY_TIMEOUT_S", 2.0)
    proc = SimpleNamespace(poll=lambda: None)

    canary_serve._wait_ready(proc, engine.url)  # type: ignore[arg-type]

    assert engine.paths == ["/health"]


def test_a_canary_request_skips_the_proxy(engine: _Engine) -> None:
    server = canary_serve._Server(engine.url, "test-key")
    assert canary_serve._post(server, "/v1/embeddings", {}) == {"ok": True}


def test_the_server_health_check_skips_the_proxy(
    engine: _Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(launcher, "_session_token", lambda: "token")

    assert launcher._probe_health(engine.port) == {"ok": True}


def test_the_warm_stream_skips_the_proxy(engine: _Engine) -> None:
    # False: the stream opened and ended with no ready event. None would mean it never opened.
    assert render_warm(engine.url, 5.0) is False
    assert engine.paths == ["/api/warm/stream"]


def test_the_launch_gate_health_check_skips_the_proxy(engine: _Engine) -> None:
    # A new process imports the module, and builds what it builds at import, with the proxy set.
    done = subprocess.run(
        [sys.executable, "-c", _HEALTH_CHECK, str(engine.port)], timeout=60, check=False
    )

    assert done.returncode == 0
    assert engine.paths == ["/health"]

"""Requests to a model server on this computer never go through a proxy."""

from __future__ import annotations

import contextlib
import json
import os
import ssl
import sys
import threading
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import typer

from lilbee.cli.launchers import launcher as launcher_mod
from lilbee.core.config import cfg
from lilbee.modelhub.model_manager import classify_remote_models, discovery
from lilbee.providers.backends.liter_llm import client as provider_client
from lilbee.providers.backends.liter_llm.backend import LiterLlmBackend
from lilbee.providers.base import ProviderError
from lilbee.providers.local_servers import LM_STUDIO, OLLAMA, LocalServerSpec
from lilbee.providers.model_ref import parse_model_ref
from lilbee.providers.sdk_backend import CompletionRequest, EmbeddingRequest
from tests._self_signed import self_signed_context

pytestmark = pytest.mark.real_discovery_http

_PROXY_VARS = ("http_proxy", "https_proxy", "all_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY")
_LISTING = {
    "models": [{"name": "qwen3:8b", "details": {"family": "qwen3"}}],
    "data": [{"id": "qwen3-8b"}],
    "parameters": "temperature 0.7",
    "capabilities": ["completion"],
}
_LAN_URL = "http://model-server.invalid:11434"


@dataclass
class _Net:
    url: str
    seen: list[str] = field(default_factory=list)
    proxied: list[str] = field(default_factory=list)


def _serve(
    record: list[str], status: int, tls: ssl.SSLContext | None = None
) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def _reply(self) -> None:
            record.append(self.path)
            self.rfile.read(int(self.headers.get("content-length") or 0))
            body = json.dumps(_LISTING).encode()
            self.send_response(status)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            self._reply()

        def do_POST(self) -> None:
            self._reply()

        def log_message(self, format: str, *args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    if tls is not None:
        server.socket = tls.wrap_socket(server.socket, server_side=True)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


@pytest.fixture
def net(monkeypatch: pytest.MonkeyPatch) -> Iterator[_Net]:
    """A loopback model server, with every proxy variable set to a proxy that records."""
    seen: list[str] = []
    proxied: list[str] = []
    server = _serve(seen, 200)
    proxy = _serve(proxied, 502)
    for name in _PROXY_VARS:
        monkeypatch.setenv(name, f"http://127.0.0.1:{proxy.server_address[1]}")
    for name in ("no_proxy", "NO_PROXY"):
        monkeypatch.delenv(name, raising=False)
    discovery._discovery_client.cache_clear()
    # A request client reads the proxy variables when it is built.
    provider_client._client.cache_clear()
    url = f"http://127.0.0.1:{server.server_address[1]}"
    monkeypatch.setattr(cfg, "ollama_base_url", url)
    yield _Net(url=url, seen=seen, proxied=proxied)
    discovery._discovery_client.cache_clear()
    provider_client._client.cache_clear()
    for each in (server, proxy):
        each.shutdown()
        each.server_close()


@pytest.mark.parametrize("spec", [OLLAMA, LM_STUDIO], ids=lambda spec: spec.key)
def test_the_model_listing_skips_the_proxy(net: _Net, spec: LocalServerSpec) -> None:
    assert classify_remote_models(net.url, spec)
    assert (len(net.seen), net.proxied) == (1, [])


def test_the_adapter_requests_skip_the_proxy(net: _Net) -> None:
    assert LiterLlmBackend._list_ollama_models(net.url) == ["qwen3:8b"]
    assert LiterLlmBackend._list_openai_models(net.url, "") == ["qwen3-8b"]
    # The metadata read is for Ollama only, which the address names.
    assert LiterLlmBackend().show_model("qwen3:8b", base_url=f"{net.url}/ollama")
    assert net.seen == ["/api/tags", "/v1/models", "/ollama/api/show"]
    assert net.proxied == []


def test_a_server_elsewhere_still_uses_the_proxy(net: _Net) -> None:
    assert classify_remote_models(_LAN_URL, OLLAMA) == []
    assert net.proxied == [f"{_LAN_URL}/api/tags"]


def test_the_adapter_sends_a_server_elsewhere_through_the_proxy(net: _Net) -> None:
    with pytest.raises(ProviderError, match="Cannot list models"):
        LiterLlmBackend._list_ollama_models(_LAN_URL)
    assert LiterLlmBackend._list_openai_models(_LAN_URL, "") == []
    assert LiterLlmBackend().show_model("qwen3:8b", base_url=f"{_LAN_URL}/ollama") is None
    assert net.proxied == [
        f"{_LAN_URL}/api/tags",
        f"{_LAN_URL}/v1/models",
        f"{_LAN_URL}/ollama/api/show",
    ]


def test_a_server_here_with_a_private_certificate_is_reached(
    net: _Net, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen: list[str] = []
    server = _serve(seen, 200, self_signed_context(tmp_path))
    monkeypatch.setenv("SSL_CERT_FILE", str(tmp_path / "cert.pem"))
    url = f"https://127.0.0.1:{server.server_address[1]}"
    try:
        assert classify_remote_models(url, OLLAMA)
        assert LiterLlmBackend._list_ollama_models(url) == ["qwen3:8b"]
        assert LiterLlmBackend._list_openai_models(url, "") == ["qwen3-8b"]
        assert LiterLlmBackend().show_model("qwen3:8b", base_url=f"{url}/ollama")
    finally:
        server.shutdown()
        server.server_close()
    assert seen == ["/api/tags", "/api/tags", "/v1/models", "/ollama/api/show"]
    assert net.proxied == []


def _refused_listing(url: str) -> list[str]:
    with pytest.raises(ProviderError, match="Cannot list models"):
        LiterLlmBackend._list_ollama_models(url)
    return []


@pytest.mark.parametrize(
    "ask",
    [
        lambda url: classify_remote_models(url, OLLAMA),
        _refused_listing,
        lambda url: LiterLlmBackend._list_openai_models(url, ""),
        lambda url: LiterLlmBackend().show_model("qwen3:8b", base_url=f"{url}/ollama"),
    ],
    ids=["listing", "adapter-ollama", "adapter-openai", "adapter-details"],
)
def test_a_server_with_an_unknown_certificate_gets_no_request(
    net: _Net,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    ask: Callable[[str], object],
) -> None:
    for name in ("SSL_CERT_FILE", "SSL_CERT_DIR"):
        monkeypatch.delenv(name, raising=False)
    seen: list[str] = []
    server = _serve(seen, 200, self_signed_context(tmp_path))
    try:
        assert not ask(f"https://127.0.0.1:{server.server_address[1]}")
    finally:
        server.shutdown()
        server.server_close()
    assert (seen, net.proxied) == ([], [])


def _chat(spec: LocalServerSpec, url: str) -> None:
    LiterLlmBackend().complete(
        CompletionRequest(
            ref=parse_model_ref(f"{spec.key}/m"),
            messages=[{"role": "user", "content": "hi"}],
            api_base=url,
        )
    )


def _embed(spec: LocalServerSpec, url: str) -> None:
    LiterLlmBackend().embed(
        EmbeddingRequest(ref=parse_model_ref(f"{spec.key}/m"), inputs=["hi"], api_base=url)
    )


_SPECS = pytest.mark.parametrize("spec", [OLLAMA, LM_STUDIO], ids=lambda spec: spec.key)
_CALLS = pytest.mark.parametrize("call", [_chat, _embed], ids=["chat", "embed"])


@_SPECS
@_CALLS
@pytest.mark.parametrize("host", ["localhost", "127.0.0.1", "0.0.0.0"])
def test_chat_and_embeddings_for_a_server_here_skip_the_proxy(
    net: _Net, spec: LocalServerSpec, call: Callable[[LocalServerSpec, str], None], host: str
) -> None:
    # The recording server answers with a body that is no completion.
    with contextlib.suppress(ProviderError):
        call(spec, net.url.replace("127.0.0.1", host))
    assert (len(net.seen), net.proxied) == (1, [])


@_SPECS
@_CALLS
def test_chat_and_embeddings_for_a_server_elsewhere_use_the_proxy(
    net: _Net, spec: LocalServerSpec, call: Callable[[LocalServerSpec, str], None]
) -> None:
    with pytest.raises(ProviderError):
        call(spec, _LAN_URL)
    assert len(net.proxied) == 1 and net.proxied[0].startswith(_LAN_URL)


class _Agent:
    """A launched client that asks the loopback server with the environment it gets."""

    name = "agent"
    install_hint = ""

    def __init__(self, url: str) -> None:
        self._url = url

    def find_binary(self) -> str:
        return sys.executable

    def prepare(self, **_kwargs: object) -> tuple[list[str], dict[str, str]]:
        program = f"import urllib.request; urllib.request.urlopen('{self._url}/agent', timeout=20)"
        return ["-I", "-c", program], dict(os.environ)


def test_a_launched_agent_reaches_the_server_without_the_proxy(
    net: _Net, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        launcher_mod, "ensure_server_running", lambda **_k: (("token", 1), MagicMock())
    )
    monkeypatch.setattr(launcher_mod, "stop_spawned_server", lambda _spawned: None)
    monkeypatch.setattr(launcher_mod, "installed_chat_model_refs", lambda: [])
    monkeypatch.setattr(cfg, "chat_n_ctx_target", cfg.chat_n_ctx_target)
    monkeypatch.setattr(cfg, "worker_pool_eager_start", cfg.worker_pool_eager_start)

    with pytest.raises(typer.Exit) as done:
        launcher_mod.run_launcher(_Agent(net.url))

    assert done.value.exit_code == 0
    assert (net.seen, net.proxied) == (["/agent"], [])
    assert "no_proxy" not in os.environ and "NO_PROXY" not in os.environ


@pytest.mark.parametrize(
    ("env", "expected"),
    [
        ({}, "127.0.0.1"),
        ({"no_proxy": "corp.example"}, "corp.example,127.0.0.1"),
        ({"NO_PROXY": "a,b"}, "a,b,127.0.0.1"),
        ({"no_proxy": "a,*"}, "a,*,127.0.0.1"),
    ],
)
def test_the_child_keeps_its_own_no_proxy_entries(env: dict[str, str], expected: str) -> None:
    child = launcher_mod._bypass_proxy_for_loopback(env)
    assert (child["no_proxy"], child["NO_PROXY"]) == (expected, expected)


@pytest.mark.parametrize("value", ["*", "127.0.0.1,corp.example"])
def test_a_list_that_already_covers_loopback_stays(value: str) -> None:
    child = launcher_mod._bypass_proxy_for_loopback({"no_proxy": value})
    assert (child["no_proxy"], child["NO_PROXY"]) == (value, value)


def test_two_different_lists_each_keep_their_entries() -> None:
    child = launcher_mod._bypass_proxy_for_loopback({"no_proxy": "low", "NO_PROXY": "up"})
    assert (child["no_proxy"], child["NO_PROXY"]) == ("low,127.0.0.1", "up,127.0.0.1")

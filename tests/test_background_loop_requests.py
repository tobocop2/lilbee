"""The TUI's coroutines on the background loop, with an engine that gets real requests."""

from __future__ import annotations

import base64
import contextlib
import json
import struct
import threading
from collections.abc import Iterator
from dataclasses import replace
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from typing import Any

import pytest

from lilbee.app.dataset import import_from_path
from lilbee.app.services import set_services
from lilbee.core.config import cfg
from lilbee.data.ingest import sync
from lilbee.providers.backends.liter_llm.backend import LiterLlmBackend
from lilbee.providers.fleet.client import LlamaServerClient
from lilbee.providers.fleet.engines import LLAMA
from lilbee.providers.fleet.engines.base import EngineAdapter
from lilbee.providers.fleet.engines.tei import TEI
from lilbee.providers.fleet.launch import InstanceLaunch
from lilbee.providers.fleet.provider import FleetProvider
from lilbee.providers.fleet.swap_manager import SwapGroup
from lilbee.providers.local_servers import LocalServerSpec
from lilbee.providers.roles import WorkerRole
from lilbee.providers.sdk_llm_provider import SdkLLMProvider
from lilbee.retrieval.embedder import Embedder
from lilbee.runtime import asyncio_loop
from tests import _fake_sdk as fakes
from tests._ingesting_services import ingesting_services
from tests._quiet_http_server import QuietHTTPServer
from tests.test_fleet_provider import _FakeSwap

_MODEL = "acme/garden-embed-GGUF/garden-embed.gguf"
_WINDOW = 8192
_VECTOR = base64.b64encode(struct.pack("<768f", *[0.1] * 768)).decode()


class _Handler(BaseHTTPRequestHandler):
    """Counts tokens, reports its window and embeds, as llama-server and TEI do."""

    protocol_version = "HTTP/1.1"
    server: _Engine

    def log_message(self, *_args: object) -> None:
        pass

    def do_GET(self) -> None:
        self._answer({"max_input_length": _WINDOW})

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        if self.path.endswith("/embeddings"):
            texts = body["input"]
            vectors = [{"index": i, "embedding": _VECTOR} for i in range(len(texts))]
            self._answer({"data": vectors})
        elif "inputs" in body:
            self._answer([[{"id": 0}] * len(text.split()) for text in body["inputs"]])
        else:
            self._answer({"tokens": [0] * len(body["content"].split())})

    def _answer(self, body: Any) -> None:
        self.server.asked.append(self.path)
        data = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


class _Engine(QuietHTTPServer):
    """A loopback embedding engine that keeps the path of each request."""

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _Handler)
        self.asked: list[str] = []

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}"


class _EmbedProvider(FleetProvider):
    """The fleet provider with one embed client on the loopback engine."""

    def __init__(self, url: str, engine: EngineAdapter) -> None:
        super().__init__()
        group = SwapGroup(WorkerRole.EMBED.value)
        self._role_group = {WorkerRole.EMBED: group}
        self._swaps = {group: _FakeSwap()}
        self._launches = {
            group: (
                InstanceLaunch(role=WorkerRole.EMBED, argv=["engine"], env_overrides={}, model="m"),
            )
        }
        profile = engine.request_profile(WorkerRole.EMBED)
        self._clients = {WorkerRole.EMBED: [LlamaServerClient(url, "m", profile=profile)]}

    def list_models(self, *, server: LocalServerSpec | None = None) -> list[str]:
        return [_MODEL]


@contextlib.contextmanager
def embedding_library(adapter: EngineAdapter, root: Path) -> Iterator[tuple[_Engine, dict]]:
    """A library whose embedder is a loopback engine of *adapter*; gives it and the source table."""
    snapshot = cfg.model_copy()
    server = _Engine()
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    cfg.data_root = root
    cfg.data_dir = root / "data"
    cfg.lancedb_dir = root / "data" / "lancedb"
    cfg.documents_dir = root / "documents"
    cfg.documents_dir.mkdir()
    cfg.linked_roots = {}
    cfg.embedding_model = _MODEL
    cfg.embedding_dim = 768
    cfg.concept_graph = False
    provider = _EmbedProvider(server.url, adapter)
    services, sources = ingesting_services()
    services.store.assert_embedding_compatible = lambda: None
    set_services(replace(services, provider=provider, embedder=Embedder(cfg, provider)))
    try:
        yield server, sources
    finally:
        set_services(None)
        server.shutdown()
        server.server_close()
        thread.join(10)
        for name in type(snapshot).model_fields:
            setattr(cfg, name, getattr(snapshot, name))


@pytest.fixture(autouse=True)
def fresh_loops() -> Iterator[None]:
    asyncio_loop.shutdown()
    yield
    asyncio_loop.shutdown()


@pytest.fixture(params=[LLAMA, TEI], ids=["llama-server", "own-window"])
def library(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[tuple[_Engine, dict]]:
    with embedding_library(request.param, tmp_path) as made:
        yield made


def write_documents() -> set[str]:
    """Put two web pages and one text file in the library; returns their names."""
    for number in range(2):
        text = f"<h1>Bed {number}</h1><p>" + f"Tomatoes of bed {number} need sun. " * 30 + "</p>"
        (cfg.documents_dir / f"bed{number}.html").write_text(text, encoding="utf-8")
    (cfg.documents_dir / "water.txt").write_text(
        "Water the beds each morning. " * 30, encoding="utf-8"
    )
    return {"bed0.html", "bed1.html", "water.txt"}


def test_a_sync_on_the_background_loop_indexes_each_file(library: tuple[_Engine, dict]) -> None:
    server, sources = library
    names = write_documents()
    result = asyncio_loop.run(sync(quiet=True))
    assert (set(result.added), list(result.failed)) == (names, [])
    assert set(sources) == names
    assert any(path.endswith("/tokenize") for path in server.asked)


def test_a_batched_sync_on_the_background_loop_indexes_each_file(
    library: tuple[_Engine, dict], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cfg, "batch_extraction", True)
    names = write_documents()
    result = asyncio_loop.run(sync(quiet=True))
    assert (set(result.added), list(result.failed)) == (names, [])


def test_an_import_on_the_background_loop_embeds_each_page(
    library: tuple[_Engine, dict], tmp_path: Path
) -> None:
    server, sources = library
    rows = tmp_path / "beds.jsonl"
    row = {"source": "beds.txt", "page": 1, "text": "Water the beds. " * 30, "content_type": "text"}
    rows.write_text(json.dumps(row) + "\n", encoding="utf-8")
    asyncio_loop.run(import_from_path(rows, ""))
    assert set(sources) == {"beds.txt"}
    assert any(path.endswith("/embeddings") for path in server.asked)


def test_a_remote_request_made_on_the_background_loop_is_answered() -> None:
    sdk = fakes.FakeSdk(chat_result=fakes.text_response("By the window."))

    async def ask() -> object:
        provider = SdkLLMProvider(LiterLlmBackend())
        return provider.chat([{"role": "user", "content": "Where?"}], model="ollama/qwen3:0.6b")

    with fakes.installed(sdk):
        answer = asyncio_loop.run(ask())
    assert "By the window." in str(answer)

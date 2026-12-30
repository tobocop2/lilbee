"""Showing a model says whether its holder has it, on every surface."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import httpx
import pytest
from typer.testing import CliRunner

from lilbee.app.services import set_services
from lilbee.catalog.models import CatalogModel
from lilbee.catalog.types import ModelTask
from lilbee.cli.app import app
from lilbee.core.config import cfg
from lilbee.mcp_server import model_show
from lilbee.modelhub.model_manager import discovery
from lilbee.modelhub.model_manager.core import ModelManager
from lilbee.providers.local_servers import OLLAMA
from lilbee.server.handlers import models as handlers
from tests._clock import CLOCK_TICK_S
from tests.conftest import make_hf_client, make_mock_services

pytestmark = pytest.mark.real_discovery_http

_PRESENT = "present:latest"


@pytest.fixture
def server_url() -> Iterator[str]:
    """A loopback server that lists one model, as Ollama and LM Studio do."""

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            row = {"name": _PRESENT, "details": {"parameter_size": "7B"}}
            body = json.dumps({"models": [row], "data": [{"id": "present"}]}).encode()
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def _set(monkeypatch: pytest.MonkeyPatch, setting: str, value: str) -> None:
    """Set *setting* where the CLI, which reads the settings again, finds it too."""
    monkeypatch.setattr(cfg, setting, value)
    monkeypatch.setenv(f"LILBEE_{setting.upper()}", value)


@pytest.fixture(autouse=True)
def services(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> Iterator[None]:
    """The real model manager over an empty models folder, with no hosted key."""
    monkeypatch.setattr(cfg, "models_dir", tmp_path / "models")
    _set(monkeypatch, "openai_api_key", "")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    discovery._discovery_client.cache_clear()
    fake = make_mock_services(
        model_manager=ModelManager(cfg.models_dir, cfg, hf_client=make_hf_client())
    )
    fake.provider.show_model.return_value = None
    set_services(fake)
    yield
    set_services(None)


async def _installed_on_every_surface(ref: str) -> list[object]:
    """The installed state of *ref* from the CLI, the API and the MCP tool."""
    cli = CliRunner().invoke(app, ["--json", "model", "show", ref])
    assert cli.exit_code == 0, cli.output
    api = await handlers.models_show(ref)
    assert api.facts is not None
    tool = model_show(ref)
    assert tool["installed"] == tool["facts"]["installed"]
    return [json.loads(cli.output)["installed"], api.facts.installed, tool["installed"]]


@pytest.mark.parametrize(
    ("setting", "ref", "expected"),
    [
        ("ollama_base_url", "ollama/present:latest", True),
        ("ollama_base_url", "ollama/present", True),
        ("ollama_base_url", "ollama/absent:latest", False),
        # Ollama matches a name in any letter case; LM Studio is matched as written.
        ("ollama_base_url", "ollama/Present:LATEST", True),
        ("lm_studio_base_url", "lm_studio/Present", False),
        ("lm_studio_base_url", "lm_studio/present", True),
        # A bare name has no server prefix to ask by.
        ("ollama_base_url", _PRESENT, True),
        ("lm_studio_base_url", "lm_studio/absent", False),
    ],
)
async def test_a_server_model_is_installed_when_the_server_lists_it(
    monkeypatch: pytest.MonkeyPatch, server_url: str, setting: str, ref: str, expected: bool
) -> None:
    _set(monkeypatch, setting, server_url)
    assert await _installed_on_every_surface(ref) == [expected] * 3


@pytest.mark.parametrize("ref", ["ollama/absent:latest", "lm_studio/absent"])
async def test_a_server_that_cannot_be_asked_leaves_the_state_unknown(
    monkeypatch: pytest.MonkeyPatch, ref: str
) -> None:
    _set(monkeypatch, "ollama_base_url", "http://127.0.0.1:1")
    _set(monkeypatch, "lm_studio_base_url", "http://127.0.0.1:1/v1")
    assert await _installed_on_every_surface(ref) == [None] * 3


async def test_the_row_the_server_lists_fills_the_details(
    monkeypatch: pytest.MonkeyPatch, server_url: str
) -> None:
    _set(monkeypatch, "ollama_base_url", server_url)
    facts = (await handlers.models_show(f"ollama/{_PRESENT}")).facts
    assert facts is not None
    assert (facts.name, facts.parameters) == (_PRESENT, "7B")


async def test_a_catalog_model_in_no_source_is_not_installed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    listed = CatalogModel(
        hf_repo="org/model-GGUF",
        gguf_filename="model-Q4_K_M.gguf",
        size_gb=1.0,
        min_ram_gb=1.0,
        description="",
        featured=True,
        downloads=0,
        task=ModelTask.CHAT,
    )
    monkeypatch.setattr("lilbee.catalog.find_pick", lambda _ref, *, hf_client: listed)
    assert await _installed_on_every_surface(listed.hf_repo) == [False] * 3


@pytest.fixture
def silent_server_url() -> Iterator[str]:
    """A loopback server that accepts a request and never answers it."""
    release = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            release.wait()

        def log_message(self, format: str, *args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    release.set()
    server.shutdown()
    server.server_close()


@pytest.mark.parametrize(
    ("setting", "ref"),
    [("ollama_base_url", "ollama/present"), ("lm_studio_base_url", "lm_studio/present")],
)
def test_details_give_up_on_a_server_that_does_not_answer(
    monkeypatch: pytest.MonkeyPatch, silent_server_url: str, setting: str, ref: str
) -> None:
    _set(monkeypatch, setting, silent_server_url)
    shown: list[object] = []
    asked = threading.Thread(target=lambda: shown.append(model_show(ref)["installed"]), daemon=True)
    started = time.monotonic()
    asked.start()
    # Longer than the two seconds a server gets, far shorter than no limit at all.
    asked.join(timeout=20)
    assert shown == [None]
    assert time.monotonic() - started >= 2.0 - CLOCK_TICK_S


def test_the_wait_a_caller_sets_reaches_the_server_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    waits: list[float] = []

    def refuse(url: str, *, timeout: float, headers: dict[str, str] | None = None) -> None:
        waits.append(timeout)
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(discovery, "_http_get", refuse)
    _set(monkeypatch, "ollama_base_url", "http://127.0.0.1:1")
    _set(monkeypatch, "lm_studio_base_url", "http://127.0.0.1:1/v1")
    model_show("ollama/present")
    model_show("lm_studio/present")
    assert set(waits) == {2.0}
    waits.clear()
    discovery.classify_remote_models("http://127.0.0.1:1", OLLAMA, timeout=1.5)
    assert waits == [1.5]


async def test_a_hosted_model_without_a_key_is_unknown() -> None:
    assert await _installed_on_every_surface("openai/gpt-4o") == [None] * 3


async def test_a_hosted_model_with_a_key_is_installed(monkeypatch: pytest.MonkeyPatch) -> None:
    _set(monkeypatch, "openai_api_key", "sk-test")
    assert await _installed_on_every_surface("openai/gpt-4o") == [True] * 3


@pytest.mark.parametrize(("key", "shown"), [("", "unknown"), ("sk-test", "True")])
def test_the_text_output_prints_the_state(
    monkeypatch: pytest.MonkeyPatch, key: str, shown: str
) -> None:
    _set(monkeypatch, "openai_api_key", key)
    result = CliRunner().invoke(app, ["model", "show", "openai/gpt-4o"])
    assert f"installed:    {shown}" in result.output

"""The catalog listing and the self-check download follow the Hub address setting."""

from __future__ import annotations

import http.server
import json
import logging
import tempfile
import threading
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest
from huggingface_hub import constants

from conftest import make_hf_client
from lilbee.catalog import header_probe, hf_client
from lilbee.catalog.header_probe import BAD_HUB_ADDRESS
from lilbee.cli.commands import setup
from lilbee.core.config import cfg

_TOKEN = "hf_invented_mirror_token"
_LISTED = [{"id": "acme/tiny-GGUF", "siblings": [{"rfilename": "tiny-Q4_K_M.gguf"}]}]
_WEIGHTS = b"GGUF-bytes"
_BAD_ADDRESSES = ["http://xn--", "http://localhost:abc", "mirror.example.com", "ftp://host"]


class _Mirror(http.server.BaseHTTPRequestHandler):
    seen: list[tuple[str, str | None]]

    def log_message(self, *args: object) -> None:
        pass

    def do_GET(self) -> None:
        self.seen.append((self.path.split("?")[0], self.headers.get("Authorization")))
        body = json.dumps(_LISTED).encode() if self.path.startswith("/api/") else _WEIGHTS
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def _point_hub_at(monkeypatch: pytest.MonkeyPatch, address: str) -> None:
    """Set the address as the Hub library holds it after it reads HF_ENDPOINT."""
    monkeypatch.setattr(constants, "ENDPOINT", address)
    monkeypatch.setattr(
        constants,
        "HUGGINGFACE_CO_URL_TEMPLATE",
        address + "/{repo_id}/resolve/{revision}/{filename}",
    )


@pytest.fixture
def mirror(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[tuple[str, str | None]]]:
    """A loopback mirror the Hub library points at; yields (path, Authorization) pairs."""
    seen: list[tuple[str, str | None]] = []
    handler = type("Handler", (_Mirror,), {"seen": seen})
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("HF_TOKEN", _TOKEN)
    monkeypatch.delenv("LILBEE_HF_TOKEN", raising=False)
    _point_hub_at(monkeypatch, f"http://127.0.0.1:{server.server_port}")
    yield seen
    server.shutdown()
    server.server_close()


@pytest.mark.real_hf_client
def test_the_listing_reads_the_mirror_and_sends_the_token_there(
    mirror: list[tuple[str, str | None]],
) -> None:
    page = make_hf_client(cfg).fetch_models()

    assert [m.hf_repo for m in page.models] == ["acme/tiny-GGUF"]
    assert mirror == [("/api/models", f"Bearer {_TOKEN}")]


def test_the_self_check_downloads_from_the_mirror_without_a_token(
    mirror: list[tuple[str, str | None]], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))

    path = setup._download_self_check_model("acme/tiny-GGUF", "tiny.gguf")

    assert path.read_bytes() == _WEIGHTS
    assert mirror == [("/acme/tiny-GGUF/resolve/main/tiny.gguf", None)]


@pytest.mark.real_hf_client
@pytest.mark.parametrize("address", _BAD_ADDRESSES)
def test_a_listing_from_a_bad_address_is_named_and_sends_nothing(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, address: str
) -> None:
    _point_hub_at(monkeypatch, address)
    sent: list[object] = []
    monkeypatch.setattr(httpx, "get", lambda *a, **kw: sent.append(a))

    with caplog.at_level(logging.WARNING, logger=hf_client.log.name):
        page = make_hf_client(cfg).fetch_models()

    assert page.models == []
    assert sent == []
    assert [r.getMessage() for r in caplog.records] == [f"Cannot list models: {BAD_HUB_ADDRESS}"]


@pytest.mark.parametrize("address", _BAD_ADDRESSES)
def test_a_self_check_from_a_bad_address_is_named_and_leaves_no_folder(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, address: str
) -> None:
    _point_hub_at(monkeypatch, address)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))

    with pytest.raises(RuntimeError, match="HF_ENDPOINT is not a valid web address"):
        setup._download_self_check_model("acme/tiny-GGUF", "tiny.gguf")

    assert list(tmp_path.iterdir()) == []


def test_a_self_check_from_an_address_with_a_password_names_it_without_the_password(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # With no port, the client reads the password as the port and refuses it.
    _point_hub_at(monkeypatch, "http://user:invented-secret@localhost")
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setenv("no_proxy", "*")

    with pytest.raises(RuntimeError) as raised:
        setup._download_self_check_model("acme/tiny-GGUF", "tiny.gguf")

    assert str(raised.value) == BAD_HUB_ADDRESS
    assert raised.value.__suppress_context__
    assert "invented-secret" not in capsys.readouterr().out
    assert list(tmp_path.iterdir()) == []


def test_a_header_read_from_an_address_with_no_scheme_is_named(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING, logger=header_probe.log.name):
        header = header_probe.probe_header("mirror.example.com/r/resolve/main/m.gguf")

    assert header == header_probe.GgufHeader()
    assert [r.getMessage() for r in caplog.records] == [
        f"Cannot read the model header: {BAD_HUB_ADDRESS}"
    ]


@pytest.mark.parametrize(
    ("address", "valid"),
    [
        ("https://huggingface.co/api/models", True),
        ("http://127.0.0.1:8080/api/models", True),
        ("http:///api/models", False),
        ("http://xn--/api/models", False),
        ("http://localhost:abc/api/models", False),
        ("localhost:8080/api/models", False),
        ("/api/models", False),
    ],
)
def test_is_web_address(address: str, valid: bool) -> None:
    assert header_probe.is_web_address(address) is valid

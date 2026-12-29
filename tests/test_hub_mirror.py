"""The catalog listing and the self-check download follow the Hub address setting."""

from __future__ import annotations

import http.server
import json
import logging
import subprocess
import sys
import tempfile
import threading
import urllib.request
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from unittest.mock import MagicMock

import httpx
import pytest
from huggingface_hub import constants
from typer.testing import CliRunner

from _gguf_fixture import make_minimal_gguf
from conftest import clean_env, make_hf_client
from lilbee.catalog import compat, header_probe, hf_client
from lilbee.catalog.download import gated_repo_message
from lilbee.catalog.header_probe import BAD_HUB_ADDRESS
from lilbee.catalog.types import HubReadError, ModelFormat, ReadFailure
from lilbee.cli.app import app
from lilbee.cli.commands import setup
from lilbee.cli.tui import messages as msg
from lilbee.core.config import cfg

_TOKEN = "hf_invented_mirror_token"
_SECRET = "invented-secret"
_LISTED = [{"id": "acme/tiny-GGUF", "siblings": [{"rfilename": "tiny-Q4_K_M.gguf"}]}]
_RECORD_PATH = "/api/models/acme/tiny-GGUF"
_WEIGHTS = b"GGUF-bytes"
_BAD_ADDRESSES = ["http://xn--", "mirror.example.com", "ftp://host"]


@dataclass
class _Server:
    """A loopback Hub; ``seen`` holds (path, Authorization) pairs."""

    address: str = ""
    redirect_to: str = ""
    weights: bytes = _WEIGHTS
    seen: list[tuple[str, str | None]] = field(default_factory=list)


class _Handler(http.server.BaseHTTPRequestHandler):
    hub: _Server

    def log_message(self, *args: object) -> None:
        pass

    def do_GET(self) -> None:
        path = self.path.split("?")[0]
        self.hub.seen.append((path, self.headers.get("Authorization")))
        if self.hub.redirect_to and path == "/api/models":
            self.send_response(302)
            self.send_header("Location", self.hub.redirect_to)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if path == _RECORD_PATH:
            body = json.dumps(_LISTED[0]).encode()
        elif path.startswith("/api/"):
            body = json.dumps(_LISTED).encode()
        else:
            body = self.hub.weights
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def _serve() -> Iterator[_Server]:
    hub = _Server()
    handler = type("Handler", (_Handler,), {"hub": hub})
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    hub.address = f"http://127.0.0.1:{server.server_port}"
    yield hub
    server.shutdown()
    server.server_close()


def _point_hub_at(monkeypatch: pytest.MonkeyPatch, address: str) -> None:
    """Set the address as the Hub library holds it after it reads HF_ENDPOINT."""
    monkeypatch.setattr(constants, "ENDPOINT", address)
    monkeypatch.setattr(
        constants,
        "HUGGINGFACE_CO_URL_TEMPLATE",
        address + "/{repo_id}/resolve/{revision}/{filename}",
    )


@pytest.fixture
def mirror(monkeypatch: pytest.MonkeyPatch) -> Iterator[_Server]:
    """A loopback mirror the Hub library points at."""
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    monkeypatch.setenv("HF_TOKEN", _TOKEN)
    monkeypatch.delenv("LILBEE_HF_TOKEN", raising=False)
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", False)
    for hub in _serve():
        _point_hub_at(monkeypatch, hub.address)
        yield hub


@pytest.fixture
def other_host() -> Iterator[_Server]:
    """A second loopback server, a different origin from the mirror."""
    yield from _serve()


@pytest.fixture
def downloads(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """The folder that receives the self-check's temp folders."""
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    return tmp_path


def _download() -> Path:
    return setup._download_self_check_model("acme/tiny-GGUF", "tiny.gguf")


@pytest.mark.real_hf_client
def test_the_listing_reads_the_mirror_and_sends_the_token_there(mirror: _Server) -> None:
    page = make_hf_client(cfg).fetch_models()

    assert [m.hf_repo for m in page.models] == ["acme/tiny-GGUF"]
    assert mirror.seen == [("/api/models", f"Bearer {_TOKEN}")]


@pytest.mark.real_hf_client
def test_the_listing_follows_a_redirect_on_the_mirror(mirror: _Server) -> None:
    mirror.redirect_to = f"{mirror.address}/api/moved"

    page = make_hf_client(cfg).fetch_models()

    assert [m.hf_repo for m in page.models] == ["acme/tiny-GGUF"]
    assert mirror.seen[-1] == ("/api/moved", f"Bearer {_TOKEN}")


@pytest.mark.real_hf_client
def test_the_check_of_a_full_name_reads_the_record_and_the_header_on_the_mirror(
    mirror: _Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(compat, "probe_header", header_probe.probe_header)
    mirror.weights = make_minimal_gguf("qwen35")

    assert make_hf_client(cfg).weights_arch("acme/tiny-GGUF") == "qwen35"
    assert mirror.seen == [
        (_RECORD_PATH, f"Bearer {_TOKEN}"),
        ("/acme/tiny-GGUF/resolve/main/tiny-Q4_K_M.gguf", None),
    ]


@pytest.mark.real_hf_client
@pytest.mark.parametrize("address", _BAD_ADDRESSES)
def test_the_check_of_a_full_name_at_a_bad_address_fails_with_a_reason(
    address: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", False)
    _point_hub_at(monkeypatch, address)

    with pytest.raises(HubReadError):
        make_hf_client(cfg).weights_arch("acme/tiny-GGUF")


@pytest.mark.real_hf_client
def test_a_pull_reads_the_job_of_the_repo_on_the_mirror(mirror: _Server) -> None:
    row = make_hf_client(cfg).fetch_model("acme/tiny-GGUF", ModelFormat.GGUF)

    assert row is not None
    assert mirror.seen == [(_RECORD_PATH, f"Bearer {_TOKEN}")]


@pytest.mark.real_hf_client
def test_a_redirect_to_another_host_gets_no_token(mirror: _Server, other_host: _Server) -> None:
    mirror.redirect_to = f"{other_host.address}/api/moved"

    page = make_hf_client(cfg).fetch_models()

    assert [m.hf_repo for m in page.models] == ["acme/tiny-GGUF"]
    assert other_host.seen == [("/api/moved", None)]


def test_the_self_check_downloads_from_the_mirror_without_a_token(
    mirror: _Server, downloads: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _download()

    assert path.read_bytes() == _WEIGHTS
    assert mirror.seen == [("/acme/tiny-GGUF/resolve/main/tiny.gguf", None)]
    printed = capsys.readouterr().out.replace("\n", "")
    assert printed == f"Downloading {mirror.address}/acme/tiny-GGUF/resolve/main/tiny.gguf"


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
    assert page.failure is ReadFailure.UNREACHABLE
    assert sent == []
    assert [r.getMessage() for r in caplog.records] == [f"Cannot list models: {BAD_HUB_ADDRESS}"]


@pytest.mark.parametrize("address", _BAD_ADDRESSES)
def test_a_self_check_from_a_bad_address_is_named_and_leaves_no_folder(
    monkeypatch: pytest.MonkeyPatch, downloads: Path, address: str
) -> None:
    _point_hub_at(monkeypatch, address)

    with pytest.raises(RuntimeError, match="HF_ENDPOINT is not a valid web address"):
        _download()

    assert list(downloads.iterdir()) == []


@pytest.mark.parametrize(
    "address",
    [
        f"http://{_SECRET}@127.0.0.1:9",
        f"http://:{_SECRET}@127.0.0.1:9",
        f"http://user:{_SECRET}@127.0.0.1:9",
        f"http://user:{_SECRET}@localhost",
        f"http://us?er:{_SECRET}@localhost",
    ],
)
def test_a_self_check_refuses_an_address_with_a_user_part_and_prints_none_of_it(
    monkeypatch: pytest.MonkeyPatch,
    downloads: Path,
    capsys: pytest.CaptureFixture[str],
    address: str,
) -> None:
    _point_hub_at(monkeypatch, address)
    opened: list[object] = []

    def record(url: str, **kwargs: object) -> None:
        opened.append(url)
        raise OSError("no request expected")

    monkeypatch.setattr(urllib.request, "urlopen", record)

    with pytest.raises(RuntimeError) as raised:
        _download()

    assert "user name or a password" in str(raised.value)
    assert _SECRET not in str(raised.value)
    assert _SECRET not in capsys.readouterr().out
    assert opened == []
    assert list(downloads.iterdir()) == []


def test_a_failed_download_keeps_a_secret_out_of_the_library_error(
    monkeypatch: pytest.MonkeyPatch, downloads: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _point_hub_at(monkeypatch, f"http://127.0.0.1:9/?token={_SECRET}&at=")

    def refuse(url: str, **kwargs: object) -> None:
        raise OSError(f"cannot open {url}")

    monkeypatch.setattr(urllib.request, "urlopen", refuse)

    with pytest.raises(RuntimeError, match="failed after 3 attempts") as raised:
        _download()

    out = capsys.readouterr().out.replace("\n", "")
    assert "Downloading http://127.0.0.1:9/?[redacted]&at=" in out
    assert _SECRET not in out
    assert _SECRET not in str(raised.value)
    assert "cannot open http://127.0.0.1:9/?[redacted]" in str(raised.value)


@pytest.mark.parametrize(
    ("address", "failure"),
    [
        pytest.param(
            "mirror.example.com",
            "HF_ENDPOINT is set to '***'. "
            "Set it to a web address such as https://huggingface.co, or unset it.",
            id="bad-address",
        ),
        pytest.param(
            f"http://user:{_SECRET}@127.0.0.1:9",
            "The self-check cannot use an HF_ENDPOINT that holds a user name or a password. "
            "Remove that part, or unset HF_ENDPOINT.",
            id="login",
        ),
    ],
)
def test_the_self_check_command_names_the_setting(
    tmp_path: Path, address: str, failure: str
) -> None:
    env = {
        **clean_env(tmp_path),
        "LILBEE_MODELS_DIR": str(tmp_path / "models"),
        "HF_ENDPOINT": address,
        "PYTHONIOENCODING": "utf-8",
    }

    done = subprocess.run(
        [sys.executable, "-m", "lilbee", "self-check"],
        env=env,
        capture_output=True,
        encoding="utf-8",
        timeout=120,
        check=False,
    )

    assert done.returncode == 1, done.stderr
    assert f"SELF-CHECK FAILED: {RuntimeError(failure)!r}" in done.stdout.splitlines()
    assert _SECRET not in done.stdout + done.stderr


def test_a_self_check_from_an_address_the_client_refuses_is_named(
    mirror: _Server, monkeypatch: pytest.MonkeyPatch, downloads: Path
) -> None:
    _point_hub_at(monkeypatch, f"{mirror.address}/a path")

    with pytest.raises(RuntimeError) as raised:
        _download()

    assert str(raised.value) == BAD_HUB_ADDRESS
    assert raised.value.__suppress_context__
    assert mirror.seen == []
    assert list(downloads.iterdir()) == []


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


_STORED = "hf_invented_stored_token"


@pytest.fixture
def stored_token(mirror: _Server, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A made-up token in the Hugging Face folder and none that the user gave lilbee."""
    path = tmp_path / "token"
    path.write_text(_STORED, encoding="utf-8")
    monkeypatch.setattr(constants, "HF_TOKEN_PATH", str(path))
    monkeypatch.delenv("HF_TOKEN")
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
    monkeypatch.setattr(cfg, "hf_token", "")


def _read_everything() -> None:
    """Each catalog read that the Hub answers."""
    client = make_hf_client(cfg)
    client.fetch_models()
    client.fetch_model("acme/tiny-GGUF", ModelFormat.GGUF)
    hf_client.read_model_config("acme/tiny-GGUF")
    hf_client.read_parameter_count("acme/tiny-GGUF")


@pytest.mark.real_hf_client
@pytest.mark.usefixtures("stored_token")
def test_the_stored_token_is_sent_without_the_switch(
    mirror: _Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(constants, "HF_HUB_DISABLE_IMPLICIT_TOKEN", False)

    _read_everything()

    assert [auth for _, auth in mirror.seen] == [f"Bearer {_STORED}"] * 4


@pytest.mark.real_hf_client
@pytest.mark.usefixtures("stored_token")
def test_the_switch_keeps_the_stored_token_off_every_request(
    mirror: _Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(constants, "HF_HUB_DISABLE_IMPLICIT_TOKEN", True)

    _read_everything()

    assert [auth for _, auth in mirror.seen] == [None] * 4
    assert hf_client.hf_token() is None


@pytest.mark.real_hf_client
@pytest.mark.usefixtures("stored_token")
@pytest.mark.parametrize("given", ["HF_TOKEN", "LILBEE_HF_TOKEN", "hf_token"])
def test_a_token_given_to_lilbee_is_sent_with_the_switch(
    mirror: _Server, monkeypatch: pytest.MonkeyPatch, given: str
) -> None:
    monkeypatch.setattr(constants, "HF_HUB_DISABLE_IMPLICIT_TOKEN", True)
    if given == "hf_token":
        monkeypatch.setattr(cfg, "hf_token", _TOKEN)
    else:
        monkeypatch.setenv(given, _TOKEN)

    _read_everything()

    assert [auth for _, auth in mirror.seen] == [f"Bearer {_TOKEN}"] * 4


@pytest.mark.parametrize("switch", [True, False])
def test_the_gated_text_names_the_switch_only_when_it_is_set(
    monkeypatch: pytest.MonkeyPatch, switch: bool
) -> None:
    monkeypatch.setattr(constants, "HF_HUB_DISABLE_IMPLICIT_TOKEN", switch)

    text = gated_repo_message("acme/gated")

    assert ("HF_HUB_DISABLE_IMPLICIT_TOKEN" in text) is switch
    assert ("lilbee login" in text) is not switch


@pytest.mark.parametrize("switch", [True, False])
def test_a_login_says_when_the_stored_token_is_not_sent(
    monkeypatch: pytest.MonkeyPatch, switch: bool
) -> None:
    monkeypatch.setattr(constants, "HF_HUB_DISABLE_IMPLICIT_TOKEN", switch)
    monkeypatch.setattr("huggingface_hub.get_token", lambda: None)
    monkeypatch.setattr("huggingface_hub.login", MagicMock())

    result = CliRunner().invoke(app, ["login", "--no-open"], input="hf_invented\n")

    assert result.exit_code == 0, result.output
    assert (msg.LOGIN_SWITCH_NOTE in result.output) is switch
    assert ("now accessible" in result.output) is not switch


def test_a_declined_second_login_says_that_the_token_is_not_sent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(constants, "HF_HUB_DISABLE_IMPLICIT_TOKEN", True)
    monkeypatch.setattr("huggingface_hub.get_token", lambda: "hf_invented")

    result = CliRunner().invoke(app, ["login", "--no-open"], input="n\n")

    assert result.exit_code == 0, result.output
    assert msg.LOGIN_SWITCH_NOTE in result.output

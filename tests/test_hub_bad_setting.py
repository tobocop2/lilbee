"""A setting that the Hub library refuses at its load stops only what needs the Hub."""

from __future__ import annotations

import logging
import os
import subprocess
import sys
import threading
import types
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from huggingface_hub import constants, set_client_factory
from huggingface_hub.utils import get_session
from huggingface_hub.utils._http import default_client_factory
from typer.testing import CliRunner

import lilbee._hub_load as hub_module
from conftest import clean_env, make_hf_client
from lilbee._hub_load import REFUSED_ENDPOINT, HubSettingError, hub_load
from lilbee.catalog import header_probe, hf_client
from lilbee.catalog.types import HubReadError, ModelFormat, ReadFailure, read_failure_text
from lilbee.cli.app import app
from lilbee.cli.commands import setup
from lilbee.providers.fleet.gpu_env import gpu_environ

_ENDPOINT = "HF_ENDPOINT"
_PORT = "http://localhost:99999"
_SHOWN = {_PORT: "http://localhost:***"}
_REFUSAL = f"{_ENDPOINT} is set to 'http://x:99999'. Set it to a web address, or unset it."
_BAD_VALUES = [
    (_ENDPOINT, _PORT),
    (_ENDPOINT, "http://localhost:8001 "),
    (_ENDPOINT, "http://[::1"),
    (_ENDPOINT, "http://localhost:8001\n"),
    ("HF_HUB_ETAG_TIMEOUT", "abc"),
    ("HF_HUB_ETAG_TIMEOUT", ""),
    ("HF_HUB_DOWNLOAD_TIMEOUT", "1.5"),
]


def _lilbee(tmp_path: Path, name: str, value: str, *args: str) -> subprocess.CompletedProcess[str]:
    env = {
        **clean_env(tmp_path),
        "LILBEE_MODELS_DIR": str(tmp_path / "models"),
        "COLUMNS": "400",
        "PYTHONIOENCODING": "utf-8",
        name: value,
    }
    return subprocess.run(
        [sys.executable, "-m", "lilbee", *args],
        env=env,
        capture_output=True,
        encoding="utf-8",
        timeout=120,
        check=False,
    )


@pytest.mark.parametrize(("name", "value"), _BAD_VALUES)
def test_a_command_that_needs_no_hub_works(tmp_path: Path, name: str, value: str) -> None:
    done = _lilbee(tmp_path, name, value, "status")

    assert done.returncode == 0, done.stderr
    assert "Traceback" not in done.stderr


@pytest.mark.parametrize(("name", "value"), _BAD_VALUES)
def test_a_pull_names_the_setting_and_the_value_in_one_line(
    tmp_path: Path, name: str, value: str
) -> None:
    done = _lilbee(tmp_path, name, value, "model", "pull", "acme/tiny-GGUF")

    out = done.stdout + done.stderr
    assert done.returncode != 0
    assert "Traceback" not in out
    shown = _SHOWN.get(value, value)
    assert any(f"{name} is set to {shown!r}" in line for line in out.splitlines()), out


@pytest.mark.parametrize(
    ("name", "value", "shown"),
    [
        (_ENDPOINT, "", "''"),
        (_ENDPOINT, "abc", "'***'"),
        (_ENDPOINT, "localhost:8001", "'***'"),
        ("HF_HUB_ETAG_TIMEOUT", "-5", "'-5'"),
        ("HF_HUB_DOWNLOAD_TIMEOUT", "-5", "'-5'"),
        ("HF_HUB_ETAG_TIMEOUT", "1" * 20, repr("1" * 20)),
    ],
)
def test_a_pull_names_a_setting_that_loads_and_cannot_be_used(
    tmp_path: Path, name: str, value: str, shown: str
) -> None:
    done = _lilbee(tmp_path, name, value, "model", "pull", "acme/tiny-GGUF")

    out = done.stdout + done.stderr
    assert done.returncode != 0
    assert "Traceback" not in out
    assert any(f"{name} is set to {shown}" in line for line in out.splitlines()), out


def test_a_login_in_the_address_is_not_printed(tmp_path: Path) -> None:
    done = _lilbee(
        tmp_path,
        _ENDPOINT,
        "http://someone:invented-secret@host:99999",
        "model",
        "pull",
        "acme/tiny-GGUF",
    )

    out = done.stdout + done.stderr
    assert "'http://host:***'" in out
    assert "invented-secret" not in out


@pytest.mark.parametrize("password", ["invented-secret", "73019284"])
def test_a_password_in_the_place_of_the_port_is_not_printed(tmp_path: Path, password: str) -> None:
    done = _lilbee(
        tmp_path, _ENDPOINT, f"http://someone:{password}", "model", "pull", "acme/tiny-GGUF"
    )

    out = done.stdout + done.stderr
    assert "'http://someone:***'" in out
    assert password not in out


@pytest.mark.parametrize(
    ("address", "shown"),
    [
        ("http://someone:S3cretPw@host:8001", "http://host:8001"),
        ("http://someone:x@S3cretPw@host:8001", "http://host:8001"),
        ("http://S3cretPw@host:8001", "http://host:8001"),
        ("//someone:S3cretPw@host:8001", "//host:8001"),
        ("http://someone:S3cretPw/x@host:8001", "http://***"),
        ("http://someone:x/S3cretPw@host:8001", "http://***"),
        ("http://someone:x#S3cretPw@host:8001", "http://***"),
        ("http://someone:x?S3cretPw@host:8001", "http://***"),
        ("http://host:8001/?token=S3cretPw", "http://host:8001"),
        ("http://host:8001/S3cretPw", "http://host:8001"),
        ("http://host:8001#S3cretPw", "http://host:8001"),
        ("someone:S3cretPw@http://host:8001", "***"),
        ("someone:S3cretPw@host:8001", "***"),
        ("http://someone:S3cretPw", "http://someone:***"),
        ("http://someone:pa:S3cretPw", "http://someone:***"),
        ("http://[::1]:S3cretPw", "http://[::1]:***"),
        ("http://[S3cretPw", "http://[:***"),
        ("http://[::1", "http://[::1"),
        ("http://localhost:8001\n", "http://localhost:8001\n"),
        ("http://[::1]:65535", "http://[::1]:65535"),
        ("http://host:008001", "http://host:008001"),
        ("http://host:", "http://host:"),
        # A number above the highest port is no port, so it can be a password.
        ("http://someone:65536", "http://someone:***"),
        ("http://someone:73019284", "http://someone:***"),
        ("http://someone:73019284/", "http://someone:***"),
        ("http:// someone:73019284", "http:// someone:***"),
    ],
)
def test_the_refusal_shows_only_scheme_host_and_port(
    _loads, monkeypatch: pytest.MonkeyPatch, address: str, shown: str
) -> None:
    monkeypatch.setenv(_ENDPOINT, address)
    _loads.bad.add(_ENDPOINT)

    _loads.load()

    assert _loads.refusal.startswith(f"HF_ENDPOINT is set to {shown!r}. ")
    assert "S3cretPw" not in _loads.refusal


def test_two_refused_settings_name_the_first(tmp_path: Path) -> None:
    env = {
        **clean_env(tmp_path),
        _ENDPOINT: _PORT,
        "HF_HUB_ETAG_TIMEOUT": "abc",
        "HF_HUB_DOWNLOAD_TIMEOUT": "5",
    }
    script = (
        "import lilbee, os\n"
        "from lilbee._hub_load import hub_load\n"
        "print(sorted(hub_load.refused_names))\n"
        "print(os.environ['HF_ENDPOINT'], os.environ['HF_HUB_ETAG_TIMEOUT'])\n"
    )

    done = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        encoding="utf-8",
        timeout=120,
        check=True,
    )

    assert done.stdout.splitlines() == [
        "['HF_ENDPOINT', 'HF_HUB_ETAG_TIMEOUT']",
        f"{_PORT} abc",
    ]


@pytest.fixture
def _loads(monkeypatch: pytest.MonkeyPatch) -> Iterator[hub_module._HubLoad]:
    """A fresh loader whose imports are stand-ins: a set bad variable makes a load fail."""
    bad: set[str] = set()

    def loads_with(overrides: dict[str, str | None]) -> bool:
        return not (bad - set(overrides))

    monkeypatch.setattr(hub_module, "_loads_with", loads_with)
    monkeypatch.setattr(hub_module, "_forget", lambda: None)
    for name in ("HF_ENDPOINT", "HF_HUB_ETAG_TIMEOUT", "HF_HUB_DOWNLOAD_TIMEOUT"):
        monkeypatch.delenv(name, raising=False)
    loader = hub_module._HubLoad()
    loader.bad = bad  # type: ignore[attr-defined]
    monkeypatch.setattr(loader, "_refuse_requests", MagicMock())
    yield loader


def test_no_setting_means_no_trial(_loads, monkeypatch: pytest.MonkeyPatch) -> None:
    trial = MagicMock()
    monkeypatch.setattr(hub_module, "_loads_with", trial)

    _loads.load()

    trial.assert_not_called()
    assert _loads.refusal == ""


def test_a_value_the_library_takes_is_left_alone(_loads, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(_ENDPOINT, "https://mirror.example.com")

    _loads.load()

    assert _loads.refusal == ""
    _loads._refuse_requests.assert_not_called()


def test_the_refusal_states_what_the_setting_must_hold(
    _loads, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HF_HUB_ETAG_TIMEOUT", "abc")
    _loads.bad.add("HF_HUB_ETAG_TIMEOUT")

    _loads.load()

    assert _loads.refusal == (
        "HF_HUB_ETAG_TIMEOUT is set to 'abc'. "
        "Set it to a whole number of seconds, such as 10, or unset it."
    )
    _loads._refuse_requests.assert_called_once_with()


def test_a_failure_of_no_setting_is_raised_as_it_is(
    _loads, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(_ENDPOINT, "https://mirror.example.com")
    monkeypatch.setattr(hub_module, "_loads_with", lambda overrides: False)
    monkeypatch.setattr(
        hub_module.importlib, "import_module", MagicMock(side_effect=ValueError("broken install"))
    )

    with pytest.raises(ValueError, match="broken install"):
        _loads.load()


def test_a_load_that_works_on_the_last_try_refuses_nothing(
    _loads, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(_ENDPOINT, "https://mirror.example.com")
    monkeypatch.setattr(hub_module, "_loads_with", lambda overrides: False)
    importing = MagicMock()
    monkeypatch.setattr(hub_module.importlib, "import_module", importing)

    _loads.load()

    importing.assert_called_once_with(hub_module._LOADED_AT_START)
    assert _loads.refusal == ""
    _loads._refuse_requests.assert_not_called()


def test_forget_drops_only_the_library(monkeypatch: pytest.MonkeyPatch) -> None:
    modules = {"huggingface_hub": 1, "huggingface_hub.utils": 2, "huggingface_hubris": 3}
    monkeypatch.setattr(hub_module, "sys", types.SimpleNamespace(modules=modules))

    hub_module._forget()

    assert modules == {"huggingface_hubris": 3}


@pytest.mark.parametrize(("error", "loaded"), [(None, True), (ValueError("bad"), False)])
def test_a_trial_replaces_the_variables_and_puts_them_back(
    monkeypatch: pytest.MonkeyPatch, error: Exception | None, loaded: bool
) -> None:
    monkeypatch.setenv(_ENDPOINT, _PORT)
    monkeypatch.setenv("HF_HUB_ETAG_TIMEOUT", "abc")
    monkeypatch.delenv("HF_HUB_DOWNLOAD_TIMEOUT", raising=False)
    seen: list[tuple[str | None, str | None]] = []

    def importing(name: str) -> None:
        seen.append((os.environ.get(_ENDPOINT), os.environ.get("HF_HUB_ETAG_TIMEOUT")))
        if error:
            raise error

    monkeypatch.setattr(hub_module.importlib, "import_module", importing)
    overrides = {
        _ENDPOINT: REFUSED_ENDPOINT,
        "HF_HUB_ETAG_TIMEOUT": None,
        "HF_HUB_DOWNLOAD_TIMEOUT": "5",
    }

    assert hub_module._loads_with(overrides) is loaded
    assert seen == [(REFUSED_ENDPOINT, None)]
    assert os.environ[_ENDPOINT] == _PORT
    assert os.environ["HF_HUB_ETAG_TIMEOUT"] == "abc"
    assert "HF_HUB_DOWNLOAD_TIMEOUT" not in os.environ


@pytest.mark.parametrize(
    ("address", "taken"),
    [
        ("https://mirror.example.com", True),
        (REFUSED_ENDPOINT, True),
        ("http://localhost:8001\n", False),
        ("", False),
        ("abc", False),
        ("localhost:8001", False),
        ("ftp://mirror.example.com", False),
        ("http://", False),
    ],
)
def test_an_address_no_request_can_use_fails_the_load(
    monkeypatch: pytest.MonkeyPatch, address: str, taken: bool
) -> None:
    monkeypatch.setattr(constants, "ENDPOINT", address)

    assert hub_module._can_use_settings() is taken


@pytest.mark.parametrize("name", ["HF_HUB_ETAG_TIMEOUT", "HF_HUB_DOWNLOAD_TIMEOUT"])
@pytest.mark.parametrize(
    ("seconds", "usable"), [(10, True), (1, True), (-5, False), (10**20, False)]
)
def test_a_timeout_no_request_can_use_fails_the_load(
    monkeypatch: pytest.MonkeyPatch, name: str, seconds: int, usable: bool
) -> None:
    monkeypatch.setattr(constants, "ENDPOINT", "https://mirror.example.com")
    monkeypatch.setattr(constants, name, seconds)

    assert hub_module._can_use_settings() is usable


def test_the_address_is_in_the_environment_for_every_import(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(hub_load, "refusal", "")
    monkeypatch.setattr(hub_load, "refused_names", frozenset())
    monkeypatch.setattr(hub_module._HubLoad, "_refuse_requests", MagicMock())
    monkeypatch.setattr(hub_module, "_forget", MagicMock())
    monkeypatch.setattr(hub_module, "_can_use_settings", lambda: True)
    monkeypatch.setenv(_ENDPOINT, _PORT)
    monkeypatch.setenv("HF_HUB_ETAG_TIMEOUT", "abc")
    seen: list[str | None] = []

    def importing(name: str) -> None:
        seen.append(os.environ.get(_ENDPOINT))
        if os.environ.get(_ENDPOINT) == _PORT or os.environ.get("HF_HUB_ETAG_TIMEOUT"):
            raise ValueError("refused")

    monkeypatch.setattr(hub_module.importlib, "import_module", importing)

    hub_load.load()

    assert hub_load.refused_names == {_ENDPOINT, "HF_HUB_ETAG_TIMEOUT"}
    assert None not in seen


def test_a_trial_leaves_the_library_unloaded(monkeypatch: pytest.MonkeyPatch) -> None:
    forget = MagicMock()
    monkeypatch.setattr(hub_module, "_forget", forget)
    monkeypatch.setattr(hub_module, "_loads_with", lambda overrides: True)

    assert hub_module._trial({}) is True
    forget.assert_called_once_with()


@pytest.fixture
def _refused_library(monkeypatch: pytest.MonkeyPatch) -> Iterator[hub_module._HubLoad]:
    """The real library pointed at the address it cannot reach, restored after."""
    monkeypatch.setattr(constants, "ENDPOINT", REFUSED_ENDPOINT)
    loader = hub_module._HubLoad()
    loader.refusal = _REFUSAL
    loader._refuse_requests()
    yield loader
    set_client_factory(default_client_factory)


def test_a_request_of_the_library_names_the_setting(_refused_library) -> None:
    with pytest.raises(HubSettingError, match="HF_ENDPOINT is set to"):
        get_session().get(f"{constants.ENDPOINT}/api/models/acme/tiny")


def test_a_request_to_another_server_still_goes(_refused_library) -> None:
    client = get_session()

    assert client.event_hooks["request"][0](MagicMock()) is None


@pytest.fixture
def _refused(monkeypatch: pytest.MonkeyPatch) -> str:
    """The process state after a load that refused a setting."""
    monkeypatch.setattr(hub_load, "refusal", _REFUSAL)
    monkeypatch.setattr(hub_load, "refused_names", frozenset({_ENDPOINT}))
    return _REFUSAL


@pytest.mark.real_hf_client
def test_the_listing_gives_the_refusal_as_its_failure(
    _refused: str, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(constants, "ENDPOINT", "refused-hub://hub")

    with caplog.at_level(logging.WARNING):
        page = make_hf_client().fetch_models()

    assert page.failure is ReadFailure.BAD_SETTING
    assert read_failure_text(page.failure) == _refused
    assert f"Cannot list models: {_refused}" in caplog.messages


def test_an_architecture_read_gives_the_refusal(
    _refused: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    api = MagicMock()
    api.return_value.model_info.side_effect = HubSettingError(_refused)
    monkeypatch.setattr(hf_client, "HfApi", api)

    with pytest.raises(HubReadError) as raised:
        make_hf_client().weights_arch("acme/tiny")

    assert str(raised.value) == _refused


def test_a_header_read_names_the_refusal(_refused: str, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING):
        header = header_probe.probe_header("refused-hub://hub/acme/tiny/resolve/main/a.gguf")

    assert header.architecture == ""
    assert f"Cannot read the model header: {_refused}" in caplog.messages


def test_the_self_check_names_the_refusal(_refused: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(constants, "ENDPOINT", "refused-hub://hub")
    monkeypatch.setattr(setup, "hf_hub_url", lambda repo, filename: "refused-hub://hub/a")

    with pytest.raises(RuntimeError) as raised:
        setup._download_self_check_model("acme/tiny", "a.gguf")

    assert str(raised.value) == _refused


def test_a_login_prints_the_refusal_and_asks_for_no_token(_refused: str) -> None:
    result = CliRunner().invoke(app, ["login"], input="hf_invented\n")

    assert result.exit_code == 1
    assert _refused in result.output
    assert "Paste your" not in result.output


def test_an_engine_gets_no_other_address_for_a_refused_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(hub_load, "refused_names", frozenset({_ENDPOINT, "HF_HUB_ETAG_TIMEOUT"}))
    monkeypatch.setenv(_ENDPOINT, _PORT)
    monkeypatch.setenv("HF_HUB_ETAG_TIMEOUT", "abc")
    monkeypatch.setenv("HF_HOME", "/invented")

    env = gpu_environ()

    assert env[_ENDPOINT] == REFUSED_ENDPOINT
    assert "HF_HUB_ETAG_TIMEOUT" not in env
    assert env["HF_HOME"] == "/invented"


def test_an_engine_keeps_a_good_address_beside_a_refused_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(hub_load, "refused_names", frozenset({"HF_HUB_ETAG_TIMEOUT"}))
    monkeypatch.setenv(_ENDPOINT, "https://mirror.example.com")

    assert gpu_environ()[_ENDPOINT] == "https://mirror.example.com"


def test_the_listing_of_one_repo_is_none(_refused: str, monkeypatch: pytest.MonkeyPatch) -> None:
    api = MagicMock()
    api.return_value.model_info.side_effect = HubSettingError(_refused)
    monkeypatch.setattr(hf_client, "HfApi", api)

    assert make_hf_client().fetch_model("acme/tiny", ModelFormat.GGUF) is None


class _Recorder(BaseHTTPRequestHandler):
    """A proxy that records where a connection wants to go, and refuses it."""

    def do_CONNECT(self) -> None:
        self.server.seen.append(self.path)  # type: ignore[attr-defined]
        self.send_error(502)

    def do_GET(self) -> None:
        self.do_CONNECT()

    def do_HEAD(self) -> None:
        self.do_CONNECT()

    def log_message(self, format: str, *args: object) -> None:
        pass


@pytest.fixture
def proxy() -> Iterator[ThreadingHTTPServer]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Recorder)
    server.seen = []  # type: ignore[attr-defined]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server
    server.shutdown()
    server.server_close()


def _connections(
    proxy: ThreadingHTTPServer, tmp_path: Path, settings: dict[str, str], argv: list[str]
) -> list[str]:
    """The hosts that *argv* tries to reach, with every connection sent to the recorder."""
    address = f"http://127.0.0.1:{proxy.server_address[1]}"
    env = {
        **clean_env(tmp_path),
        "LILBEE_MODELS_DIR": str(tmp_path / "models"),
        "HF_HOME": str(tmp_path / "hf"),
        "PYTHONIOENCODING": "utf-8",
    }
    for name in ("HF_ENDPOINT", "HF_TOKEN", "HF_HUB_OFFLINE", "NO_PROXY", "no_proxy"):
        env.pop(name, None)
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
        env[name] = address
    env.update(settings)
    proxy.seen.clear()  # type: ignore[attr-defined]
    subprocess.run([sys.executable, *argv], env=env, capture_output=True, timeout=180, check=False)
    return list(proxy.seen)  # type: ignore[attr-defined]


_HEADER_READ = (
    "import lilbee\n"
    "from huggingface_hub import hf_hub_url\n"
    "from lilbee.catalog.header_probe import probe_header\n"
    "probe_header(hf_hub_url('acme/tiny-GGUF', 'a.gguf'))\n"
)
_ENGINE_CHILD = (
    "import subprocess, sys\n"
    "import lilbee\n"
    "from lilbee.providers.fleet.gpu_env import engine_environ\n"
    "child = 'from huggingface_hub import HfApi; HfApi().model_info(\"acme/tiny\", timeout=4)'\n"
    "subprocess.run([sys.executable, '-c', child], env=engine_environ(), capture_output=True)\n"
)
_REQUESTS = {
    "header-read": ["-c", _HEADER_READ],
    "self-check": ["-m", "lilbee", "self-check"],
    "pull": ["-m", "lilbee", "model", "pull", "acme/tiny-GGUF"],
    "engine-child": ["-c", _ENGINE_CHILD],
}


@pytest.mark.parametrize("request_of", list(_REQUESTS))
def test_the_recorder_sees_a_request_with_good_settings(
    proxy: ThreadingHTTPServer, tmp_path: Path, request_of: str
) -> None:
    assert _connections(proxy, tmp_path, {}, _REQUESTS[request_of])


@pytest.mark.parametrize("request_of", list(_REQUESTS))
def test_a_refused_address_reaches_no_other_server(
    proxy: ThreadingHTTPServer, tmp_path: Path, request_of: str
) -> None:
    assert _connections(proxy, tmp_path, {_ENDPOINT: _PORT}, _REQUESTS[request_of]) == []


@pytest.mark.parametrize("request_of", ["header-read", "self-check", "pull"])
def test_a_refused_timeout_reaches_no_server(
    proxy: ThreadingHTTPServer, tmp_path: Path, request_of: str
) -> None:
    settings = {"HF_HUB_ETAG_TIMEOUT": "abc"}

    assert _connections(proxy, tmp_path, settings, _REQUESTS[request_of]) == []

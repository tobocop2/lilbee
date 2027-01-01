"""The llama-server that runs is compared with the pinned build, on every surface."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import httpx
import pytest
from textual.widgets import DataTable, Static, TabbedContent
from typer.testing import CliRunner

import lilbee.providers.fleet.client as client_mod
from lilbee._generated.engine_archs import (
    ENGINE_LLAMA_CPP_REF,
    LLAMA_CPP_BASE_BUILD,
    LLAMA_CPP_COMMIT,
)
from lilbee.app import engine_service
from lilbee.app.services import get_services
from lilbee.catalog import runnable
from lilbee.cli.app import app as cli_app
from lilbee.cli.tui import engine_commands
from lilbee.cli.tui.screens.settings import SettingsScreen
from lilbee.cli.tui.screens.settings_engines import ENGINES_PANE_ID
from lilbee.core.client_text import full_text
from lilbee.core.config import cfg
from lilbee.core.health_warnings import WarningCode
from lilbee.mcp_server import engine_list_tool
from lilbee.providers.base import ProviderError, ProviderErrorKind
from lilbee.providers.fleet import binary, first_use, tool_install
from lilbee.providers.fleet.engine_store import EngineStore, PinLock, engines_root
from lilbee.providers.fleet.engines import LLAMA, ik_llama, llama_build
from lilbee.providers.fleet.engines.llama_build import BuildState, server_build
from lilbee.providers.fleet.host_caps import collect
from lilbee.providers.roles import WorkerRole
from lilbee.server import handlers
from lilbee.server.route_names import name_engine_list, name_routes, name_tools
from tests._archives import make_pack
from tests._async_wait import wait_until
from tests._lilbee_app_test_host import LilbeeAppHost
from tests.test_fleet_client import _unprobed_client

pytestmark = pytest.mark.real_engine_resolution

# PATH lookup finds a program on Windows by its extension.
_SERVER_NAME = "llama-server.exe" if sys.platform == "win32" else "llama-server"
# The file beside a stand-in engine that holds its answer to ``--version``.
_ANSWER_SUFFIX = ".answer"

BASE = int(LLAMA_CPP_BASE_BUILD.removeprefix("b"))
OLD_BUILD = BASE - 1
PHRASE = "older than the pinned build"
OLD_REF = "memory-20000101-000000"
NEW_REF = "memory-99990101-000000"
LOCAL_MODEL = "org/repo/model.gguf"
REMOTE_MODEL = "ollama/llama3"


def _new(build: int, commit: str = "dde879bc4") -> str:
    return f"version: 0.8.0-dev (build {build}, commit {commit})\n"


def _old(build: int, commit: str = "e2ef8fe42") -> str:
    return f"version: {build} ({commit})\n"


@pytest.fixture(autouse=True)
def _host(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """A Linux CPU host with no engine, and a list of the install calls made."""
    cfg.models_dir = tmp_path / "models"
    cfg.llama_server_path = ""
    cfg.chat_model = LOCAL_MODEL
    cfg.embedding_model = ""
    cfg.reranker_model = ""
    cfg.vision_model = ""
    monkeypatch.setenv("PATH", f"/usr/bin{os.pathsep}/bin")
    monkeypatch.setitem(sys.modules, "lilbee_engine_llama_cpp", None)
    host = collect(
        system="Linux",
        machine="x86_64",
        cpu_info={"flags": ["avx2"], "brand_raw": "Test CPU"},
        nvidia=None,
    )
    monkeypatch.setattr(runnable, "session_host", lambda: host)
    installs: list[str] = []

    def refuse_install(*_a: object, **_k: object) -> Any:
        installs.append("install")
        raise AssertionError("the check started an install")

    monkeypatch.setattr(first_use, "install_pack", refuse_install)
    monkeypatch.setattr(tool_install, "tool_on_first_use", refuse_install)
    llama_build._probe_cached.cache_clear()
    return installs


@pytest.fixture(autouse=True)
def probed(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    """Answer the probe of each stand-in engine, and list the files that were probed."""
    started: list[Path] = []
    real_run = subprocess.run

    def run(argv: list[str], **kwargs: Any) -> Any:
        answer = Path(f"{argv[0]}{_ANSWER_SUFFIX}")
        if not answer.is_file():
            return real_run(argv, **kwargs)
        started.append(Path(argv[0]))
        code, out, err = json.loads(answer.read_text(encoding="utf-8"))
        return subprocess.CompletedProcess(argv, code, out, err)

    monkeypatch.setattr(subprocess, "run", run)
    return started


def _executable(path: Path, text: str, exit_code: int = 0, *, stderr: bool = False) -> Path:
    """A stand-in engine file whose ``--version`` prints *text*, on a host of any system."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    path.chmod(0o755)
    out, err = ("", text) if stderr else (text, "")
    answer = Path(f"{path}{_ANSWER_SUFFIX}")
    answer.write_text(json.dumps([exit_code, out, err]), encoding="utf-8")
    return path


def _override(tmp_path: Path, text: str, exit_code: int = 0, *, stderr: bool = False) -> Path:
    server = _executable(tmp_path / "own" / _SERVER_NAME, text, exit_code, stderr=stderr)
    cfg.llama_server_path = str(server)
    return server


def _on_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, text: str) -> Path:
    server = _executable(tmp_path / "bin" / _SERVER_NAME, text)
    monkeypatch.setenv("PATH", f"{server.parent}{os.pathsep}/usr/bin{os.pathsep}/bin")
    return server


def _wheel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ref: str | None, pin: str | None = None
) -> Path:
    server = _executable(tmp_path / "wheel" / _SERVER_NAME, _new(1))
    fake = types.ModuleType("lilbee_engine_llama_cpp")
    fake.get_llama_server_path = lambda: str(server)  # type: ignore[attr-defined]
    text = pin if pin is not None else f"llama-cpp-{ref}+swap-v285+cpu"
    if ref is not None or pin is not None:
        fake.get_engine_pin = lambda: text  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "lilbee_engine_llama_cpp", fake)
    return server


def _pack(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, version: str) -> Path:
    wheel = tmp_path / "pack.tar.gz"
    sha = make_pack(wheel, tool="llama-server", body="#!/bin/sh\nexit 0\n")
    store = EngineStore(engines_root(cfg.models_dir))
    store.install_from_archive(
        PinLock("llama.cpp", version, "cpu", {}, ("MIT",), sha, "llama-server"), wheel
    )
    pinned = {**LLAMA.pack_pin(), "version": version, "backend": "cpu"}
    monkeypatch.setattr(type(LLAMA), "pack_pin", lambda _self: pinned)
    return next(b.binary for b in store.installed() if b.binary is not None)


@pytest.mark.parametrize(
    ("text", "state", "build"),
    [
        (_new(OLD_BUILD), BuildState.OLDER, f"b{OLD_BUILD}"),
        (_old(OLD_BUILD), BuildState.OLDER, f"b{OLD_BUILD}"),
        (_new(BASE), BuildState.CURRENT, None),
        (_new(BASE + 1), BuildState.NEWER, None),
        (_new(1, LLAMA_CPP_COMMIT[:9]), BuildState.CURRENT, None),
        (_new(1), BuildState.UNKNOWN, None),
        (_new(0, "unknown"), BuildState.UNKNOWN, None),
        ("llama-server: hello\n", BuildState.UNKNOWN, None),
        ("", BuildState.UNKNOWN, None),
    ],
)
def test_the_version_output_of_a_path_engine_decides_the_state(
    text: str,
    state: BuildState,
    build: str | None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    _host: list[str],
) -> None:
    server = _on_path(tmp_path, monkeypatch, text)
    found = server_build()
    assert found is not None
    assert (found.source, found.file, found.state, found.build, found.pinned_build) == (
        binary.EngineSource.PATH,
        server,
        state,
        build,
        LLAMA_CPP_BASE_BUILD,
    )
    assert (found.remedy is None) == (state is not BuildState.OLDER)
    assert (found.message is None) == (state is not BuildState.OLDER)
    assert _host == []


def test_an_older_path_engine_is_answered_with_the_pack_install(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, _host: list[str]
) -> None:
    _on_path(tmp_path, monkeypatch, _new(OLD_BUILD))
    found = server_build()
    assert found is not None
    assert "lilbee engine install llama.cpp" in str(found.remedy)


def test_an_older_path_engine_is_not_answered_with_an_install_that_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, _host: list[str]
) -> None:
    arm = collect(system="Linux", machine="aarch64", cpu_info={}, nvidia=None)
    monkeypatch.setattr(runnable, "session_host", lambda: arm)
    _on_path(tmp_path, monkeypatch, _new(OLD_BUILD))
    found = server_build()
    assert found is not None
    assert found.remedy == "Update that llama-server."


def test_the_version_printed_on_stderr_is_read(tmp_path: Path) -> None:
    _override(tmp_path, _new(OLD_BUILD), stderr=True)
    found = server_build()
    assert found is not None
    assert found.build == f"b{OLD_BUILD}"


@pytest.mark.skipif(sys.platform == "win32", reason="the engine is a shell script")
@pytest.mark.parametrize("redirect", ["", ">&2"], ids=["stdout", "stderr"])
def test_the_probe_starts_the_engine_file_and_reads_its_output(
    redirect: str, tmp_path: Path
) -> None:
    server = tmp_path / "llama-server"
    line = _new(OLD_BUILD).strip()
    server.write_text(f"#!/bin/sh\necho '{line}' {redirect}\n", encoding="utf-8")
    server.chmod(0o755)
    cfg.llama_server_path = str(server)
    found = server_build()
    assert found is not None
    assert found.build == f"b{OLD_BUILD}"


def test_a_failing_probe_is_unknown(tmp_path: Path) -> None:
    _override(tmp_path, _new(OLD_BUILD), exit_code=1)
    found = server_build()
    assert found is not None
    assert found.state is BuildState.UNKNOWN


@pytest.mark.skipif(sys.platform == "win32", reason="mode bits do not stop a run on Windows")
def test_a_file_that_cannot_run_is_unknown(tmp_path: Path) -> None:
    server = tmp_path / _SERVER_NAME
    server.write_text(_new(OLD_BUILD), encoding="utf-8")
    server.chmod(0o644)
    cfg.llama_server_path = str(server)
    found = server_build()
    assert found is not None
    assert found.state is BuildState.UNKNOWN


def test_one_file_is_probed_once_until_it_changes(tmp_path: Path, probed: list[Path]) -> None:
    server = _override(tmp_path, _new(OLD_BUILD))
    server_build()
    server_build()
    assert probed == [server]
    # A longer file, so its signature changes within one timestamp step.
    _override(tmp_path, _new(BASE) + "\n")
    found = server_build()
    assert found is not None
    assert found.state is BuildState.CURRENT
    assert probed == [server, server]


@pytest.mark.parametrize(
    ("ref", "state", "build", "pinned"),
    [
        (OLD_REF, BuildState.OLDER, OLD_REF, ENGINE_LLAMA_CPP_REF),
        (ENGINE_LLAMA_CPP_REF, BuildState.CURRENT, None, ENGINE_LLAMA_CPP_REF),
        (NEW_REF, BuildState.NEWER, None, ENGINE_LLAMA_CPP_REF),
        (f"b{OLD_BUILD}", BuildState.OLDER, f"b{OLD_BUILD}", LLAMA_CPP_BASE_BUILD),
        (LLAMA_CPP_BASE_BUILD, BuildState.CURRENT, None, LLAMA_CPP_BASE_BUILD),
        ("dev-abc", BuildState.UNKNOWN, None, LLAMA_CPP_BASE_BUILD),
    ],
)
def test_a_wheel_engine_is_identified_by_its_pin_ref(
    ref: str,
    state: BuildState,
    build: str | None,
    pinned: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _wheel(tmp_path, monkeypatch, ref)
    found = server_build()
    assert found is not None
    assert (found.state, found.build, found.pinned_build) == (state, build, pinned)


@pytest.mark.parametrize("pin", [None, "something-else"])
def test_a_wheel_without_a_usable_pin_is_unknown(
    pin: str | None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _wheel(tmp_path, monkeypatch, None, pin)
    found = server_build()
    assert found is not None
    assert found.state is BuildState.UNKNOWN


@pytest.mark.parametrize(
    ("version", "state"),
    [
        (f"1.{OLD_BUILD}.1", BuildState.OLDER),
        (f"1.{BASE}.1", BuildState.CURRENT),
        (f"1.{BASE + 1}.1", BuildState.NEWER),
        ("0+gitacb18b1", BuildState.UNKNOWN),
        (f"2.{OLD_BUILD}.1", BuildState.UNKNOWN),
    ],
)
def test_a_pack_engine_is_identified_by_its_version(
    version: str, state: BuildState, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _pack(tmp_path, monkeypatch, version)
    found = server_build()
    assert found is not None
    assert (found.source, found.state) == (binary.EngineSource.PACK, state)


def test_an_older_pack_says_that_no_newer_pack_is_published(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _pack(tmp_path, monkeypatch, f"1.{OLD_BUILD}.1")
    found = server_build()
    assert found is not None
    expected = f"No llama.cpp pack at build {LLAMA_CPP_BASE_BUILD} or newer is published yet."
    assert found.remedy == expected


def test_no_engine_has_no_build(_host: list[str]) -> None:
    assert server_build() is None
    assert _host == []


def test_a_configured_path_that_is_no_file_has_no_build(tmp_path: Path) -> None:
    cfg.llama_server_path = str(tmp_path / "absent")
    assert server_build() is None
    assert not binary.llama_server_ready()


def _list_json() -> dict[str, Any]:
    result = CliRunner().invoke(cli_app, ["--json", "engine", "list"])
    assert result.exit_code == 0, result.output
    return json.loads(result.output.strip().splitlines()[-1])


def test_every_list_surface_reports_the_same_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server = _override(tmp_path, _new(OLD_BUILD))
    # The CLI reads its settings again, so the path comes from the environment.
    monkeypatch.setenv("LILBEE_LLAMA_SERVER_PATH", str(server))
    record = _list_json()["server_build"]
    cfg.mcp_engines_enabled = True
    assert record == {
        "source": "override",
        "file": str(server),
        "build": f"b{OLD_BUILD}",
        "pinned_build": LLAMA_CPP_BASE_BUILD,
        "state": "older",
        "remedy": "Point LILBEE_LLAMA_SERVER_PATH at a newer llama-server, or unset it.",
    }
    assert engine_list_tool()["server_build"] == record
    message = str(server_build().message)  # type: ignore[union-attr]
    text = CliRunner().invoke(cli_app, ["engine", "list"], env={"COLUMNS": "600"})
    assert message in text.output
    assert message in engine_commands._builds_text()


def test_a_current_engine_adds_no_line_to_the_list(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LILBEE_LLAMA_SERVER_PATH", str(_override(tmp_path, _new(BASE))))
    text = CliRunner().invoke(cli_app, ["engine", "list"], env={"COLUMNS": "600"})
    assert PHRASE not in text.output
    assert PHRASE not in engine_commands._builds_text()


def test_no_engine_lists_a_null_server_build() -> None:
    assert _list_json()["server_build"] is None


def test_an_engine_list_names_the_route_and_the_tool_for_the_install_command() -> None:
    payload = {
        "damaged": [],
        "notice": None,
        "server_build": {"remedy": "Run 'lilbee engine install llama.cpp'."},
    }
    over_http = name_engine_list(payload, name_routes)["server_build"]["remedy"]
    assert "POST /api/engines/install" in over_http
    over_mcp = name_engine_list(payload, name_tools)["server_build"]["remedy"]
    assert "the engine_install tool" in over_mcp
    empty = {"damaged": [], "notice": None, "server_build": None}
    assert name_engine_list(empty, name_routes)["server_build"] is None


def test_the_text_list_with_no_engine_says_nothing_of_a_build() -> None:
    result = CliRunner().invoke(cli_app, ["engine", "list"], env={"COLUMNS": "600"})
    assert result.exit_code == 0, result.output
    assert engine_service.NO_BUILDS in result.output
    assert PHRASE not in result.output
    assert PHRASE not in engine_commands._builds_text()


def _warnings() -> list[str]:
    return [
        w.line
        for w in get_services().provider.health_warnings()
        if w.code == WarningCode.ENGINE_OUTDATED
    ]


def test_an_older_path_engine_warns_before_any_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, _host: list[str]
) -> None:
    _on_path(tmp_path, monkeypatch, _new(OLD_BUILD))
    assert _warnings() == [server_build().message]  # type: ignore[union-attr]
    assert _host == []


@pytest.mark.parametrize("text", [_new(BASE), _new(BASE + 1), _new(1)])
def test_an_engine_that_is_not_older_warns_of_nothing(
    text: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _on_path(tmp_path, monkeypatch, text)
    assert _warnings() == []


def test_a_file_the_user_chose_warns_of_nothing(tmp_path: Path) -> None:
    _override(tmp_path, _new(OLD_BUILD))
    assert _warnings() == []


@pytest.mark.parametrize(
    ("chat", "embed", "warns"),
    [
        (REMOTE_MODEL, "ollama/nomic-embed-text", False),
        ("mlx-community/chat#mlx", "", False),
        (REMOTE_MODEL, LOCAL_MODEL, True),
        ("", "", True),
    ],
)
def test_health_is_silent_when_no_configured_model_runs_on_llama_server(
    chat: str, embed: str, warns: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _on_path(tmp_path, monkeypatch, _new(OLD_BUILD))
    cfg.chat_model = chat
    cfg.embedding_model = embed
    assert bool(_warnings()) is warns


async def test_health_reads_the_engine_warnings_off_the_event_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    on_loop: list[bool] = []

    def read() -> list[Any]:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            on_loop.append(False)
        else:
            on_loop.append(True)
        return []

    monkeypatch.setattr(get_services().provider, "health_warnings", read)
    await handlers.health()
    assert on_loop == [False]


def _failed_load(tail: str, monkeypatch: pytest.MonkeyPatch, profile: Any = None) -> str:
    monkeypatch.setattr(client_mod, "_upstream_failure_tail", lambda _resp: tail)
    client = _unprobed_client()
    if profile is not None:
        client._profile = profile
    response = httpx.Response(500, text='{"error": "upstream command exited prematurely"}')
    with pytest.raises(ProviderError) as raised:
        client._raise_for_status(response)
    return str(raised.value)


@pytest.mark.parametrize(
    "tail",
    ["error loading model: unknown pre-tokenizer inkling2", "GGML_ASSERT failed"],
)
def test_a_failed_load_on_an_older_engine_adds_the_likely_cause(
    tail: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _override(tmp_path, _new(OLD_BUILD))
    text = _failed_load(tail, monkeypatch)
    assert server_build().failed_load_sentence in text  # type: ignore[union-attr,operator]


@pytest.mark.parametrize(
    ("tail", "kind"),
    [
        ("cudaMalloc failed: out of memory", ProviderErrorKind.CAPACITY),
        ("couldn't bind HTTP server socket: address in use", ProviderErrorKind.PORT_CONFLICT),
        (
            "llama-server: error while loading shared libraries: libx.so: cannot open shared "
            "object file",
            ProviderErrorKind.MISSING_LIBRARY,
        ),
        ("Illegal instruction", ProviderErrorKind.CPU_UNSUPPORTED),
    ],
)
def test_a_failed_load_that_never_reached_the_model_blames_no_old_engine(
    tail: str,
    kind: ProviderErrorKind,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _override(tmp_path, _new(OLD_BUILD))
    assert client_mod.classify_upstream_death(tail) is kind
    assert PHRASE not in _failed_load(tail, monkeypatch)


def test_a_failed_load_on_a_current_engine_adds_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _override(tmp_path, _new(BASE))
    assert PHRASE not in _failed_load("GGML_ASSERT failed", monkeypatch)


def test_another_engine_blames_no_old_llama_server(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _override(tmp_path, _new(OLD_BUILD))
    profile = ik_llama.ADAPTER.request_profile(WorkerRole.CHAT)
    assert PHRASE not in _failed_load("GGML_ASSERT failed", monkeypatch, profile)


class _SettingsApp(LilbeeAppHost):
    def on_mount(self) -> None:
        self.push_screen(SettingsScreen())


@pytest.mark.parametrize(("build", "shown"), [(OLD_BUILD, True), (BASE, False)])
@pytest.mark.parametrize("size", [(80, 40), (200, 60)])
async def test_the_engines_tab_names_an_older_engine(
    size: tuple[int, int], build: int, shown: bool, tmp_path: Path
) -> None:
    server = _override(tmp_path, _new(build))
    app = _SettingsApp()
    async with app.run_test(size=size) as pilot:
        await pilot.pause()
        app.screen.query_one("#settings-tabs", TabbedContent).active = ENGINES_PANE_ID
        hint = app.screen.query_one("#engines-hint", Static)
        table = app.screen.query_one("#engines-table", DataTable)
        assert await wait_until(pilot, lambda: table.row_count > 0, timeout=20)
        text = str(hint.render())
    assert (PHRASE in text) is shown
    assert (str(server) in text) is shown


def _unreadable_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A set llama-server path whose folder refuses the stat, on every platform."""
    server = tmp_path / "closed" / _SERVER_NAME
    real_is_file = Path.is_file

    def is_file(path: Path) -> bool:
        if path == server:
            raise PermissionError(13, "Permission denied", str(path))
        return real_is_file(path)

    monkeypatch.setattr(Path, "is_file", is_file)
    monkeypatch.setenv("LILBEE_LLAMA_SERVER_PATH", str(server))
    cfg.llama_server_path = str(server)
    return server


def test_a_set_path_that_cannot_be_read_is_a_provider_error_at_launch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server = _unreadable_path(tmp_path, monkeypatch)
    with pytest.raises(ProviderError, match="LILBEE_LLAMA_SERVER_PATH cannot be read") as caught:
        binary.resolve_llama_server()
    assert str(server) in str(caught.value)
    assert not binary.llama_server_ready()
    assert server_build() is None


def test_the_engine_list_notes_a_set_path_that_cannot_be_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server = _unreadable_path(tmp_path, monkeypatch)
    note = (
        f"LILBEE_LLAMA_SERVER_PATH cannot be read: {server} (Permission denied). "
        "Correct or clear it."
    )
    assert note in str(_list_json()["notice"])
    text = CliRunner().invoke(cli_app, ["engine", "list"], env={"COLUMNS": "600"})
    assert text.exit_code == 0, text.output
    assert note in text.output
    assert note in engine_commands._builds_text()


def test_the_engine_list_notes_a_set_path_that_is_no_file(tmp_path: Path) -> None:
    cfg.llama_server_path = str(tmp_path / "absent")
    assert f"is not a file: {tmp_path / 'absent'}" in full_text(engine_service.engine_list().notice)


@pytest.mark.parametrize(
    ("tail", "refused"),
    [
        ("error loading model: unknown pre-tokenizer type: 'inkling2'", True),
        ("llama_model_load: error loading model: missing tensor 'blk.0.ffn_gate.weight'", True),
        ("done_getting_tensors: wrong number of tensors; expected 291, got 290", True),
        ("warning: missing tensor 'output.weight', using the tied one", False),
        ("GGML_ASSERT failed", False),
    ],
)
def test_a_load_that_the_model_file_ends_is_told_apart(
    tail: str, refused: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(client_mod, "_upstream_failure_tail", lambda _resp: tail)
    response = httpx.Response(500, text='{"error": "upstream command exited prematurely"}')
    with pytest.raises(ProviderError) as raised:
        _unprobed_client()._raise_for_status(response)
    assert isinstance(raised.value, client_mod.ModelRefusedError) is refused

"""An upgrade of lilbee keeps an installed engine until the build of the new pin is installed."""

from __future__ import annotations

import json
import socket
from pathlib import Path
from typing import Any

import pytest
from textual.widgets import DataTable, Static, TabbedContent
from typer.testing import CliRunner

from lilbee import mcp_server
from lilbee.app import engine_choice, engine_service
from lilbee.app.services import get_services
from lilbee.catalog import runnable
from lilbee.catalog.types import ModelFormat
from lilbee.cli.app import app as cli_app
from lilbee.cli.tui import engine_commands
from lilbee.cli.tui.screens.settings import SettingsScreen
from lilbee.cli.tui.screens.settings_engines import ENGINES_PANE_ID
from lilbee.cli.tui.widgets.confirm_dialog import ConfirmDialog
from lilbee.core.client_text import full_text
from lilbee.core.config import cfg
from lilbee.modelhub import models
from lilbee.providers.fleet import binary, engine_manifest
from lilbee.providers.fleet.engine_store import (
    RECORD_NAME,
    EngineStore,
    engines_root,
    prune_engines,
)
from lilbee.providers.fleet.engines import LLAMA, choice
from lilbee.providers.fleet.engines.base import EngineName
from lilbee.providers.fleet.host_caps import collect
from lilbee.providers.roles import WorkerRole
from lilbee.server.routes import engines as engine_routes
from tests._async_wait import wait_until
from tests._lilbee_app_test_host import LilbeeAppHost
from tests.conftest import install_fake_model
from tests.test_engine_server_build import _unreadable_path

_OLD_VERSION = "0.0.1"
_NAME = EngineName.MISTRAL
_COMMAND = f"lilbee engine install {_NAME}"


@pytest.fixture(autouse=True)
def _host(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A Linux CPU host with an engines folder of its own."""
    cfg.models_dir = tmp_path / "models"
    monkeypatch.setenv("LILBEE_DATA", str(tmp_path / "data"))
    monkeypatch.setenv("LILBEE_ENGINE_DIR", str(tmp_path / "slot"))
    host = collect(
        system="Linux",
        machine="x86_64",
        cpu_info={"flags": ["avx2"], "brand_raw": "Test CPU"},
        nvidia=None,
    )
    monkeypatch.setattr(runnable, "session_host", lambda: host)


def _pin_parts(name: EngineName = _NAME) -> tuple[str, str, str]:
    """The version, backend and cell digest that the pin of the engine names here."""
    lock = choice.host_lock(choice.ADAPTERS[name].pin_record(), runnable.session_host())
    return lock.version, lock.backend, lock.sha256


def _place(version: str, backend: str, digest: str = "0" * 64, name: EngineName = _NAME) -> Path:
    """Lay one complete build out as the store does: a folder and its record."""
    folder = engines_root(cfg.models_dir) / name / f"{version}-{backend}"
    folder.mkdir(parents=True)
    record = {
        "engine": name.value,
        "version": version,
        "backend": backend,
        "sha256": digest,
        "licences": ["MIT"],
        "installed_at": "2026-11-17T00:00:00+00:00",
        "binary": None,
    }
    (folder / RECORD_NAME).write_text(json.dumps(record), encoding="utf-8")
    return folder


def _old_llama_pack() -> Path:
    return _place(_OLD_VERSION, "cpu", name=EngineName.LLAMA)


def _llama_pack_that_runs() -> Path:
    """A pack of the pin version and backend from another download, with its server."""
    lock = choice.host_lock(LLAMA.pack_pin(), runnable.session_host())
    folder = _place(lock.version, lock.backend, name=EngineName.LLAMA)
    _record(folder, binary="bin/llama-server")
    (folder / "bin").mkdir()
    server = folder / "bin" / "llama-server"
    server.write_text("#!/bin/sh\n", encoding="utf-8")
    server.chmod(0o755)
    return folder


def _record(folder: Path, **changes: str) -> None:
    record = json.loads((folder / RECORD_NAME).read_text(encoding="utf-8"))
    (folder / RECORD_NAME).write_text(json.dumps(record | changes), encoding="utf-8")


def _llama_states() -> list[engine_service.EngineState]:
    return [r.state for r in engine_service.engine_rows() if r.engine == EngineName.LLAMA]


def _old_build() -> Path:
    return _place(_OLD_VERSION, _pin_parts()[1])


def _versions() -> list[str]:
    return [b.version for b in EngineStore(engines_root(cfg.models_dir)).installed()]


def test_a_start_keeps_the_old_build_until_the_pin_build_is_installed() -> None:
    old = _old_build()
    assert prune_engines(cfg.models_dir) == []
    assert old.is_dir()

    _place(*_pin_parts())

    assert prune_engines(cfg.models_dir) == [old]
    assert _versions() == [_pin_parts()[0]]


def test_a_pin_build_from_another_wheel_keeps_the_older_build() -> None:
    old = _old_build()
    _place(*_pin_parts()[:2])
    assert prune_engines(cfg.models_dir) == []
    assert old.is_dir()


def test_the_engine_list_names_the_install_command_on_each_surface() -> None:
    _old_build()

    text = CliRunner().invoke(cli_app, ["engine", "list"], env={"COLUMNS": "600"})
    assert text.exit_code == 0, text.output
    assert _COMMAND in text.output
    as_json = CliRunner().invoke(cli_app, ["--json", "engine", "list"])
    assert _COMMAND in json.loads(as_json.output.strip().splitlines()[-1])["notice"]
    assert _COMMAND in engine_commands._builds_text()
    assert _versions() == [_OLD_VERSION]


async def test_the_rest_and_mcp_lists_name_their_own_install(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _old_build()
    monkeypatch.setattr(cfg, "mcp_engines_enabled", True)

    rest = str((await engine_routes.engine_builds_route.fn()).notice)
    tool = str(mcp_server.engine_list_tool()["notice"])

    assert "POST /api/engines/install" in rest
    assert "engine_install" in tool


def test_an_engine_that_was_never_installed_adds_no_notice() -> None:
    assert engine_service.engine_list().notice is None


class _SettingsApp(LilbeeAppHost):
    def on_mount(self) -> None:
        self.push_screen(SettingsScreen())


async def test_the_engines_tab_names_the_install_command() -> None:
    _old_build()
    app = _SettingsApp()
    async with app.run_test(size=(200, 60)) as pilot:
        await pilot.pause()
        app.screen.query_one("#settings-tabs", TabbedContent).active = ENGINES_PANE_ID
        hint = app.screen.query_one("#engines-hint", Static)
        table = app.screen.query_one("#engines-table", DataTable)
        assert await wait_until(pilot, lambda: table.row_count > 0, timeout=20)
        assert "/engine install mistral.rs" in str(hint.render())


def _chosen(preferred: str, installed: choice.InstalledEngines) -> choice.EngineChoice:
    return choice.choose_engine(
        fmt=ModelFormat.GGUF,
        host=runnable.session_host,
        installed=installed,
        preferred=preferred,
        override=None,
        outdated=choice.outdated_engines(installed),
    )


@pytest.mark.parametrize(
    "installed",
    [{}, {EngineName.LLAMA: frozenset({ModelFormat.GGUF})}],
    ids=["no-engine-loads-it", "llama-takes-over"],
)
def test_an_engine_start_names_the_install_command(installed: dict[Any, Any]) -> None:
    _old_build()
    notice = _chosen(_NAME, installed).notice
    assert notice is not None
    assert _COMMAND in notice


def test_a_start_with_no_choice_names_the_old_engine_that_loads_the_format() -> None:
    _old_build()
    chosen = _chosen(choice.AUTO, {})
    assert chosen.name is None
    assert _COMMAND in str(chosen.notice)


_TWO_OLD_ADVICE = (
    "The installed ik_llama.cpp build is not the one this lilbee uses. "
    "Run lilbee engine install ik_llama.cpp. "
    "The installed mistral.rs build is not the one this lilbee uses. "
    "Run lilbee engine install mistral.rs."
)


def _two_old_builds() -> None:
    for name in (EngineName.IK_LLAMA, EngineName.MISTRAL):
        _place(_OLD_VERSION, _pin_parts(name)[1], name=name)


def test_the_list_notice_names_each_old_engine() -> None:
    _two_old_builds()
    assert engine_service.engine_list().notice == _TWO_OLD_ADVICE


def test_the_start_hint_names_each_old_engine_that_loads_the_format() -> None:
    _two_old_builds()
    notice = _chosen(choice.AUTO, {}).notice
    assert notice == f"No installed engine loads the gguf format. {_TWO_OLD_ADVICE}"


def test_an_engine_list_makes_no_network_request(monkeypatch: pytest.MonkeyPatch) -> None:
    asked: list[object] = []

    def refuse(*args: object, **_kwargs: object) -> Any:
        asked.append(args)
        raise OSError("no network in this test")

    monkeypatch.setattr(socket, "getaddrinfo", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    _old_build()

    assert CliRunner().invoke(cli_app, ["engine", "list"]).exit_code == 0

    assert asked == []


def _no_engine_loads_anything(monkeypatch: pytest.MonkeyPatch) -> None:
    for module in (choice, engine_choice, models):
        monkeypatch.setattr(module, "installed_engines", dict)


def test_a_model_run_names_the_install_command(monkeypatch: pytest.MonkeyPatch) -> None:
    _old_build()
    _no_engine_loads_anything(monkeypatch)
    cfg.chat_model = install_fake_model("tiny/Tiny-1B-GGUF", "tiny-1b-Q4_K_M.gguf", "chat")

    notice = engine_choice.resolve_engines(cfg).choices[WorkerRole.CHAT].notice

    assert _COMMAND in str(notice)


def test_a_format_with_no_engine_names_the_install_command() -> None:
    _old_build()

    with pytest.raises(choice.NoEngineError, match=_COMMAND):
        engine_choice.engine_for_format(ModelFormat.GGUF, cfg, installed={})


def test_a_pull_with_no_engine_names_the_install_command(monkeypatch: pytest.MonkeyPatch) -> None:
    _old_build()
    _no_engine_loads_anything(monkeypatch)
    monkeypatch.setattr("lilbee.modelhub.model_manager.classify_all_remote_models", lambda: [])
    install_fake_model("tiny/Tiny-1B-GGUF", "tiny-1b-Q4_K_M.gguf", "chat")

    with pytest.raises(RuntimeError, match=_COMMAND):
        models.ensure_chat_model(hf_client=get_services().hf_client, describe=repr)


@pytest.mark.parametrize("name", list(choice.ADAPTERS))
def test_the_install_advice_of_each_engine_is_no_internal_error(name: EngineName) -> None:
    advice = choice.install_advice(choice.ADAPTERS[name], runnable.session_host())
    assert "pin record is not usable" not in advice


def test_an_old_llama_pack_leads_to_the_install_command() -> None:
    _old_llama_pack()
    assert engine_service.engine_list().notice == (
        "The installed llama.cpp build is not the one this lilbee uses. "
        "Run lilbee engine install llama.cpp."
    )


def test_the_advice_for_no_assigned_engine_leaves_out_the_engine_in_the_package() -> None:
    advice = choice.install_any_advice(runnable.session_host())
    assert "lilbee engine install llama.cpp" not in advice


def test_a_host_with_an_unread_platform_is_offered_no_llama_pack() -> None:
    unread = collect(system="Plan9", machine="x86_64", cpu_info={}, nvidia=None)
    assert not choice.install_offered(EngineName.LLAMA, unread)


def test_the_tab_offers_an_install_for_a_llama_pack_that_runs_and_differs() -> None:
    old = _llama_pack_that_runs()
    assert _llama_states() == [
        engine_service.EngineState.NOT_INSTALLED,
        engine_service.EngineState.DIFFERS_FROM_PIN,
    ]
    assert old.is_dir()


def test_the_tab_offers_an_install_for_an_old_llama_pack_beside_a_server_on_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _old_llama_pack()
    server = str(tmp_path / "llama-server")
    monkeypatch.setattr(
        binary.shutil, "which", lambda name: server if name == "llama-server" else None
    )
    assert _llama_states() == [
        engine_service.EngineState.NOT_INSTALLED,
        engine_service.EngineState.DIFFERS_FROM_PIN,
        engine_service.EngineState.BUNDLED,
    ]


def test_the_tab_keeps_the_bundled_row_for_a_set_server_and_offers_no_pack(
    tmp_path: Path,
) -> None:
    _old_llama_pack()
    server = tmp_path / "llama-server"
    server.write_text("#!/bin/sh\n", encoding="utf-8")
    cfg.llama_server_path = str(server)
    assert _llama_states() == [
        engine_service.EngineState.DIFFERS_FROM_PIN,
        engine_service.EngineState.BUNDLED,
    ]


def test_the_tab_shows_no_bundled_row_beside_the_pack_that_runs() -> None:
    folder = _llama_pack_that_runs()
    lock = choice.host_lock(LLAMA.pack_pin(), runnable.session_host())
    _record(folder, sha256=lock.sha256)
    assert _llama_states() == [engine_service.EngineState.INSTALLED]


def _server_on_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    server = str(tmp_path / "llama-server")
    monkeypatch.setattr(
        binary.shutil, "which", lambda name: server if name == "llama-server" else None
    )


def _old_glibc(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(engine_manifest, "host_os_version", lambda _os: "2.17")


def test_an_unread_session_host_refuses_the_llama_pack(monkeypatch: pytest.MonkeyPatch) -> None:
    unread = collect(system="Plan9", machine="x86_64", cpu_info={}, nvidia=None)
    monkeypatch.setattr(runnable, "session_host", lambda: unread)
    assert not choice.install_answer(LLAMA, unread).ok


def test_an_old_glibc_is_offered_no_llama_pack(monkeypatch: pytest.MonkeyPatch) -> None:
    _old_glibc(monkeypatch)
    assert not choice.install_offer(LLAMA, runnable.session_host()).ok


def test_the_install_row_of_a_missing_llama_names_the_pack() -> None:
    (row,) = [r for r in engine_service.engine_rows() if r.engine == EngineName.LLAMA]
    assert row.backend == "cpu"
    assert row.download_bytes


def test_the_tab_offers_no_pack_when_no_llama_build_is_installed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _server_on_path(tmp_path, monkeypatch)
    assert _llama_states() == [engine_service.EngineState.BUNDLED]


def test_the_tab_offers_no_pack_that_an_old_glibc_cannot_install(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _old_llama_pack()
    _server_on_path(tmp_path, monkeypatch)
    _old_glibc(monkeypatch)
    assert _llama_states() == [
        engine_service.EngineState.DIFFERS_FROM_PIN,
        engine_service.EngineState.BUNDLED,
    ]


def _pinned_llama_pack() -> Path:
    folder = _llama_pack_that_runs()
    _record(folder, sha256=choice.host_lock(LLAMA.pack_pin(), runnable.session_host()).sha256)
    return folder


_FIX_PATH = "Correct or clear it."


def _set_path_that_is_no_file(tmp_path: Path) -> str:
    cfg.llama_server_path = str(tmp_path / "absent")
    return f"LILBEE_LLAMA_SERVER_PATH is not a file: {cfg.llama_server_path}. " + _FIX_PATH


def test_a_broken_set_path_leaves_the_pinned_pack_alone(tmp_path: Path) -> None:
    _pinned_llama_pack()
    refusal = _set_path_that_is_no_file(tmp_path)
    listed = engine_service.engine_list()
    assert full_text(listed.notice) == refusal
    assert [b.differs_from_pin for b in listed.builds] == [False]
    assert _llama_states() == [engine_service.EngineState.INSTALLED]


def _wheel(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    server = tmp_path / "wheel-llama-server"
    server.write_text("#!/bin/sh\n", encoding="utf-8")
    server.chmod(0o755)
    monkeypatch.setattr(binary, "_bundled_tool", lambda _tool: server)


def _break_set_path(kind: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    """Set a llama-server path that cannot serve; return the reason every surface gives."""
    if kind == "unreadable":
        server = _unreadable_path(tmp_path, monkeypatch)
        reason = f"LILBEE_LLAMA_SERVER_PATH cannot be read: {server} (Permission denied)."
        return f"{reason} {_FIX_PATH}"
    refusal = _set_path_that_is_no_file(tmp_path)
    # The command reads the config again, so the path goes in the environment too.
    monkeypatch.setenv("LILBEE_LLAMA_SERVER_PATH", cfg.llama_server_path)
    if kind == "folder":
        Path(cfg.llama_server_path).mkdir()
    return refusal


def _cli_llama_lines() -> tuple[list[str], str]:
    """The llama.cpp lines of ``engine list``, and its whole output."""
    result = CliRunner().invoke(cli_app, ["engine", "list"], env={"COLUMNS": "900"})
    assert result.exit_code == 0, result.output
    lines = [line for line in result.output.splitlines() if line.startswith(EngineName.LLAMA)]
    return lines, result.output


@pytest.mark.parametrize("wheel", [False, True], ids=["no wheel", "wheel"])
@pytest.mark.parametrize("kind", ["missing", "folder", "unreadable"])
def test_the_list_command_shows_the_pinned_pack_and_why_the_set_path_fails(
    kind: str, wheel: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _pinned_llama_pack()
    if wheel:
        _wheel(tmp_path, monkeypatch)
    refusal = _break_set_path(kind, tmp_path, monkeypatch)
    pin = choice.host_lock(LLAMA.pack_pin(), runnable.session_host())
    lines, output = _cli_llama_lines()
    assert lines == [f"llama.cpp {pin.version} ({pin.backend})"]
    assert refusal in output
    assert engine_service.DIFFERS_FROM_PIN_TEXT not in output


def test_the_list_command_marks_only_the_old_pack_under_a_broken_set_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _old_llama_pack()
    _pinned_llama_pack()
    refusal = _break_set_path("missing", tmp_path, monkeypatch)
    pin = choice.host_lock(LLAMA.pack_pin(), runnable.session_host())
    lines, output = _cli_llama_lines()
    assert refusal in output
    assert lines == [
        f"llama.cpp {_OLD_VERSION} (cpu), differs from the pin",
        f"llama.cpp {pin.version} ({pin.backend})",
    ]


def test_an_install_under_a_broken_set_path_and_a_wheel_asks_for_no_second_install(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _wheel(tmp_path, monkeypatch)
    refusal = _set_path_that_is_no_file(tmp_path)
    with pytest.raises(engine_service.EngineInstallRefusedError) as refused:
        engine_service.install(EngineName.LLAMA.value)
    assert str(refused.value) == (
        f"{refusal} Engine llama.cpp ships with lilbee. There is nothing to install."
    )


def test_a_broken_set_path_offers_no_install_for_an_old_pack(tmp_path: Path) -> None:
    _old_llama_pack()
    refusal = _set_path_that_is_no_file(tmp_path)
    assert full_text(engine_service.engine_list().notice) == refusal
    assert _llama_states() == [engine_service.EngineState.DIFFERS_FROM_PIN]


def test_a_broken_set_path_shows_no_row_without_a_pack_and_lists_llama_as_absent(
    tmp_path: Path,
) -> None:
    _set_path_that_is_no_file(tmp_path)
    assert _llama_states() == []
    assert EngineName.LLAMA in engine_service.engine_list().not_installed


def test_an_install_under_a_broken_set_path_is_refused_with_the_path(tmp_path: Path) -> None:
    refusal = _set_path_that_is_no_file(tmp_path)
    with pytest.raises(engine_service.EngineInstallRefusedError) as refused:
        engine_service.install(EngineName.LLAMA.value)
    assert str(refused.value) == f"{refusal[:-1]}, then install llama.cpp again."


def test_an_install_refusal_adds_no_second_period(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg.llama_server_path = "llama-server"
    refusal = "Cannot read it. Correct or clear it."
    monkeypatch.setattr(engine_service, "configured_server_refusal", lambda: refusal)
    with pytest.raises(engine_service.EngineInstallRefusedError) as refused:
        engine_service.install(EngineName.LLAMA.value)
    assert str(refused.value) == (
        "Cannot read it. Correct or clear it, then install llama.cpp again."
    )


@pytest.mark.parametrize("supplier", ["wheel", "set path", "broken set path"])
def test_a_damaged_llama_folder_names_no_install_that_would_be_refused(
    supplier: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (engines_root(cfg.models_dir) / EngineName.LLAMA / "1.0-cpu").mkdir(parents=True)
    server = tmp_path / "llama-server"
    server.write_text("#!/bin/sh\n", encoding="utf-8")
    server.chmod(0o755)
    if supplier == "wheel":
        monkeypatch.setattr(binary, "_bundled_tool", lambda _tool: server)
    else:
        cfg.llama_server_path = str(server if supplier == "set path" else tmp_path / "absent")
    (damaged,) = engine_service.damaged_folders()
    assert str(damaged).endswith("If they do not, remove it.")


def test_a_damaged_llama_folder_names_the_install_that_would_run() -> None:
    (engines_root(cfg.models_dir) / EngineName.LLAMA / "1.0-cpu").mkdir(parents=True)
    (damaged,) = engine_service.damaged_folders()
    assert str(damaged).endswith("remove it and run 'lilbee engine install llama.cpp'.")


def test_the_tab_offers_no_install_when_one_llama_pack_is_the_pinned_one() -> None:
    _old_llama_pack()
    _pinned_llama_pack()
    assert engine_service.EngineState.NOT_INSTALLED not in _llama_states()


def test_the_notes_of_the_engine_list_stand_apart(tmp_path: Path) -> None:
    _old_build()
    refusal = _set_path_that_is_no_file(tmp_path)
    notice = full_text(engine_service.engine_list().notice)
    assert notice.startswith(f"{refusal} The installed {_NAME} build")


async def test_the_install_row_of_the_llama_pack_asks_to_download_it() -> None:
    _llama_pack_that_runs()
    app = _SettingsApp()
    async with app.run_test(size=(200, 60)) as pilot:
        await pilot.pause()
        app.screen.query_one("#settings-tabs", TabbedContent).active = ENGINES_PANE_ID
        table = app.screen.query_one("#engines-table", DataTable)
        assert await wait_until(pilot, lambda: table.row_count > 0, timeout=20)
        keys = [str(k.value) for k in table.rows]
        row = next(
            i for i, k in enumerate(keys) if k.startswith("llama.cpp|") and "not_installed" in k
        )
        assert str(table.get_row_at(row)[6]) == "Install"
        table.focus()
        table.move_cursor(row=row)
        await pilot.press("enter")
        assert await wait_until(pilot, lambda: isinstance(app.screen, ConfirmDialog), timeout=10)

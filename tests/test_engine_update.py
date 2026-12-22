"""Engine updates: the start check, the offer for one build, the pinned version and the service."""

from __future__ import annotations

import dataclasses
import http.server
import json
import stat
import subprocess
import sys
import threading
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from typer.testing import CliRunner

from lilbee._generated.engine_pins import TEI_VERSION
from lilbee.app import engine_service
from lilbee.cli import app as cli_app
from lilbee.cli.tui.engine_commands import run_engine_command
from lilbee.core import settings
from lilbee.core.config import cfg
from lilbee.core.config.model import ENGINE_INDEX_URL
from lilbee.providers.base import ProviderError
from lilbee.providers.fleet import engine_index, engine_manifest, engine_update
from lilbee.providers.fleet.devices import DeviceProbe
from lilbee.providers.fleet.engine_index import (
    CACHE_NAME,
    PUBLISHED,
    compiled_rows,
    fetch_index,
)
from lilbee.providers.fleet.engine_store import InstalledEngine, engines_root
from lilbee.providers.fleet.engine_update import (
    StartCheckError,
    candidate_lock,
    newer_pack,
    offer_rows,
    start_check,
)
from lilbee.providers.fleet.gpu_env import engine_environ
from lilbee.providers.fleet.host_caps import Feature, HostArch, HostCaps, HostOS
from tests._engine_index_refresh import wait_for_refresh
from tests.test_engine_index import _base, _row

HOST = HostCaps(
    os=HostOS.LINUX,
    arch=HostArch.X86_64,
    avx2=Feature(present=True),
    neon=Feature(present=False),
    gpus=(),
    nvidia_driver_cuda=None,
    nvidia_reason="",
    nvidia_known=True,
)
UPDATE = engine_service.EngineUpdate("tei", "1.9.4", "cpu", "1.9.5", "tei-1.9.5.whl")


def _script(path: Path, code: int) -> Path:
    path.write_text(f"#!/bin/sh\nexit {code}\n", encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def _adapter(probe: DeviceProbe | Exception) -> MagicMock:
    adapter = MagicMock()
    adapter.runtime_env.return_value = {}
    if isinstance(probe, Exception):
        adapter.discover_devices.side_effect = probe
    else:
        adapter.discover_devices.return_value = probe
    return adapter


NO_LISTING = DeviceProbe([], "", has_listing=False)
ANSWERED = DeviceProbe([], "", spoke_protocol=True)


@pytest.mark.skipif(sys.platform == "win32", reason="the binary is a shell script")
def test_start_check_passes_a_binary_that_exits_zero(tmp_path: Path) -> None:
    start_check(_adapter(NO_LISTING), _script(tmp_path / "server", 0))


@pytest.mark.skipif(sys.platform == "win32", reason="the binary is a shell script")
def test_start_check_names_the_exit_code_of_a_binary_that_fails(tmp_path: Path) -> None:
    with pytest.raises(StartCheckError) as raised:
        start_check(_adapter(NO_LISTING), _script(tmp_path / "server", 3))
    assert str(raised.value) == "It did not start: it exited with code 3."


def test_start_check_names_a_binary_that_cannot_run(tmp_path: Path) -> None:
    with pytest.raises(StartCheckError, match="did not start"):
        start_check(_adapter(NO_LISTING), tmp_path / "missing")


def test_start_check_names_a_binary_that_hangs(tmp_path: Path) -> None:
    hang = subprocess.TimeoutExpired("server", 1)
    with (
        patch.object(engine_update.subprocess, "run", side_effect=hang),
        pytest.raises(StartCheckError, match="did not start"),
    ):
        start_check(_adapter(NO_LISTING), tmp_path / "server")


def test_start_check_runs_the_binary_with_the_adapter_environment_and_a_limit(
    tmp_path: Path,
) -> None:
    binary = tmp_path / "server"
    done = subprocess.CompletedProcess([str(binary)], 0)
    adapter = _adapter(NO_LISTING)
    adapter.runtime_env.return_value = {"LD_LIBRARY_PATH": "/pack/lib"}
    with patch.object(engine_update.subprocess, "run", return_value=done) as run:
        start_check(adapter, binary)
    adapter.runtime_env.assert_called_once_with(binary)
    run.assert_called_once_with(
        [str(binary), "--help"],
        env={**engine_environ(), "LD_LIBRARY_PATH": "/pack/lib"},
        capture_output=True,
        timeout=engine_update.START_CHECK_TIMEOUT_S,
        check=False,
    )


def test_start_check_asks_the_adapter_to_probe_the_devices_of_the_binary(tmp_path: Path) -> None:
    binary = tmp_path / "server"
    adapter = _adapter(ANSWERED)
    done = subprocess.CompletedProcess([str(binary)], 0)
    with patch.object(engine_update.subprocess, "run", return_value=done):
        start_check(adapter, binary)
    adapter.discover_devices.assert_called_once_with(binary)


def test_start_check_refuses_an_adapter_probe_that_gets_no_answer(tmp_path: Path) -> None:
    binary = tmp_path / "server"
    done = subprocess.CompletedProcess([str(binary)], 0)
    with (
        patch.object(engine_update.subprocess, "run", return_value=done),
        pytest.raises(StartCheckError) as raised,
    ):
        start_check(_adapter(DeviceProbe([], "")), binary)
    assert str(raised.value) == "It did not start: it gave no answer to the device listing."


def test_start_check_names_a_probe_that_the_adapter_refuses(tmp_path: Path) -> None:
    binary = tmp_path / "server"
    done = subprocess.CompletedProcess([str(binary)], 0)
    with (
        patch.object(engine_update.subprocess, "run", return_value=done),
        pytest.raises(StartCheckError) as raised,
    ):
        start_check(_adapter(ProviderError("The probe was killed.")), binary)
    assert str(raised.value) == "It did not start: The probe was killed."


def test_offer_rows_are_the_compiled_rows_without_a_url(tmp_path: Path) -> None:
    assert offer_rows("", tmp_path / "models") == compiled_rows()


def test_offer_rows_add_the_cached_published_rows_with_a_url(tmp_path: Path) -> None:
    newer = _row(_base(), version="1.9.5")
    folder = engines_root(tmp_path / "models")
    folder.mkdir(parents=True)
    (folder / CACHE_NAME).write_text(json.dumps([newer]), encoding="utf-8")
    assert newer in offer_rows("https://example.test/list.json", tmp_path / "models")
    assert newer not in offer_rows("", tmp_path / "models")


def _installed(version: str, backend: str, sha256: str = "0" * 64) -> InstalledEngine:
    return InstalledEngine(
        "tei", version, backend, sha256, ("MIT",), "2026-12-01", Path("x"), Path("x/server")
    )


def test_newer_pack_offers_the_row_that_beats_the_installed_build() -> None:
    base = _base()
    build = _installed("1.9.4", "cpu", base["sha256"])
    row = _row(base, version="1.9.5")
    assert newer_pack(build, HOST, "0.6.5", [row], [base]) == row


def test_newer_pack_gives_nothing_for_a_host_with_an_unknown_system() -> None:
    unknown = dataclasses.replace(HOST, os=None)
    build = _installed("1.9.4", "cpu")
    assert newer_pack(build, unknown, "0.6.5", [_row(_base(), version="1.9.5")], []) is None


def test_newer_pack_gives_nothing_for_a_backend_the_host_has_no_cell_for() -> None:
    build = _installed("1.9.4", "no-such-backend")
    assert newer_pack(build, HOST, "0.6.5", [_row(_base(), version="1.9.5")], []) is None


def test_candidate_lock_takes_the_version_digest_and_cells_of_the_row() -> None:
    row = _row(_base(), version="1.9.5")
    pin = engine_service.choice.ADAPTERS[engine_service.EngineName.TEI].pin_record()
    lock = candidate_lock(pin, row, "cpu")
    assert lock.version == "1.9.5"
    assert lock.sha256 == row["sha256"]
    assert lock.backend == "cpu"


def test_the_pinned_version_stays_the_compiled_one_without_an_installed_build(
    tmp_path: Path,
) -> None:
    cfg.models_dir = tmp_path / "models"
    assert engine_manifest.pinned_version("tei", "1.9.4", HOST, "cpu") == "1.9.4"


def test_the_pinned_version_follows_an_installed_published_build(tmp_path: Path) -> None:
    cfg.models_dir = tmp_path / "models"
    newer = _row(_base(), version="1.9.5")
    folder = engines_root(tmp_path / "models")
    (folder / "tei" / "1.9.5-cpu").mkdir(parents=True)
    (folder / CACHE_NAME).write_text(json.dumps([newer]), encoding="utf-8")
    PUBLISHED.reset()
    assert engine_manifest.pinned_version("tei", "1.9.4", HOST, "cpu") == "1.9.5"


def test_the_tei_pin_record_follows_an_installed_published_build(tmp_path: Path) -> None:
    from lilbee.catalog import runnable
    from lilbee.providers.fleet.engines import tei

    cfg.models_dir = tmp_path / "models"
    folder = engines_root(tmp_path / "models")
    (folder / "tei" / "1.9.5-cpu").mkdir(parents=True)
    newer = _row(_base(), version="1.9.5")
    (folder / CACHE_NAME).write_text(json.dumps([newer]), encoding="utf-8")
    PUBLISHED.reset()
    with (
        patch.object(runnable, "session_host", return_value=HOST),
        patch.object(tei.TeiAdapter, "pick_build", return_value=tei.BuildPick("cpu", "")),
    ):
        record = tei.TeiAdapter().pin_record()
    assert record["version"] == "1.9.5"


def test_the_pinned_version_ignores_a_build_no_list_names(tmp_path: Path) -> None:
    cfg.models_dir = tmp_path / "models"
    (engines_root(tmp_path / "models") / "tei" / "9.9.9-cpu").mkdir(parents=True)
    assert engine_manifest.pinned_version("tei", "1.9.4", HOST, "cpu") == "1.9.4"


def test_the_pinned_version_keeps_the_compiled_one_while_that_build_is_installed(
    tmp_path: Path,
) -> None:
    cfg.models_dir = tmp_path / "models"
    series, patch = TEI_VERSION.rsplit(".", 1)
    next_patch = f"{series}.{int(patch) + 1}"
    for version in (TEI_VERSION, next_patch):
        (engines_root(tmp_path / "models") / "tei" / f"{version}-cpu").mkdir(parents=True)
    newer = _row(_base(), version=next_patch)
    (engines_root(tmp_path / "models") / CACHE_NAME).write_text(
        json.dumps([newer]), encoding="utf-8"
    )
    assert engine_manifest.pinned_version("tei", TEI_VERSION, HOST, "cpu") == TEI_VERSION


def test_update_refuses_an_unknown_engine() -> None:
    with pytest.raises(engine_service.EngineRefusedError):
        engine_service.update("no-such-engine")


def test_update_installs_every_offer_and_returns_them() -> None:
    with (
        patch.object(engine_service, "available_updates", return_value=[UPDATE]),
        patch.object(engine_service, "_update_one") as one,
    ):
        assert engine_service.update() == [UPDATE]
        assert engine_service.update("tei") == [UPDATE]
    assert one.call_count == 2


def test_update_of_one_engine_leaves_the_other_engines_alone() -> None:
    other = engine_service.EngineUpdate("mlx", "0.1", "metal", "0.2", "mlx-0.2.whl")
    with (
        patch.object(engine_service, "available_updates", return_value=[UPDATE, other]),
        patch.object(engine_service, "_update_one") as one,
    ):
        assert engine_service.update("tei") == [UPDATE]
    one.assert_called_once()


def _store(tmp_path: Path) -> MagicMock:
    store = MagicMock()
    store.root = engines_root(tmp_path / "models")
    return store


def test_a_build_with_no_server_is_removed_and_refused(tmp_path: Path) -> None:
    store = _store(tmp_path)
    row = _row(_base(), version="1.9.5")
    found = engine_service.EngineUpdate("tei", "1.9.4", "cpu", "1.9.5", row["file"])
    with (
        patch.object(engine_service, "offer_rows", return_value=[row]),
        patch.object(engine_service, "refresh_session_host", return_value=HOST),
        patch.object(engine_service, "host_cell", return_value="linux-x86_64-cpu"),
        patch.object(engine_service.choice, "built_tool", return_value=None),
        pytest.raises(engine_service.EngineRefusedError, match="no server"),
    ):
        engine_service._install_update(store, found, cfg, None, None, None)
    store.remove.assert_called_once()


@pytest.mark.parametrize(
    ("fault", "message"),
    [
        (engine_service.choice.PinError("no wheel"), "cannot be updated: no wheel"),
        (engine_service.ChecksumError("digest differs"), "digest differs"),
        (OSError("disk gone"), "was not updated: disk gone"),
    ],
    ids=["pin", "store", "wheel"],
)
def test_an_install_fault_is_refused_with_the_engine_named(
    tmp_path: Path, fault: Exception, message: str
) -> None:
    store = _store(tmp_path)
    row = _row(_base(), version="1.9.5")
    found = engine_service.EngineUpdate("tei", "1.9.4", "cpu", "1.9.5", row["file"])
    store.ensure.side_effect = fault
    with (
        patch.object(engine_service, "offer_rows", return_value=[row]),
        patch.object(engine_service, "refresh_session_host", return_value=HOST),
        patch.object(engine_service, "host_cell", return_value="linux-x86_64-cpu"),
        pytest.raises(engine_service.EngineRefusedError, match=message),
    ):
        engine_service._install_update(store, found, cfg, None, None, None)
    store.remove.assert_not_called()


def test_available_updates_names_the_offer_for_an_installed_build(tmp_path: Path) -> None:
    cfg.models_dir = tmp_path / "models"
    row = _row(_base(), version="1.9.5")
    build = _installed("1.9.4", "cpu")
    store = MagicMock()
    store.installed.return_value = [build]
    with (
        patch.object(engine_service, "EngineStore", return_value=store),
        patch.object(engine_service.PUBLISHED, "refresh_in_background"),
        patch.object(engine_service, "offer_rows", return_value=[row]),
        patch.object(engine_service.runnable, "session_host", return_value=HOST),
        patch.object(engine_service, "newer_pack", return_value=row),
        patch.object(engine_service.choice, "host_answer") as answer,
    ):
        answer.return_value.ok = True
        found = engine_service.available_updates(cfg)
        refresh = engine_service.PUBLISHED.refresh_in_background
    refresh.assert_called_once_with(cfg.engine_index_url, engines_root(cfg.models_dir))
    assert [(u.engine, u.new_version) for u in found] == [("tei", "1.9.5")]


def test_available_updates_skips_an_engine_the_host_cannot_run(tmp_path: Path) -> None:
    cfg.models_dir = tmp_path / "models"
    build = _installed("1.9.4", "cpu")
    store = MagicMock()
    store.installed.return_value = [build]
    with (
        patch.object(engine_service, "EngineStore", return_value=store),
        patch.object(engine_service.PUBLISHED, "refresh_in_background"),
        patch.object(engine_service.choice, "host_answer") as answer,
    ):
        answer.return_value.ok = False
        assert engine_service.available_updates(cfg) == []


def test_the_label_of_a_build_with_an_update_names_the_new_version() -> None:
    view = engine_service.BuildView("tei", "1.9.4", "cpu", update="1.9.5")
    assert view.label.endswith("update available: 1.9.5")
    assert "update available" not in engine_service.BuildView("tei", "1.9.4", "cpu").label


def test_the_engine_list_payload_carries_the_update_field(tmp_path: Path) -> None:
    view = engine_service.BuildView("tei", "1.9.4", "cpu", update="1.9.5")
    listing = engine_service.EngineListView([view], [], [], tmp_path)
    builds = listing.payload()["builds"]
    assert builds[0]["update"] == "1.9.5"


def test_the_engine_update_command_prints_what_changed() -> None:
    with patch.object(engine_service, "update", return_value=[UPDATE]):
        result = CliRunner().invoke(cli_app, ["engine", "update", "tei", "--yes"])
    assert result.exit_code == 0
    assert "tei 1.9.4 (cpu) to 1.9.5" in result.output


def test_the_engine_update_command_says_when_nothing_is_newer() -> None:
    with patch.object(engine_service, "update", return_value=[]):
        result = CliRunner().invoke(cli_app, ["engine", "update"])
    assert result.exit_code == 0
    assert engine_service.NO_UPDATES in result.output


def test_the_engine_update_command_prints_json() -> None:
    with patch.object(engine_service, "update", return_value=[UPDATE]):
        result = CliRunner().invoke(cli_app, ["--json", "engine", "update"])
    data = json.loads(result.output)
    assert data["command"] == "engine update"
    assert data["updated"] == [UPDATE.label]


def test_the_engine_update_command_refuses_with_the_reason() -> None:
    refusal = engine_service.EngineRefusedError("Engine tei is running.")
    with patch.object(engine_service, "update", side_effect=refusal):
        result = CliRunner().invoke(cli_app, ["engine", "update"])
    assert result.exit_code == 1
    assert "running" in result.output


def test_the_chat_command_updates_and_reports() -> None:
    with patch.object(engine_service, "update", return_value=[UPDATE]):
        result = run_engine_command("update tei")
    assert result.ok
    assert "tei 1.9.4 (cpu) to 1.9.5" in result.text


def test_the_chat_command_says_when_nothing_is_newer() -> None:
    with patch.object(engine_service, "update", return_value=[]):
        result = run_engine_command("update")
    assert engine_service.NO_UPDATES in result.text


def test_the_chat_command_shows_a_refusal_as_text() -> None:
    refusal = engine_service.EngineRefusedError("Engine tei is running.")
    with patch.object(engine_service, "update", side_effect=refusal):
        result = run_engine_command("update")
    assert not result.ok
    assert "running" in result.text


def test_the_index_setting_defaults_to_the_published_list_and_empty_turns_it_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from lilbee.core.config import Config

    assert Config.model_fields["engine_index_url"].default == ENGINE_INDEX_URL
    monkeypatch.setenv("LILBEE_ENGINE_INDEX_URL", "")
    assert Config().engine_index_url == ""


def test_a_root_that_names_no_list_address_takes_the_built_in_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("LILBEE_SKIP_TOML_CONFIG", raising=False)
    monkeypatch.delenv("LILBEE_ENGINE_INDEX_URL", raising=False)
    cfg.engine_index_url = "https://other.test/engine_packs.json"
    settings.overlay_persisted_settings(tmp_path)
    assert cfg.engine_index_url == ENGINE_INDEX_URL


URL = "https://index.test/engine_packs.json"


def _tei_pin(tmp_path: Path) -> dict[str, object]:
    from lilbee.catalog import runnable
    from lilbee.providers.fleet.engines import tei

    with (
        patch.object(runnable, "session_host", return_value=HOST),
        patch.object(tei.TeiAdapter, "pick_build", return_value=tei.BuildPick("cpu", "")),
    ):
        return dict(tei.TeiAdapter().pin_record())


def test_an_engine_launch_reads_the_published_list_once_when_the_cache_is_stale(
    tmp_path: Path,
) -> None:
    cfg.models_dir = tmp_path / "models"
    cfg.engine_index_url = URL
    rows = [_row(_base(), version="1.9.5")]
    with patch.object(engine_index, "fetch_index", return_value=rows) as fetch:
        _tei_pin(tmp_path)
        wait_for_refresh()
        _tei_pin(tmp_path)
        wait_for_refresh()
    fetch.assert_called_once_with(URL)
    cache = engines_root(tmp_path / "models") / CACHE_NAME
    assert json.loads(cache.read_text(encoding="utf-8")) == rows


def test_an_engine_launch_does_not_wait_for_a_slow_list_server(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = [_row(_base(), version="1.9.5")]
    requests: list[str] = []
    release = threading.Event()

    class Slow(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            requests.append(self.path)
            release.wait(2)
            body = json.dumps(rows).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            return None

    monkeypatch.setattr(engine_index, "fetch_index", fetch_index)
    waits = []
    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), Slow) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        cfg.engine_index_url = f"http://127.0.0.1:{server.server_address[1]}/list.json"
        try:
            # Each folder is a first launch; the fastest one is free of scheduler noise.
            for attempt in range(5):
                cfg.models_dir = tmp_path / str(attempt) / "models"
                start = time.perf_counter()
                engine_manifest.effective_manifests()
                waits.append(time.perf_counter() - start)
            release.set()
            wait_for_refresh()
            assert len(requests) == 5
            assert "1.9.5" in engine_manifest.effective_manifests()["tei"]
            wait_for_refresh()
            assert len(requests) == 5
        finally:
            release.set()
            server.shutdown()
    assert min(waits) < 0.05


def test_an_engine_launch_makes_no_request_while_the_cache_is_fresh(tmp_path: Path) -> None:
    cfg.models_dir = tmp_path / "models"
    cfg.engine_index_url = URL
    folder = engines_root(tmp_path / "models")
    folder.mkdir(parents=True)
    (folder / CACHE_NAME).write_text(json.dumps([_row(_base(), version="1.9.5")]), encoding="utf-8")
    with patch.object(engine_index, "fetch_index") as fetch:
        _tei_pin(tmp_path)
        wait_for_refresh()
    fetch.assert_not_called()


def test_an_engine_launch_goes_on_when_the_list_cannot_be_read(tmp_path: Path) -> None:
    cfg.models_dir = tmp_path / "models"
    cfg.engine_index_url = URL
    with patch.object(engine_index, "fetch_index", return_value=None) as fetch:
        record = _tei_pin(tmp_path)
        wait_for_refresh()
    fetch.assert_called_once_with(URL)
    from lilbee.providers.fleet.engines import tei

    assert record["version"] == tei._VERSION


def test_an_engine_launch_reads_no_list_with_an_empty_address(tmp_path: Path) -> None:
    cfg.models_dir = tmp_path / "models"
    cfg.engine_index_url = ""
    with patch.object(engine_index, "fetch_index") as fetch:
        _tei_pin(tmp_path)
        wait_for_refresh()
    fetch.assert_not_called()


def test_an_engine_launch_takes_the_effective_table_from_the_active_config(
    tmp_path: Path,
) -> None:
    other = cfg.model_copy(update={"models_dir": tmp_path / "other", "engine_index_url": URL})
    with (
        patch.object(engine_manifest, "active_config", return_value=other),
        patch.object(engine_index, "fetch_index", return_value=None) as fetch,
    ):
        engine_manifest.effective_manifests()
        wait_for_refresh()
    fetch.assert_called_once_with(URL)


def test_the_store_verbs_ask_for_no_confirmation_unless_the_caller_gives_one() -> None:
    from lilbee.cli.tui.engine_commands import _store_verb

    with patch.object(engine_service, "update", return_value=[]) as update:
        _store_verb("update", [], [])
    assert update.call_args.args == (None, None, None, None, False)
    with patch.object(engine_service, "remove_build", return_value="tei 1 (cpu)") as remove:
        _store_verb("remove", ["tei", "1", "cpu"], ["tei", "1", "cpu"])
    assert remove.call_args.kwargs == {"confirmed": False}


def test_the_remove_verb_reports_the_build_and_names_the_setting_it_changed() -> None:
    from lilbee.cli.tui.engine_commands import CHOICES_KEY

    with patch.object(engine_service, "remove_build", return_value="tei 1 (cpu)") as remove:
        result = run_engine_command("remove tei 1 cpu --yes")
    assert remove.call_args.args == ("tei", "1", "cpu")
    assert remove.call_args.kwargs == {"confirmed": True}
    assert (result.ok, result.changed) == (True, CHOICES_KEY)
    assert result.text == engine_service.REMOVE_DONE.format(build="tei 1 (cpu)")


def test_the_update_verb_passes_every_hook_on_and_shows_one_line_for_each_change() -> None:
    from lilbee.cli.tui.engine_commands import CHOICES_KEY

    other = engine_service.EngineUpdate("mlx", "1", "metal", "2", "mlx-2.whl")
    heard, cancel = MagicMock(), MagicMock()
    retry = MagicMock()
    with patch.object(engine_service, "update", return_value=[UPDATE, other]) as update:
        result = run_engine_command("update --yes", heard, retry, cancel)
    assert update.call_args.args == (None, heard, retry, cancel, True)
    assert result.ok is True
    assert result.changed == CHOICES_KEY
    assert result.text == (
        "Updated engine tei 1.9.4 (cpu) to 1.9.5.\nUpdated engine mlx 1 (metal) to 2."
    )


def test_the_install_verb_shows_the_build_the_folder_and_its_note_on_separate_lines() -> None:
    from lilbee.cli.tui.engine_commands import CHOICES_KEY

    built = MagicMock(label="tei 1.9.4 (cpu)", note="Run it once to warm it.")
    with (
        patch.object(engine_service, "install", return_value=built),
        patch.object(engine_service, "engines_folder", return_value=Path("/engines")),
    ):
        result = run_engine_command("install tei")
        built.note = ""
        bare = run_engine_command("install tei")
    assert (result.ok, result.changed) == (True, CHOICES_KEY)
    lines = result.text.split("\n")
    assert lines[-1] == "Run it once to warm it."
    assert lines[1] == engine_service.FOLDER_LINE.format(folder=Path("/engines"))
    assert len(bare.text.split("\n")) == 2


def test_a_blank_index_address_counts_as_set_and_a_blank_chat_model_does_not() -> None:
    from lilbee.core.config.model import value_is_set

    assert value_is_set("engine_index_url", "") is True
    assert value_is_set("engine_index_url", "   ") is True
    assert value_is_set("engine_index_url", None) is False
    assert value_is_set("chat_model", "") is False
    assert value_is_set("engine_index_url", URL) is True


def test_the_index_setting_is_an_advanced_text_setting_in_the_local_servers_group() -> None:
    from lilbee.app.settings_map import SETTINGS_MAP, SettingGroup

    definition = SETTINGS_MAP["engine_index_url"]
    assert definition.type is str
    assert definition.nullable is False
    assert definition.advanced is True
    assert definition.group == SettingGroup.LOCAL_SERVERS
    assert "engine update" in definition.help_text

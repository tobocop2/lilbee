"""Engine update on a real engine store: only the download and the host are stood in for."""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import sys
import threading
import time
import zipfile
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any
from unittest import mock

import httpx
import pytest
from typer.testing import CliRunner

import lilbee.mcp_server as mcp_server
from lilbee._generated.engine_pins import TEI_VERSION
from lilbee.app import engine_service
from lilbee.app.engine_service import EngineRefusedError, EngineUpdate
from lilbee.catalog import runnable
from lilbee.cli import app as cli_app
from lilbee.cli.tui.engine_commands import run_engine_command
from lilbee.core import cached_fetch
from lilbee.core.config import Config, cfg
from lilbee.providers.fleet import engine_index, engine_manifest, engine_store
from lilbee.providers.fleet.build_use import BuildHolds
from lilbee.providers.fleet.engine_index import CACHE_NAME, PUBLISHED, fetch_index
from lilbee.providers.fleet.engine_manifest import MANIFESTS
from lilbee.providers.fleet.engine_store import EngineStore, PinLock, engines_root
from lilbee.providers.fleet.engines import choice
from lilbee.server.routes import engines as engine_routes
from tests._engine_index_refresh import wait_for_refresh
from tests._litestar_test_client import create_test_client
from tests.test_engine_index import _base
from tests.test_engine_update import HOST

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="the engine is a shell script")

INDEX_URL = "https://index.test/engine_packs.json"
TOOL = "text-embeddings-router"
OLD = TEI_VERSION
# The next patch release, so the list offers one build above the pin.
_SERIES, _PATCH = OLD.rsplit(".", 1)
NEW = f"{_SERIES}.{int(_PATCH) + 1}"
CELL = "linux-x86_64-cpu"
LABEL = f"tei {OLD} (cpu) to {NEW}"


def _wheel(path: Path, script: str, licence: str = "MIT", tool: str = TOOL) -> bytes:
    meta = (
        "Metadata-Version: 2.4\nName: lilbee-engine-tei\nVersion: 1\n"
        f"License-Expression: {licence}\n"
    )
    with zipfile.ZipFile(path, "w") as archive:
        info = zipfile.ZipInfo(f"lilbee_engine_tei/bin/{tool}")
        info.external_attr = (stat.S_IFREG | 0o755) << 16
        archive.writestr(info, script)
        archive.writestr("lilbee_engine_tei-1.dist-info/METADATA", meta)
    return path.read_bytes()


@dataclass
class Download:
    """One call of the stood-in download."""

    url: str
    size: int
    on_progress: Any
    on_retry: Any
    cancel: Any


@dataclass
class World:
    """A models folder with the pinned tei installed and a list that offers the next one."""

    root: Path
    downloads: list[Download] = field(default_factory=list)
    served: dict[str, bytes] = field(default_factory=dict)

    @property
    def models(self) -> Path:
        return self.root / "models"

    @property
    def engines(self) -> Path:
        return engines_root(self.models)

    @property
    def old_build(self) -> Path:
        return self.engines / "tei" / f"{OLD}-cpu"

    @property
    def new_build(self) -> Path:
        return self.engines / "tei" / f"{NEW}-cpu"

    @property
    def start_log(self) -> Path:
        return self.root / "start.log"

    def install_old(self) -> None:
        """Install the pinned tei through the store and stamp the digest of the compiled pin."""
        path = self.root / "old.whl"
        data = _wheel(path, "#!/bin/sh\nexit 0\n")
        lock = PinLock("tei", OLD, "cpu", {}, ("MIT",), hashlib.sha256(data).hexdigest(), TOOL)
        build = EngineStore(self.engines).install_from_wheel(lock, path)
        record = build / engine_store.RECORD_NAME
        stamped = json.loads(record.read_text(encoding="utf-8"))
        stamped["sha256"] = MANIFESTS["tei"][OLD][CELL]["sha256"]
        record.write_text(json.dumps(stamped), encoding="utf-8")

    def publish(
        self,
        *,
        exit_code: int = 0,
        licence: str = "MIT",
        digest: str | None = None,
        tool: str = TOOL,
        lilbee: str | None = None,
    ) -> dict[str, Any]:
        """Publish the next tei in the cache of the list; the script logs the old build at start."""
        script = (
            f'#!/bin/sh\nif [ -d "{self.old_build}" ]; '
            f'then echo old=present >> "{self.start_log}"; '
            f'else echo old=gone >> "{self.start_log}"; fi\nexit {exit_code}\n'
        )
        path = self.root / "new.whl"
        data = _wheel(path, script, licence, tool)
        file = _base()["file"].replace(f"-{OLD}-", f"-{NEW}-", 1)
        url = _base()["url"].rsplit("/", 1)[0] + "/" + file
        row = {
            "file": file,
            "url": url,
            "sha256": digest or hashlib.sha256(data).hexdigest(),
            "size": len(data),
        }
        if lilbee is not None:
            row["lilbee"] = lilbee
        self.served[url] = data
        self.engines.mkdir(parents=True, exist_ok=True)
        (self.engines / CACHE_NAME).write_text(json.dumps([row]), encoding="utf-8")
        return row

    def builds(self) -> list[str]:
        return sorted(p.name for p in (self.engines / "tei").iterdir())


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[World]:
    cfg.models_dir = tmp_path / "models"
    cfg.engine_index_url = INDEX_URL
    place = World(tmp_path)

    def download(url: str, dest: Path, size: int, **kwargs: Any) -> Path:
        place.downloads.append(
            Download(url, size, kwargs["on_progress"], kwargs["on_retry"], kwargs["cancel"])
        )
        dest.mkdir(parents=True, exist_ok=True)
        target = dest / url.rsplit("/", 1)[1]
        target.write_bytes(place.served[url])
        return target

    monkeypatch.setattr(engine_store, "download_url", download)
    monkeypatch.setattr(runnable, "session_host", lambda: HOST)
    monkeypatch.setattr(engine_service, "refresh_session_host", lambda: HOST)
    monkeypatch.setattr(engine_manifest, "host_os_version", lambda host_os: "2.39")
    place.install_old()
    yield place


def test_an_update_installs_the_new_build_and_removes_the_old_one(world: World) -> None:
    row = world.publish()
    changed = engine_service.update("tei")
    assert changed == [EngineUpdate("tei", OLD, "cpu", NEW, row["file"])]
    assert world.builds() == [f"{NEW}-cpu"]
    assert (world.new_build / "lilbee_engine_tei" / "bin" / TOOL).is_file()
    assert [d.url for d in world.downloads] == [row["url"]]
    assert world.downloads[0].size == row["size"]


def test_the_new_build_starts_while_the_old_build_is_still_installed(world: World) -> None:
    world.publish()
    engine_service.update("tei")
    assert world.start_log.read_text(encoding="utf-8").splitlines() == ["old=present"]


def test_an_update_of_every_engine_updates_the_installed_one(world: World) -> None:
    world.publish()
    assert [u.label for u in engine_service.update()] == [LABEL]
    assert world.builds() == [f"{NEW}-cpu"]


def test_an_update_of_another_engine_leaves_the_build_alone(world: World) -> None:
    world.publish()
    assert engine_service.update("mlx") == []
    assert world.builds() == [f"{OLD}-cpu"]
    assert world.downloads == []


def test_an_update_with_nothing_newer_downloads_nothing(world: World) -> None:
    world.publish()
    (world.engines / CACHE_NAME).write_text("[]", encoding="utf-8")
    assert engine_service.update("tei") == []
    assert world.builds() == [f"{OLD}-cpu"]
    assert world.downloads == []


def test_a_build_that_does_not_start_is_removed_and_the_old_build_stays(world: World) -> None:
    world.publish(exit_code=3)
    with pytest.raises(EngineRefusedError) as raised:
        engine_service.update("tei")
    assert str(raised.value) == (
        f"Engine {LABEL} was not installed. It did not start: it exited with code 3. "
        f"The build {OLD} stays in use."
    )
    assert world.builds() == [f"{OLD}-cpu"]


def test_a_digest_mismatch_keeps_the_old_build_and_leaves_no_new_one(world: World) -> None:
    world.publish(digest="f" * 64)
    with pytest.raises(EngineRefusedError, match="does not match its pin"):
        engine_service.update("tei")
    assert world.builds() == [f"{OLD}-cpu"]
    assert [p.name for p in world.engines.iterdir() if p.name.startswith(".download")] == []


def test_a_refused_licence_keeps_the_old_build_and_leaves_no_new_one(world: World) -> None:
    world.publish(licence="GPL-3.0-only")
    with pytest.raises(EngineRefusedError, match=r"GPL-3\.0-only"):
        engine_service.update("tei")
    assert world.builds() == [f"{OLD}-cpu"]


def test_an_engine_in_use_is_refused_before_any_download(world: World) -> None:
    world.publish()
    hold = BuildHolds([world.old_build])
    try:
        with pytest.raises(EngineRefusedError) as raised:
            engine_service.update("tei")
    finally:
        hold.close()
    assert str(raised.value) == (
        f"Engine tei {OLD} (cpu) is running. "
        "Stop it with 'lilbee engine stop', then run the update again."
    )
    assert world.downloads == []
    assert world.builds() == [f"{OLD}-cpu"]


def test_the_download_gets_the_progress_retry_and_cancel_hooks(world: World) -> None:
    world.publish()
    seen: list[str] = []
    cancel = threading.Event()
    engine_service.update("tei", None, seen.append, cancel)
    [download] = world.downloads
    assert download.on_progress is None
    assert callable(download.on_retry)
    assert download.cancel is cancel


def test_the_progress_hook_reaches_the_download_when_it_is_given(world: World) -> None:
    world.publish()
    heard: list[Any] = []
    engine_service.update("tei", heard.append)
    world.downloads[0].on_progress(5_000_000, 10_000_000)
    [progress] = heard
    assert progress.percent == 50.0
    assert "5" in progress.detail


def test_a_failed_attempt_of_the_download_reaches_the_retry_hook(world: World) -> None:
    world.publish()
    seen: list[str] = []
    engine_service.update("tei", None, seen.append)
    world.downloads[0].on_retry(2, 3, "reset")
    assert len(seen) == 1
    assert "reset" in seen[0]


def test_the_embedder_check_gets_no_confirmation_unless_the_caller_gives_one(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    world.publish()
    asked: list[bool] = []
    monkeypatch.setattr(
        engine_service, "_check_removal_keeps_embedder", lambda *args: asked.append(args[-1])
    )
    engine_service.update("tei")
    assert asked == [False]


def test_the_log_names_the_change_and_the_new_build(
    world: World, caplog: pytest.LogCaptureFixture
) -> None:
    world.publish()
    caplog.set_level("INFO", logger="lilbee.app.engine_service")
    engine_service.update("tei")
    messages = [r.getMessage() for r in caplog.records if r.name == "lilbee.app.engine_service"]
    assert f"Updated engine {LABEL} to {world.new_build}" in messages


def test_a_pack_without_the_server_is_removed_and_the_old_build_stays(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    world.publish()
    monkeypatch.setattr(choice, "built_tool", lambda build, tool: None)
    with pytest.raises(EngineRefusedError) as raised:
        engine_service.update("tei")
    assert str(raised.value) == (
        f"Engine {LABEL} was not installed. It has no server to start. "
        f"The build {OLD} stays in use."
    )
    assert world.builds() == [f"{OLD}-cpu"]


def test_a_pack_is_offered_only_to_the_lilbee_versions_that_its_range_names(
    world: World,
) -> None:
    row = world.publish(lilbee=">=0.0.1")
    assert engine_service.available_updates(cfg) == [
        EngineUpdate("tei", OLD, "cpu", NEW, row["file"])
    ]
    PUBLISHED.reset()
    world.publish(lilbee=">=999")
    assert engine_service.available_updates(cfg) == []


def test_a_removal_that_the_store_refuses_after_the_install_is_reported_in_the_store_words(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    world.publish()
    removed: list[tuple[Any, ...]] = []

    def refuse(self: EngineStore, *args: Any, **kwargs: Any) -> None:
        removed.append((args, kwargs))
        raise engine_store.EngineInUseError("A launch holds the old build.")

    monkeypatch.setattr(EngineStore, "remove", refuse)
    with pytest.raises(EngineRefusedError) as raised:
        engine_service.update("tei")
    assert str(raised.value) == "A launch holds the old build."
    assert removed[0][0] == ("tei", OLD, "cpu")
    assert callable(removed[0][1]["in_use"])


def test_the_tool_of_a_pinned_build_is_found_in_the_real_store(world: World) -> None:
    pin = choice.ADAPTERS[choice.EngineName.TEI].pin_record()
    found = choice.store_tool(pin, TOOL, HOST)
    assert found == world.old_build / "lilbee_engine_tei" / "bin" / TOOL


def test_a_store_that_holds_two_builds_for_the_pin_names_the_conflict(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    def conflict(self: EngineStore, lock: PinLock) -> Path:
        raise engine_store.EngineConflictError("Two builds hold this pin.")

    monkeypatch.setattr(EngineStore, "complete_build", conflict)
    pin = choice.ADAPTERS[choice.EngineName.TEI].pin_record()
    with pytest.raises(choice.ProviderError, match=r"^Two builds hold this pin\.$"):
        choice.store_tool(pin, TOOL, HOST)


def test_an_engine_that_the_host_cannot_run_is_not_offered_and_the_next_one_still_is(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    row = world.publish()
    real = EngineStore(world.engines).installed()
    refused = replace(real[0], engine="mlx")

    class Answer:
        def __init__(self, ok: bool) -> None:
            self.ok = ok

    monkeypatch.setattr(EngineStore, "installed", lambda self: [refused, *real])
    monkeypatch.setattr(choice, "host_answer", lambda engine, _host: Answer(engine == "tei"))
    assert engine_service.available_updates(cfg) == [
        EngineUpdate("tei", OLD, "cpu", NEW, row["file"])
    ]


def test_the_list_payload_names_each_damaged_folder_and_its_error() -> None:
    class Damage(Exception):
        folder = Path("/engines/tei")

    view = engine_service.EngineListView([], [Damage("it is broken")], [], Path("/engines"))
    assert view.payload()["damaged"] == [{"folder": "/engines/tei", "error": "it is broken"}]


def test_the_confirmation_reaches_the_embedder_check(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    world.publish()
    asked: list[tuple[Any, ...]] = []

    def check(store: EngineStore, engine: str, version: str, backend: str, confirmed: bool) -> None:
        asked.append((store.root, engine, version, backend, confirmed))

    monkeypatch.setattr(engine_service, "_check_removal_keeps_embedder", check)
    engine_service.update("tei", confirmed=True)
    assert asked == [(world.engines, "tei", OLD, "cpu", True)]


def test_an_update_reads_the_folder_of_the_active_config(
    world: World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    world.publish()
    other: Config = cfg.model_copy(update={"models_dir": tmp_path / "elsewhere" / "models"})
    monkeypatch.setattr(engine_service, "active_config", lambda: other)
    assert engine_service.update("tei") == []
    assert world.builds() == [f"{OLD}-cpu"]


def test_an_offer_that_the_list_no_longer_holds_is_refused_with_the_engine_named(
    world: World,
) -> None:
    world.publish()
    gone = EngineUpdate("tei", OLD, "cpu", NEW, "lilbee_engine_tei-9.9.9-1.cpu-py3-none-any.whl")
    with pytest.raises(EngineRefusedError) as raised:
        engine_service._install_update(EngineStore(world.engines), gone, cfg, None, None, None)
    assert str(raised.value) == (
        f"Engine {LABEL} cannot be updated: the list no longer offers "
        "lilbee_engine_tei-9.9.9-1.cpu-py3-none-any.whl."
    )


def test_the_offer_names_the_installed_build_the_new_version_and_the_file(world: World) -> None:
    row = world.publish()
    assert engine_service.available_updates(cfg) == [
        EngineUpdate("tei", OLD, "cpu", NEW, row["file"])
    ]


def test_the_engine_list_marks_the_build_with_its_update(world: World) -> None:
    world.publish()
    payload = engine_service.engine_list(cfg).payload()
    [build] = [b for b in payload["builds"] if b["engine"] == "tei"]
    assert build["update"] == NEW
    assert build["version"] == OLD


def test_the_engine_list_marks_no_update_without_an_offer(world: World) -> None:
    payload = engine_service.engine_list(cfg).payload()
    [build] = [b for b in payload["builds"] if b["engine"] == "tei"]
    assert build["update"] is None


def test_a_store_refusal_while_the_old_build_goes_leaves_both_builds(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    world.publish()
    holds: list[BuildHolds] = []

    def late_launch(*_: Any) -> None:
        holds.append(BuildHolds([world.old_build]))

    monkeypatch.setattr(engine_service, "_check_removal_keeps_embedder", late_launch)
    try:
        with pytest.raises(EngineRefusedError):
            engine_service.update("tei")
    finally:
        holds[0].close()
    assert world.builds() == [f"{OLD}-cpu", f"{NEW}-cpu"]


def test_the_update_command_prints_the_change_and_swaps_the_build(world: World) -> None:
    world.publish()
    result = CliRunner().invoke(cli_app, ["engine", "update", "tei"])
    assert result.exit_code == 0, result.output
    assert f"Updated engine {LABEL}." in result.output.replace("\n", " ")
    assert world.builds() == [f"{NEW}-cpu"]


def test_the_update_command_says_when_nothing_is_newer(world: World) -> None:
    result = CliRunner().invoke(cli_app, ["engine", "update"])
    assert result.exit_code == 0, result.output
    assert engine_service.NO_UPDATES in result.output
    assert world.builds() == [f"{OLD}-cpu"]


def test_the_update_command_prints_json(world: World) -> None:
    world.publish()
    result = CliRunner().invoke(cli_app, ["--json", "engine", "update"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output[result.output.index('{"') :])
    assert payload == {
        "command": "engine update",
        "updated": [LABEL],
        "engines_folder": str(world.engines),
    }


def test_the_update_command_refuses_a_running_engine_with_the_way_to_stop_it(
    world: World,
) -> None:
    world.publish()
    hold = BuildHolds([world.old_build])
    try:
        result = CliRunner().invoke(cli_app, ["engine", "update"])
    finally:
        hold.close()
    assert result.exit_code == 1
    assert "lilbee engine stop" in result.output
    assert world.builds() == [f"{OLD}-cpu"]


def test_the_update_command_without_yes_refuses_a_change_that_orphans_the_index(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    world.publish()
    seen: list[bool] = []

    def check(store: EngineStore, engine: str, version: str, backend: str, confirmed: bool) -> None:
        seen.append(confirmed)
        if not confirmed:
            raise engine_service.EmbedConfirmRequiredError("docs", 3)

    monkeypatch.setattr(engine_service, "_check_removal_keeps_embedder", check)
    refused = CliRunner().invoke(cli_app, ["engine", "update"])
    assert refused.exit_code == 1
    assert "--yes" in refused.output
    assert world.builds() == [f"{OLD}-cpu"]
    allowed = CliRunner().invoke(cli_app, ["engine", "update", "--yes"])
    assert allowed.exit_code == 0, allowed.output
    assert seen == [False, True]
    assert world.builds() == [f"{NEW}-cpu"]


def _asks_once(monkeypatch: pytest.MonkeyPatch) -> list[bool]:
    """Make the embedder check ask for a confirmation until the caller gives one."""
    seen: list[bool] = []

    def check(store: EngineStore, engine: str, version: str, backend: str, confirmed: bool) -> None:
        seen.append(confirmed)
        if not confirmed:
            raise engine_service.EmbedConfirmRequiredError("docs", 3)

    monkeypatch.setattr(engine_service, "_check_removal_keeps_embedder", check)
    return seen


def test_a_terminal_that_answers_yes_runs_the_update_confirmed(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    world.publish()
    seen = _asks_once(monkeypatch)
    questions: list[tuple[Any, ...]] = []

    def confirm(*args: Any, **kwargs: Any) -> bool:
        questions.append((args, kwargs))
        return True

    monkeypatch.setattr("lilbee.cli.engine.is_interactive_terminal", lambda: True)
    monkeypatch.setattr("lilbee.cli.engine.typer.confirm", confirm)
    result = CliRunner().invoke(cli_app, ["engine", "update"])
    assert result.exit_code == 0, result.output
    assert seen == [False, True]
    [(args, kwargs)] = questions
    assert args[0].endswith(" Continue?")
    assert kwargs == {"default": False}
    assert world.builds() == [f"{NEW}-cpu"]


def test_a_terminal_that_answers_no_leaves_the_engine_unchanged(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    world.publish()
    seen = _asks_once(monkeypatch)
    monkeypatch.setattr("lilbee.cli.engine.is_interactive_terminal", lambda: True)
    monkeypatch.setattr("lilbee.cli.engine.typer.confirm", lambda *_a, **_k: False)
    result = CliRunner().invoke(cli_app, ["engine", "update"])
    assert result.exit_code == 1
    assert re.search(r"(^|\s)The engine is unchanged\.(\s|$)", result.output)
    assert seen == [False]
    assert world.builds() == [f"{OLD}-cpu"]


def test_the_update_route_swaps_the_build_and_reports_it(world: World) -> None:
    world.publish()
    cfg.allow_http_engines = True
    with create_test_client([engine_routes.engine_update_route], debug=False) as client:
        res = client.post("/api/engines/update", json={"engine": "tei"})
    assert res.status_code == 200
    assert res.json() == {"updated": [LABEL], "engines_folder": str(world.engines)}
    assert world.builds() == [f"{NEW}-cpu"]


def test_the_update_route_answers_the_refusal_of_a_running_engine(world: World) -> None:
    world.publish()
    cfg.allow_http_engines = True
    hold = BuildHolds([world.old_build])
    try:
        with create_test_client([engine_routes.engine_update_route], debug=False) as client:
            res = client.post("/api/engines/update", json={})
    finally:
        hold.close()
    assert res.status_code == 422
    assert "lilbee engine stop" in res.text


def test_the_mcp_update_tool_swaps_the_build_and_reports_it(world: World) -> None:
    world.publish()
    cfg.mcp_engines_enabled = True
    assert mcp_server.engine_update_tool("tei") == {
        "updated": [LABEL],
        "engines_folder": str(world.engines),
    }
    assert world.builds() == [f"{NEW}-cpu"]


def test_the_chat_command_updates_the_build_and_reports_it(world: World) -> None:
    world.publish()
    result = run_engine_command("update tei")
    assert result.ok
    assert result.text == f"Updated engine {LABEL}."
    assert world.builds() == [f"{NEW}-cpu"]


class _Answer:
    """A list server answer with the parts that the fetch reads."""

    def __init__(self, body: Any) -> None:
        self.body = body

    def raise_for_status(self) -> None:
        return None

    def json(self) -> Any:
        return self.body


@pytest.fixture
def listed(world: World, monkeypatch: pytest.MonkeyPatch) -> Iterator[mock.Mock]:
    """Only the request is stood in for: no cache, and the real fetch, check and cache write."""
    reply = _Answer([world.publish()])

    def answer(url: str, **kwargs: Any) -> _Answer:
        # Late enough that a caller that does not wait finds no rows.
        time.sleep(0.2)
        return reply

    get = mock.Mock(side_effect=answer, return_value=reply)
    (world.engines / CACHE_NAME).unlink()
    PUBLISHED.reset()
    monkeypatch.setattr(engine_index, "fetch_index", fetch_index)
    monkeypatch.setattr(cached_fetch.httpx, "get", get)
    yield get
    wait_for_refresh()


def test_a_list_from_the_network_ends_in_a_swapped_build(world: World, listed: mock.Mock) -> None:
    rows = listed.return_value.body
    assert engine_service.update("tei") == [
        EngineUpdate("tei", OLD, "cpu", NEW, row["file"]) for row in rows
    ]
    assert world.builds() == [f"{NEW}-cpu"]
    assert [d.url for d in world.downloads] == [row["url"] for row in rows]
    assert json.loads((world.engines / CACHE_NAME).read_text(encoding="utf-8")) == rows
    wait_for_refresh()
    assert [call.args for call in listed.call_args_list] == [(INDEX_URL,)]


def test_a_network_that_is_down_changes_nothing_and_is_asked_once(
    world: World, listed: mock.Mock
) -> None:
    listed.side_effect = httpx.ConnectError("down")
    assert engine_service.update("tei") == []
    assert engine_service.update("tei") == []
    wait_for_refresh()
    assert listed.call_count == 1
    assert world.builds() == [f"{OLD}-cpu"]


def _cli_text() -> str:
    result = CliRunner().invoke(cli_app, ["engine", "list"])
    assert result.exit_code == 0, result.output
    return result.output


def _cli_json() -> str:
    result = CliRunner().invoke(cli_app, ["--json", "engine", "list"])
    assert result.exit_code == 0, result.output
    return json.dumps(json.loads(result.output))


def _chat_text() -> str:
    result = run_engine_command("list")
    assert result.ok
    return result.text


def _rest_json() -> str:
    with create_test_client([engine_routes.engine_builds_route], debug=False) as client:
        res = client.get("/api/engines")
    assert res.status_code == 200
    return json.dumps(res.json())


def _mcp_json() -> str:
    cfg.mcp_engines_enabled = True
    return json.dumps(mcp_server.engine_list_tool())


TEXT_OFFER = f"tei {OLD} (cpu), update available: {NEW}"
JSON_OFFER = f'"update": "{NEW}"'
LIST_SURFACES = pytest.mark.parametrize(
    ("read", "offer"),
    [
        pytest.param(_cli_text, TEXT_OFFER, id="cli"),
        pytest.param(_cli_json, JSON_OFFER, id="cli-json"),
        pytest.param(_chat_text, TEXT_OFFER, id="chat"),
        pytest.param(_rest_json, JSON_OFFER, id="rest"),
        pytest.param(_mcp_json, JSON_OFFER, id="mcp"),
    ],
)


@LIST_SURFACES
def test_a_list_request_with_a_cold_cache_waits_for_a_slow_server_and_shows_the_offer(
    world: World, listed: mock.Mock, read: Callable[[], str], offer: str
) -> None:
    shown = read()
    assert offer in shown
    assert engine_service.PACK_LIST_NOT_READ not in shown
    assert listed.call_count == 1


@LIST_SURFACES
def test_a_list_request_that_cannot_read_the_server_shows_the_cached_offer_and_says_so(
    world: World, listed: mock.Mock, read: Callable[[], str], offer: str
) -> None:
    world.publish()
    os.utime(world.engines / CACHE_NAME, (0, 0))
    listed.side_effect = httpx.ConnectError("down")
    for _ in range(2):
        shown = read()
        assert offer in shown
        assert engine_service.PACK_LIST_NOT_READ in shown
    assert listed.call_count == 1


def test_the_engine_list_with_the_check_off_asks_nothing_and_has_no_notice(
    world: World, listed: mock.Mock
) -> None:
    cfg.engine_index_url = ""
    assert engine_service.engine_list().notice is None
    assert listed.call_count == 0


def test_the_engine_rows_do_not_wait_for_the_network(world: World, listed: mock.Mock) -> None:
    answer = threading.Event()
    reply = listed.return_value

    def late(url: str, **kwargs: Any) -> _Answer:
        assert answer.wait(10)
        return reply

    listed.side_effect = late
    try:
        rows = engine_service.engine_rows()
    finally:
        answer.set()
    assert [row.version for row in rows if row.engine == "tei"] == [OLD]
    wait_for_refresh()
    assert listed.call_count == 1

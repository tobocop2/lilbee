"""The engine update in the TUI: the Engines tab shows the offer, `u` runs it, as does /engine."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any
from unittest import mock

import pytest
from textual.widgets import Static

from lilbee.app import engine_service
from lilbee.app.engine_service import BuildView, EngineListView, EngineUpdate
from lilbee.catalog.models import DownloadProgress
from lilbee.cli.tui import messages as msg
from lilbee.cli.tui.engine_commands import update_names
from lilbee.cli.tui.engine_install_flow import update_then
from lilbee.cli.tui.screens.chat import ChatScreen
from lilbee.cli.tui.task_queue import TaskStatus
from lilbee.cli.tui.widgets.confirm_dialog import ConfirmDialog
from tests._async_wait import wait_until
from tests._lilbee_app_test_host import await_chat
from tests._toasts import posted_toasts
from tests.test_tui_engine_choice import _ChatApp
from tests.test_tui_settings_engines import (  # noqa: F401
    _config,
    _engine_tasks,
    _open_engines,
    _plain,
    _SettingsApp,
    _toasts,
    service,
)

_OFFERED = "update available: 1.0"
_CHANGE = EngineUpdate("tei", "0.9", "cpu", "1.0", "tei-1.0.whl")
_DONE = "Updated engine tei 0.9 (cpu) to 1.0."
_SIZES = [(60, 30), (140, 40)]


@pytest.fixture(autouse=True)
def _listed(service, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[BuildView]:  # noqa: F811
    """The list the service reads: tei has an offer, the ik_llama.cpp build has none."""
    builds = [
        BuildView("ik_llama.cpp", "1.2.3", "cuda"),
        BuildView("tei", "0.9", "cpu", update="1.0"),
    ]
    listed = EngineListView(builds, [], [], tmp_path)
    monkeypatch.setattr(engine_service, "engine_list", lambda *_a, **_k: listed)
    return builds


async def _cursor_on(pilot, table, engine: str) -> None:
    index = next(i for i, key in enumerate(table.rows) if str(key.value).startswith(f"{engine}|"))
    table.focus()
    table.move_cursor(row=index)
    await pilot.pause()


def _update_returns_after_progress(changed: list[EngineUpdate]) -> mock.Mock:
    def _update(name: str | None, on_update: Any, *_a: object) -> list[EngineUpdate]:
        on_update(DownloadProgress(50.0, "5 MB of 10 MB", False))
        return changed

    return mock.Mock(side_effect=_update)


@pytest.mark.parametrize("size", _SIZES)
async def test_a_build_with_an_offer_shows_the_new_version_and_the_update_key(
    size: tuple[int, int],
) -> None:
    app = _SettingsApp()
    async with app.run_test(size=size) as pilot:
        table = await _open_engines(app, pilot)
        cells = {str(key.value).split("|")[0]: table.get_row(key) for key in table.rows}
        assert _plain(cells["tei"][4]) == f"installed, {_OFFERED}"
        assert _plain(cells["tei"][6]) == "Update (u), Remove"
        assert _plain(cells["ik_llama.cpp"][4]) == "installed"
        assert _plain(cells["ik_llama.cpp"][6]) == "Remove"
        hint = app.screen.query_one("#engines-hint", Static)
        assert str(hint.render()) == msg.ENGINES_HINT
        assert "Press u to update" in msg.ENGINES_HINT


@pytest.mark.parametrize("size", _SIZES)
async def test_pressing_u_updates_the_engine_as_a_task_and_refreshes_the_table(
    size: tuple[int, int], monkeypatch: pytest.MonkeyPatch, _listed: list[BuildView]
) -> None:
    update = _update_returns_after_progress([_CHANGE])
    monkeypatch.setattr(engine_service, "update", update)
    app = _SettingsApp()
    async with app.run_test(size=size) as pilot:
        table = await _open_engines(app, pilot)
        await _cursor_on(pilot, table, "tei")
        _listed[1] = BuildView("tei", "1.0", "cpu")
        await pilot.press("u")
        assert await wait_until(pilot, lambda: bool(_engine_tasks(app)))
        task = _engine_tasks(app)[0]
        assert task.name == "Update engine tei"
        assert await wait_until(pilot, lambda: task.status is TaskStatus.DONE)
        assert await wait_until(pilot, lambda: _DONE in _toasts())
    assert update.call_args.args[0] == "tei"
    assert update.call_args.args[4] is False


async def test_pressing_u_on_a_build_with_no_offer_says_so_and_updates_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    update = mock.Mock()
    monkeypatch.setattr(engine_service, "update", update)
    app = _SettingsApp()
    async with app.run_test(size=(140, 40)) as pilot:
        table = await _open_engines(app, pilot)
        await _cursor_on(pilot, table, "ik_llama.cpp")
        await pilot.press("u")
        text = "No update is available for ik_llama.cpp 1.2.3 (cuda)."
        assert await wait_until(pilot, lambda: text in _toasts())
        assert _engine_tasks(app) == []
    update.assert_not_called()


async def test_pressing_u_with_no_rows_does_nothing(
    service,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    update = mock.Mock()
    monkeypatch.setattr(engine_service, "update", update)
    service.rows = []
    app = _SettingsApp()
    async with app.run_test(size=(140, 40)) as pilot:
        await _open_engines(app, pilot, rows=0)
        app.screen.query_one("#engines-table").focus()
        await pilot.press("u")
        await pilot.pause()
        assert _engine_tasks(app) == []
    update.assert_not_called()


def _asks_then_updates(
    name: str | None, on_update: Any, on_retry: Any, cancel: Any, confirmed: bool = False
) -> list[EngineUpdate]:
    if not confirmed:
        raise engine_service.EmbedConfirmRequiredError("lib", 7)
    return [_CHANGE]


async def test_an_update_that_changes_the_embedding_engine_asks_then_runs_confirmed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    update = mock.Mock(side_effect=_asks_then_updates)
    monkeypatch.setattr(engine_service, "update", update)
    app = _SettingsApp()
    async with app.run_test(size=(140, 40)) as pilot:
        table = await _open_engines(app, pilot)
        await _cursor_on(pilot, table, "tei")
        await pilot.press("u")
        assert await wait_until(pilot, lambda: isinstance(app.screen, ConfirmDialog))
        text = str(app.screen.query_one("#confirm-message", Static).render())
        assert text == (
            "Library lib holds 7 documents. tei runs the embedding model. "
            "The update replaces it, and the vectors can become unusable by the index. Continue?"
        )
        await pilot.press("y")
        assert await wait_until(pilot, lambda: update.call_count == 2)
        assert update.call_args.args[4] is True
        assert await wait_until(pilot, lambda: _DONE in _toasts())


async def test_declining_the_embed_question_keeps_the_build(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    update = mock.Mock(side_effect=_asks_then_updates)
    monkeypatch.setattr(engine_service, "update", update)
    app = _SettingsApp()
    async with app.run_test(size=(140, 40)) as pilot:
        table = await _open_engines(app, pilot)
        await _cursor_on(pilot, table, "tei")
        await pilot.press("u")
        assert await wait_until(pilot, lambda: isinstance(app.screen, ConfirmDialog))
        await pilot.press("n")
        assert await wait_until(pilot, lambda: msg.ENGINE_EMBED_CANCELLED in _toasts())
    assert update.call_count == 1


async def test_an_update_that_finds_nothing_says_so(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(engine_service, "update", mock.Mock(return_value=[]))
    app = _SettingsApp()
    async with app.run_test(size=(140, 40)) as pilot:
        table = await _open_engines(app, pilot)
        await _cursor_on(pilot, table, "tei")
        await pilot.press("u")
        assert await wait_until(pilot, lambda: engine_service.NO_UPDATES in _toasts())


async def test_a_refused_update_fails_the_task_with_the_refusal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    refused = engine_service.EngineRefusedError("Engine tei 0.9 (cpu) is running.")
    monkeypatch.setattr(engine_service, "update", mock.Mock(side_effect=refused))
    app = _SettingsApp()
    async with app.run_test(size=(140, 40)) as pilot:
        table = await _open_engines(app, pilot)
        await _cursor_on(pilot, table, "tei")
        await pilot.press("u")
        assert await wait_until(pilot, lambda: bool(_engine_tasks(app)))
        task = _engine_tasks(app)[0]
        assert await wait_until(pilot, lambda: task.status is TaskStatus.FAILED)
        assert "is running" in str(task.detail)


async def test_a_retry_during_the_update_is_shown_as_a_warning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _update(name: str | None, on_update: Any, on_retry: Any, *_a: object) -> list[EngineUpdate]:
        on_retry("Download failed, trying again.")
        return [_CHANGE]

    monkeypatch.setattr(engine_service, "update", mock.Mock(side_effect=_update))
    app = _SettingsApp()
    async with app.run_test(size=(140, 40)) as pilot:
        table = await _open_engines(app, pilot)
        await _cursor_on(pilot, table, "tei")
        await pilot.press("u")
        assert await wait_until(pilot, lambda: "Download failed, trying again." in _toasts())


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        ("update", []),
        ("update tei", ["tei"]),
        ("update tei --yes", ["tei"]),
        ("update --yes", []),
        ("update a b", None),
        ("install tei", None),
        ("", None),
        ("update 'tei", None),
    ],
)
def test_update_names_reads_the_engines_an_update_command_names(
    args: str, expected: list[str] | None
) -> None:
    assert update_names(args) == expected


async def test_the_slash_update_runs_as_a_task_with_progress_and_shows_the_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    update = _update_returns_after_progress([_CHANGE])
    monkeypatch.setattr(engine_service, "update", update)
    app = _ChatApp()
    async with app.run_test(size=(120, 40)) as pilot:
        chat = await await_chat(app, pilot)
        assert isinstance(chat, ChatScreen)
        chat._cmd_engine("update tei")
        assert await wait_until(pilot, lambda: bool(_engine_tasks(app)))
        task = _engine_tasks(app)[0]
        assert task.name == "Update engine tei"
        assert await wait_until(pilot, lambda: task.status is TaskStatus.DONE)
        assert await wait_until(pilot, lambda: _DONE in _toasts())
    assert update.call_args.args[0] == "tei"


async def test_the_slash_update_with_no_name_updates_every_engine(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    update = mock.Mock(return_value=[])
    monkeypatch.setattr(engine_service, "update", update)
    app = _ChatApp()
    async with app.run_test(size=(120, 40)) as pilot:
        chat = await await_chat(app, pilot)
        assert isinstance(chat, ChatScreen)
        chat._cmd_engine("update")
        assert await wait_until(pilot, lambda: bool(_engine_tasks(app)))
        assert _engine_tasks(app)[0].name == "Update all engines"
        assert await wait_until(pilot, lambda: engine_service.NO_UPDATES in _toasts())
    assert update.call_args.args[0] is None


async def test_the_slash_update_that_needs_a_confirm_asks_for_yes_and_fails_the_task(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(engine_service, "update", mock.Mock(side_effect=_asks_then_updates))
    app = _ChatApp()
    async with app.run_test(size=(120, 40)) as pilot:
        chat = await await_chat(app, pilot)
        assert isinstance(chat, ChatScreen)
        chat._cmd_engine("update tei")
        assert await wait_until(pilot, lambda: bool(_engine_tasks(app)))
        task = _engine_tasks(app)[0]
        assert await wait_until(pilot, lambda: task.status is TaskStatus.FAILED)
        assert any("--yes" in text for text in _toasts())
        assert "--yes" in str(task.detail)


def _update_that_waits(release: threading.Event, changed: list[EngineUpdate]) -> mock.Mock:
    def _update(name: str | None, on_update: Any, on_retry: Any, *_a: object) -> list[EngineUpdate]:
        on_update(DownloadProgress(50.0, "5 MB of 10 MB", False))
        on_retry("Download failed, trying again.")
        release.wait(10)
        return changed

    return mock.Mock(side_effect=_update)


async def test_the_update_task_shows_the_percent_and_the_engine_while_it_downloads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    release = threading.Event()
    update = _update_that_waits(release, [_CHANGE])
    monkeypatch.setattr(engine_service, "update", update)
    app = _SettingsApp()
    async with app.run_test(size=(140, 40)) as pilot:
        table = await _open_engines(app, pilot)
        await _cursor_on(pilot, table, "tei")
        await pilot.press("u")
        assert await wait_until(pilot, lambda: bool(_engine_tasks(app)))
        task = _engine_tasks(app)[0]
        assert await wait_until(pilot, lambda: task.progress == 50.0)
        assert task.detail == "tei: 5 MB of 10 MB"
        assert await wait_until(pilot, lambda: "Download failed, trying again." in _toasts())
        release.set()
        assert await wait_until(pilot, lambda: task.status is TaskStatus.DONE)
    retry = [n for n in posted_toasts() if n.message == "Download failed, trying again."]
    assert [n.severity for n in retry] == ["warning"]
    assert update.call_args.args[3] is not None


async def test_the_slash_update_task_shows_the_percent_and_the_engine_while_it_downloads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    release = threading.Event()
    update = _update_that_waits(release, [_CHANGE])
    monkeypatch.setattr(engine_service, "update", update)
    app = _ChatApp()
    async with app.run_test(size=(120, 40)) as pilot:
        chat = await await_chat(app, pilot)
        assert isinstance(chat, ChatScreen)
        chat._cmd_engine("update tei")
        assert await wait_until(pilot, lambda: bool(_engine_tasks(app)))
        task = _engine_tasks(app)[0]
        assert await wait_until(pilot, lambda: task.progress == 50.0)
        assert task.detail == "tei: 5 MB of 10 MB"
        release.set()
        assert await wait_until(pilot, lambda: task.status is TaskStatus.DONE)
    assert update.call_args.args[3] is not None


async def test_a_finished_update_refreshes_the_table_and_tells_the_app_the_engines_changed(
    monkeypatch: pytest.MonkeyPatch, _listed: list[BuildView]
) -> None:
    other = EngineUpdate("ik_llama.cpp", "1.2.3", "cuda", "1.3.0", "ik-1.3.0.whl")
    monkeypatch.setattr(engine_service, "update", mock.Mock(return_value=[_CHANGE, other]))
    app = _SettingsApp()
    async with app.run_test(size=(140, 40)) as pilot:
        table = await _open_engines(app, pilot)
        await _cursor_on(pilot, table, "tei")
        _listed[1] = BuildView("tei", "1.0", "cpu")
        with mock.patch.object(app, "check_engines") as checked:
            await pilot.press("u")
            expected = f"{_DONE}\nUpdated engine ik_llama.cpp 1.2.3 (cuda) to 1.3.0."
            assert await wait_until(pilot, lambda: expected in _toasts())
        checked.assert_called_once_with(publish=True)
        assert await wait_until(
            pilot,
            lambda: any(
                _plain(table.get_row(key)[4]) == "installed" and str(key.value).startswith("tei|")
                for key in table.rows
            ),
        )


async def test_a_confirmed_update_refreshes_the_table_for_the_engine_that_was_asked(
    monkeypatch: pytest.MonkeyPatch, _listed: list[BuildView]
) -> None:
    update = mock.Mock(side_effect=_asks_then_updates)
    monkeypatch.setattr(engine_service, "update", update)
    app = _SettingsApp()
    async with app.run_test(size=(140, 40)) as pilot:
        table = await _open_engines(app, pilot)
        await _cursor_on(pilot, table, "tei")
        _listed[1] = BuildView("tei", "1.0", "cpu")
        await pilot.press("u")
        assert await wait_until(pilot, lambda: isinstance(app.screen, ConfirmDialog))
        await pilot.press("y")
        assert await wait_until(pilot, lambda: _DONE in _toasts())
        assert await wait_until(
            pilot,
            lambda: any(
                _plain(table.get_row(key)[4]) == "installed" and str(key.value).startswith("tei|")
                for key in table.rows
            ),
        )
    assert [call.args[0] for call in update.call_args_list] == ["tei", "tei"]


async def test_the_callback_of_an_update_runs_once_after_the_embed_question_is_confirmed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    then = mock.Mock()
    monkeypatch.setattr(engine_service, "update", mock.Mock(side_effect=_asks_then_updates))
    app = _SettingsApp()
    async with app.run_test(size=(140, 40)) as pilot:
        update_then(app, "tei", then)
        assert await wait_until(pilot, lambda: isinstance(app.screen, ConfirmDialog))
        then.assert_not_called()
        await pilot.press("y")
        assert await wait_until(pilot, lambda: then.call_count == 1)
        assert await wait_until(pilot, lambda: _DONE in _toasts())
    then.assert_called_once_with()


async def test_a_slash_engine_command_without_a_build_runs_with_the_text_that_was_typed() -> None:
    app = _ChatApp()
    async with app.run_test(size=(120, 40)) as pilot:
        chat = await await_chat(app, pilot)
        assert isinstance(chat, ChatScreen)
        with mock.patch.object(ChatScreen, "_run_engine_command") as run:
            chat._cmd_engine("list --all")
        run.assert_called_once_with("list --all")


async def test_the_engines_pane_is_mounted_under_its_own_id(
    service,  # noqa: F811
) -> None:
    app = _SettingsApp()
    async with app.run_test(size=(140, 40)) as pilot:
        await _open_engines(app, pilot)
        pane = app.screen.query_one("#settings-tab-engines-body")
        assert pane.id == "settings-tab-engines-body"


async def test_the_slash_install_names_its_task_and_fails_it_with_the_refusal_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    refused = engine_service.EngineRefusedError("Engine tei cannot be installed here.")
    monkeypatch.setattr(engine_service, "install", mock.Mock(side_effect=refused))
    app = _ChatApp()
    async with app.run_test(size=(120, 40)) as pilot:
        chat = await await_chat(app, pilot)
        assert isinstance(chat, ChatScreen)
        chat._cmd_engine("install tei")
        assert await wait_until(pilot, lambda: bool(_engine_tasks(app)))
        task = _engine_tasks(app)[0]
        assert task.name == "Install engine tei"
        assert await wait_until(pilot, lambda: task.status is TaskStatus.FAILED)
        assert str(task.detail) == "Engine tei cannot be installed here."


async def test_the_engines_tab_says_that_the_published_list_was_not_read(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    notice = engine_service.PACK_LIST_NOT_READ
    listed = EngineListView([], [], [], tmp_path, notice)
    monkeypatch.setattr(engine_service, "engine_list", lambda: listed)
    app = _SettingsApp()
    async with app.run_test(size=(140, 40)) as pilot:
        await _open_engines(app, pilot)
        hint = app.screen.query_one("#engines-hint", Static)
        assert str(hint.render()).splitlines() == [notice, msg.ENGINES_HINT]

"""The words for the state and the download size of an engine, and the install retry notice."""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import pytest

from lilbee.app import engine_service
from lilbee.app.engine_service import EngineOption, InstallRoute
from lilbee.cli.tui import engine_install_flow, engine_mark
from lilbee.cli.tui import messages as msg
from lilbee.cli.tui.screens.engine_picker import state_text


def test_a_bundled_engine_reads_bundled() -> None:
    assert state_text(EngineOption("llama.cpp", bundled=True)) == msg.ENGINE_STATE_BUNDLED


def test_an_installed_engine_reads_installed() -> None:
    assert state_text(EngineOption("tei")) == msg.ENGINE_STATE_INSTALLED


def test_a_missing_engine_of_unknown_size_reads_not_installed() -> None:
    option = EngineOption("openvino", installed=False)
    assert state_text(option) == msg.ENGINE_STATE_NOT_INSTALLED


def test_an_engine_with_no_pack_reads_no_download_yet() -> None:
    option = EngineOption("openvino", installed=False, route=InstallRoute.NO_PACK)
    assert state_text(option) == msg.ENGINE_STATE_NO_DOWNLOAD == "no download yet"


def test_an_engine_the_user_installs_reads_install_it_yourself() -> None:
    option = EngineOption("lemonade", installed=False, route=InstallRoute.BY_HAND)
    assert state_text(option) == msg.ENGINE_STATE_BY_HAND == "install it yourself"


def test_a_missing_engine_shows_its_size() -> None:
    option = EngineOption("openvino", installed=False, download_bytes=180_000_000)
    assert state_text(option) == msg.ENGINE_STATE_DOWNLOAD.format(size="180 MB")


@pytest.mark.parametrize(
    ("size", "text"),
    [(1, "1 MB"), (180_000_000, "180 MB"), (1_200_000_000, "1.2 GB")],
)
def test_a_download_size_reads_as_one_short_figure(size: int, text: str) -> None:
    assert engine_mark.format_size(size) == text


def test_the_download_question_names_the_size_when_it_is_known() -> None:
    option = EngineOption("openvino", installed=False, download_bytes=2_000_000_000)
    assert "2.0 GB" in engine_install_flow.confirm_text(option)


def test_the_download_question_has_no_size_when_it_is_not_known() -> None:
    option = EngineOption("openvino", installed=False)
    text = engine_install_flow.confirm_text(option)
    assert text == msg.ENGINE_DOWNLOAD_MESSAGE_NO_SIZE.format(engine="openvino")


def test_a_retry_of_the_install_task_shows_as_a_warning_toast(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = MagicMock()
    calls: list[tuple[Any, ...]] = []
    monkeypatch.setattr(
        engine_install_flow, "call_from_thread", lambda _app, fn, *a, **k: calls.append((fn, a, k))
    )

    def fake_install(name: str, *, on_update: Any, on_retry: Any, cancel: Any) -> Any:
        on_retry("try 2 of 3")
        return engine_service.InstalledBuild(name, "1", "cpu")

    monkeypatch.setattr(engine_service, "install", fake_install)
    engine_install_flow.install_then(app, "openvino", lambda: None)
    target = app.task_bar.start_task.call_args.args[2]
    target(MagicMock())
    assert calls == [(app.notify, ("try 2 of 3",), {"severity": "warning"})]


@pytest.mark.parametrize(
    ("note", "toasts"),
    [("Update the [driver].", [("Update the [driver].",)]), ("", [])],
    ids=["cpu-fallback", "no-note"],
)
def test_the_install_task_toasts_the_note_of_the_build(
    note: str, toasts: list[tuple[str, ...]], monkeypatch: pytest.MonkeyPatch
) -> None:
    app = MagicMock()
    calls: list[tuple[Any, ...]] = []
    monkeypatch.setattr(
        engine_install_flow, "call_from_thread", lambda _app, fn, *a, **k: calls.append((fn, a, k))
    )
    built = engine_service.InstalledBuild("tei", "1", "cpu", note)
    monkeypatch.setattr(engine_service, "install", lambda _name, **_signals: built)
    engine_install_flow.install_then(app, "tei", lambda: None)
    app.task_bar.start_task.call_args.args[2](MagicMock())
    assert calls == [
        (app.notify, args, {"severity": "warning", "markup": False}) for args in toasts
    ]

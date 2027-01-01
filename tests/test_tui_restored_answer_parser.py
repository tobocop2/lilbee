"""A saved answer that the Markdown parser rejects opens as plain text."""

from __future__ import annotations

from typing import Any
from unittest.mock import patch

import pytest
from textual.widgets import Markdown, Static

from lilbee.app.services import get_services, set_services
from lilbee.cli.tui.app import LilbeeApp
from lilbee.cli.tui.widgets.message import AssistantMessage, _AnswerMarkdownIt
from lilbee.cli.tui.widgets.sessions_drawer import SessionsDrawer
from lilbee.sessions import MessageRole, SessionMessage, TitleSource
from tests._async_wait import wait_until
from tests._lilbee_app_test_host import await_chat
from tests.conftest import make_mock_services

_BAD = "BADTEXT"


@pytest.fixture(autouse=True)
def _services():
    set_services(make_mock_services())
    yield
    set_services(None)


@pytest.fixture(autouse=True)
def _patch_chat_setup():
    with (
        patch("lilbee.cli.tui.app.chat_ready", return_value=True),
        patch("lilbee.cli.tui.app.embedding_ready", return_value=True),
        patch("lilbee.cli.tui.screens.chat.ChatScreen._embedding_ready", return_value=False),
        patch("lilbee.cli.tui.widgets.model_bar.ModelBar.on_mount"),
    ):
        yield


@pytest.fixture(autouse=True)
def _parser_rejects_the_bad_text(monkeypatch: pytest.MonkeyPatch) -> None:
    parse = _AnswerMarkdownIt.parse

    def rejecting(self: Any, src: str, env: Any = None) -> Any:
        if _BAD in src:
            raise RuntimeError("parser rejects this text")
        return parse(self, src, env)

    monkeypatch.setattr(_AnswerMarkdownIt, "parse", rejecting)


def _seed(*answers: str) -> None:
    store = get_services().session_store
    session_id = store.create(model_ref="", scope="both")
    store.set_title(session_id, "Saved chat", TitleSource.AUTO)
    for number, answer in enumerate(answers):
        store.add_message(
            session_id, SessionMessage(role=MessageRole.USER, content=f"question {number}")
        )
        store.add_message(session_id, SessionMessage(role=MessageRole.ASSISTANT, content=answer))


async def _open_saved_chat(app: LilbeeApp, pilot: Any, answers: int) -> list[AssistantMessage]:
    await await_chat(app, pilot)
    await pilot.press("ctrl+o")
    assert await wait_until(pilot, lambda: bool(app.screen.query(SessionsDrawer)))
    await pilot.press("enter")
    assert await wait_until(
        pilot, lambda: len(app.screen.query(AssistantMessage)) == answers, timeout=30.0
    )
    return list(app.screen.query(AssistantMessage))


def _plain_text(bubble: AssistantMessage) -> str:
    return " ".join(
        str(widget.render()) for widget in bubble.query(".response-md") if type(widget) is Static
    )


def _markdown_source(bubble: AssistantMessage) -> str:
    return " ".join(widget.source for widget in bubble.query(Markdown))


async def test_a_saved_answer_that_the_parser_rejects_shows_as_plain_text() -> None:
    _seed(f"{_BAD} one", "fine **two**")
    app = LilbeeApp()
    async with app.run_test(size=(120, 40)) as pilot:
        bad, good = await _open_saved_chat(app, pilot, 2)
        assert await wait_until(pilot, lambda: f"{_BAD} one" in _plain_text(bad), timeout=30.0)
        assert await wait_until(
            pilot, lambda: "fine **two**" in _markdown_source(good), timeout=30.0
        )
        assert app.is_running


async def test_the_markdown_key_keeps_the_app_open_on_a_rejected_answer() -> None:
    _seed(f"{_BAD} one")
    app = LilbeeApp()
    async with app.run_test(size=(120, 40)) as pilot:
        (bad,) = await _open_saved_chat(app, pilot, 1)
        assert await wait_until(pilot, lambda: _BAD in _plain_text(bad), timeout=30.0)
        await pilot.press("ctrl+r")
        await pilot.press("ctrl+r")
        assert await wait_until(pilot, lambda: _BAD in _plain_text(bad), timeout=30.0)
        await app.workers.wait_for_complete()
        assert app.is_running
        assert len(bad.query(".response-md")) == 1


async def test_a_long_saved_chat_opens_at_its_end() -> None:
    last = "\n\n".join(f"paragraph {number}" for number in range(600))
    _seed(*[f"answer {number}\n\n- a\n- b\n- c\n- d" for number in range(19)], last)
    app = LilbeeApp()
    async with app.run_test(size=(100, 30)) as pilot:
        await _open_saved_chat(app, pilot, 20)
        log = app.screen.query_one("#chat-log")

        def _at_end() -> bool:
            return log.max_scroll_y > 0 and log.scroll_y == log.max_scroll_y

        await app.workers.wait_for_complete()
        assert await wait_until(pilot, _at_end, timeout=30.0)
        # The user reads from the top, then opens the saved chat again.
        await pilot.press("escape", "g")
        assert await wait_until(pilot, lambda: log.scroll_y == 0, timeout=30.0)
        await _open_saved_chat(app, pilot, 20)
        assert await wait_until(pilot, _at_end, timeout=30.0)

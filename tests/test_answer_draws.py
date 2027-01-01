"""A streamed answer draws one Markdown update at a time and ends on its whole text."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Awaitable, Iterator
from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import pytest
from textual.app import ComposeResult
from textual.containers import VerticalScroll
from textual.widget import AwaitRemove
from textual.widgets import Footer, Markdown, Static
from textual.widgets.markdown import MarkdownBlock

from lilbee.app.services import get_services, set_services
from lilbee.cli.tui import messages as msg
from lilbee.cli.tui.app import LilbeeApp
from lilbee.cli.tui.widgets.message import AssistantMessage, _AnswerMarkdownIt
from lilbee.retrieval.reasoning import StreamToken
from tests._async_wait import wait_for_turn_end, wait_until
from tests._lilbee_app_test_host import LilbeeAppHost, await_chat
from tests.conftest import make_mock_services

_WAIT = 30.0


class _Host(LilbeeAppHost):
    CSS = ""

    def compose(self) -> ComposeResult:
        yield VerticalScroll(id="log")
        yield Footer()


@pytest.fixture(autouse=True)
def _draw_at_every_token() -> Iterator[None]:
    with patch("lilbee.cli.tui.widgets.message._MD_UPDATE_INTERVAL", 0.0):
        yield


@contextmanager
def _held_draws(widget: Markdown) -> Iterator[tuple[list[str], asyncio.Event]]:
    """Keep each draw of *widget* unfinished until the event is set; yield the texts asked for."""
    asked: list[str] = []
    release = asyncio.Event()
    update = widget.update

    def held(text: str) -> asyncio.Task[None]:
        # Like Markdown.update, the text is taken at the call; only the completion waits.
        asked.append(text)
        drawn = update(text)

        async def completion() -> None:
            await release.wait()
            await drawn

        return asyncio.ensure_future(completion())

    with patch.object(widget, "update", held):
        yield asked, release


async def _mounted(pilot) -> tuple[AssistantMessage, Markdown]:
    bubble = AssistantMessage()
    await pilot.app.query_one("#log").mount(bubble)
    return bubble, bubble.query_one(Markdown)


async def test_text_that_arrives_during_a_draw_is_drawn_once_after_it() -> None:
    async with _Host().run_test(size=(80, 24)) as pilot:
        bubble, widget = await _mounted(pilot)
        with _held_draws(widget) as (asked, release):
            bubble.append_content("one ")
            assert await wait_until(pilot, lambda: len(asked) == 1, timeout=_WAIT)
            bubble.append_content("two ")
            bubble.append_content("three")
            await pilot.pause()
            assert asked == ["one "]
            release.set()
            assert await wait_until(pilot, lambda: widget.source == "one two three", timeout=_WAIT)
        assert asked == ["one ", "one two three"]


async def test_a_later_token_draws_after_the_earlier_draws_ended() -> None:
    async with _Host().run_test(size=(80, 24)) as pilot:
        bubble, widget = await _mounted(pilot)
        bubble.append_content("one ")
        assert await wait_until(pilot, lambda: widget.source == "one ", timeout=_WAIT)
        bubble.append_content("two")
        assert await wait_until(pilot, lambda: widget.source == "one two", timeout=_WAIT)


async def test_a_switch_of_rendering_during_a_draw_keeps_the_whole_answer() -> None:
    async with _Host().run_test(size=(80, 24)) as pilot:
        bubble, widget = await _mounted(pilot)
        with _held_draws(widget) as (asked, release):
            bubble.append_content("one ")
            assert await wait_until(pilot, lambda: len(asked) == 1, timeout=_WAIT)
            bubble.append_content("two ")
            await bubble.rebuild_content_widget(use_markdown=False)
            release.set()
            await pilot.pause()
        bubble.append_content("three ")
        await bubble.rebuild_content_widget(use_markdown=True)
        drawn = bubble.query_one(Markdown)
        bubble.append_content("four")
        assert await wait_until(pilot, lambda: drawn.source == "one two three four", timeout=_WAIT)


async def test_a_finished_answer_reaches_the_widget_at_once_during_a_draw() -> None:
    async with _Host().run_test(size=(80, 24)) as pilot:
        bubble, widget = await _mounted(pilot)
        with _held_draws(widget) as (asked, release):
            bubble.append_content("one ")
            assert await wait_until(pilot, lambda: len(asked) == 1, timeout=_WAIT)
            bubble.append_content("two")
            bubble.finish()
            assert widget.source == "one two"
            release.set()
            await pilot.app.workers.wait_for_complete()
        assert widget.source == "one two"
        # The finished text is drawn once: a second draw of a long answer costs seconds.
        assert asked == ["one ", "one two"]


async def test_the_draw_of_a_replaced_widget_does_not_let_a_second_draw_start() -> None:
    async with _Host().run_test(size=(80, 24)) as pilot:
        bubble, old = await _mounted(pilot)
        remove = old.remove
        with ExitStack() as holds, _held_draws(old) as (old_asked, _):
            bubble.append_content("one ")
            assert await wait_until(pilot, lambda: len(old_asked) == 1, timeout=_WAIT)
            new_draws: list[tuple[list[str], asyncio.Event]] = []

            def take_a_token_then_remove() -> AwaitRemove:
                # The new widget is in place and the old draw still runs.
                new = bubble.query(Markdown).last()
                new_draws.append(holds.enter_context(_held_draws(new)))
                bubble.append_content("two ")
                return remove()

            with patch.object(old, "remove", take_a_token_then_remove):
                await bubble.rebuild_content_widget(use_markdown=True)
            asked, release = new_draws[0]
            assert await wait_until(pilot, lambda: len(asked) == 1, timeout=_WAIT)
            await pilot.pause()
            bubble.append_content("three")
            await pilot.pause()
            assert asked == ["one two "]
            release.set()
            drawn = bubble.query_one(Markdown)
            assert await wait_until(pilot, lambda: drawn.source == "one two three", timeout=_WAIT)


async def test_a_parser_fault_keeps_the_app_open_and_the_whole_answer(
    caplog: pytest.LogCaptureFixture,
) -> None:
    async with _Host().run_test(size=(80, 24)) as pilot:
        bubble, _ = await _mounted(pilot)
        with patch.object(_AnswerMarkdownIt, "parse", side_effect=RuntimeError("parser broke")):
            bubble.append_content("one ")
            assert await wait_until(pilot, lambda: _draw_errors(caplog) == 1, timeout=_WAIT)
            bubble.append_content("two")
            bubble.finish()
            assert await wait_until(pilot, lambda: "one two" in _shown_plain(bubble), timeout=_WAIT)
        assert pilot.app.is_running
        assert _draw_errors(caplog) == 1


@pytest.mark.parametrize("remove", ["switch", "bubble"])
async def test_removing_the_widget_in_the_middle_of_a_long_draw_is_quiet(remove: str) -> None:
    async with _Host().run_test(size=(80, 24)) as pilot:
        bubble, widget = await _mounted(pilot)
        bubble.append_content("A paragraph.\n\n" * 900)
        assert await wait_until(pilot, lambda: bool(widget.children), timeout=_WAIT)
        if remove == "switch":
            await bubble.rebuild_content_widget(use_markdown=False)
        else:
            await bubble.remove()
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()
        assert pilot.app.return_code is None
        assert not pilot.app.query(Markdown)
        if remove == "switch":
            assert pilot.app.query(Static)


@contextmanager
def _failing_draws(widget: Markdown, failing: set[int]) -> Iterator[list[str]]:
    """Fail each draw of *widget* whose number, from 1, is in *failing*; yield the texts asked."""
    asked: list[str] = []
    update = widget.update

    def draw(text: str) -> Awaitable[None]:
        asked.append(text)
        if len(asked) not in failing:
            return update(text)

        async def broken() -> None:
            raise RuntimeError("draw broke")

        return asyncio.ensure_future(broken())

    with patch.object(widget, "update", draw):
        yield asked


def _draw_errors(caplog: pytest.LogCaptureFixture) -> int:
    return sum("draw of an answer failed" in record.getMessage() for record in caplog.records)


def _shown_plain(bubble: AssistantMessage) -> str:
    return " ".join(
        str(widget.render()) for widget in bubble.query(".response-md") if type(widget) is Static
    )


async def test_a_failed_draw_in_the_stream_is_followed_by_the_next_draw(
    caplog: pytest.LogCaptureFixture,
) -> None:
    async with _Host().run_test(size=(80, 24)) as pilot:
        bubble, widget = await _mounted(pilot)
        with _failing_draws(widget, {1}) as asked:
            bubble.append_content("one ")
            assert await wait_until(pilot, lambda: _draw_errors(caplog) == 1, timeout=_WAIT)
            bubble.append_content("two")
            assert await wait_until(pilot, lambda: widget.source == "one two", timeout=_WAIT)
            bubble.finish()
            assert await wait_until(pilot, lambda: len(asked) == 3, timeout=_WAIT)
        assert pilot.app.is_running
        assert _draw_errors(caplog) == 1


async def test_a_failed_last_draw_shows_the_whole_answer_as_plain_text(
    caplog: pytest.LogCaptureFixture,
) -> None:
    async with _Host().run_test(size=(80, 24)) as pilot:
        bubble, widget = await _mounted(pilot)
        with _failing_draws(widget, {3}):
            bubble.append_content("one ")
            assert await wait_until(pilot, lambda: widget.source == "one ", timeout=_WAIT)
            bubble.append_content("two")
            assert await wait_until(pilot, lambda: widget.source == "one two", timeout=_WAIT)
            bubble.finish()
            assert await wait_until(pilot, lambda: "one two" in _shown_plain(bubble), timeout=_WAIT)
        assert pilot.app.is_running
        assert _draw_errors(caplog) == 1


async def test_an_answer_whose_every_draw_fails_ends_whole_with_one_log_entry(
    caplog: pytest.LogCaptureFixture,
) -> None:
    async with _Host().run_test(size=(80, 24)) as pilot:
        bubble, widget = await _mounted(pilot)
        with _failing_draws(widget, set(range(1, 20))) as asked:
            bubble.append_content("one ")
            assert await wait_until(pilot, lambda: len(asked) == 1, timeout=_WAIT)
            bubble.append_content("two")
            assert await wait_until(pilot, lambda: len(asked) == 2, timeout=_WAIT)
            bubble.finish()
            bubble.show_sources([])
            assert await wait_until(pilot, lambda: "one two" in _shown_plain(bubble), timeout=_WAIT)
            await pilot.app.workers.wait_for_complete()
        assert pilot.app.is_running
        assert len(bubble.query(".response-md")) == 1
        assert _draw_errors(caplog) == 1


async def test_a_cancel_during_a_draw_is_quiet_and_a_later_token_draws(
    caplog: pytest.LogCaptureFixture,
) -> None:
    async with _Host().run_test(size=(80, 24)) as pilot:
        bubble, widget = await _mounted(pilot)
        with _held_draws(widget) as (asked, release):
            bubble.append_content("one ")
            assert await wait_until(pilot, lambda: len(asked) == 1, timeout=_WAIT)
            pilot.app.workers.cancel_all()
            await pilot.pause()
            release.set()
            bubble.append_content("two")
            assert await wait_until(pilot, lambda: widget.source == "one two", timeout=_WAIT)
        assert pilot.app.is_running
        assert _draw_errors(caplog) == 0


async def test_a_draw_that_fails_after_its_widget_left_is_not_an_error(
    caplog: pytest.LogCaptureFixture,
) -> None:
    async with _Host().run_test(size=(80, 24)) as pilot:
        bubble, widget = await _mounted(pilot)
        release = asyncio.Event()
        failed = asyncio.Event()

        def draw(text: str) -> asyncio.Task[None]:
            async def broken() -> None:
                await release.wait()
                failed.set()
                raise RuntimeError("draw broke")

            return asyncio.ensure_future(broken())

        with patch.object(widget, "update", draw):
            bubble.append_content("one")
            bubble.finish()
            await bubble.rebuild_content_widget(use_markdown=False)
            release.set()
            assert await wait_until(pilot, failed.is_set, timeout=_WAIT)
            await pilot.app.workers.wait_for_complete()
        assert pilot.app.is_running
        assert _draw_errors(caplog) == 0


def _on_screen(widget: Markdown) -> list[str]:
    return [str(block.render()) for block in widget.query(MarkdownBlock)]


async def test_a_cancel_during_the_last_draw_leaves_the_whole_answer_on_screen() -> None:
    release_stream = threading.Event()

    def answer(question: str, **_kwargs: object) -> Iterator[StreamToken]:
        release_stream.wait(_WAIT)
        yield StreamToken(content="The pump starts.\n\nThe tank fills.", is_reasoning=False)

    set_services(make_mock_services())
    try:
        with (
            patch("lilbee.cli.tui.app.chat_ready", return_value=True),
            patch("lilbee.cli.tui.app.embedding_ready", return_value=True),
            patch("lilbee.app.placement.chat_engine_ready", return_value=True),
            patch("lilbee.cli.tui.screens.chat.ChatScreen._embedding_ready", return_value=False),
            patch("lilbee.cli.tui.widgets.model_bar.ModelBar.on_mount"),
            patch.object(get_services().searcher, "ask_stream", side_effect=answer),
        ):
            app = LilbeeApp()
            async with app.run_test(size=(120, 40)) as pilot:
                try:
                    screen = await await_chat(app, pilot)
                    await pilot.press(*"pump", "enter")
                    assert await wait_until(
                        pilot,
                        lambda: any(w.is_mounted for w in screen.query(".response-md")),
                        timeout=_WAIT,
                    )
                    widget = screen.query_one(AssistantMessage).query_one(Markdown)
                    # A draw takes the widget's lock, so the last draw waits here.
                    async with widget.lock:
                        release_stream.set()
                        await wait_for_turn_end(pilot, screen)
                        with patch.object(screen, "notify") as notify:
                            await pilot.press("slash", *"cancel", "enter")
                            assert await wait_until(pilot, lambda: notify.called, timeout=_WAIT)
                        notify.assert_called_once_with(msg.CMD_CANCEL)
                        assert _on_screen(widget) == []
                    # The lock is first come, first served: a draw that still waits ends first.
                    async with widget.lock:
                        assert _on_screen(widget) == ["The pump starts.", "The tank fills."]
                finally:
                    release_stream.set()
    finally:
        set_services(None)

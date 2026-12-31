"""A streamed answer draws one Markdown update at a time and ends on its whole text."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from contextlib import contextmanager
from unittest.mock import patch

import pytest
from textual.app import ComposeResult
from textual.containers import VerticalScroll
from textual.widgets import Footer, Markdown, Static

from lilbee.cli.tui.widgets.message import AssistantMessage
from tests._async_wait import wait_until
from tests._lilbee_app_test_host import LilbeeAppHost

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

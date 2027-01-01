"""A new block of Markdown does not restyle the blocks already on screen."""

from __future__ import annotations

from unittest.mock import patch

import pytest
from textual.app import ComposeResult
from textual.dom import DOMNode
from textual.geometry import Spacing
from textual.widgets import Footer, HelpPanel, Markdown, Static
from textual.widgets.markdown import MarkdownBlock

from lilbee.cli.tui.widgets.message import AssistantMessage
from tests._async_wait import wait_until
from tests._lilbee_app_test_host import LilbeeAppHost

_WAIT = 30.0
_PARAGRAPHS = "".join(f"The pump moves water, step {n}.\n\n" for n in range(5))
_TABLE = "| part | state |\n|---|---|\n| pump | runs |\n\nThe valve is open."
_HELP = "## Pumps\n\nPress enter to start the pump.\n\nThe last paragraph."


class _Host(LilbeeAppHost):
    """The app with its real style sheet and one widget that has a help text."""

    def __init__(self, help_text: str = "") -> None:
        super().__init__()
        self._help_text = help_text

    def compose(self) -> ComposeResult:
        box = Static()
        box.can_focus = True
        box.HELP = self._help_text
        yield box
        yield Footer()


@pytest.mark.parametrize("answer", [_PARAGRAPHS, _TABLE], ids=["paragraphs", "table"])
async def test_a_new_block_leaves_the_earlier_blocks_unstyled(answer: str) -> None:
    async with _Host().run_test(size=(100, 40)) as pilot:
        bubble = AssistantMessage(answer)
        await pilot.app.mount(bubble)
        widget = bubble.query_one(Markdown)
        assert await wait_until(pilot, lambda: bool(widget.children), timeout=_WAIT)
        earlier = list(widget.query(MarkdownBlock))
        assert earlier

        styled: list[DOMNode] = []
        stylesheet = pilot.app.stylesheet
        apply = stylesheet.apply

        def record(node: DOMNode, **kwargs) -> None:
            styled.append(node)
            apply(node, **kwargs)

        newest = Static("A new block.")
        with patch.object(stylesheet, "apply", record):
            await widget.mount(newest)
            await pilot.pause()
        assert newest in styled
        assert not [block for block in earlier if block in styled]


async def test_the_help_box_ends_at_its_last_block() -> None:
    async with _Host(_HELP).run_test(size=(120, 40)) as pilot:
        pilot.app.query_one(Static).focus()
        await pilot.press("question_mark")
        assert await wait_until(
            pilot, lambda: bool(pilot.app.screen.query("#widget-help MarkdownBlock")), timeout=_WAIT
        )
        box = pilot.app.screen.query_one("#widget-help", Markdown)
        blocks = box.query_children(MarkdownBlock)
        assert await wait_until(
            pilot, lambda: blocks.last().styles.margin == Spacing(0, 0, 0, 0), timeout=_WAIT
        )
        assert blocks.first().styles.margin.bottom == 1
        assert await wait_until(
            pilot, lambda: box.content_region.bottom == blocks.last().region.bottom, timeout=_WAIT
        )


async def test_the_help_panel_opens_on_a_widget_without_help() -> None:
    async with _Host().run_test(size=(120, 40)) as pilot:
        pilot.app.query_one(Static).focus()
        await pilot.press("question_mark")
        assert await wait_until(
            pilot, lambda: bool(pilot.app.screen.query(HelpPanel)), timeout=_WAIT
        )
        assert not pilot.app.screen.query("#widget-help MarkdownBlock")

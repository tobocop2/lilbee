"""The context chip: how full the model's memory is, and when it is condensing."""

from __future__ import annotations

import asyncio
import threading
from unittest.mock import MagicMock, patch

import pytest

from lilbee.app.services import set_services
from lilbee.cli.tui import messages as msg
from lilbee.cli.tui.app import LilbeeApp
from lilbee.cli.tui.screens import chat
from lilbee.cli.tui.widgets.context_chip import ContextChip
from lilbee.core.config import cfg
from lilbee.retrieval.query.compaction import CompactionResult
from tests._async_wait import wait_until
from tests._lilbee_app_test_host import await_chat
from tests.conftest import make_mock_services


@pytest.fixture(autouse=True)
def _services():
    store = MagicMock()
    store.get_sources.return_value = []
    set_services(make_mock_services(store=store))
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


def test_stays_quiet_while_the_window_is_half_empty() -> None:
    """A chip that always shouts is one the eye stops reading."""
    chip = ContextChip()
    chip.usage = 0.2
    assert str(chip.render()) == ""


def test_shows_the_percentage_once_the_window_is_filling() -> None:
    chip = ContextChip()
    chip.usage = 0.62
    assert "62" in str(chip.render())


def test_reports_full_rather_than_over_full() -> None:
    """Usage can exceed 1.0 before the next turn trims; 137% would read as a bug."""
    chip = ContextChip()
    chip.usage = 1.37
    assert "100" in str(chip.render())


def test_warns_that_turns_will_drop_only_when_compaction_is_off() -> None:
    """The nudge is worth showing exactly when the user can still act on it.

    Compaction off and the window nearly full: turns are about to leave the
    model's view and flipping the setting (or asking the important thing now)
    would prevent it. With compaction on it resolves itself, so saying anything
    would be noise.
    """
    cfg.chat_compaction = False
    chip = ContextChip()
    chip.usage = 0.85
    assert "drop" in str(chip.render()), "the user is about to lose turns and can act"

    cfg.chat_compaction = True
    assert "drop" not in str(chip.render()), "nothing to decide; the number is enough"
    assert "85" in str(chip.render())


def test_does_not_warn_before_there_is_anything_to_warn_about() -> None:
    """Advice that fires while nothing is wrong is advice people learn to ignore."""
    cfg.chat_compaction = False
    chip = ContextChip()
    chip.usage = 0.6  # filling, but nothing is dropping yet
    rendered = str(chip.render())
    assert "60" in rendered
    assert "drop" not in rendered


def test_says_it_is_condensing_while_the_model_call_blocks() -> None:
    """The whole point: a 20-50s pause on CPU must not look like a hang."""
    chip = ContextChip()
    chip.usage = 0.9
    chip.compacting = True
    rendered = str(chip.render())
    assert rendered == msg.CONTEXT_CHIP_COMPACTING
    assert "%" not in rendered, "the pause is the news, not the percentage"


async def test_the_chip_tracks_a_real_conversation_filling_the_window() -> None:
    """Driven from the screen: usage rises with history, and falls after a trim."""
    cfg.chat_n_ctx_target = 2048  # budget 1024
    cfg.chat_compaction = False
    app = LilbeeApp()
    async with app.run_test(size=(120, 40)) as pilot:
        screen = await await_chat(app, pilot)
        chip = screen.query_one("#context-chip", ContextChip)
        screen._refresh_context_usage()
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert chip.usage == pytest.approx(0.0), "an empty chat shows an empty window"

        screen._history = [{"role": "user", "content": "x" * 2000}]  # ~500 tokens
        screen._refresh_context_usage()
        await app.workers.wait_for_complete()
        await pilot.pause()
        filling = chip.usage
        assert filling > 0.4, "the chip sees the window filling"

        screen._history = [
            {"role": "user" if i % 2 == 0 else "assistant", "content": "x" * 2000} for i in range(6)
        ]
        # Compaction off: the fold trims and makes no model call.
        screen._compact_history(None, screen._conversation_generation)
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert chip.usage < filling * 6, "the chip falls back after turns leave the prompt"


async def test_the_chip_is_actually_visible_on_screen() -> None:
    """It must occupy columns, not merely return text from render().

    The chip's width is `auto`, so it is measured from its own text. A reactive
    that only repaints redraws inside the box the widget already has: mounted
    empty at 0% it measures zero columns and stays invisible no matter what it
    renders later. Every other test here calls render() directly and would pass
    against a chip nobody can see, which is exactly how this shipped once.
    """
    cfg.chat_compaction = False
    app = LilbeeApp()
    async with app.run_test(size=(120, 30)) as pilot:
        screen = await await_chat(app, pilot)
        chip = screen.query_one("#context-chip", ContextChip)
        assert chip.region.width == 0, "quiet at 0%: nothing to say, no space taken"

        chip.usage = 0.85
        await pilot.pause()
        assert chip.region.width > 0, "the chip must take space once it has something to say"
        assert chip.region.width >= len(str(chip.render())), "and enough space to be read"


async def test_the_chip_shrinks_back_when_it_goes_quiet() -> None:
    """The reverse of the same layout bug: it must give the space back."""
    app = LilbeeApp()
    async with app.run_test(size=(120, 30)) as pilot:
        screen = await await_chat(app, pilot)
        chip = screen.query_one("#context-chip", ContextChip)
        chip.usage = 0.85
        await pilot.pause()
        assert chip.region.width > 0
        chip.usage = 0.1  # a new chat: nothing to report
        await pilot.pause()
        assert chip.region.width == 0, "a quiet chip must not hold columns hostage"


async def test_the_screen_flips_the_chip_while_compacting() -> None:
    app = LilbeeApp()
    async with app.run_test(size=(120, 40)) as pilot:
        screen = await await_chat(app, pilot)
        chip = screen.query_one("#context-chip", ContextChip)
        assert chip.compacting is False
        screen._set_compacting(True)
        assert chip.compacting is True
        screen._set_compacting(False)
        assert chip.compacting is False


def test_an_estimated_share_is_marked_approximate() -> None:
    chip = ContextChip()
    chip.estimated = True
    chip.usage = 0.62
    assert "~62%" in str(chip.render())
    chip.estimated = False
    assert "~" not in str(chip.render())


async def _measured_chip(history: list[dict[str, str]], *, ready: bool, count=None) -> tuple:
    services = make_mock_services()
    services.provider.role_ready.return_value = ready
    services.provider.count_chat_text_tokens.side_effect = count
    set_services(services)
    cfg.chat_n_ctx_target = 2048  # budget 1024
    app = LilbeeApp()
    async with app.run_test(size=(120, 40)) as pilot:
        screen = await await_chat(app, pilot)
        chip = screen.query_one("#context-chip", ContextChip)
        services.provider.count_chat_text_tokens.reset_mock()
        screen._history = history
        screen._refresh_context_usage()
        await app.workers.wait_for_complete()
        await pilot.pause()
        return chip.usage, chip.estimated, services.provider.count_chat_text_tokens


async def test_the_chip_shows_the_share_the_engine_counted() -> None:
    cjk = [{"role": "user", "content": "京" * 600}]  # 1800 bytes, past the budget
    usage, estimated, count = await _measured_chip(cjk, ready=True, count=lambda text: 700)
    assert usage == pytest.approx(700 / 1024)
    assert not estimated
    assert count.call_count == 1


async def test_the_chip_does_not_ask_an_engine_that_is_not_serving() -> None:
    history = [{"role": "user", "content": "x" * 3000}]
    usage, estimated, count = await _measured_chip(history, ready=False, count=lambda text: 1)
    assert count.call_count == 0
    assert estimated
    assert usage == pytest.approx(750 / 1024)


async def test_the_chip_does_not_count_a_history_it_would_not_show() -> None:
    history = [{"role": "user", "content": "x" * 400}]
    _usage, _estimated, count = await _measured_chip(history, ready=True, count=lambda text: 1)
    assert count.call_count == 0


async def test_clearing_the_chat_empties_the_chip() -> None:
    cfg.chat_n_ctx_target = 2048  # budget 1024
    app = LilbeeApp()
    async with app.run_test(size=(120, 40)) as pilot:
        screen = await await_chat(app, pilot)
        chip = screen.query_one("#context-chip", ContextChip)
        screen._history = [{"role": "user", "content": "x" * 8000}]
        screen._refresh_context_usage()
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert chip.usage > 0.5
        screen._cmd_clear("")
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert chip.usage == pytest.approx(0.0)


async def test_a_measure_posted_late_leaves_the_newer_count() -> None:
    """A measure that ends before a newer one starts never shows after it."""
    cfg.chat_n_ctx_target = 2048  # budget 1024
    counts = iter([900, 600])
    held, release = threading.Event(), threading.Event()
    services = make_mock_services()
    services.provider.role_ready.return_value = True
    set_services(services)
    app = LilbeeApp()
    async with app.run_test(size=(120, 40)) as pilot:
        screen = await await_chat(app, pilot)
        await app.workers.wait_for_complete()
        chip = screen.query_one("#context-chip", ContextChip)
        services.provider.count_chat_text_tokens.side_effect = lambda text: next(counts)
        deliver = chat.call_from_thread

        def late(node, func, *args):
            if func == screen._show_context_usage and args[0] == pytest.approx(900 / 1024):
                held.set()
                release.wait(10)
            return deliver(node, func, *args)

        def measured() -> bool:
            return held.is_set() or chip.usage == pytest.approx(900 / 1024)

        with patch.object(chat, "call_from_thread", late):
            screen._history = [{"role": "user", "content": "x" * 3000}]
            screen._refresh_context_usage()
            assert await wait_until(pilot, measured, timeout=10)
            screen._refresh_context_usage()
            assert await wait_until(
                pilot, lambda: chip.usage == pytest.approx(600 / 1024), timeout=10
            )
            release.set()
            await app.workers.wait_for_complete()
            await pilot.pause()
        assert chip.usage == pytest.approx(600 / 1024)


async def test_the_screen_compacts_by_the_engine_count() -> None:
    services = make_mock_services()
    services.provider.count_chat_text_tokens.return_value = 2000
    services.searcher.summarize_history = MagicMock(
        return_value=CompactionResult(summary="notes", condensed=4, stranded=0)
    )
    set_services(services)
    cfg.chat_n_ctx_target = 2048  # budget 1024
    cfg.chat_compaction = True
    app = LilbeeApp()
    async with app.run_test(size=(120, 40)) as pilot:
        screen = await await_chat(app, pilot)
        # About 300 tokens by the estimate, well under the trigger.
        screen._history = [
            {"role": "user" if i % 2 == 0 else "assistant", "content": "x" * 200} for i in range(8)
        ]
        stop = threading.Event()
        await asyncio.to_thread(
            screen._compact_history, None, screen._conversation_generation, stop
        )
        await pilot.pause()
        services.searcher.summarize_history.assert_called_once()
        assert services.searcher.summarize_history.call_args.kwargs["cancel"] is stop
        assert len(screen._history) == 4


async def test_a_measure_of_a_replaced_conversation_is_discarded() -> None:
    app = LilbeeApp()
    async with app.run_test(size=(120, 40)) as pilot:
        screen = await await_chat(app, pilot)
        chip = screen.query_one("#context-chip", ContextChip)
        screen._show_context_usage(0.9, True, screen._conversation_generation - 1)
        assert chip.usage == pytest.approx(0.0)


async def test_the_chip_counts_the_summary() -> None:
    cfg.chat_n_ctx_target = 2048  # budget 1024
    services = make_mock_services()
    services.provider.role_ready.return_value = False
    set_services(services)
    app = LilbeeApp()
    async with app.run_test(size=(120, 40)) as pilot:
        screen = await await_chat(app, pilot)
        chip = screen.query_one("#context-chip", ContextChip)
        screen._history = [{"role": "user", "content": "x" * 400}]
        screen._summary = "y" * 4000
        screen._refresh_context_usage()
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert chip.usage > 1.0


async def test_the_screen_compaction_counts_the_summary() -> None:
    services = make_mock_services()
    services.provider.count_chat_text_tokens.side_effect = lambda text, cancel=None: (
        2000 if "earlier-notes" in text else 10
    )
    services.searcher.summarize_history = MagicMock(
        return_value=CompactionResult(summary="notes", condensed=4, stranded=0)
    )
    set_services(services)
    cfg.chat_n_ctx_target = 2048  # budget 1024
    cfg.chat_compaction = True
    app = LilbeeApp()
    async with app.run_test(size=(120, 40)) as pilot:
        screen = await await_chat(app, pilot)
        screen._history = [
            {"role": "user" if i % 2 == 0 else "assistant", "content": "x" * 200} for i in range(8)
        ]
        screen._summary = "earlier-notes"
        await asyncio.to_thread(screen._compact_history, None, screen._conversation_generation)
        await pilot.pause()
        services.searcher.summarize_history.assert_called_once()


async def test_a_newer_measure_wins_over_a_slower_older_one() -> None:
    cfg.chat_n_ctx_target = 2048  # budget 1024
    entered, release = threading.Event(), threading.Event()

    def count(text: str) -> int:
        if entered.is_set():
            return 600
        entered.set()
        release.wait(10)
        return 900

    services = make_mock_services()
    services.provider.role_ready.return_value = True
    set_services(services)
    app = LilbeeApp()
    async with app.run_test(size=(120, 40)) as pilot:
        screen = await await_chat(app, pilot)
        await app.workers.wait_for_complete()
        chip = screen.query_one("#context-chip", ContextChip)
        services.provider.count_chat_text_tokens.side_effect = count
        screen._history = [{"role": "user", "content": "x" * 3000}]
        screen._refresh_context_usage()
        assert await asyncio.to_thread(entered.wait, 10)
        screen._refresh_context_usage()
        while chip.usage != pytest.approx(600 / 1024):
            await pilot.pause()
        release.set()
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert chip.usage == pytest.approx(600 / 1024)


async def test_a_chat_model_change_makes_the_chip_measure_again() -> None:
    cfg.chat_n_ctx_target = 2048  # budget 1024
    services = make_mock_services()
    services.provider.role_ready.return_value = True
    services.provider.count_chat_text_tokens.return_value = 700
    set_services(services)
    app = LilbeeApp()
    async with app.run_test(size=(120, 40)) as pilot:
        screen = await await_chat(app, pilot)
        chip = screen.query_one("#context-chip", ContextChip)
        screen._history = [{"role": "user", "content": "x" * 3000}]
        screen._refresh_context_usage()
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert not chip.estimated
        # The engine has no count of the new model yet.
        services.provider.count_chat_text_tokens.return_value = None
        app.publish_settings(["chat_model"])
        # The signal reaches the screen later. The chip shows the value before the worker
        # ends, and the next measure cancels a worker that has not ended.
        assert await wait_until(pilot, lambda: chip.estimated, timeout=10.0)
        await app.workers.wait_for_complete()
        assert chip.estimated
        assert chip.usage == pytest.approx(750 / 1024)
        # The swap ends and the new model counts.
        services.provider.count_chat_text_tokens.return_value = 650
        screen._on_model_swapped()
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert not chip.estimated
        assert chip.usage == pytest.approx(650 / 1024)

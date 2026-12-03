"""The context chip: how full the model's memory is, and when it is condensing."""

from __future__ import annotations

import math
import threading
from unittest.mock import MagicMock, patch

import pytest

from lilbee.app.services import get_services, set_services
from lilbee.cli.tui import messages as msg
from lilbee.cli.tui.app import LilbeeApp
from lilbee.cli.tui.screens.chat import _Turn
from lilbee.cli.tui.widgets.context_chip import ContextChip
from lilbee.core.config import cfg
from lilbee.providers.tokens import fallback_tokens
from lilbee.retrieval.query.compaction import CompactionResult, prompt_history, summary_messages
from lilbee.sessions import MessageRole, SessionMessage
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
        assert chip.usage == pytest.approx(0.0), "an empty chat shows an empty window"

        screen._history = [{"role": "user", "content": "x" * 2000}]  # 667 tokens
        # Compaction off: the trim counts the history and makes no model call.
        screen._compact_history(None, screen._conversation_generation)
        screen._refresh_context_usage()
        filling = chip.usage
        assert filling > 0.4, "the chip sees the window filling"

        screen._history = [
            {"role": "user" if i % 2 == 0 else "assistant", "content": "x" * 2000} for i in range(6)
        ]
        screen._compact_history(None, screen._conversation_generation)
        screen._refresh_context_usage()
        assert len(screen._history) == 2
        assert chip.usage == pytest.approx(filling * 2), "the chip falls back after turns leave"


def _engine_at(ratio: float, main_thread_calls: list[str]):
    """A chat engine that counts ``ratio`` tokens per fallback token and notes main-thread asks."""

    def count(text: str) -> int:
        if threading.current_thread() is threading.main_thread():
            main_thread_calls.append(text)
        return math.ceil(fallback_tokens(text) * ratio)

    return count


def _charged(messages: list[dict[str, str]], ratio: float, pad: int) -> int:
    """The engine's count of each message, plus *pad* tokens of calibration round-up per message."""
    return sum(math.ceil(fallback_tokens(m["content"]) * ratio) + pad for m in messages)


@pytest.mark.parametrize(("ratio", "left"), [(0.6, 4), (1.6, 14)])
async def test_the_trim_its_marker_and_the_chip_charge_the_summary_in_the_engine_unit(
    ratio: float, left: int
) -> None:
    """Notes and turns are charged with one engine count: the trim keeps what fits beside
    the notes, the marker counts what left, and the chip shows that count."""
    cfg.chat_n_ctx_target = 2000  # budget 1000
    cfg.chat_compaction = False
    main_thread_calls: list[str] = []
    summary = "n" * 900
    history = [
        {"role": "user" if i % 2 == 0 else "assistant", "content": f"m{i} " + "x" * 300}
        for i in range(16)
    ]
    pair = summary_messages(summary)
    app = LilbeeApp()
    async with app.run_test(size=(120, 40)) as pilot:
        screen = await await_chat(app, pilot)
        chip = screen.query_one("#context-chip", ContextChip)
        get_services().provider.count_chat_text_tokens.side_effect = _engine_at(
            ratio, main_thread_calls
        )
        screen._history = list(history)
        screen._summary = summary
        worker = threading.Thread(
            target=screen._compact_history, args=(None, screen._conversation_generation)
        )
        worker.start()
        assert await wait_until(pilot, lambda: not worker.is_alive())
        used = round(chip.usage * 1000)
        assert main_thread_calls == [], "the chip asked the engine on the main thread"
        kept = list(screen._history)
        assert len(history) - len(kept) == left
        assert _charged([*pair, *kept], ratio, 0) <= 1000, "the prompt overflows the budget"
        assert _charged([*pair, *history[left - 2 :]], ratio, 1) > 1000, "a pair that fits left"
        assert _charged([*pair, *kept], ratio, 0) <= used <= _charged([*pair, *kept], ratio, 1)
        assert await wait_until(pilot, lambda: bool(screen.query(".compaction-marker")))
        marker = str(screen.query(".compaction-marker").first().render())
        assert msg.CHAT_TRIMMED.format(count=left) in marker
        assert prompt_history(kept, summary, max_tokens=1000) == [*pair, *kept], (
            "the prompt drops more than the marker counts"
        )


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


async def test_a_resumed_conversation_is_counted_for_the_chip_off_the_main_thread() -> None:
    """At twice the fallback, the chip shows twice the fallback of the notes and turns."""
    cfg.chat_n_ctx_target = 2000  # budget 1000
    store = get_services().session_store
    session_id = store.create(model_ref=cfg.chat_model, scope="both")
    store.add_message(session_id, SessionMessage(role=MessageRole.USER, content="q" * 300))
    store.add_message(session_id, SessionMessage(role=MessageRole.ASSISTANT, content="a" * 600))
    store.set_summary(session_id, "n" * 900)
    main_thread_calls: list[str] = []
    app = LilbeeApp()
    async with app.run_test(size=(120, 40)) as pilot:
        screen = await await_chat(app, pilot)
        chip = screen.query_one("#context-chip", ContextChip)
        get_services().provider.count_chat_text_tokens.side_effect = _engine_at(
            2.0, main_thread_calls
        )
        screen.resume_session(session_id)
        texts = [m["content"] for m in summary_messages("n" * 900)] + ["q" * 300, "a" * 600]
        expected = 2 * sum(fallback_tokens(text) for text in texts) / 1000
        assert await wait_until(pilot, lambda: chip.usage == pytest.approx(expected))
        assert main_thread_calls == [], "the resume asked the engine on the main thread"


async def test_an_answer_is_counted_for_the_chip_when_it_is_saved() -> None:
    """The chip at a turn's end includes the answer, at the engine's count."""
    cfg.chat_n_ctx_target = 2000  # budget 1000
    main_thread_calls: list[str] = []
    app = LilbeeApp()
    async with app.run_test(size=(120, 40)) as pilot:
        screen = await await_chat(app, pilot)
        chip = screen.query_one("#context-chip", ContextChip)
        get_services().provider.count_chat_text_tokens.side_effect = _engine_at(
            2.0, main_thread_calls
        )
        screen._history = [{"role": "user", "content": "q" * 300}]
        generation = screen._conversation_generation
        turn = _Turn("q" * 300, MagicMock(), generation, None, answer="a" * 600)
        worker = threading.Thread(target=screen._save_turn, args=(turn,))
        worker.start()
        assert await wait_until(pilot, lambda: not worker.is_alive())
        screen._refresh_context_usage()
        assert chip.usage == pytest.approx(2 * (100 + 200) / 1000)
        assert main_thread_calls == []


async def _on_a_worker(pilot, fn, *args) -> list[Exception]:
    """Run ``fn(*args)`` on its own thread, as the screen's workers do; return what it raised."""
    raised: list[Exception] = []

    def body() -> None:
        try:
            fn(*args)
        except Exception as exc:  # recorded for the test to assert on
            raised.append(exc)

    worker = threading.Thread(target=body)
    worker.start()
    assert await wait_until(pilot, lambda: not worker.is_alive())
    return raised


def _doubled(messages: list[dict[str, str]]) -> float:
    """The chip's share of a 1000-token budget for *messages* at twice the fallback."""
    return 2 * sum(fallback_tokens(m["content"]) for m in messages) / 1000


async def test_a_failed_count_keeps_the_answer_saved_and_the_last_count_shown() -> None:
    """The chip is a display: an engine that cannot count must not cost the answer."""
    cfg.chat_n_ctx_target = 2000  # budget 1000
    app = LilbeeApp()
    async with app.run_test(size=(120, 40)) as pilot:
        screen = await await_chat(app, pilot)
        chip = screen.query_one("#context-chip", ContextChip)
        engine = get_services().provider.count_chat_text_tokens
        engine.side_effect = _engine_at(2.0, [])
        generation = screen._conversation_generation
        screen._history = [{"role": "user", "content": "q" * 300}]
        with patch.object(screen, "_save_assistant_turn") as save:
            first = _Turn("q" * 300, MagicMock(), generation, None, answer="a" * 600)
            assert await _on_a_worker(pilot, screen._save_turn, first) == []
            engine.side_effect = KeyError("tokens")
            second = _Turn("r" * 300, MagicMock(), generation, None, answer="b" * 600)
            assert await _on_a_worker(pilot, screen._save_turn, second) == []
        assert [c.args[1] for c in save.call_args_list] == ["a" * 600, "b" * 600]
        assert screen._history[-1] == {"role": "assistant", "content": "b" * 600}
        screen._refresh_context_usage()
        assert chip.usage == pytest.approx(_doubled(screen._history[:2]))


async def test_a_count_for_a_conversation_that_is_gone_is_dropped() -> None:
    cfg.chat_n_ctx_target = 2000  # budget 1000
    entered, release = threading.Event(), threading.Event()

    def held_count(text: str) -> int:
        entered.set()
        release.wait(5)
        return 2 * fallback_tokens(text)

    app = LilbeeApp()
    async with app.run_test(size=(120, 40)) as pilot:
        screen = await await_chat(app, pilot)
        chip = screen.query_one("#context-chip", ContextChip)
        get_services().provider.count_chat_text_tokens.side_effect = held_count
        screen._history = [{"role": "user", "content": "q" * 3000}]
        generation = screen._conversation_generation
        worker = threading.Thread(target=screen._count_context_usage, args=(generation,))
        worker.start()
        assert await wait_until(pilot, entered.is_set)
        screen._reset_conversation()
        release.set()
        assert await wait_until(pilot, lambda: not worker.is_alive())
        screen._refresh_context_usage()
        assert chip.usage == 0, "the count of the cleared conversation reached the chip"


async def test_a_slow_count_never_replaces_a_newer_one() -> None:
    """A resume count that finishes after a turn's count of the same chat is the older one."""
    cfg.chat_n_ctx_target = 2000  # budget 1000
    entered, release = threading.Event(), threading.Event()
    calls: list[str] = []

    def first_call_held(text: str) -> int:
        calls.append(text)
        if len(calls) == 1:
            entered.set()
            release.wait(5)
        return 2 * fallback_tokens(text)

    app = LilbeeApp()
    async with app.run_test(size=(120, 40)) as pilot:
        screen = await await_chat(app, pilot)
        chip = screen.query_one("#context-chip", ContextChip)
        get_services().provider.count_chat_text_tokens.side_effect = first_call_held
        screen._history = [{"role": "user", "content": "q" * 300}]
        generation = screen._conversation_generation
        slow = threading.Thread(target=screen._count_context_usage, args=(generation,))
        slow.start()
        assert await wait_until(pilot, entered.is_set)
        turn = _Turn("q" * 300, MagicMock(), generation, None, answer="a" * 600)
        with patch.object(screen, "_save_assistant_turn"):
            assert await _on_a_worker(pilot, screen._save_turn, turn) == []
        release.set()
        assert await wait_until(pilot, lambda: not slow.is_alive())
        screen._refresh_context_usage()
        assert chip.usage == pytest.approx(_doubled(screen._history))


async def test_a_new_conversation_shows_an_empty_window() -> None:
    cfg.chat_n_ctx_target = 2000  # budget 1000
    app = LilbeeApp()
    async with app.run_test(size=(120, 40)) as pilot:
        screen = await await_chat(app, pilot)
        chip = screen.query_one("#context-chip", ContextChip)
        get_services().provider.count_chat_text_tokens.side_effect = _engine_at(2.0, [])
        screen._history = [{"role": "user", "content": "q" * 3000}]
        generation = screen._conversation_generation
        assert await _on_a_worker(pilot, screen._count_context_usage, generation) == []
        screen._refresh_context_usage()
        assert chip.usage > 0
        screen._reset_conversation()
        screen._refresh_context_usage()
        assert chip.usage == 0, "the cleared conversation still shows the old one's count"


async def test_the_chip_counts_the_notes_and_the_turns_left_after_a_fold() -> None:
    cfg.chat_n_ctx_target = 2000  # budget 1000
    cfg.chat_compaction = True
    app = LilbeeApp()
    async with app.run_test(size=(120, 40)) as pilot:
        screen = await await_chat(app, pilot)
        chip = screen.query_one("#context-chip", ContextChip)
        services = get_services()
        services.provider.count_chat_text_tokens.side_effect = _engine_at(2.0, [])
        screen._history = [
            {"role": "user" if i % 2 == 0 else "assistant", "content": f"m{i} " + "x" * 600}
            for i in range(8)
        ]
        folded = CompactionResult(summary="NOTES", condensed=4, stranded=0)
        with patch.object(services.searcher, "summarize_history", return_value=folded):
            generation = screen._conversation_generation
            assert await _on_a_worker(pilot, screen._compact_history, None, generation) == []
        assert screen._summary == "NOTES"
        screen._refresh_context_usage()
        assert chip.usage == pytest.approx(_doubled([*summary_messages("NOTES"), *screen._history]))


async def test_opening_a_session_with_no_engine_serving_makes_no_engine_call() -> None:
    """The chip waits for the session's first turn rather than load a model to count."""
    cfg.chat_n_ctx_target = 2000  # budget 1000
    store = get_services().session_store
    session_id = store.create(model_ref=cfg.chat_model, scope="both")
    store.add_message(session_id, SessionMessage(role=MessageRole.USER, content="q" * 300))
    store.add_message(session_id, SessionMessage(role=MessageRole.ASSISTANT, content="a" * 600))
    asked: list[str] = []
    app = LilbeeApp()
    async with app.run_test(size=(120, 40)) as pilot:
        screen = await await_chat(app, pilot)
        chip = screen.query_one("#context-chip", ContextChip)
        provider = get_services().provider
        provider.role_ready.return_value = False
        provider.count_chat_text_tokens.side_effect = lambda text: asked.append(text) or 1
        screen.resume_session(session_id)
        await screen.workers.wait_for_complete()
        await pilot.pause()
        assert asked == [], "opening a session asked the engine to count"
        assert chip.usage == 0


async def test_a_count_started_before_a_trim_lands_never_replaces_the_trims_count() -> None:
    """A count of the history from before the trim's delete is older than the trim's own."""
    cfg.chat_n_ctx_target = 2000  # budget 1000
    cfg.chat_compaction = False
    entered = [threading.Event(), threading.Event()]
    gates = [threading.Event(), threading.Event()]
    order = threading.Lock()
    calls: list[str] = []

    def first_two_held(text: str) -> int:
        with order:
            index = len(calls)
            calls.append(text)
        if index < len(gates):
            entered[index].set()
            gates[index].wait(5)
        return 2 * fallback_tokens(text)

    app = LilbeeApp()
    async with app.run_test(size=(120, 40)) as pilot:
        screen = await await_chat(app, pilot)
        chip = screen.query_one("#context-chip", ContextChip)
        get_services().provider.count_chat_text_tokens.side_effect = first_two_held
        screen._history = [
            {"role": "user" if i % 2 == 0 else "assistant", "content": f"m{i} " + "x" * 300}
            for i in range(16)
        ]
        generation = screen._conversation_generation
        trim = threading.Thread(target=screen._compact_history, args=(None, generation))
        trim.start()
        assert await wait_until(pilot, entered[0].is_set)
        early = threading.Thread(target=screen._count_context_usage, args=(generation,))
        early.start()
        assert await wait_until(pilot, entered[1].is_set)
        gates[0].set()
        assert await wait_until(pilot, lambda: not trim.is_alive())
        gates[1].set()
        assert await wait_until(pilot, lambda: not early.is_alive())
        assert len(screen._history) < 16, "the trim dropped nothing; the test proves nothing"
        screen._refresh_context_usage()
        assert chip.usage == pytest.approx(_doubled(screen._history))

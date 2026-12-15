"""Proposed tests for the fix round of #2294: the chat screen prune defers to the engine count.

The fix lane moves these into tests/test_chat_embedder_adopt.py and tests/test_compaction.py.
Every test here runs the real prune: none replaces ChatScreen._compact_history.
"""

from __future__ import annotations

from collections.abc import Callable
from unittest.mock import MagicMock, patch

from lilbee.cli.tui.screens.chat import ChatScreen, _Turn
from lilbee.core.config import cfg
from lilbee.retrieval.query.compaction import overflow
from tests.test_chat_embedder_adopt import TestStreamResponseDispatch

WINDOW = 4096
SHARE = WINDOW // 2
KANJI_PER_TURN = 100
# Each turn is 100 tokens by the count below, 300 by the bytes bound and 25 by characters / 4.
FIT_BY_COUNT = 20
FIT_BY_BOUND = 6
QUESTION = {"role": "user", "content": "q"}


def _kanji_count(text: str) -> int:
    """One token per kanji; digits, spaces and line breaks cost nothing."""
    return text.count("京")


def _turns(total: int = 40) -> list[dict[str, str]]:
    return [
        {"role": "user" if i % 2 == 0 else "assistant", "content": f"{i} " + "京" * KANJI_PER_TURN}
        for i in range(total)
    ]


def _send(
    monkeypatch, turns: list[dict[str, str]], count: Callable[[str], int | None]
) -> tuple[ChatScreen, MagicMock]:
    """Run the real stream body, prune included, up to the ask."""
    monkeypatch.setattr(cfg, "chat_n_ctx_target", WINDOW)
    monkeypatch.setattr(cfg, "chat_compaction", False)
    screen = TestStreamResponseDispatch()._screen()
    screen._conversation_generation = 0
    screen._on_history_trimmed = MagicMock()  # type: ignore[method-assign]
    screen._history = [*turns, QUESTION]
    services = MagicMock()
    services.provider.count_chat_text_tokens.side_effect = count
    services.searcher.ask_stream.side_effect = RuntimeError("stop")
    with (
        patch("lilbee.cli.tui.screens.chat.get_services", return_value=services),
        patch(
            "lilbee.cli.tui.screens.chat.call_from_thread",
            side_effect=lambda _node, fn, *a, **k: fn(*a, **k),
        ),
    ):
        screen._do_stream_response(_Turn("q", MagicMock(), 0, None, "both"), None)
    return screen, services


def test_the_chat_screen_sends_every_cjk_turn_the_engine_count_fits(monkeypatch) -> None:
    turns = _turns()
    _screen, services = _send(monkeypatch, turns, _kanji_count)
    sent = services.searcher.ask_stream.call_args.kwargs["history"]
    assert len(sent) == FIT_BY_COUNT
    assert sent == turns[-FIT_BY_COUNT:]


def test_the_chat_screen_prune_leaves_exactly_the_turns_it_sends(monkeypatch) -> None:
    turns = _turns()
    screen, services = _send(monkeypatch, turns, _kanji_count)
    sent = services.searcher.ask_stream.call_args.kwargs["history"]
    assert screen._history == [*sent, QUESTION]
    assert len(screen._history) == FIT_BY_COUNT + 1
    screen._on_history_trimmed.assert_called_once_with(len(turns) - FIT_BY_COUNT)


def test_the_chat_screen_prune_keeps_the_bound_fit_with_no_engine_count(monkeypatch) -> None:
    turns = _turns()
    screen, services = _send(monkeypatch, turns, lambda text: None)
    sent = services.searcher.ask_stream.call_args.kwargs["history"]
    assert sent == turns[-FIT_BY_BOUND:]
    assert screen._history == [*sent, QUESTION]


def test_overflow_drops_only_the_turns_the_engine_count_does_not_fit() -> None:
    turns = _turns()
    dropped = overflow(turns, max_tokens=SHARE, count=_kanji_count)
    assert dropped == turns[: len(turns) - FIT_BY_COUNT]


def test_overflow_with_no_count_drops_by_the_bound() -> None:
    turns = _turns()
    dropped = overflow(turns, max_tokens=SHARE, count=None)
    assert dropped == turns[: len(turns) - FIT_BY_BOUND]

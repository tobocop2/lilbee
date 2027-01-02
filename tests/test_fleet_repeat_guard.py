"""A run of identical lines ends a vision OCR stream."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from lilbee.providers.base import ChatResult, FinishReason
from lilbee.providers.cut_pages import collect_cut_pages
from lilbee.providers.fleet import provider as prov_mod
from lilbee.providers.fleet.client import LlamaServerClient
from lilbee.providers.fleet.engines import LLAMA
from lilbee.providers.fleet.repeat_guard import RepeatedLineGuard
from lilbee.providers.roles import WorkerRole

ROW = "| | | | |"
MESSAGES = [{"role": "user", "content": "ocr"}]


def _guard() -> RepeatedLineGuard:
    return RepeatedLineGuard(run_length=8, short_run_length=50, short_line_chars=8)


def _run(lines: list[str], *, piece: int = 7) -> tuple[bool, int | None]:
    """Feed *lines* in pieces of *piece* characters; the verdict and the cut."""
    guard = _guard()
    text = "".join(line + "\n" for line in lines)
    fired = False
    for i in range(0, len(text), piece):
        if guard.feed(text[i : i + piece]):
            fired = True
            break
    return fired, guard.cut_at


def test_eight_identical_lines_fire_and_cut_before_the_eighth() -> None:
    fired, cut = _run(["header"] + [ROW] * 8)
    assert fired
    assert cut == len("header\n") + len(ROW + "\n") * 7


def test_seven_identical_lines_do_not_fire() -> None:
    assert _run(["header"] + [ROW] * 7 + ["footer"]) == (False, None)


def test_similar_but_not_identical_rows_do_not_fire() -> None:
    rows = [f"| row {i:03d} | present | 08:00 |" for i in range(200)]
    assert _run(rows) == (False, None)


@pytest.mark.parametrize("line", ["|", "0", "1234567", "   1234567   "])
def test_a_short_line_fires_at_the_fiftieth(line: str) -> None:
    assert _run([line] * 49 + ["end"]) == (False, None)
    fired, cut = _run([line] * 50)
    assert fired
    assert cut == len(line + "\n") * 49


def test_a_line_of_eight_characters_fires_at_the_eighth() -> None:
    fired, cut = _run(["12345678"] * 8)
    assert fired
    assert cut == len("12345678\n") * 7


def test_blank_lines_are_never_a_run() -> None:
    assert _run(["", "   "] * 50) == (False, None)


def test_a_different_line_or_a_blank_line_resets_the_run() -> None:
    assert _run([ROW] * 7 + ["other line here"] + [ROW] * 7) == (False, None)
    assert _run([ROW] * 7 + [""] + [ROW] * 7) == (False, None)
    assert _run([ROW] * 7 + ["  "] + [ROW] * 7) == (False, None)


def test_a_short_line_ends_a_run_of_long_lines() -> None:
    assert _run([ROW] * 7 + ["0"] + [ROW] * 7) == (False, None)


def test_a_vision_call_records_the_page_it_cuts() -> None:
    cut: list[str] = []
    with collect_cut_pages(cut):
        text = prov_mod._vision_call(_client(["head\n"] + [ROW + "\n"] * 20), MESSAGES, None)
        prov_mod._vision_call(_client(["whole\n"], "stop"), MESSAGES, None)
    assert cut == [text]
    prov_mod._vision_call(_client([ROW + "\n"] * 20), MESSAGES, None)
    assert cut == [text]


def test_lines_compare_after_stripping() -> None:
    fired, _ = _run([ROW, "  " + ROW + "  "] * 4)
    assert fired


def _stream(text_pieces: list[str], finish: str) -> httpx.Response:
    frames = [
        "data: " + json.dumps({"choices": [{"delta": {"content": piece}}]}) + "\n\n"
        for piece in text_pieces
    ]
    last = json.dumps({"choices": [{"delta": {}, "finish_reason": finish}]})
    done = f"data: {last}\n\ndata: [DONE]\n\n"
    return httpx.Response(200, text="".join(frames) + done)


def _client(pieces: list[str], finish: str = "length") -> LlamaServerClient:
    def handler(request: httpx.Request) -> httpx.Response:
        return _stream(pieces, finish)

    http = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://gpu0")
    client = LlamaServerClient(
        "http://gpu0",
        "test-model",
        http=http,
        async_transport=httpx.MockTransport(handler),
        profile=LLAMA.request_profile(WorkerRole.VISION),
    )
    client._needs_alternation = False
    return client


def test_the_client_ends_a_looping_stream_and_keeps_the_text_before_the_run() -> None:
    pieces = ["| a | b |\n"] + [ROW + "\n"] * 30
    result = _client(pieces).chat_abortable(MESSAGES, repeat_guard=_guard())
    assert result.finish_reason is FinishReason.STOP
    assert result.text == "| a | b |\n" + (ROW + "\n") * 7


def test_a_cut_looping_stream_returns_no_tool_calls() -> None:
    pieces = ["| a | b |\n"] + [ROW + "\n"] * 30
    result = _client(pieces).chat_abortable(MESSAGES, repeat_guard=_guard())
    assert result == ChatResult(
        text="| a | b |\n" + (ROW + "\n") * 7, tool_calls=(), finish_reason=FinishReason.STOP
    )


def test_the_client_without_a_guard_keeps_the_whole_looping_stream() -> None:
    pieces = [ROW + "\n"] * 30
    result = _client(pieces).chat_abortable(MESSAGES)
    assert result.text == (ROW + "\n") * 30
    assert result.finish_reason is FinishReason.LENGTH


def test_a_vision_call_cuts_a_page_that_loops_one_row() -> None:
    pieces = ["| a | b |\n"] + [ROW + "\n"] * 400
    text = prov_mod._vision_call(_client(pieces), MESSAGES, None)
    assert text == "| a | b |\n" + (ROW + "\n") * 7


def test_a_vision_call_keeps_a_page_with_seven_copies() -> None:
    pieces = [ROW + "\n"] * 7 + ["end\n"]
    text = prov_mod._vision_call(_client(pieces, "stop"), MESSAGES, None)
    assert text == (ROW + "\n") * 7 + "end\n"


@pytest.mark.parametrize("line", ["|", "| | |", "1234567"])
def test_a_vision_call_cuts_looping_short_lines_at_the_fiftieth(line: str) -> None:
    pieces = ["head\n"] + [line + "\n"] * 400
    text = prov_mod._vision_call(_client(pieces), MESSAGES, None)
    assert text == "head\n" + (line + "\n") * 49


@pytest.mark.parametrize("copies", [8, 49])
def test_a_vision_call_keeps_a_column_of_short_values(copies: int) -> None:
    pieces = ["0\n"] * copies + ["end\n"]
    text = prov_mod._vision_call(_client(pieces, "stop"), MESSAGES, None)
    assert text == "0\n" * copies + "end\n"


def test_a_vision_call_cuts_looping_lines_of_eight_characters() -> None:
    line = "12345678"
    assert len(line) == 8
    pieces = ["head\n"] + [line + "\n"] * 400
    text = prov_mod._vision_call(_client(pieces), MESSAGES, None)
    assert text == "head\n" + (line + "\n") * 7


def test_the_guard_uses_the_lengths_it_is_given() -> None:
    guard = RepeatedLineGuard(run_length=2, short_run_length=3, short_line_chars=3)
    assert guard.cut_at is None
    assert not guard.feed("abc\n")
    assert guard.feed("abc\n")
    assert guard.cut_at == len("abc\n")
    short = RepeatedLineGuard(run_length=2, short_run_length=3, short_line_chars=3)
    assert not short.feed("ab\nab\n")
    assert short.feed("ab\n")


def test_a_run_from_the_first_line_cuts_at_the_start_of_the_text() -> None:
    fired, cut = _run([ROW] * 8)
    assert fired
    assert cut == len(ROW + "\n") * 7


def test_a_run_of_one_line_cuts_at_the_start_of_the_text() -> None:
    guard = RepeatedLineGuard(run_length=1, short_run_length=1, short_line_chars=3)
    assert guard.feed("abc\n")
    assert guard.cut_at == 0


def test_a_run_after_a_short_line_cuts_at_the_start_of_its_last_line() -> None:
    fired, cut = _run(["x"] + [ROW] * 8)
    assert fired
    assert cut == len("x\n") + len(ROW + "\n") * 7


def _recorded_replies() -> dict[str, str]:
    path = Path(__file__).parent / "fixtures" / "ocr_replies_2052.json"
    replies: dict[str, str] = json.loads(path.read_text(encoding="utf-8"))
    assert len(replies) == 10
    return replies


def test_recorded_replies_of_repeating_pages_are_never_cut() -> None:
    replies = _recorded_replies()
    kept = {name: text for name, text in replies.items() if name != "blank_ruled_notes"}
    assert len(kept) == 9
    for name, text in kept.items():
        guard = _guard()
        assert not any(guard.feed(text[i : i + 5]) for i in range(0, len(text), 5)), name


def test_the_recorded_blank_ruled_page_is_cut_after_its_first_rows() -> None:
    text = _recorded_replies()["blank_ruled_notes"]
    guard = _guard()
    fired = any(guard.feed(text[i : i + 5]) for i in range(0, len(text), 5))
    assert fired
    assert guard.cut_at == 171
    assert len(text) == 7517

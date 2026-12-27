"""An error event inside a chat stream ends the turn with an error."""

from __future__ import annotations

import pytest
from typer.testing import CliRunner

from lilbee.app.services import build_services, set_services
from lilbee.cli import app
from lilbee.core.config import cfg
from lilbee.providers.base import ProviderError, ProviderErrorKind
from lilbee.providers.fleet.client import PromptTooLongError, _stream_error
from tests._chat_turn_rig import SURFACES, OneEngineProvider, chat_client, engine, stream_frame
from tests.test_added_server_chat import _add_server, _turn
from tests.test_chat_turn_message import _READERS, _SHOWS_ERROR

_WORD = stream_frame({"content": "Bed"})
# A stream that ends this way counts as complete for a reader that skips the event.
_DONE = "data: [DONE]\n\n"
_BODY = '{"code": 500, "message": "out of seeds", "type": "server_error"}'
_EVENTS = {
    "error line": f"error: {_BODY}\n\n",
    "data object": f'data: {{"error": {_BODY}}}\n\n',
    "bare object": '{"error": "out of "seeds""}\n\n',
    "error text": 'data: {"error": "out of seeds"}\n\n',
    "plain error line": "error: out of seeds\n\n",
}


@pytest.mark.parametrize("read", _READERS)
@pytest.mark.parametrize("event", _EVENTS.values(), ids=_EVENTS)
@pytest.mark.parametrize("words", [(), (_WORD,)], ids=["no word", "one word"])
def test_every_reader_raises_on_an_error_event(read, event: str, words: tuple[str, ...]) -> None:
    with engine(*words, event) as url, pytest.raises(ProviderError, match="seeds") as caught:
        read(chat_client(url))

    assert caught.value.public_message is not None
    assert "seeds" not in caught.value.public_message


def test_the_text_before_an_error_event_reaches_the_caller() -> None:
    shown: list[str] = []
    with engine(_WORD, _EVENTS["data object"]) as url, pytest.raises(ProviderError):
        shown.extend(chat_client(url).chat([{"role": "user", "content": "Q"}], stream=True))

    assert shown == ["Bed"]


@pytest.mark.parametrize(
    ("body", "kind"),
    [
        ('{"code": 429, "message": "slow down"}', ProviderErrorKind.RATE_LIMIT),
        ('{"status_code": 503, "message": "busy"}', ProviderErrorKind.SERVER),
        (
            '{"type": "exceed_context_size_error", "message": "."}',
            ProviderErrorKind.CONTEXT_OVERFLOW,
        ),
    ],
)
@pytest.mark.parametrize("read", _READERS)
def test_an_error_event_keeps_the_kind_it_names(read, body: str, kind: ProviderErrorKind) -> None:
    with engine(f"error: {body}\n\n") as url, pytest.raises(ProviderError) as caught:
        read(chat_client(url))

    assert caught.value.kind is kind


@pytest.mark.parametrize("read", _READERS)
def test_an_overflow_in_an_event_counts_the_prompt(read) -> None:
    body = '{"type": "exceed_context_size_error", "n_prompt_tokens": 60009}'
    with engine(f"error: {body}\n\n") as url, pytest.raises(PromptTooLongError) as caught:
        read(chat_client(url))

    assert caught.value.prompt_tokens == 60009


@pytest.mark.parametrize("read", _READERS)
@pytest.mark.parametrize(
    "line",
    ['data: {"error": null}', 'data: {"note": "error"}', 'data: {"error": "cut'],
)
def test_a_line_that_is_no_error_event_is_not_one(read, line: str) -> None:
    with engine(_WORD, f"{line}\n\n", "data: [DONE]\n\n") as url:
        assert read(chat_client(url)) == "Bed"


@pytest.mark.parametrize("surface", [s for s in SURFACES if s.endswith("-stream")] + ["tui", "acp"])
@pytest.mark.parametrize("event", _EVENTS.values(), ids=_EVENTS)
async def test_a_turn_with_an_error_event_is_not_an_empty_answer(
    turn_env,
    surface: str,
    event: str,
) -> None:
    with engine(event, _DONE) as url:
        set_services(build_services(cfg, provider=OneEngineProvider(url)))
        shown = await _turn(surface)

    assert _SHOWS_ERROR.search(shown), shown


@pytest.mark.parametrize("surface", [s for s in SURFACES if s.endswith("-stream")] + ["tui", "acp"])
@pytest.mark.parametrize(
    "frames", [(_EVENTS["error line"], _DONE), (_DONE,)], ids=["error line", "nothing"]
)
async def test_an_added_server_stream_with_no_answer_is_an_error(
    server_env,
    surface: str,
    frames: tuple[str, ...],
) -> None:
    with engine(*frames, listed=("garden",)) as url:
        _add_server(url)
        set_services(build_services(cfg))
        shown = await _turn(surface)

    assert _SHOWS_ERROR.search(shown), shown


@pytest.mark.parametrize("event", _EVENTS.values(), ids=_EVENTS)
def test_ask_with_an_error_event_fails(turn_env, monkeypatch, event: str) -> None:
    # A chat-only library, which the one-shot command refuses before it asks.
    searcher = "lilbee.retrieval.query.searcher.Searcher.search_unavailable"
    monkeypatch.setattr(searcher, lambda _self: False)
    with engine(event, _DONE) as url:
        set_services(build_services(cfg, provider=OneEngineProvider(url)))
        result = CliRunner().invoke(app, ["ask", "Where are the seedlings?"])

    assert result.exit_code == 1, result.output
    assert _SHOWS_ERROR.search(result.output), result.output


@pytest.mark.parametrize(
    ("line", "status", "message"),
    [
        (f'data: {{"error": {_BODY}}}', 500, "out of seeds"),
        (f"error: {_BODY}", 500, "out of seeds"),
        ('data: {"error": {"code": "500", "message": "out of seeds"}}', None, "out of seeds"),
    ],
)
def test_an_error_event_reads_its_status_and_its_message(
    line: str, status: int | None, message: str
) -> None:
    event = _stream_error(line)

    assert event is not None
    assert (event.status, event.message) == (status, message)


@pytest.mark.parametrize("read", _READERS)
def test_an_event_with_the_overflow_status_of_the_engine_is_an_overflow(read) -> None:
    body = '{"code": 400, "type": "exceed_context_size_error"}'
    with engine(f"error: {body}\n\n") as url, pytest.raises(PromptTooLongError):
        read(chat_client(url))

"""An error event inside a chat stream ends the turn with an error."""

from __future__ import annotations

import pytest

from lilbee.app.services import build_services, set_services
from lilbee.core.config import cfg
from lilbee.providers.base import ProviderError, ProviderErrorKind
from lilbee.providers.fleet.client import PromptTooLongError
from tests._chat_turn_rig import SURFACES, OneEngineProvider, chat_client, engine, stream_frame
from tests.test_added_server_chat import _turn, server_env  # noqa: F401  (fixture)
from tests.test_added_server_chat import _add_server
from tests.test_chat_turn_message import _READERS, _SHOWS_ERROR, turn_env  # noqa: F401

_WORD = stream_frame({"content": "Bed"})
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


def test_the_text_before_an_error_event_reaches_the_caller() -> None:
    shown: list[str] = []
    with engine(_WORD, _EVENTS["data object"]) as url:
        with pytest.raises(ProviderError):
            shown.extend(chat_client(url).chat([{"role": "user", "content": "Q"}], stream=True))

    assert shown == ["Bed"]


@pytest.mark.parametrize(
    ("body", "kind"),
    [
        ('{"code": 429, "message": "slow down"}', ProviderErrorKind.RATE_LIMIT),
        ('{"status_code": 503, "message": "busy"}', ProviderErrorKind.SERVER),
        ('{"type": "exceed_context_size_error", "message": "."}', ProviderErrorKind.CONTEXT_OVERFLOW),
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
    ['data: {"error": null}', 'data: {"note": "error"}'],
)
def test_a_line_that_is_no_error_event_is_not_one(read, line: str) -> None:
    with engine(_WORD, f"{line}\n\n", "data: [DONE]\n\n") as url:
        assert read(chat_client(url)) == "Bed"


@pytest.mark.parametrize("surface", [s for s in SURFACES if s.endswith("-stream")] + ["tui", "acp"])
@pytest.mark.parametrize("event", _EVENTS.values(), ids=_EVENTS)
async def test_a_turn_with_an_error_event_is_not_an_empty_answer(
    turn_env, surface: str, event: str  # noqa: F811
) -> None:
    with engine(event) as url:
        set_services(build_services(cfg, provider=OneEngineProvider(url)))
        shown = await _turn(surface)

    assert _SHOWS_ERROR.search(shown), shown


@pytest.mark.parametrize("surface", [s for s in SURFACES if s.endswith("-stream")] + ["tui", "acp"])
async def test_an_added_server_that_writes_an_error_line_is_an_error(
    server_env, surface: str  # noqa: F811
) -> None:
    with engine(_EVENTS["error line"], listed=("garden",)) as url:
        _add_server(url)
        set_services(build_services(cfg))
        shown = await _turn(surface)

    assert _SHOWS_ERROR.search(shown), shown

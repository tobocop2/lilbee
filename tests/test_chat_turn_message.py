"""A chat turn ends with the right message: a dead engine, a refusal and a shortened chat."""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

import httpx
import pytest

from lilbee.app.services import build_services, set_services
from lilbee.core.config import cfg
from lilbee.providers.base import ProviderError, ProviderErrorKind
from lilbee.providers.fleet.client import (
    LlamaServerClient,
    PromptTooLongError,
    StreamInterruptedError,
)
from lilbee.providers.fleet.engines import LLAMA
from lilbee.providers.fleet.engines.base import EngineAdapter
from lilbee.providers.fleet.engines.lemonade import LEMONADE
from lilbee.providers.fleet.engines.openvino import OPENVINO
from lilbee.providers.roles import WorkerRole
from lilbee.providers.windowing import fit_chat_window, shorter_window
from tests._chat_turn_rig import (
    MODEL,
    SURFACES,
    OneEngineProvider,
    chat_client,
    engine,
    stream_frame,
)

_SHOWS_ERROR = re.compile("error|stopped|disconnected|not responding", re.IGNORECASE)
_MESSAGES = [{"role": "user", "content": "Where are the seedlings?"}]
_NO_ANSWER = "stopped before it answered"


@pytest.fixture
def turn_env(tmp_path, monkeypatch):
    """A chat-only library whose routes know the served model."""
    from lilbee.app import placement
    from lilbee.server import auth

    cfg.data_dir = tmp_path / "data"
    cfg.documents_dir = tmp_path / "documents"
    cfg.chat_mode = "chat"
    cfg.chat_model = MODEL
    cfg.sessions_enabled = False
    cfg.memory_enabled = False
    # A request waits for the library to open; a busy host passes the server's own limit.
    monkeypatch.setattr("lilbee.server.app._UPGRADE_WAIT_SECONDS", 120.0)
    monkeypatch.setattr(placement, "chat_engine_ready", lambda: True)
    monkeypatch.setattr("lilbee.mcp_server._ask_refusal", lambda: None)
    for module in (
        "chat_dispatch.dispatch",
        "chat_completions_api.routes",
        "anthropic_api.routes",
    ):
        monkeypatch.setattr(f"lilbee.server.{module}.preflight_chat_request", lambda _req: "m")
    monkeypatch.setattr("lilbee.server.handlers.rag._chat_warming_events", lambda: [])
    # The model of a request is the served one, so no request switches it.
    monkeypatch.setattr(OneEngineProvider, "_switch_chat_model", lambda *_args: None)
    monkeypatch.setattr(OneEngineProvider, "_chat_serves", lambda *_args: True)
    monkeypatch.setattr(auth.session_manager, "token", "t" * 43)
    yield
    set_services(None)


@pytest.mark.parametrize("surface", SURFACES)
async def test_an_engine_that_dies_before_the_first_word_is_an_error(
    turn_env, surface: str
) -> None:
    with engine() as url:
        set_services(build_services(cfg, provider=OneEngineProvider(url)))
        turn = SURFACES[surface]()
        async with turn.ready():
            await turn.start("Where are the seedlings?")
            shown = await turn.answer()

    assert _SHOWS_ERROR.search(shown), shown


def _whole_stream(client: LlamaServerClient) -> str:
    return "".join(client.chat(_MESSAGES, stream=True))


def _item_stream(client: LlamaServerClient) -> str:
    return "".join(i for i in client.chat_stream_items(_MESSAGES) if isinstance(i, str))


def _abortable(client: LlamaServerClient) -> str:
    return client.chat_abortable(_MESSAGES, deadline_s=30.0).text


_READERS: list[Callable[[LlamaServerClient], str]] = [_whole_stream, _item_stream, _abortable]
_WORD = stream_frame({"content": "Bed"})
_DONE = "data: [DONE]\n\n"


@pytest.mark.parametrize("read", _READERS)
@pytest.mark.parametrize("frames", [(), (stream_frame({}),)], ids=["no frame", "no word"])
def test_a_stream_that_ends_before_the_first_word_is_an_error(
    read: Callable[[LlamaServerClient], str], frames: tuple[str, ...]
) -> None:
    with engine(*frames) as url, pytest.raises(ProviderError, match=_NO_ANSWER) as caught:
        read(chat_client(url))

    assert caught.value.kind is ProviderErrorKind.SERVER


@pytest.mark.parametrize("read", _READERS)
def test_a_stream_that_ends_after_a_word_is_cut(read: Callable[[LlamaServerClient], str]) -> None:
    with engine(_WORD) as url, pytest.raises(StreamInterruptedError):
        read(chat_client(url))


@pytest.mark.parametrize("read", _READERS)
@pytest.mark.parametrize(
    "end", [_DONE, stream_frame({}, "stop")], ids=["done line", "finish reason"]
)
@pytest.mark.parametrize("words", [(), (_WORD,)], ids=["empty answer", "one word"])
def test_a_stream_that_says_it_ended_is_an_answer(
    read: Callable[[LlamaServerClient], str], words: tuple[str, ...], end: str
) -> None:
    with engine(*words, end) as url:
        answer = read(chat_client(url))

    assert answer == ("Bed" if words else "")


def _refusal(status: int, body: dict[str, Any]) -> ProviderError:
    http = httpx.Client(
        transport=httpx.MockTransport(lambda _request: httpx.Response(status, json=body)),
        base_url="http://chat0",
    )
    client = chat_client("http://chat0")
    client._http = http
    with pytest.raises(ProviderError) as caught:
        client.chat_result(_MESSAGES)
    return caught.value


@pytest.mark.parametrize(
    "message",
    [
        "The grammar sets a context size of zero.",
        "the field 'context size' is unknown",
        'the schema holds "type": "exceed_context_size_error"',
        "Prompt sequence length is greater than 10",
    ],
)
def test_a_refusal_of_another_type_is_not_a_long_prompt(message: str) -> None:
    error = {"code": 400, "message": message, "type": "invalid_request_error"}

    refusal = _refusal(400, {"error": error})

    assert refusal.kind is not ProviderErrorKind.CONTEXT_OVERFLOW
    assert message.split('"')[0] in str(refusal)


@pytest.mark.parametrize(
    "error",
    [
        pytest.param({"type": "exceed_context_size_error", "message": "."}, id="llama.cpp"),
        pytest.param(
            {
                "type": "invalid_request_error",
                "code": "context_length_exceeded",
                "message": "request exceeds the available context size",
                "details": {"response": {"error": {"n_prompt_tokens": 60009, "n_ctx": 4096}}},
            },
            id="lemonade",
        ),
    ],
)
def test_a_refusal_typed_as_a_long_prompt_is_one(error: dict[str, Any]) -> None:
    assert isinstance(_refusal(400, {"error": error}), PromptTooLongError)


@pytest.mark.parametrize("adapter", [LLAMA, LEMONADE, OPENVINO], ids=lambda a: type(a).__name__)
def test_an_engine_reads_the_type_or_code_of_an_overflow(adapter: EngineAdapter) -> None:
    pattern = adapter.request_profile(WorkerRole.CHAT).context_overflow

    assert pattern.search('{"type":"exceed_context_size_error"}')
    assert pattern.search('{"code": "context_length_exceeded"}')
    assert not pattern.search('{"message":"the context size is unknown"}')


def _agent_chat(steps: int) -> list[dict[str, Any]]:
    """An agent's chat: old turns, one question, then *steps* tool calls with their results."""
    call = {"id": "c", "type": "function", "function": {"name": "read", "arguments": "{}"}}
    past = [{"role": "user", "content": "Hello."}, {"role": "assistant", "content": "Hello."}]
    work = [
        message
        for _ in range(steps)
        for message in (
            {"role": "assistant", "content": "", "tool_calls": [call]},
            {"role": "tool", "tool_call_id": "c", "content": "a row of the garden log " * 40},
        )
    ]
    return [*past, {"role": "user", "content": "Which bed is dry?"}, *work]


@pytest.mark.parametrize("steps", [1, 4, 13, 40])
@pytest.mark.parametrize("counted", [True, False])
def test_a_shortened_chat_keeps_the_last_question(steps: int, counted: bool) -> None:
    chat = _agent_chat(steps)
    count = (lambda kept: sum(len(str(m)) // 4 for m in kept)) if counted else None

    fitted = fit_chat_window(chat, None, 1500, count)

    contents = [m["content"] for m in fitted.messages]
    assert contents.count("Which bed is dry?") == 1
    assert fitted.dropped == len(chat) - len(fitted.messages)


def test_a_refused_chat_keeps_the_last_question_when_cut() -> None:
    kept = shorter_window(_agent_chat(13), None, 1000, 4000)

    assert kept is not None
    assert "Which bed is dry?" in [m["content"] for m in kept]


def test_a_refused_chat_with_only_the_question_to_drop_is_not_sent_again() -> None:
    chat = _agent_chat(1)[2:]

    assert shorter_window(chat, None, 10, 4000) is None


def test_a_chat_with_no_question_keeps_the_newest_turns() -> None:
    chat = [{"role": "assistant", "content": "a row " * 400}, {"role": "assistant", "content": "B"}]

    fitted = fit_chat_window(chat, None, 100, None)

    assert [m["content"] for m in fitted.messages] == ["B"]
    assert fitted.dropped == 1

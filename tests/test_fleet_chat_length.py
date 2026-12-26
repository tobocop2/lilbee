"""A chat turn against a stub engine that counts, refuses and answers like llama-server."""

from __future__ import annotations

import base64
import json
import random
import threading
from collections.abc import Callable
from enum import StrEnum
from typing import Any

import httpx
import pytest

from lilbee.core.config import cfg
from lilbee.providers.base import (
    CountUnavailableError,
    ProviderError,
    ProviderErrorKind,
    StreamFinish,
    prompt_token_budget,
)
from lilbee.providers.fleet import count_gate as count_gate_mod
from lilbee.providers.fleet.client import LlamaServerClient
from lilbee.providers.fleet.count_gate import ChatCountGate
from lilbee.providers.fleet.engines import LLAMA
from lilbee.providers.fleet.provider import FleetProvider
from lilbee.providers.roles import WorkerRole
from lilbee.providers.windowing import estimated_count
from tests.test_fleet_provider import _provider_with_clients

_CTX = 4096
_OPTIONS = {"num_predict": 4}
_BUDGET = prompt_token_budget(_CTX, _OPTIONS["num_predict"])
_TOOL = {
    "type": "function",
    "function": {
        "name": "look_up",
        "description": "Look up a note.",
        "parameters": {"type": "object", "properties": {"q": {"type": "string"}}},
    },
}
# About a quarter of the window.
_BIG_FUNCTION = {**_TOOL["function"], "description": "look up a note " * 300}
_BIG_TOOL = {"type": "function", "function": _BIG_FUNCTION}
_COUNT_ROUTES = ("apply-template", "tokenize")
# The first send, three cuts by size and the smallest prompt.
_MOST_SENDS = 5
_WORDS = ("the", "gardener", "moved", "seedlings", "to", "a", "south", "bed", "twice")


class Counts(StrEnum):
    """How the stub engine answers a count request."""

    WORK = "work"
    HANG = "hang"
    REFUSE_CONNECTION = "refuse_connection"
    UNREADABLE = "unreadable"


def _tokens(text: str) -> int:
    """A stand-in tokenizer: prose is cheap, dense ASCII and Chinese are not."""
    prose = sum(c.islower() or c == " " for c in text)
    chinese = sum(ord(c) > 0x2FF for c in text)
    return int(prose * 0.24 + chinese + (len(text) - prose - chinese) * 0.8) + 1


class _Engine:
    """A chat engine with a 4096-token window, its count routes and its length refusal."""

    def __init__(self, *, names_the_count: bool = True) -> None:
        self.counts = Counts.WORK
        self.names_the_count = names_the_count
        self.asked: list[str] = []
        self.chats: list[list[dict[str, Any]]] = []
        # The status and the body that a route answers instead of its own reply.
        self.failures: dict[str, tuple[int, dict[str, Any]]] = {}
        self.stream_body: str | None = None

    def __call__(self, request: httpx.Request) -> httpx.Response:
        route = request.url.path.rsplit("/", 1)[-1]
        body = json.loads(request.content)
        if route in _COUNT_ROUTES:
            return self._count(route, body, request)
        self.chats.append(body["messages"])
        if "chat" in self.failures:
            return self._failure("chat")
        tokens = _tokens(_rendered(body))
        if tokens > _CTX:
            return self._too_long(tokens)
        return self._reply(bool(body.get("stream")))

    def _count(self, route: str, body: dict[str, Any], request: httpx.Request) -> httpx.Response:
        self.asked.append(route)
        if self.counts is Counts.HANG:
            raise httpx.ReadTimeout("hung", request=request)
        if self.counts is Counts.REFUSE_CONNECTION:
            raise httpx.ConnectError("refused", request=request)
        if self.counts is Counts.UNREADABLE:
            return httpx.Response(200, json={"other": 1})
        if route in self.failures:
            return self._failure(route)
        if route == "apply-template":
            return httpx.Response(200, json={"prompt": _rendered(body)})
        return httpx.Response(200, json={"tokens": [0] * _tokens(body["content"])})

    def _failure(self, route: str) -> httpx.Response:
        status, body = self.failures[route]
        return httpx.Response(status, json=body)

    def _too_long(self, tokens: int) -> httpx.Response:
        return httpx.Response(400, json=self.too_long_body(tokens))

    def too_long_body(self, tokens: int) -> dict[str, Any]:
        error: dict[str, Any] = {
            "code": 400,
            "message": "the request exceeds the available context size",
            "type": "exceed_context_size_error",
        }
        if self.names_the_count:
            error |= {"n_prompt_tokens": tokens, "n_ctx": _CTX}
        return {"error": error}

    def _reply(self, stream: bool) -> httpx.Response:
        if not stream:
            choice = {"message": {"content": "ok"}, "finish_reason": "stop"}
            return httpx.Response(200, json={"choices": [choice]})
        frames = self.stream_body or _sse(
            {"choices": [{"delta": {"content": "ok"}}]},
            {"choices": [{"delta": {}, "finish_reason": "stop"}]},
        )
        return httpx.Response(200, text=frames, headers={"content-type": "text/event-stream"})


def _sse(*frames: dict[str, Any]) -> str:
    return "".join(f"data: {json.dumps(frame)}\n\n" for frame in frames) + "data: [DONE]\n\n"


def _rendered(body: dict[str, Any]) -> str:
    turns = "".join(f"<|{m.get('role')}|>{m.get('content')}\n" for m in body["messages"])
    return turns + (json.dumps(body["tools"]) if body.get("tools") else "")


def _client(engine: Callable[[httpx.Request], httpx.Response], **kwargs: Any) -> LlamaServerClient:
    http = httpx.Client(
        transport=httpx.MockTransport(engine), base_url="http://chat0", timeout=600.0
    )
    client = LlamaServerClient(
        "http://chat0",
        "m",
        http=http,
        chat_ctx=_CTX,
        lift_reasoning=True,
        profile=LLAMA.request_profile(WorkerRole.CHAT),
        count_gate=ChatCountGate(lambda: True),
        **kwargs,
    )
    client._needs_alternation = False
    return client


def _fleet(engine: Callable[[httpx.Request], httpx.Response]) -> FleetProvider:
    provider = _provider_with_clients({WorkerRole.CHAT: [_client(engine)]})
    provider._chat_ctx = _CTX
    return provider


def _text(kind: str, chars: int, seed: int) -> str:
    rng = random.Random(seed)
    if kind == "english":
        return " ".join(rng.choices(_WORDS, k=chars))[:chars]
    if kind == "chinese":
        return "".join(rng.choices("的一是在不了有和人这中大为上个国我以要他", k=chars))
    if kind == "base64":
        return base64.b64encode(rng.randbytes(chars)).decode()[:chars]
    line = "    if x_{0}[{0}] != {{}}: y += f(x_{0}, k={0}); // {0:#x}\n"
    return "".join(line.format(rng.randrange(1000)) for _ in range(chars // 40 + 1))[:chars]


def _history(kind: str, turns: int, chars: int) -> list[dict[str, Any]]:
    roles = ("user", "assistant")
    past = [{"role": roles[i % 2], "content": _text(kind, chars, i)} for i in range(turns)]
    return [*past, {"role": "user", "content": "Say OK."}]


_CELLS = [
    pytest.param(kind, turns, chars, tools, id=f"{kind}-{turns + 1}-{label}")
    for kind, turns, chars in (
        ("english", 40, 700),
        ("english", 16, 500),
        ("chinese", 30, 300),
        ("chinese", 16, 300),
        ("base64", 30, 500),
        ("base64", 16, 500),
        ("code", 30, 600),
        ("code", 16, 600),
    )
    for label, tools in (("plain", None), ("tools", [_TOOL]))
]
_UNCOUNTED_IDS = {"english-17-plain", "base64-17-plain", "code-17-plain"}


def _chat(provider: FleetProvider, messages: list[dict[str, Any]], tools: Any, call: str) -> str:
    """Run one turn through *call* and return the answer's text."""
    if call == "stream":
        items = list(provider.chat(messages, stream=True, options=dict(_OPTIONS), tools=tools))
        return "".join(item for item in items if isinstance(item, str))
    if call == "tools":
        reply = provider.chat_with_tools(messages, tools=tools or [_TOOL], options=dict(_OPTIONS))
        return reply.content or ""
    return provider.chat(messages, options=dict(_OPTIONS), tools=tools).text


@pytest.mark.parametrize("call", ["plain", "stream", "tools"])
@pytest.mark.parametrize("names_the_count", [True, False])
@pytest.mark.parametrize(("kind", "turns", "chars", "tools"), _CELLS)
def test_a_turn_whose_count_hangs_is_answered(
    kind: str, turns: int, chars: int, tools: Any, names_the_count: bool, call: str
) -> None:
    engine = _Engine(names_the_count=names_the_count)
    engine.counts = Counts.HANG
    messages = _history(kind, turns, chars)

    assert _chat(_fleet(engine), messages, tools, call) == "ok"

    sent = engine.chats[-1]
    assert sent == messages[-len(sent) :]
    assert len(engine.asked) == 1
    assert len(engine.chats) <= _MOST_SENDS
    sizes = [len(chat) for chat in engine.chats]
    assert sizes == sorted(set(sizes), reverse=True)


# Without tools, the bytes bound sends a short prompt of ASCII text uncounted.
_COUNTED_CELLS = [cell for cell in _CELLS if cell.id not in _UNCOUNTED_IDS]


@pytest.mark.parametrize(("kind", "turns", "chars", "tools"), _COUNTED_CELLS)
def test_a_counted_turn_fits_the_budget_and_is_sent_once(
    kind: str, turns: int, chars: int, tools: Any
) -> None:
    engine = _Engine()
    messages = _history(kind, turns, chars)

    assert _chat(_fleet(engine), messages, tools, "plain") == "ok"

    assert len(engine.chats) == 1
    assert _tokens(_rendered({"messages": engine.chats[0], "tools": tools})) <= _BUDGET


@pytest.mark.parametrize(("kind", "chars"), [("english", 700), ("chinese", 300)])
def test_a_counted_tool_turn_keeps_the_most_turns_that_fit(kind: str, chars: int) -> None:
    engine = _Engine()
    messages = _history(kind, 40, chars)

    _chat(_fleet(engine), messages, [_TOOL], "plain")

    kept = len(engine.chats[0])
    assert kept < len(messages)
    longer = {"messages": messages[-kept - 1 :], "tools": [_TOOL]}
    assert _tokens(_rendered(longer)) > _BUDGET


def test_the_estimate_leaves_room_for_the_tools() -> None:
    engine = _Engine()
    engine.counts = Counts.HANG

    _chat(_fleet(engine), _history("english", 40, 700), [_BIG_TOOL], "plain")

    assert len(engine.chats) == 1
    estimate = estimated_count([_BIG_TOOL])(engine.chats[0])
    assert _BUDGET * 0.9 < estimate <= _BUDGET


def test_one_cut_of_a_refused_prompt_leaves_room_for_the_tools() -> None:
    engine = _Engine()
    engine.counts = Counts.HANG

    _chat(_fleet(engine), _history("chinese", 30, 300), [_BIG_TOOL], "plain")

    assert len(engine.chats) == 2


def test_a_refused_prompt_is_cut_to_the_count_the_engine_names() -> None:
    engine = _Engine()
    engine.counts = Counts.HANG
    messages = _history("chinese", 30, 300)

    _chat(_fleet(engine), messages, None, "plain")

    assert len(engine.chats) == 2
    kept = engine.chats[1]
    assert _BUDGET * 0.8 < _tokens(_rendered({"messages": kept})) <= _BUDGET


@pytest.mark.parametrize("call", ["plain", "stream", "tools"])
def test_the_refusal_surfaces_when_the_smallest_prompt_is_too_long(call: str) -> None:
    engine = _Engine()
    engine.counts = Counts.HANG
    # Under the budget by the character estimate and twice the window by the engine's count.
    messages = [*_history("english", 6, 200)[:-1], {"role": "user", "content": "国" * 9000}]

    with pytest.raises(ProviderError) as excinfo:
        _chat(_fleet(engine), messages, None, call)

    assert excinfo.value.kind is ProviderErrorKind.CONTEXT_OVERFLOW
    assert engine.chats[-1] == messages[-1:]


def test_a_tool_turn_that_only_the_estimate_finds_too_long_is_sent() -> None:
    engine = _Engine()
    engine.counts = Counts.HANG
    # 13,500 characters are 4,500 tokens to the estimate and about 3,300 to the engine.
    messages = [{"role": "user", "content": _text("english", 13_500, 1)}]

    assert _chat(_fleet(engine), messages, [_TOOL], "plain") == "ok"

    assert engine.chats == [messages]


def test_an_engine_that_refuses_every_length_gets_a_limited_number_of_turns() -> None:
    engine = _Engine(names_the_count=False)
    engine.counts = Counts.HANG
    engine.failures["chat"] = (400, engine.too_long_body(9000))

    with pytest.raises(ProviderError, match="context window"):
        _chat(_fleet(engine), _history("chinese", 90, 100), None, "plain")

    # Cuts by half alone would take seven sends to reach one turn.
    assert len(engine.chats) == _MOST_SENDS
    assert len(engine.chats[-1]) == 1


@pytest.mark.parametrize("call", ["plain", "stream", "tools"])
@pytest.mark.parametrize("status", [400, 429, 500])
def test_a_refusal_for_another_reason_is_not_sent_again(status: int, call: str) -> None:
    engine = _Engine()
    engine.failures["chat"] = (status, {"error": {"message": "bad role"}})

    with pytest.raises(ProviderError) as excinfo:
        _chat(_fleet(engine), _history("english", 6, 200), None, call)

    assert excinfo.value.kind is not ProviderErrorKind.CONTEXT_OVERFLOW
    assert len(engine.chats) == 1


def test_no_turn_is_sent_again_after_its_first_word() -> None:
    engine = _Engine()
    engine.stream_body = _sse({"choices": [{"delta": {"content": "first"}}]}).replace(
        "data: [DONE]\n\n", ""
    )
    stream = _fleet(engine).chat(_history("english", 6, 200), stream=True)

    assert next(stream) == "first"
    with pytest.raises(ProviderError):
        list(stream)

    assert len(engine.chats) == 1


def test_a_length_refusal_with_no_known_window_surfaces() -> None:
    engine = _Engine()
    provider = _fleet(engine)
    provider._chat_ctx = None

    with pytest.raises(ProviderError) as excinfo:
        _chat(provider, _history("chinese", 30, 300), None, "plain")

    assert excinfo.value.kind is ProviderErrorKind.CONTEXT_OVERFLOW
    assert len(engine.chats) == 1


_GOOD = _history("english", 6, 200)
_BAD_BODY = {"error": {"code": 400, "message": "unsupported", "type": "invalid_request_error"}}


@pytest.mark.parametrize(
    "bad",
    [
        {"messages": [{"role": "assistant", "content": "a"}, {"role": "system", "content": "b"}]},
        {"messages": [{"role": "user", "content": [{"type": "input_audio"}]}]},
        {"messages": [{"content": "hi"}]},
        {"messages": [{"role": "user", "content": 7}]},
        {"messages": [{"role": "user", "content": [{"type": "video_url"}]}]},
        {"messages": _GOOD, "tools": [_TOOL], "tool_choice": "sometimes"},
        {"messages": _GOOD, "tools": [{"type": "nonsense"}]},
    ],
    ids=["late-system", "audio", "no-role", "number", "video", "tool-choice", "tool-type"],
)
@pytest.mark.parametrize("status", [400, 500])
def test_a_refused_request_leaves_the_next_long_turn_counted(
    bad: dict[str, Any], status: int
) -> None:
    engine = _Engine()
    provider = _fleet(engine)
    provider._clients[WorkerRole.CHAT][0]._accepts_inner_system = True
    engine.failures["apply-template"] = (status, _BAD_BODY)
    with pytest.raises(ProviderError, match="unsupported"):
        provider.count_chat_prompt_tokens(**bad)
    engine.failures.clear()
    engine.asked.clear()

    assert _chat(provider, _history("chinese", 30, 300), None, "plain") == "ok"

    assert engine.asked[:2] == ["apply-template", "tokenize"]
    assert len(engine.chats) == 1


@pytest.mark.parametrize("route", _COUNT_ROUTES)
@pytest.mark.parametrize("status", [429, 502])
def test_a_busy_engine_starts_no_pause(monkeypatch, status: int, route: str) -> None:
    monkeypatch.setattr("lilbee.providers.fleet.client._GATEWAY_BACKOFF_BASE_S", 0.0)
    engine = _Engine()
    provider = _fleet(engine)
    engine.failures[route] = (status, {"error": "busy"})
    with pytest.raises(ProviderError):
        provider.count_chat_prompt_tokens(_GOOD)
    engine.failures.clear()

    assert provider.count_chat_prompt_tokens(_GOOD) == _tokens(_rendered({"messages": _GOOD}))


@pytest.mark.parametrize(
    "count",
    [
        pytest.param(lambda c: c.count_chat_text_tokens("two words"), id="history"),
        pytest.param(lambda c: c.count_chat_prompt_tokens(_GOOD), id="prompt"),
    ],
)
def test_a_gateway_error_during_a_count_is_not_sent_again(
    count: Callable[[LlamaServerClient], int],
) -> None:
    engine = _Engine()
    sent: list[httpx.Request] = []
    replies = iter([httpx.Response(502, text="starting")])

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return next(replies, None) or engine(request)

    client = _client(handler)
    with pytest.raises(CountUnavailableError, match="starting"):
        count(client)

    assert len(sent) == 1
    assert count(client) == count(_client(engine))


def test_a_hung_count_stops_both_counts() -> None:
    engine = _Engine()
    client = _client(engine)
    engine.counts = Counts.HANG
    with pytest.raises(CountUnavailableError, match="gave no token count"):
        client.count_chat_text_tokens("two words")
    engine.counts = Counts.WORK
    engine.asked.clear()

    with pytest.raises(CountUnavailableError, match="a moment ago"):
        client.count_chat_text_tokens("two words")
    with pytest.raises(CountUnavailableError, match="a moment ago"):
        client.count_chat_prompt_tokens(_GOOD)

    assert engine.asked == []


def test_a_refused_connection_leaves_the_next_count_to_the_engine() -> None:
    engine = _Engine()
    client = _client(engine)
    engine.counts = Counts.REFUSE_CONNECTION
    with pytest.raises(CountUnavailableError, match="gave no token count"):
        client.count_chat_text_tokens("two words")
    engine.counts = Counts.WORK

    assert client.count_chat_text_tokens("two words") == _tokens("two words")


def test_an_unreadable_count_is_estimated_and_starts_no_pause() -> None:
    engine = _Engine()
    provider = _fleet(engine)
    engine.counts = Counts.UNREADABLE

    assert _chat(provider, _history("chinese", 30, 300), None, "plain") == "ok"

    engine.counts = Counts.WORK
    assert provider.count_chat_text_tokens("two words") == _tokens("two words")


def test_a_new_client_starts_with_no_pause() -> None:
    engine = _Engine()
    provider = _fleet(engine)
    engine.counts = Counts.HANG
    with pytest.raises(CountUnavailableError, match="gave no token count"):
        provider.count_chat_text_tokens("two words")
    engine.counts = Counts.WORK
    with pytest.raises(CountUnavailableError, match="a moment ago"):
        provider.count_chat_text_tokens("two words")

    provider._clients[WorkerRole.CHAT] = [_client(engine)]

    assert provider.count_chat_text_tokens("two words") == _tokens("two words")


def test_the_limit_covers_the_requests_of_one_count_together(monkeypatch) -> None:
    monkeypatch.setattr(count_gate_mod, "_CHAT_COUNT_LIMIT_S", 0.6)
    engine = _Engine()
    released = threading.Event()

    def handler(request: httpx.Request) -> httpx.Response:
        # Each request alone stays under the limit; the two of a count pass it.
        released.wait(0.4)
        return engine(request)

    client = _client(handler)
    with pytest.raises(CountUnavailableError, match="gave no token count"):
        client.count_chat_prompt_tokens(_GOOD)
    released.set()

    with pytest.raises(CountUnavailableError, match="a moment ago"):
        client.count_chat_text_tokens("two words")


@pytest.mark.parametrize("call", ["plain", "stream", "tools"])
def test_a_prompt_that_the_count_finds_too_long_names_the_model(monkeypatch, call: str) -> None:
    monkeypatch.setattr(cfg, "chat_model", "org/chat-GGUF/chat.gguf")
    engine = _Engine()

    with pytest.raises(ProviderError, match=r"budget for 'org/chat-GGUF/chat\.gguf'"):
        _chat(_fleet(engine), [{"role": "user", "content": "国" * 9000}], [_TOOL], call)

    assert engine.chats == []


@pytest.mark.parametrize("call", ["chat", "stream", "chat_with_tools"])
def test_the_count_gets_the_tool_choice_of_the_turn(call: str) -> None:
    engine = _Engine()
    rendered: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("apply-template"):
            rendered.append(json.loads(request.content))
        return engine(request)

    provider = _fleet(handler)
    if call == "stream":
        list(provider.chat(_GOOD, stream=True, tools=[_TOOL], tool_choice="required"))
    else:
        getattr(provider, call)(_GOOD, tools=[_TOOL], tool_choice="required")

    assert rendered
    assert {body.get("tool_choice") for body in rendered} == {"required"}


def test_a_streamed_answer_after_a_cut_ends_like_any_other() -> None:
    engine = _Engine()
    engine.counts = Counts.HANG
    provider = _fleet(engine)

    items = list(provider.chat(_history("code", 30, 600), stream=True, options=dict(_OPTIONS)))

    assert any(isinstance(item, StreamFinish) for item in items)
    assert provider._clients[WorkerRole.CHAT][0].in_flight == 0

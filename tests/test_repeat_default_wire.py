"""A default repeat penalty sits under the file's value and the request's."""

from __future__ import annotations

import json

import httpx
import pytest

from lilbee.providers.fleet.client import LlamaServerClient
from lilbee.providers.fleet.engines.llama import LLAMA
from lilbee.providers.fleet.engines.mistral import MISTRAL
from lilbee.providers.roles import WorkerRole

_MESSAGES = [{"role": "user", "content": "hi"}]
_TOOLS = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]
_ROUTES = ["chat_result", "chat_stream_items", "chat_tools", "chat"]


def _send(engine, route, options, *, default=1.1, file_sampling=None, with_defaults=None) -> dict:
    bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        if bodies[-1].get("stream"):
            frame = 'data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}\n\n'
            return httpx.Response(200, content=(frame + "data: [DONE]\n\n").encode())
        return httpx.Response(
            200, json={"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}
        )

    client = LlamaServerClient(
        "http://gpu0",
        "m",
        http=httpx.Client(transport=httpx.MockTransport(handler), base_url="http://gpu0"),
        profile=engine.request_profile(WorkerRole.CHAT),
        file_sampling=lambda: file_sampling or {},
        default_options=lambda: {} if default is None else {"repeat_penalty": default},
    )
    client._needs_alternation = False
    # None sends no flag at all, so the route's own default is what is under test.
    flag = {} if with_defaults is None else {"with_defaults": with_defaults}
    if route == "chat_result":
        client.chat_result(_MESSAGES, options=options, **flag)
    elif route == "chat_tools":
        client.chat_tools(_MESSAGES, tools=_TOOLS, options=options, **flag)
    elif route == "chat_stream_items":
        list(client.chat_stream_items(_MESSAGES, options=options, **flag))
    elif route == "_open_chat_stream":
        list(client._open_chat_stream(_MESSAGES, None, None, options, **flag))
    elif route == "_chat_payload":
        return client._chat_payload(_MESSAGES, None, None, options, stream=False, **flag)
    else:
        client.chat(_MESSAGES, options=options)
    return bodies[-1]


@pytest.mark.parametrize("route", _ROUTES[:3])
class TestTheDefaultOnTheUserRoutes:
    def test_it_is_sent_when_nothing_else_sets_a_penalty(self, route) -> None:
        assert _send(LLAMA, route, None)["repeat_penalty"] == 1.1

    def test_it_keeps_the_other_request_fields(self, route) -> None:
        body = _send(LLAMA, route, {"temperature": 0.2})
        assert (body["temperature"], body["repeat_penalty"]) == (0.2, 1.1)

    @pytest.mark.parametrize("value", [1.0, 1.3])
    def test_a_request_value_wins_even_when_it_is_the_engine_default(self, route, value) -> None:
        assert _send(LLAMA, route, {"repeat_penalty": value})["repeat_penalty"] == value

    def test_an_engine_that_renames_the_field_gets_the_default_under_its_name(self, route) -> None:
        body = _send(MISTRAL, route, None)
        assert body["repetition_penalty"] == 1.1
        assert "repeat_penalty" not in body

    def test_the_file_value_wins_over_the_default(self, route) -> None:
        body = _send(MISTRAL, route, None, file_sampling={"repeat_penalty": 1.37})
        assert body["repetition_penalty"] == 1.37

    def test_a_request_value_wins_over_the_file_and_the_default(self, route) -> None:
        body = _send(
            MISTRAL, route, {"repeat_penalty": 1.0}, file_sampling={"repeat_penalty": 1.37}
        )
        assert body["repetition_penalty"] == 1.0

    def test_a_client_with_no_default_sends_no_penalty(self, route) -> None:
        body = _send(LLAMA, route, {"temperature": 0.2}, default=None)
        assert "repeat_penalty" not in body

    def test_an_internal_call_sends_exactly_what_it_asked_for(self, route) -> None:
        body = _send(LLAMA, route, {"temperature": 0.2}, with_defaults=False)
        assert body["temperature"] == 0.2
        assert "repeat_penalty" not in body


def test_the_plain_chat_route_sends_no_default() -> None:
    assert "repeat_penalty" not in _send(LLAMA, "chat", {"temperature": 0.2})


class TestTheDefaultOfTheFlagItself:
    """No flag is sent: the route's own default decides whether the penalty goes out."""

    @pytest.mark.parametrize("route", ["chat_result", "chat_stream_items", "chat_tools"])
    def test_a_public_route_sends_the_default_when_it_is_not_told_otherwise(self, route) -> None:
        assert _send(LLAMA, route, None)["repeat_penalty"] == 1.1

    @pytest.mark.parametrize("route", ["_open_chat_stream", "_chat_payload"])
    def test_a_private_builder_sends_no_default_when_it_is_not_asked(self, route) -> None:
        assert "repeat_penalty" not in _send(LLAMA, route, {"temperature": 0.2})

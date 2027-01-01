"""The reasoning limit as the fleet client, the SDK provider and the routes apply it."""

import base64
import json
import logging
import struct
import threading
from unittest.mock import MagicMock

import httpx
import pytest

from lilbee.core.config import cfg
from lilbee.providers.base import NoAnswerError, ProviderError, ReasoningDelta
from lilbee.providers.engine_params import chat_options_to_kwargs
from lilbee.providers.fleet.adapters import ROLE_SPECS
from lilbee.providers.fleet.client import LlamaServerClient
from lilbee.providers.fleet.engines import llama, mlx, openvino
from lilbee.providers.model_ref import parse_model_ref, translate_options
from lilbee.providers.reasoning_limit import (
    BUDGET_MESSAGE,
    STOP_THINKING_PROMPT,
    stop_thinking_prompt,
)
from lilbee.providers.roles import WorkerRole
from lilbee.providers.sdk_backend import CompletionResult, StreamChunk
from lilbee.providers.sdk_llm_provider import SdkLLMProvider
from lilbee.server.anthropic_api.models import MessagesRequest
from lilbee.server.anthropic_api.translate import (
    messages_to_canonical_request,
    resolve_reasoning_mode,
)
from lilbee.server.chat_dispatch.dispatch import _provider_options

_MESSAGES = [{"role": "user", "content": "q"}]
_OFF = {"chat_template_kwargs": {"enable_thinking": False, "tone": 1}}
_ASK_AGAIN = {"role": "user", "content": STOP_THINKING_PROMPT}
_TOOLS = [{"type": "function", "function": {"name": "f"}}]
_PLAIN = r"gave no answer\. Use another model\.$"
_AT_LIMIT = "gave no answer .* set a higher max_reasoning_tokens"


@pytest.fixture(autouse=True)
def limit_settings():
    snapshot = cfg.model_copy()
    cfg.max_reasoning_tokens = None
    cfg.max_reasoning_seconds = 900
    yield
    cfg.max_reasoning_tokens = snapshot.max_reasoning_tokens
    cfg.max_reasoning_seconds = snapshot.max_reasoning_seconds


class _Engine:
    """The routes of a chat server, with a scripted reply to each chat request."""

    def __init__(self, *turns, prompt_tokens=500, count_status=200, field="reasoning_content"):
        self.turns = list(turns)
        self.prompt_tokens = prompt_tokens
        self.count_status = count_status
        self.field = field
        self.chats: list[dict] = []
        self.controls: list[dict] = []
        self.paths: list[str] = []
        self.controlled = threading.Event()

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content or b"{}")
        path = request.url.path
        if "messages" in body and not any(m.get("content") == "q" for m in body["messages"]):
            # The client's probe of the chat template, not a turn of the test.
            return httpx.Response(200, json={})
        self.paths.append(path)
        if path.endswith("/control"):
            self.controls.append(body)
            self.controlled.set()
            return httpx.Response(200, json={"success": True})
        if path.endswith("/apply-template"):
            return httpx.Response(self.count_status, json={"prompt": "p"})
        if path.endswith("/tokenize"):
            return httpx.Response(200, json={"tokens": [0] * self.prompt_tokens})
        self.chats.append(body)
        reasoning, answer = self.turns.pop(0)
        if not body.get("stream"):
            message = {self.field: "".join(reasoning), "content": answer}
            choice = {"message": message, "finish_reason": "stop"}
            return httpx.Response(200, json={"id": "cmpl-1", "choices": [choice]})
        return httpx.Response(200, content=self._sse(reasoning, answer))

    def _sse(self, reasoning, answer):
        for text in reasoning:
            yield self._line({self.field: text})
        if answer:
            yield self._line({"content": answer})
        yield self._line({}, finish="stop")
        yield b"data: [DONE]\n\n"

    @staticmethod
    def _line(delta, finish=None):
        chunk = {"id": "cmpl-1", "choices": [{"delta": delta, "finish_reason": finish}]}
        return f"data: {json.dumps(chunk)}\n\n".encode()


class _LongerSecondPrompt(_Engine):
    """An engine that counts the second prompt as nearly the whole window."""

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/apply-template"):
            body = json.loads(request.content)
            if any(STOP_THINKING_PROMPT in str(m.get("content")) for m in body["messages"]):
                self.prompt_tokens = 8000
        return super().__call__(request)


def _client(engine, *, profile=llama._PROFILE, ctx=8192, lift=True, **kwargs):
    http = httpx.Client(base_url="http://engine", transport=httpx.MockTransport(engine))
    return LlamaServerClient(
        "http://engine",
        "m",
        http=http,
        lift_reasoning=lift,
        chat_ctx=ctx,
        profile=profile,
        model_ref="org/model",
        **kwargs,
    )


def _reasoned(items) -> str:
    return "".join(item.text for item in items if isinstance(item, ReasoningDelta))


class TestEngineBudget:
    def test_a_stream_sends_the_room_as_the_budget_and_arms_the_control(self):
        engine = _Engine((["t"], "a"))
        list(_client(engine).chat_stream_items(_MESSAGES))
        body = engine.chats[0]
        assert body["thinking_budget_tokens"] == 6540
        assert body["reasoning_budget_message"] == BUDGET_MESSAGE
        assert body["reasoning_control"] is True

    def test_a_request_value_goes_under_the_engine_name_only(self):
        engine = _Engine((["t"], "a"))
        options = {"reasoning_budget_tokens": 2000}
        list(_client(engine).chat_stream_items(_MESSAGES, options=options))
        body = engine.chats[0]
        assert body["thinking_budget_tokens"] == 2000
        assert "reasoning_budget_tokens" not in body
        assert "reasoning_control" not in body

    def test_a_non_stream_call_sends_the_budget_without_the_control(self):
        engine = _Engine((["t"], "a"))
        _client(engine).chat_result(_MESSAGES, options={"max_tokens": 2000})
        body = engine.chats[0]
        assert body["thinking_budget_tokens"] == 1500
        assert "reasoning_control" not in body

    def test_a_tool_call_sends_the_budget_and_reports_a_cut(self, caplog):
        engine = _Engine((["t" + BUDGET_MESSAGE], "a"))
        with caplog.at_level(logging.WARNING):
            _client(engine).chat_tools(_MESSAGES, tools=[])
        assert engine.chats[0]["thinking_budget_tokens"] == 6540
        assert any("org/model" in line and "room limit" in line for line in caplog.messages)

    @pytest.mark.parametrize("stream", [True, False])
    def test_a_cut_by_the_engine_warns_once(self, stream, caplog):
        engine = _Engine((["think", BUDGET_MESSAGE], "a"))
        client = _client(engine)
        with caplog.at_level(logging.WARNING):
            if stream:
                list(client.chat_stream_items(_MESSAGES))
            else:
                client.chat_result(_MESSAGES)
        assert caplog.messages == [
            "Reasoning of org/model stopped at the room limit of 6540 tokens."
        ]

    def test_a_slow_turn_gets_the_control_request(self, caplog):
        cfg.max_reasoning_seconds = 1
        engine = _Engine()
        release = engine.controlled

        def _slow():
            yield engine._line({"reasoning_content": "t"})
            assert release.wait(10)
            yield engine._line({"content": "a"}, finish="stop")
            yield b"data: [DONE]\n\n"

        def _handler(request):
            if request.url.path == "/v1/chat/completions":
                return httpx.Response(200, content=_slow())
            return engine(request)

        with caplog.at_level(logging.WARNING):
            items = list(_client(_handler).chat_stream_items(_MESSAGES))
        assert "a" in items
        assert engine.controls == [{"id": "cmpl-1", "action": "reasoning_end"}]
        assert "/upstream/m/v1/chat/completions/control" in engine.paths
        assert caplog.messages == ["Reasoning of org/model stopped by the time limit of 1 seconds."]

    def test_a_client_that_lifts_no_reasoning_sends_no_budget(self):
        engine = _Engine(([], "a"))
        _client(engine, lift=False).chat_result(_MESSAGES, options=_OFF)
        assert "thinking_budget_tokens" not in engine.chats[0]
        assert engine.paths == ["/v1/chat/completions"]

    def test_an_embedding_request_carries_no_reasoning_field(self):
        bodies: list[dict] = []

        def _handler(request):
            bodies.append(json.loads(request.content or b"{}"))
            vector = base64.b64encode(struct.pack("<2f", 0.5, 0.25)).decode()
            return httpx.Response(200, json={"data": [{"index": 0, "embedding": vector}]})

        [vector] = _client(_handler).embed(["a text"])
        assert vector.tolist() == [0.5, 0.25]
        sent = [body for body in bodies if "input" in body]
        assert len(sent) == 1
        assert not {"thinking_budget_tokens", "reasoning_control"} & set(sent[0])

    def test_no_bound_at_all_sends_no_budget(self):
        cfg.max_reasoning_tokens = 0
        engine = _Engine((["t"], "a"))
        list(_client(engine, ctx=None).chat_stream_items(_MESSAGES))
        assert "thinking_budget_tokens" not in engine.chats[0]
        assert "reasoning_control" not in engine.chats[0]

    def test_a_server_that_cannot_count_gets_an_estimated_budget(self):
        engine = _Engine((["t"], "a"), count_status=404)
        list(_client(engine).chat_stream_items(_MESSAGES))
        assert engine.chats[0]["thinking_budget_tokens"] == 7039

    def test_a_client_with_no_window_bounds_by_the_ceiling_and_counts_nothing(self):
        engine = _Engine((["t"], "a"))
        list(_client(engine, ctx=None).chat_stream_items(_MESSAGES))
        assert engine.chats[0]["thinking_budget_tokens"] == 64_000
        assert engine.paths == ["/v1/chat/completions"]


class TestClientCut:
    def _engine(self, *turns):
        return _Engine(*turns, field="reasoning")

    def test_a_long_stream_is_cut_and_asked_again_without_thinking(self):
        engine = self._engine((["abc"] * 100, ""), ([], "done"))
        client = _client(engine, profile=mlx._PROFILE, ctx=800)
        options = {"reasoning_budget_tokens": 20}
        items = list(client.chat_stream_items(_MESSAGES, options=options))
        assert "done" in items
        first, second = engine.chats
        assert "thinking_budget_tokens" not in first
        assert "reasoning_budget_tokens" not in first
        assert second["chat_template_kwargs"] == {"enable_thinking": False}
        prompt = second["messages"][-1]["content"]
        assert STOP_THINKING_PROMPT in prompt
        assert f"<quote>\n{'abc' * 20}\n</quote>" in prompt
        assert _reasoned(items).endswith("asking for a direct answer]\n")

    def test_a_stream_with_tools_is_cut_too(self):
        engine = self._engine((["abc"] * 100, ""), ([], "done"))
        client = _client(engine, profile=mlx._PROFILE)
        cfg.max_reasoning_tokens = 5
        tools = [{"type": "function", "function": {"name": "f"}}]
        assert "done" in list(client.chat_stream_items(_MESSAGES, tools=tools))
        assert engine.chats[1]["tools"] == tools

    def test_a_finished_turn_that_only_reasoned_is_asked_again(self):
        engine = self._engine((["abc" * 100], ""), ([], "done"))
        cfg.max_reasoning_tokens = 5
        options = {"chat_template_kwargs": {"tone": 1}}
        result = _client(engine, profile=mlx._PROFILE).chat_result(_MESSAGES, options=options)
        assert result.text == "done"
        second = engine.chats[1]
        assert second["chat_template_kwargs"] == {"tone": 1, "enable_thinking": False}
        quoted = stop_thinking_prompt(("abc" * 100)[:15])
        assert second["messages"][-1] == {"role": "user", "content": quoted}

    def test_a_turn_within_the_time_limit_is_read_whole(self):
        engine = self._engine((["abc"] * 3, "done"))
        client = _client(engine, profile=mlx._PROFILE)
        items = list(client.chat_stream_items(_MESSAGES))
        assert "done" in items
        assert _reasoned(items) == "abc" * 3
        assert len(engine.chats) == 1


class TestSdkProvider:
    def _provider(self, backend) -> SdkLLMProvider:
        return SdkLLMProvider(backend)

    def test_a_long_stream_is_cut_and_asked_again(self):
        cfg.max_reasoning_tokens = 5
        backend = MagicMock()
        backend.complete_stream.side_effect = [
            (chunk for chunk in [StreamChunk(content="", reasoning="abc" * 20)]),
            (chunk for chunk in [StreamChunk(content="done")]),
        ]
        provider = self._provider(backend)
        items = list(
            provider.chat(_MESSAGES, stream=True, model="openai/gpt-x", options={"num_predict": 9})
        )
        assert items[-1] == "done"
        second = backend.complete_stream.call_args_list[1].args[0]
        assert STOP_THINKING_PROMPT in second.messages[-1]["content"]
        assert "reasoning_budget_tokens" not in second.options

    def test_a_finished_turn_that_only_reasoned_is_asked_again(self):
        backend = MagicMock()
        backend.complete.side_effect = [
            CompletionResult(content="", reasoning=("abc" * 20,)),
            CompletionResult(content="done"),
        ]
        result = self._provider(backend).chat(
            _MESSAGES, model="openai/gpt-x", options={"reasoning_budget_tokens": 5}
        )
        assert result.text == "done"
        resent = backend.complete.call_args_list[1].args[0]
        assert resent.messages[-1]["role"] == "user"
        assert resent.messages[-1]["content"].startswith(STOP_THINKING_PROMPT)
        assert resent.messages[:-1] == _MESSAGES
        first = backend.complete.call_args_list[0].args[0]
        assert "reasoning_budget_tokens" not in first.options

    def test_a_vision_call_has_no_limit(self):
        cfg.max_reasoning_tokens = 5
        backend = MagicMock()
        backend.complete.return_value = CompletionResult(content="", reasoning=("abc" * 20,))
        result = self._provider(backend).chat(
            _MESSAGES, model="openai/gpt-x", role=WorkerRole.VISION
        )
        assert result.reasoning == ("abc" * 20,)
        assert backend.complete.call_count == 1


class TestThinkingOff:
    """A request with thinking off gets no reasoning, on every path."""

    def test_llama_stream_has_a_zero_budget_and_no_reasoning(self):
        engine = _Engine((["t"], "a"))
        items = list(_client(engine).chat_stream_items(_MESSAGES, options=_OFF))
        sent = engine.chats[0]
        assert sent["thinking_budget_tokens"] == 0
        assert sent["chat_template_kwargs"]["enable_thinking"] is False
        assert "reasoning_control" not in sent
        assert "a" in items
        assert _reasoned(items) == ""
        assert engine.paths == ["/v1/chat/completions"]

    def test_llama_result_has_a_zero_budget_and_no_reasoning(self):
        engine = _Engine((["t"], "a"))
        result = _client(engine).chat_result(_MESSAGES, options=_OFF)
        assert engine.chats[0]["thinking_budget_tokens"] == 0
        assert (result.text, result.reasoning) == ("a", ())

    def test_llama_tool_call_has_a_zero_budget(self):
        engine = _Engine((["t"], ""))
        _client(engine).chat_tools(_MESSAGES, tools=_TOOLS, options=_OFF)
        assert [sent["thinking_budget_tokens"] for sent in engine.chats] == [0]

    def test_other_engine_stream_is_cut_at_the_first_reasoning_and_asked_again(self):
        engine = _Engine((["t"] * 3, "first"), (["more"], "done"), field="reasoning")
        client = _client(engine, profile=mlx._PROFILE)
        items = list(client.chat_stream_items(_MESSAGES, options=_OFF))
        assert "done" in items
        assert "first" not in items
        assert _reasoned(items) == ""
        second = engine.chats[1]
        assert second["messages"][-1] == _ASK_AGAIN
        assert second["chat_template_kwargs"] == _OFF["chat_template_kwargs"]
        assert "thinking_budget_tokens" not in second

    def test_other_engine_stream_without_reasoning_is_asked_once(self):
        engine = _Engine(([], "a"), ([], "done"), field="reasoning")
        client = _client(engine, profile=mlx._PROFILE)
        items = list(client.chat_stream_items(_MESSAGES, options=_OFF))
        assert "a" in items
        assert len(engine.chats) == 1

    def test_other_engine_result_resend_keeps_thinking_off(self):
        engine = _Engine((["t"], ""), ([], "done"), field="reasoning")
        _client(engine, profile=mlx._PROFILE).chat_result(_MESSAGES, options=_OFF)
        assert engine.chats[1]["chat_template_kwargs"] == _OFF["chat_template_kwargs"]

    @pytest.mark.parametrize(("answer", "asked"), [("", 2), ("a", 1)])
    def test_other_engine_result_is_asked_again_only_without_an_answer(self, answer, asked):
        engine = _Engine((["t"], answer), (["more"], "done"), field="reasoning")
        client = _client(engine, profile=mlx._PROFILE)
        result = client.chat_result(_MESSAGES, options=_OFF)
        assert (result.text, result.reasoning) == (answer or "done", ())
        assert len(engine.chats) == asked
        if asked == 2:
            assert engine.chats[1]["messages"][-1] == _ASK_AGAIN

    @pytest.mark.parametrize(("answer", "asked"), [("", 2), ("a", 1)])
    def test_other_engine_tool_call_is_asked_again_only_without_an_answer(self, answer, asked):
        engine = _Engine((["t"], answer), (["more"], "done"), field="reasoning")
        client = _client(engine, profile=mlx._PROFILE)
        result = client.chat_tools(_MESSAGES, tools=_TOOLS, options=_OFF)
        assert result.content == (answer or "done")
        assert len(engine.chats) == asked
        if asked == 2:
            assert engine.chats[1]["messages"][-1] == _ASK_AGAIN

    @pytest.mark.parametrize("ref", ["openai/gpt-x", "ollama/qwen3"])
    def test_sdk_stream_is_cut_and_asked_again(self, ref):
        backend = MagicMock()
        backend.complete_stream.side_effect = [
            (chunk for chunk in [StreamChunk(content="", reasoning="t")]),
            (chunk for chunk in [StreamChunk(content="done", reasoning="more")]),
        ]
        items = list(
            SdkLLMProvider(backend).chat(
                _MESSAGES, stream=True, model=ref, options={"think": False}
            )
        )
        assert items == ["done"]
        first, second = (call.args[0] for call in backend.complete_stream.call_args_list)
        assert second.messages[-1] == _ASK_AGAIN
        assert second.options == first.options

    @pytest.mark.parametrize(("options", "message"), [(None, _AT_LIMIT), (_OFF, _PLAIN)])
    def test_other_engine_stream_stops_a_second_call_that_runs_on(self, options, message):
        engine = _Engine((["x" * 400] * 9, ""), (["x" * 400] * 9, "never"), field="reasoning")
        cfg.max_reasoning_tokens = 100
        client = _client(engine, profile=mlx._PROFILE)
        items: list[object] = []
        with pytest.raises(NoAnswerError, match=message):
            items.extend(client.chat_stream_items(_MESSAGES, options=options))
        assert "never" not in items
        assert len(engine.chats) == 2

    @pytest.mark.parametrize(("options", "message"), [(None, _AT_LIMIT), (_OFF, _PLAIN)])
    def test_other_engine_result_raises_when_the_second_call_has_no_answer(self, options, message):
        engine = _Engine((["x" * 400] * 9, ""), ([], ""), field="reasoning")
        cfg.max_reasoning_tokens = 100
        client = _client(engine, profile=mlx._PROFILE)
        with pytest.raises(NoAnswerError, match=message):
            client.chat_result(_MESSAGES, options=options)
        assert len(engine.chats) == 2

    def test_the_second_call_is_limited_by_the_room_its_own_prompt_leaves(self):
        # The second prompt quotes the first reasoning, so it leaves less room.
        engine = _Engine((["x" * 4000] * 9, ""), (["x" * 4000] * 3, "never"), field="reasoning")
        client = _client(engine, profile=mlx._PROFILE)
        with pytest.raises(NoAnswerError, match=_PLAIN):
            list(client.chat_stream_items(_MESSAGES))
        assert len(engine.chats) == 2

    @pytest.mark.parametrize(("options", "message"), [({}, _AT_LIMIT), ({"think": False}, _PLAIN)])
    def test_sdk_stream_stops_a_second_call_that_runs_on(self, options, message):
        cfg.max_reasoning_tokens = 100
        long = [StreamChunk(content="", reasoning="x" * 400) for _ in range(9)]
        backend = MagicMock()
        backend.complete_stream.side_effect = [
            (chunk for chunk in long),
            (chunk for chunk in [*long, StreamChunk(content="never")]),
        ]
        items: list[object] = []
        stream = SdkLLMProvider(backend).chat(
            _MESSAGES, stream=True, model="openai/gpt-x", options=options
        )
        with pytest.raises(NoAnswerError, match=message):
            items.extend(stream)
        assert "never" not in items
        assert backend.complete_stream.call_count == 2

    def test_the_second_call_with_thinking_off_is_limited_by_its_own_room(self):
        engine = _LongerSecondPrompt((["t"], ""), (["x" * 4000] * 3, "never"))
        # An engine that counts prompts and takes no reasoning budget.
        client = _client(engine, profile=openvino._PROFILE)
        items: list[object] = []
        with pytest.raises(NoAnswerError, match=_PLAIN):
            items.extend(client.chat_stream_items(_MESSAGES, options=_OFF))
        assert "never" not in items
        assert len(engine.chats) == 2

    @pytest.mark.parametrize("off", [{}, _OFF])
    def test_the_second_call_keeps_the_limit_of_the_request(self, off):
        engine = _Engine((["x" * 400] * 9, ""), (["x" * 400] * 9, "never"), field="reasoning")
        client = _client(engine, profile=mlx._PROFILE)
        options = {**off, "reasoning_budget_tokens": 20}
        items: list[object] = []
        with pytest.raises(NoAnswerError, match=_PLAIN):
            items.extend(client.chat_stream_items(_MESSAGES, options=options))
        assert "never" not in items
        assert len(engine.chats) == 2

    @pytest.mark.parametrize("off", [{}, {"think": False}])
    def test_the_second_sdk_call_keeps_the_limit_of_the_request(self, off):
        long = [StreamChunk(content="", reasoning="x" * 400) for _ in range(9)]
        backend = MagicMock()
        backend.complete_stream.side_effect = [
            (chunk for chunk in long),
            (chunk for chunk in [*long, StreamChunk(content="never")]),
        ]
        options = {**off, "reasoning_budget_tokens": 20}
        items: list[object] = []
        stream = SdkLLMProvider(backend).chat(
            _MESSAGES, stream=True, model="openai/gpt-x", options=options
        )
        with pytest.raises(NoAnswerError, match=_PLAIN):
            items.extend(stream)
        assert "never" not in items
        assert backend.complete_stream.call_count == 2

    @pytest.mark.parametrize("options", [{}, {"think": False}])
    def test_an_internal_sdk_call_gets_the_reply_without_an_answer(self, options):
        cfg.max_reasoning_tokens = 5
        backend = MagicMock()
        backend.complete.return_value = CompletionResult(content="", reasoning=("abc" * 20,))
        provider = SdkLLMProvider(backend)
        reply = provider.chat(_MESSAGES, model="openai/gpt-x", options=options, internal=True)
        assert (reply.text, reply.tool_calls) == ("", ())
        assert backend.complete.call_count == 2
        with pytest.raises(NoAnswerError):
            provider.chat(_MESSAGES, model="openai/gpt-x", options=options)

    def test_a_backend_that_fails_is_an_error_for_an_internal_call_too(self):
        backend = MagicMock()
        backend.complete.side_effect = RuntimeError("down")
        with pytest.raises(ProviderError, match="down") as caught:
            SdkLLMProvider(backend).chat(_MESSAGES, model="openai/gpt-x", internal=True)
        assert not isinstance(caught.value, NoAnswerError)

    def test_a_tool_call_with_no_answer_twice_raises(self):
        engine = _Engine((["t"], ""), (["more"], ""), field="reasoning")
        client = _client(engine, profile=mlx._PROFILE)
        with pytest.raises(NoAnswerError, match=_PLAIN):
            client.chat_tools(_MESSAGES, tools=_TOOLS, options=_OFF)
        assert len(engine.chats) == 2

    def test_a_second_tool_turn_that_only_calls_a_tool_is_kept(self):
        call = '{"name": "f", "arguments": {}}'
        engine = _Engine((["t"], ""), (["more"], call), field="reasoning")
        client = _client(engine, profile=mlx._PROFILE)
        result = client.chat_tools(_MESSAGES, tools=_TOOLS, options=_OFF)
        assert (result.content, [c.name for c in result.tool_calls]) == ("", ["f"])

    def test_sdk_result_is_asked_again_and_carries_no_reasoning(self):
        backend = MagicMock()
        backend.complete.side_effect = [
            CompletionResult(content="", reasoning=("t",)),
            CompletionResult(content="done", reasoning=("more",)),
        ]
        result = SdkLLMProvider(backend).chat(
            _MESSAGES, model="openai/gpt-x", options={"think": False}
        )
        assert (result.text, result.reasoning) == ("done", ())
        assert backend.complete.call_args_list[1].args[0].messages[-1] == _ASK_AGAIN

    def test_a_messages_request_without_thinking_reaches_the_engine_with_budget_zero(self):
        body = {"model": "m", "max_tokens": 10, "messages": _MESSAGES}
        request = MessagesRequest(**body)
        mode = resolve_reasoning_mode(request.thinking, default=cfg.messages_reasoning)
        options = _provider_options(messages_to_canonical_request(request, mode=mode))
        engine = _Engine((["t"], "a"))
        result = _client(engine).chat_result(_MESSAGES, options=chat_options_to_kwargs(options))
        assert engine.chats[0]["thinking_budget_tokens"] == 0
        assert engine.chats[0]["chat_template_kwargs"] == {"enable_thinking": False}
        assert result.reasoning == ()


@pytest.mark.parametrize("ref", ["openai/gpt-x", "ollama/qwen3"])
def test_no_remote_server_gets_the_budget_option(ref):
    out = translate_options({"reasoning_budget_tokens": 9}, parse_model_ref(ref))
    assert "reasoning_budget_tokens" not in out


@pytest.mark.parametrize(
    ("thinking", "want"),
    [
        ({"type": "enabled", "budget_tokens": 5000}, 5000),
        ({"type": "disabled", "budget_tokens": 5000}, None),
        (None, None),
    ],
)
def test_the_thinking_budget_of_a_messages_request_becomes_a_chat_option(thinking, want):
    body = {"model": "m", "max_tokens": 10, "messages": _MESSAGES}
    if thinking:
        body["thinking"] = thinking
    req = messages_to_canonical_request(MessagesRequest(**body))
    assert req.reasoning_budget_tokens == want
    assert (_provider_options(req) or {}).get("reasoning_budget_tokens") == want


def test_the_chat_server_is_launched_with_the_budget_message():
    args = ROLE_SPECS[WorkerRole.CHAT].extra_args
    assert args[args.index("--reasoning-budget-message") + 1] == BUDGET_MESSAGE

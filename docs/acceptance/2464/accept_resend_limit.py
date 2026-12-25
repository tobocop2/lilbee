"""Acceptance rows for #2464: the second request of a stopped turn has a reasoning limit.

Run from the repository root with the project venv:

    PYTHONPATH=src:. python docs/acceptance/2464/accept_resend_limit.py

Each row scripts two engine turns. The first reasons until lilbee stops it, and the second is
the behaviour under test. ``mlx`` rows drive the real engine client against a fake
OpenAI-compatible server, ``hosted`` rows drive the SDK provider against a fake backend, and
``surface`` rows send the same scene through the HTTP routes and the searcher.
"""

# The data directory must be set before lilbee is imported.
# The fake engine's numbers are the row inputs.
# ruff: noqa: E402, I001, PLR2004

from __future__ import annotations

import json
import logging
import os
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any
from unittest.mock import MagicMock

import httpx

import tests._suite_data_root  # noqa: F401  # must run before lilbee loads

os.environ["LILBEE_NO_SPLASH"] = "1"

from litestar import Litestar
from litestar.testing import TestClient

from lilbee.app.memory import auto_extract
from lilbee.app.services import get_services, set_services
from lilbee.core.config import cfg
from lilbee.data.extract.document import _enrich_texts
from lilbee.providers.base import ProviderError, ReasoningDelta, ToolCallDelta
from lilbee.providers.engine_params import chat_options_to_kwargs
from lilbee.providers.fleet.client import LlamaServerClient
from lilbee.providers.fleet.engines import mlx
from lilbee.providers.sdk_backend import (
    CompletionResult,
    SdkToolCall,
    SdkToolCallDelta,
    StreamChunk,
)
from lilbee.providers.sdk_llm_provider import SdkLLMProvider
from lilbee.retrieval.entities.extractor import (
    ExtractionStats,
    extract_entities,
    induce_schema,
)
from lilbee.retrieval.entities.schema import EntitySchema, EntityType, ExtractorKind
from lilbee.retrieval.query import Searcher
from lilbee.retrieval.query.intent import QueryIntent
from lilbee.server import auth as auth_mod
from lilbee.server.anthropic_api.routes import anthropic_router
from lilbee.server.chat_completions_api.routes import completions_router
from lilbee.server.routes.search import chat_route, chat_stream_route
from lilbee.wiki.page import request_wiki_text
from lilbee.wiki.stats import BuildStats
from tests.conftest import make_mock_services
from tests.server.chat_completions_api.test_routes import (
    INSTALLED_REF,
    _installed_chat_model,
    _services_with,
)

WORD = "abcd "
ANSWER = "every five thousand kilometres"
MESSAGES = [{"role": "user", "content": "how often is the filter changed?"}]
TOOLS = [{"type": "function", "function": {"name": "f"}}]
OFF = {"think": False}
LIMIT = 100
# The most reasoning text a stream may deliver for a 100-token limit, and well under a
# second turn that runs on.
BOUND = 1000
ENDLESS = 2000
MESSAGE_WORDS = ("no answer", "another model")
# The message names this only when the reasoning limit stopped the turn.
SETTING = "max_reasoning_tokens"

RESULTS: list[tuple[str, str, str]] = []


@dataclass(frozen=True)
class Turn:
    """One engine reply: reasoning words, then the answer or a tool call."""

    think: int = 0
    answer: str = ""
    tool: bool = False
    delay: float = 0.0
    tail: int = 0


@dataclass
class Scene:
    turns: list[Turn]
    chats: int = 0

    def next_turn(self) -> Turn:
        self.chats += 1
        return self.turns.pop(0) if self.turns else Turn(answer="a third request")


def _words(count: int, delay: float) -> Iterator[str]:
    for _ in range(count):
        if delay:
            time.sleep(delay)
        yield WORD


# ---- mlx: the engine client over a fake server ----


def _sse(turn: Turn) -> Iterator[bytes]:
    def line(delta: dict[str, Any], finish: str | None = None) -> bytes:
        chunk = {"id": "c", "choices": [{"delta": delta, "finish_reason": finish}]}
        return f"data: {json.dumps(chunk)}\n\n".encode()

    for word in _words(turn.think, turn.delay):
        yield line({"reasoning": word})
    if turn.answer:
        yield line({"content": turn.answer})
    if turn.tool:
        call = {"index": 0, "id": "t1", "function": {"name": "f", "arguments": "{}"}}
        yield line({"tool_calls": [call]})
    for word in _words(turn.tail, turn.delay):
        yield line({"reasoning": word})
    yield line({}, "stop")
    yield b"data: [DONE]\n\n"


def _server(scene: Scene) -> Callable[[httpx.Request], httpx.Response]:
    def handle(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content or b"{}")
        if "messages" in body and not any("filter" in str(m) for m in body["messages"]):
            return httpx.Response(200, json={})
        turn = scene.next_turn()
        if body.get("stream"):
            return httpx.Response(200, content=_sse(turn))
        message: dict[str, Any] = {
            "reasoning": WORD * turn.think,
            "content": turn.answer,
        }
        if turn.tool:
            message["tool_calls"] = [{"id": "t1", "function": {"name": "f", "arguments": "{}"}}]
        choice = {"message": message, "finish_reason": "stop"}
        return httpx.Response(200, json={"id": "c", "choices": [choice]})

    return handle


def mlx_client(scene: Scene, ctx: int) -> LlamaServerClient:
    http = httpx.Client(base_url="http://engine", transport=httpx.MockTransport(_server(scene)))
    return LlamaServerClient(
        "http://engine",
        "m",
        http=http,
        lift_reasoning=True,
        chat_ctx=ctx,
        profile=mlx._PROFILE,
        model_ref=INSTALLED_REF,
    )


def mlx_chat(scene: Scene, ctx: int = 65536) -> Callable[..., Any]:
    client = mlx_client(scene, ctx)

    def chat(messages: Any, *, stream: bool, think: bool = True, tools: Any = None) -> Any:
        options = chat_options_to_kwargs({} if think else OFF) or None
        call = client.chat_stream_items if stream else client.chat_result
        return call(messages, tools=tools, options=options)

    return chat


# ---- hosted: the SDK provider over a fake backend ----


def _chunks(turn: Turn) -> Iterator[StreamChunk]:
    for word in _words(turn.think, turn.delay):
        yield StreamChunk(content="", reasoning=word)
    if turn.answer:
        yield StreamChunk(content=turn.answer)
    if turn.tool:
        delta = SdkToolCallDelta(index=0, id="t1", name="f", arguments_delta="{}")
        yield StreamChunk(content="", tool_call_deltas=(delta,))
    for word in _words(turn.tail, turn.delay):
        yield StreamChunk(content="", reasoning=word)
    yield StreamChunk(content="", finish_reason="stop")


def hosted_chat(scene: Scene) -> Callable[..., Any]:
    backend = MagicMock()
    backend.complete_stream.side_effect = lambda _request: _chunks(scene.next_turn())

    def complete(_request: Any) -> CompletionResult:
        turn = scene.next_turn()
        calls = (SdkToolCall(id="t1", name="f", arguments="{}"),) if turn.tool else ()
        return CompletionResult(
            content=turn.answer,
            tool_calls=calls,
            reasoning=(WORD * turn.think,) if turn.think else (),
        )

    backend.complete.side_effect = complete
    provider = SdkLLMProvider(backend)

    def chat(messages: Any, *, stream: bool, think: bool = True, tools: Any = None) -> Any:
        options = {} if think else dict(OFF)
        return provider.chat(
            messages, stream=stream, options=options, tools=tools, model="openai/gpt-x"
        )

    return chat


ENGINES: dict[str, Callable[[Scene], Callable[..., Any]]] = {
    "mlx": mlx_chat,
    "hosted": hosted_chat,
}


# ---- what one call produced ----


@dataclass
class Seen:
    text: str = ""
    reasoning: str = ""
    tools: int = 0
    error: str = ""
    after_cut: str = ""


def drive(chat: Callable[..., Any], *, stream: bool, think: bool = True, tools: Any = None) -> Seen:
    seen = Seen()
    notice = False
    try:
        out = chat(MESSAGES, stream=stream, think=think, tools=tools)
        if not stream:
            seen.text = out.text
            seen.reasoning = "".join(out.reasoning)
            seen.tools = len(out.tool_calls)
            return seen
        for item in out:
            if isinstance(item, str):
                seen.text += item
            elif isinstance(item, ReasoningDelta):
                if notice:
                    seen.after_cut += item.text
                notice = notice or "reasoning stopped" in item.text
                seen.reasoning += item.text
            elif isinstance(item, ToolCallDelta):
                seen.tools += 1
    except Exception as exc:
        seen.error = f"{type(exc).__name__}: {exc}"
    return seen


@contextmanager
def configured(**values: Any) -> Iterator[None]:
    snapshot = cfg.model_copy()
    try:
        for name, value in values.items():
            setattr(cfg, name, value)
        yield
    finally:
        for name in type(cfg).model_fields:
            setattr(cfg, name, getattr(snapshot, name))


def row(name: str, check: Callable[[], str | None], **config: Any) -> None:
    values = {"max_reasoning_tokens": LIMIT, **config}
    try:
        with configured(**values):
            reason = check()
    except Exception as exc:
        reason = f"{type(exc).__name__}: {exc}"
    state = "GREEN" if reason is None else "RED"
    RESULTS.append((state, name, "" if reason is None else " ".join(str(reason).split())[:160]))


def _wrong_message(shown: str, *, setting: bool) -> bool:
    missing = [word for word in MESSAGE_WORDS if word not in shown]
    return bool(missing) or (SETTING in shown) != setting


def _message(seen: Seen, *, setting: bool) -> str | None:
    if _wrong_message(seen.error, setting=setting):
        return f"wrong message: {seen.error or seen.text!r}"
    return None


def _first() -> Turn:
    return Turn(think=ENDLESS)


def _expect(scene: Scene, seen: Seen, *, text: str = "", tools: int = 0) -> str | None:
    if seen.error:
        return seen.error
    if scene.chats != 2:
        return f"{scene.chats} requests"
    if seen.text != text or seen.tools != tools:
        return f"text={seen.text[:60]!r} tools={seen.tools}"
    return None


def engine_rows(engine: str, build: Callable[[Scene], Callable[..., Any]]) -> None:
    def run(second: Turn, **how: Any) -> tuple[Scene, Seen]:
        scene = Scene([_first(), second])
        return scene, drive(build(scene), **how)

    def answers(second: Turn, *, text: str = ANSWER, tools: int = 0, **how: Any) -> Any:
        def check() -> str | None:
            scene, seen = run(second, **how)
            return _expect(scene, seen, text=text, tools=tools)

        return check

    def reasons_then_answers() -> str | None:
        scene, seen = run(Turn(think=40, answer=ANSWER), stream=True)
        if seen.after_cut != WORD * 40:
            return f"reasoning of the second request: {len(seen.after_cut)} chars"
        return _expect(scene, seen, text=ANSWER)

    def stopped(second: Turn, *, stream: bool, think: bool) -> Any:
        def check() -> str | None:
            scene, seen = run(second, stream=stream, think=think)
            shown = seen.after_cut if think else seen.reasoning
            if scene.chats != 2:
                return f"{scene.chats} requests"
            if not think and shown:
                return f"{len(shown)} chars of reasoning shown with thinking off"
            if len(shown) > BOUND:
                return f"{len(shown)} chars of reasoning after the limit"
            return _message(seen, setting=think)

        return check

    row(f"{engine}:stream:on:second-answers", answers(Turn(answer=ANSWER), stream=True))
    row(f"{engine}:stream:on:second-reasons-inside-then-answers", reasons_then_answers)
    row(
        f"{engine}:stream:on:second-passes-limit",
        stopped(Turn(think=ENDLESS), stream=True, think=True),
    )
    row(
        f"{engine}:stream:on:second-blank-then-passes-limit",
        stopped(Turn(answer="\n\n", tail=ENDLESS), stream=True, think=True),
    )
    row(
        f"{engine}:stream:off:second-passes-limit",
        stopped(Turn(think=ENDLESS), stream=True, think=False),
    )
    row(
        f"{engine}:stream:off:second-reasons-inside-then-answers",
        answers(Turn(think=40, answer=ANSWER), stream=True, think=False),
    )
    row(
        f"{engine}:stream:on:second-answers-then-reasons-long",
        answers(Turn(answer=ANSWER, tail=300), stream=True),
    )
    for think in (True, False):
        mode = "on" if think else "off"
        row(
            f"{engine}:result:{mode}:second-only-reasons",
            stopped(Turn(think=ENDLESS), stream=False, think=think),
        )
        row(
            f"{engine}:result:{mode}:second-empty",
            stopped(Turn(), stream=False, think=think),
        )
        row(
            f"{engine}:result:{mode}:second-answers-after-long-reasoning",
            answers(Turn(think=300, answer=ANSWER), stream=False, think=think),
        )
        for stream in (True, False):
            shape = "stream" if stream else "result"
            row(
                f"{engine}:{shape}:{mode}:second-calls-a-tool",
                _tool_row(build, stream=stream, think=think),
            )
    row(f"{engine}:stream:on:second-passes-time-limit", _time_row(build), **_TIMED)


def _tool_row(build: Callable[[Scene], Callable[..., Any]], *, stream: bool, think: bool) -> Any:
    def check() -> str | None:
        scene = Scene([_first(), Turn(tool=True)])
        seen = drive(build(scene), stream=stream, think=think, tools=TOOLS)
        return _expect(scene, seen, tools=1)

    return check


_TIMED = {"max_reasoning_tokens": None, "max_reasoning_seconds": 1}


def _time_row(build: Callable[[Scene], Callable[..., Any]]) -> Any:
    def check() -> str | None:
        first = Turn(think=40, delay=0.05)
        scene = Scene([first, Turn(think=100, delay=0.05)])
        seen = drive(build(scene), stream=True)
        if scene.chats != 2:
            return f"{scene.chats} requests"
        if len(seen.after_cut) > 60 * len(WORD):
            return f"{len(seen.after_cut)} chars of reasoning after the limit"
        return _message(seen, setting=False)

    return check


def longer_prompt_row() -> str | None:
    """The second prompt quotes the first reasoning, so it leaves less room than the first."""
    # 1200 words are within the first limit of this window and past the second.
    scene = Scene([Turn(think=3500), Turn(think=1200, answer=ANSWER)])
    seen = drive(mlx_chat(scene, ctx=4096), stream=True)
    if scene.chats != 2:
        return f"{scene.chats} requests"
    if len(seen.after_cut) > 4500:
        return f"{len(seen.after_cut)} chars of reasoning after the limit"
    return _message(seen, setting=False)


# ---- surfaces ----


def wire(scene: Scene) -> None:
    cfg.chat_model = INSTALLED_REF
    cfg.chat_mode = "chat"
    cfg.show_reasoning = True
    inner = mlx_chat(scene)

    def chat(
        messages: Any,
        *,
        stream: bool = False,
        options: dict[str, Any] | None = None,
        model: str | None = None,
        tools: Any = None,
        tool_choice: Any = None,
    ) -> Any:
        return inner(messages, stream=stream, tools=tools)

    provider = MagicMock()
    provider.chat.side_effect = chat
    provider.count_chat_prompt_tokens.return_value = 100
    provider.count_chat_text_tokens.side_effect = lambda text: max(1, len(text) // 4)
    provider.estimate_chat_tokens.side_effect = lambda text, *, model=None: len(text) // 4
    provider.served_chat_ctx.return_value = 65536
    set_services(_services_with(provider, [_installed_chat_model()]))


def _post(path: str, body: dict[str, Any]) -> str:
    routes = [completions_router, anthropic_router, chat_route, chat_stream_route]
    with TestClient(Litestar(route_handlers=routes, logging_config=None)) as http:
        headers = {"Authorization": f"Bearer {auth_mod.session_manager.token}"}
        response = http.post(path, json=body, headers=headers)
    return f"HTTP {response.status_code} {response.text}"


def _openai(stream: bool) -> str:
    body = {"model": INSTALLED_REF, "messages": [*MESSAGES], "stream": stream}
    return _post("/v1/chat/completions", body)


def _anthropic(stream: bool) -> str:
    body = {
        "model": INSTALLED_REF,
        "max_tokens": 100_000,
        "messages": [*MESSAGES],
        "stream": stream,
        "thinking": {"type": "enabled", "budget_tokens": 90_000},
    }
    return _post("/v1/messages", body)


def _api(path: str) -> str:
    return _post(path, {"question": MESSAGES[0]["content"], "history": []})


def _searcher_stream() -> str:
    tokens = get_services().searcher.ask_stream(MESSAGES[0]["content"])
    return "".join(str(token) for token in tokens)


SURFACES: dict[str, Callable[[], str]] = {
    "openai": lambda: _openai(False),
    "openai-stream": lambda: _openai(True),
    "messages": lambda: _anthropic(False),
    "messages-stream": lambda: _anthropic(True),
    "api-chat": lambda: _api("/api/chat"),
    "api-chat-stream": lambda: _api("/api/chat/stream"),
    "searcher-stream": _searcher_stream,
}


def surface_row(call: Callable[[], str]) -> Callable[[], str | None]:
    def check() -> str | None:
        scene = Scene([_first(), Turn(think=ENDLESS)])
        wire(scene)
        try:
            shown = call()
        except Exception as exc:
            shown = f"{type(exc).__name__}: {exc}"
        if scene.chats != 2:
            return f"{scene.chats} requests: {shown[-140:]}"
        wrong = _wrong_message(shown, setting=True)
        return f"wrong message: {shown[-140:]}" if wrong else None

    return check


# ---- internal callers: each keeps the result and the message it had before the limit ----

LONG = "what did the last service of the delivery van change?"
HISTORY = [
    {"role": "user" if i % 2 == 0 else "assistant", "content": f"turn {i} about the van"}
    for i in range(8)
]
ENTITY_SCHEMA = EntitySchema(types=[EntityType(name="part", kind=ExtractorKind.LLM)])
CHUNKS = [
    {"chunk": f"filter {i}", "source": "a.md", "chunk_index": i, "page_start": 1} for i in range(16)
]


class _Warnings(logging.Handler):
    """The warnings lilbee logs outside the provider layer."""

    def __init__(self) -> None:
        super().__init__(logging.WARNING)
        self.lines: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        if not record.name.startswith("lilbee.providers"):
            self.lines.append(record.getMessage())


def _only_reasons() -> tuple[SdkLLMProvider, MagicMock]:
    backend = MagicMock()
    backend.complete.side_effect = lambda _request: CompletionResult(
        content="", reasoning=(WORD * ENDLESS,)
    )
    return SdkLLMProvider(backend), backend


def _searcher(provider: SdkLLMProvider) -> Searcher:
    store = MagicMock()
    store.entity_schema_state.return_value = None
    return Searcher(cfg, provider, store, MagicMock(), MagicMock(), MagicMock())


def _extraction(provider: SdkLLMProvider) -> Any:
    stats = ExtractionStats()
    rows = extract_entities(CHUNKS, ENTITY_SCHEMA, provider=provider, stats=stats)
    return rows, stats.llm_batches, stats.llm_batches_failed


def _expansion(provider: SdkLLMProvider) -> Any:
    degraded: list[Any] = []
    return _searcher(provider)._llm_query_variants(LONG, [0.0], degraded), degraded


def _hyde(provider: SdkLLMProvider) -> Any:
    try:
        return _searcher(provider)._hyde_search(LONG, 3)
    except ProviderError as exc:
        return "search without 'hyde:'" in str(exc)


def _compaction(provider: SdkLLMProvider) -> Any:
    done = _searcher(provider).summarize_history(HISTORY)
    return done.summary, done.condensed, done.stranded


def _enrichment(provider: SdkLLMProvider) -> Any:
    set_services(make_mock_services(provider=provider))
    return _enrich_texts(["a", "b"], "head", "a.md")


def _memory_extraction(provider: SdkLLMProvider) -> Any:
    set_services(make_mock_services(provider=provider))
    return auto_extract("where is the van?", "in the yard")


def _wiki_page(provider: SdkLLMProvider) -> Any:
    stats = BuildStats()
    text = request_wiki_text("van", "Write about the van.", provider, cfg, stats)
    return text, stats.model_calls_failed, stats.last_model_failure


@dataclass(frozen=True)
class Caller:
    run: Callable[[SdkLLMProvider], Any]
    result: Any
    requests: int
    warning: str = ""


CALLERS = {
    "entity-extraction": Caller(_extraction, ([], 2, 0), 4),
    "schema-induction": Caller(
        lambda p: induce_schema(["a passage"], p), None, 2, "returned no parseable JSON"
    ),
    "query-expansion": Caller(_expansion, ([], []), 2),
    "hyde": Caller(_hyde, True, 2),
    "history-compaction": Caller(_compaction, ("", 0, 8), 2, "returned nothing for this batch"),
    "question-condensing": Caller(
        lambda p: _searcher(p)._condense_question(LONG, HISTORY), LONG, 2
    ),
    "intent": Caller(lambda p: _searcher(p)._classify_intent(LONG, None), QueryIntent(), 2),
    "contextual-enrichment": Caller(_enrichment, ["", ""], 4),
    "memory-extraction": Caller(_memory_extraction, [], 2),
    "wiki-page": Caller(
        _wiki_page, (None, 1, "the model returned no text"), 2, "returned an empty response"
    ),
}

_CALLER_SETTINGS = {
    "chat_model": "openai/gpt-x",
    "query_expansion_count": 2,
    "expansion_short_query_tokens": 0,
    "contextual_enrichment": True,
    "memory_enabled": True,
    "memory_auto_extract": True,
}


def caller_row(caller: Caller) -> Callable[[], str | None]:
    def check() -> str | None:
        provider, backend = _only_reasons()
        warnings = _Warnings()
        logging.getLogger("lilbee").addHandler(warnings)
        try:
            got = caller.run(provider)
        finally:
            logging.getLogger("lilbee").removeHandler(warnings)
        if got != caller.result:
            return f"result {got!r}"
        if backend.complete.call_count != caller.requests:
            return f"{backend.complete.call_count} requests"
        wanted = [caller.warning] if caller.warning else []
        if len(warnings.lines) != len(wanted) or any(
            part not in line for part, line in zip(wanted, warnings.lines, strict=True)
        ):
            return f"warnings {warnings.lines}"
        return None

    return check


def main() -> None:
    auth_mod.session_manager.token = "test-token-" + "x" * 40
    auth_mod.session_manager._initialized = True
    for engine, build in ENGINES.items():
        engine_rows(engine, build)
    name = "mlx:stream:on:room-read-for-the-longer-prompt"
    row(name, longer_prompt_row, max_reasoning_tokens=None)
    for name, call in SURFACES.items():
        row(f"surface:{name}:second-passes-limit", surface_row(call))
    for name, caller in CALLERS.items():
        row(f"caller:{name}:base-result", caller_row(caller), **_CALLER_SETTINGS)
    for state, name, reason in RESULTS:
        print(f"{state} {name}" + (f"  {reason}" if reason else ""))
    counts = {state: sum(1 for r in RESULTS if r[0] == state) for state in ("GREEN", "RED")}
    print(f"SUMMARY rows={len(RESULTS)} green={counts['GREEN']} red={counts['RED']}")


if __name__ == "__main__":
    main()

"""A wait for an engine ends when its client leaves or when lilbee stops."""

from __future__ import annotations

import asyncio
import json
import os
import signal
import subprocess
import sys
import textwrap
import threading
import time
from collections.abc import AsyncIterator, Callable, Iterator
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from litestar import Litestar
from mcp.server.mcpserver.exceptions import ToolError

from lilbee import mcp_server
from lilbee.app import services as app_services
from lilbee.app.services import set_services
from lilbee.core.config import cfg
from lilbee.providers.base import (
    PROVIDER_CLOSED_MESSAGE,
    SERVER_STOPPING_MESSAGE,
    ProviderError,
    ProviderErrorKind,
)
from lilbee.providers.fleet import request_transport
from lilbee.providers.fleet.client import LlamaServerClient
from lilbee.providers.fleet.engines import LLAMA
from lilbee.providers.fleet.provider import FleetProvider
from lilbee.providers.fleet.request_transport import RequestTransport
from lilbee.providers.roles import RerankMode, WorkerRole
from lilbee.retrieval.rerank_failure import rerank_failure
from lilbee.runtime.cancellation import (
    STOP_POLL_S,
    TaskCancelledError,
    stop_waits_on,
    wait_abandoned,
)
from lilbee.runtime.daemon_call import call_unless_stopped
from lilbee.server.handlers import rag
from lilbee.server.models import AskRequest
from lilbee.server.routes import search
from tests.conftest import make_mock_services
from tests.test_fleet_client import _embed_body
from tests.test_fleet_provider import _fake_client, _provider_with_clients

_HELD_S = 30.0
"""How long a parked engine call holds when no test lets it go."""
_PROMPT_S = 5.0
"""The time within which a wait that must end has ended."""
_CLIENTS = 50
_CALLER_THREAD = "lilbee-query-embed"


class _Loading:
    """An engine call that does not answer until the test says the engine is ready."""

    def __init__(self, answer: object = None) -> None:
        self.began = threading.Event()
        self.ready = threading.Event()
        self._answer = answer

    def __call__(self, *_args: Any, **_kwargs: Any) -> Any:
        self.began.set()
        self.ready.wait(_HELD_S)
        return self._answer


@pytest.fixture
def loading(monkeypatch: pytest.MonkeyPatch) -> Iterator[_Loading]:
    monkeypatch.setattr(cfg, "chat_mode", "search")
    monkeypatch.setattr(cfg, "query_expansion_count", 0)
    monkeypatch.setattr(cfg, "hyde", False)
    monkeypatch.setattr(cfg, "intent_routing", False)
    engine = _Loading(answer=[0.5])
    try:
        yield engine
    finally:
        engine.ready.set()
        set_services(None)


def _services_waiting_at(step: str, loading: _Loading) -> Any:
    """Services whose *step* of a query waits for the loading engine."""
    services = make_mock_services()
    if step == "embedding":
        services.embedder.embed_query.side_effect = loading
    else:
        services.store.ensure_servable.side_effect = loading
    services.store.search.return_value = []
    set_services(services)
    return services


async def _drive_and_leave(
    route: Any,
    loading: _Loading,
    scope_of: dict[str, Any],
    freed: threading.Event | None = None,
) -> list[int]:
    """Send one request to *route*, wait for its engine call, then disconnect.

    *freed* is the worker's end, which must come while the engine still loads.
    """
    app = Litestar(route_handlers=[route], logging_config=None)
    leave = asyncio.Event()
    body = scope_of.pop("body")
    sent = False

    async def receive() -> dict[str, Any]:
        nonlocal sent
        if not sent:
            sent = True
            return {"type": "http.request", "body": body, "more_body": False}
        await leave.wait()
        return {"type": "http.disconnect"}

    statuses: list[int] = []

    async def send(message: Any) -> None:
        if message["type"] == "http.response.start":
            statuses.append(message["status"])

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "scheme": "http",
        "server": ("test", 80),
        "client": ("test", 1),
        "root_path": "",
        "headers": [(b"content-type", b"application/json")],
        **scope_of,
    }
    request = asyncio.ensure_future(app(scope, receive, send))  # type: ignore[arg-type]
    try:
        assert await asyncio.to_thread(loading.began.wait, _PROMPT_S), "no engine call began"
        leave.set()
        done, _ = await asyncio.wait({request}, timeout=_PROMPT_S)
        assert done, "the request still waits for the engine after its client left"
        if freed is not None:
            assert await asyncio.to_thread(freed.wait, _PROMPT_S), "the worker still waits"
    finally:
        leave.set()
        loading.ready.set()
        await asyncio.gather(request, return_exceptions=True)
    return statuses


_SEARCHES = [("embedding", "lanterns"), ("index check", "lanterns"), ("index check", "hyde: lamps")]


@pytest.mark.parametrize(("step", "query"), _SEARCHES)
async def test_a_client_that_leaves_ends_its_http_search(
    step: str, query: str, loading: _Loading
) -> None:
    _services_waiting_at(step, loading)
    statuses = await _drive_and_leave(
        search.search_route,
        loading,
        {
            "method": "GET",
            "path": "/api/search",
            "query_string": str(httpx.QueryParams(q=query)).encode(),
            "body": b"",
        },
    )
    assert statuses == [499]


@pytest.mark.parametrize("step", ["embedding", "index check"])
async def test_a_client_that_leaves_ends_its_http_ask(step: str, loading: _Loading) -> None:
    _services_waiting_at(step, loading)
    await _drive_and_leave(
        search.ask_route,
        loading,
        {
            "method": "POST",
            "path": "/api/ask",
            "query_string": b"",
            "body": AskRequest(question="Where are the lanterns?").model_dump_json().encode(),
        },
    )


@pytest.mark.parametrize("step", ["embedding", "index check"])
async def test_a_client_that_leaves_frees_the_thread_of_its_ask_stream(
    step: str, loading: _Loading, monkeypatch: pytest.MonkeyPatch
) -> None:
    _services_waiting_at(step, loading)
    freed = threading.Event()
    resolve = rag._resolve_stream_context

    def watched(*args: Any, **kwargs: Any) -> Any:
        try:
            return resolve(*args, **kwargs)
        finally:
            freed.set()

    monkeypatch.setattr(rag, "_resolve_stream_context", watched)
    await _drive_and_leave(
        search.ask_stream_route,
        loading,
        {
            "method": "POST",
            "path": "/api/ask/stream",
            "query_string": b"",
            "body": AskRequest(question="Where are the lanterns?").model_dump_json().encode(),
        },
        freed=freed,
    )


@pytest.mark.parametrize(("step", "query"), _SEARCHES)
async def test_a_cancelled_mcp_search_frees_its_thread(
    step: str, query: str, loading: _Loading
) -> None:
    _services_waiting_at(step, loading)
    freed = threading.Event()

    def watched() -> None:
        try:
            mcp_server.search(query)
        finally:
            freed.set()

    call = asyncio.ensure_future(mcp_server._offload_sync(watched)())
    assert await asyncio.to_thread(loading.began.wait, _PROMPT_S), "no engine call began"
    call.cancel()
    assert await asyncio.to_thread(freed.wait, _PROMPT_S), "the MCP thread still waits"


def _ended(work: Callable[[], object]) -> tuple[threading.Thread, list[object]]:
    """Run *work* on a thread; the list gets its value or the error that ended it."""
    outcome: list[object] = []

    def run() -> None:
        try:
            outcome.append(work())
        except BaseException as exc:
            outcome.append(exc)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return thread, outcome


_CALLS: dict[str, tuple[WorkerRole, Callable[[FleetProvider], object]]] = {
    "embed": (WorkerRole.EMBED, lambda p: p.embed(["lanterns"])),
    "count": (WorkerRole.EMBED, lambda p: p.count_tokens("lanterns")),
    "rerank": (WorkerRole.RERANK, lambda p: p.rerank("lanterns", ["a"])),
    "chat count": (WorkerRole.CHAT, lambda p: p.count_chat_text_tokens("lanterns")),
    "chat": (WorkerRole.CHAT, lambda p: p.chat([{"role": "user", "content": "lanterns"}])),
    "chat stream": (
        WorkerRole.CHAT,
        lambda p: list(p.chat([{"role": "user", "content": "lanterns"}], stream=True)),
    ),
}


def _engine_client(
    loading: _Loading, role: WorkerRole, sends: list[bool], left: threading.Event
) -> LlamaServerClient:
    """A real client whose engine answers only once *loading* is ready.

    *sends* gets one entry per request: whether *left* was set when it arrived.
    """

    def answer() -> httpx.Response:
        return httpx.Response(200, json=_embed_body([[0.5]]))

    def direct(_request: httpx.Request) -> httpx.Response:
        sends.append(left.is_set())
        loading.began.set()
        loading.ready.wait(_HELD_S)
        return answer()

    async def cancellable(_request: httpx.Request) -> httpx.Response:
        sends.append(left.is_set())
        loading.began.set()
        while not loading.ready.is_set():
            await asyncio.sleep(0.02)
        return answer()

    transport = RequestTransport(httpx.MockTransport(direct), httpx.MockTransport(cancellable))
    return LlamaServerClient(
        "http://gpu0",
        "test-model",
        http=httpx.Client(transport=transport, base_url="http://gpu0"),
        profile=LLAMA.request_profile(role),
        rerank_mode=RerankMode.LLM if role is WorkerRole.RERANK else None,
    )


@pytest.mark.parametrize(
    ("stop", "sentence"),
    [("stop_waiting", SERVER_STOPPING_MESSAGE), ("shutdown", PROVIDER_CLOSED_MESSAGE)],
)
@pytest.mark.parametrize("call", list(_CALLS))
def test_a_stop_of_lilbee_ends_a_wait_for_the_engine_with_a_plain_sentence(
    call: str, stop: str, sentence: str, loading: _Loading, monkeypatch: pytest.MonkeyPatch
) -> None:
    role, work = _CALLS[call]
    provider = _provider_with_clients(
        {role: [_engine_client(loading, role, [], threading.Event())]}
    )
    monkeypatch.setattr(provider, "_chat_serves", lambda _model: True)
    thread, outcome = _ended(lambda: work(provider))
    assert loading.began.wait(_PROMPT_S), outcome

    getattr(provider, stop)()
    thread.join(_PROMPT_S)

    assert not thread.is_alive(), "the caller still waits for the engine"
    assert isinstance(outcome[0], ProviderError), outcome
    assert str(outcome[0]) == sentence
    assert outcome[0].public_message == sentence


def test_a_stop_reads_an_answer_that_already_arrives_to_its_end() -> None:
    stop = threading.Event()

    async def pieces() -> AsyncIterator[bytes]:
        yield b"first "
        stop.set()
        await asyncio.sleep(STOP_POLL_S * 3)
        yield b"last"

    async def engine(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=pieces())

    mock = httpx.MockTransport(engine)
    with (
        httpx.Client(transport=RequestTransport(mock, mock)) as http,
        stop_waits_on(stop),
        http.stream("GET", "http://gpu0/v1") as resp,
    ):
        assert b"".join(resp.iter_bytes()) == b"first last"


def test_only_a_request_of_an_engine_that_may_load_takes_the_path_that_a_stop_cuts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths: list[str] = []

    def engine(path: str) -> httpx.MockTransport:
        def answer(_request: httpx.Request) -> httpx.Response:
            paths.append(path)
            return httpx.Response(200)

        return httpx.MockTransport(answer)

    stop = threading.Event()
    transport = RequestTransport(engine("direct"), engine("cancellable"))
    with httpx.Client(transport=transport, base_url="http://gpu0") as http:
        with stop_waits_on(stop):
            http.get("/running")
            http.post("/v1/embeddings")
            http.post("/v1/embeddings")
            monkeypatch.setattr(request_transport, "_LOADED_FOR_S", 0.0)
            http.post("/v1/embeddings")
        stop.set()
        with stop_waits_on(stop), pytest.raises(TaskCancelledError):
            http.post("/v1/embeddings")

    assert paths == ["cancellable", "cancellable", "direct", "cancellable"]


def test_a_stop_never_shows_the_text_of_a_closed_client(loading: _Loading) -> None:
    client = _fake_client()
    provider = _provider_with_clients({WorkerRole.EMBED: [client]})

    def closed_under_the_caller(_texts: list[str]) -> None:
        provider.stop_waiting()
        raise RuntimeError("Cannot send a request, as the client has been closed.")

    client.embed.side_effect = closed_under_the_caller

    with pytest.raises(ProviderError, match=SERVER_STOPPING_MESSAGE):
        provider.embed(["lanterns"])
    assert not provider._has_failure_record(WorkerRole.EMBED)


def test_an_error_while_lilbee_runs_keeps_its_own_text(loading: _Loading) -> None:
    client = _fake_client()
    client.embed.side_effect = RuntimeError("the vectors are not numbers")
    provider = _provider_with_clients({WorkerRole.EMBED: [client]})

    with pytest.raises(RuntimeError, match="the vectors are not numbers"):
        provider.embed(["lanterns"])


def _waiting_threads() -> int:
    return [thread.name for thread in threading.enumerate()].count(_CALLER_THREAD)


def _all_gone(deadline_s: float = _PROMPT_S) -> bool:
    end = time.monotonic() + deadline_s
    while _waiting_threads():
        if time.monotonic() > end:
            return False
        time.sleep(0.02)
    return True


def test_a_client_that_leaves_does_not_end_the_shared_work_of_the_fleet() -> None:
    left = threading.Event()
    left.set()
    seen: list[bool] = []
    provider = _provider_with_clients({})
    provider._run_fleet_work = lambda: None  # type: ignore[method-assign]
    with stop_waits_on(left):
        assert wait_abandoned()
        provider._start_warm("warm", lambda: seen.append(wait_abandoned()))
    assert provider._warm_thread is not None
    provider._warm_thread.join(_PROMPT_S)
    assert seen == [False]


def test_a_waiting_thread_sends_the_request_that_a_left_caller_did_not() -> None:
    client = _engine_client(_Loading(), WorkerRole.EMBED, [], threading.Event())
    first_in = threading.Event()
    second_waits = threading.Event()

    def left_caller() -> str:
        first_in.set()
        second_waits.wait(_PROMPT_S)
        raise TaskCancelledError

    first, first_outcome = _ended(lambda: client._single_flight(("k",), left_caller))
    assert first_in.wait(_PROMPT_S)
    second, second_outcome = _ended(lambda: client._single_flight(("k",), lambda: "answer"))
    time.sleep(STOP_POLL_S)
    second_waits.set()
    first.join(_PROMPT_S)
    second.join(_PROMPT_S)

    assert isinstance(first_outcome[0], TaskCancelledError)
    assert second_outcome == ["answer"]


@pytest.mark.parametrize("end", ["ready", "stop"])
@pytest.mark.parametrize("phase", ["before the send", "the engine holds the request"])
def test_fifty_clients_that_leave_during_a_load_leave_nothing_behind(
    phase: str, end: str, loading: _Loading, monkeypatch: pytest.MonkeyPatch
) -> None:
    sends: list[bool] = []
    left = threading.Event()
    client = _engine_client(loading, WorkerRole.EMBED, sends, left)
    provider = _provider_with_clients({WorkerRole.EMBED: [client]})
    fleet_up = threading.Event()
    pool_of = provider._live_pool

    def live_pool(role: WorkerRole) -> Any:
        fleet_up.wait(_HELD_S)
        return pool_of(role)

    if phase == "before the send":
        monkeypatch.setattr(provider, "_live_pool", live_pool)

    def ask() -> object:
        return call_unless_stopped(lambda: provider.embed(["lanterns"]), left, name=_CALLER_THREAD)

    assert _all_gone(), _waiting_threads()
    callers = [_ended(ask) for _ in range(_CLIENTS)]
    started = time.monotonic() + _PROMPT_S
    while _waiting_threads() < _CLIENTS or (phase != "before the send" and len(sends) < _CLIENTS):
        assert time.monotonic() < started, (_waiting_threads(), len(sends))
        time.sleep(0.02)

    left.set()
    for thread, _ in callers:
        thread.join(_PROMPT_S)
        assert not thread.is_alive()
    # A wait for the engine's answer ends with its client; a wait for the fleet ends with it.
    held = phase == "before the send"
    if not held:
        assert _all_gone(), _waiting_threads()
    stay = _waiting_threads()

    if end == "stop":
        provider.stop_waiting()
    # A stop of the process ends the engine too, which answers every held request.
    fleet_up.set()
    loading.ready.set()
    gone = _all_gone()
    print(f"{phase}/{end}: threads after {_CLIENTS} left={stay} sends_after_left={sum(sends)}")

    assert gone, _waiting_threads()
    assert sum(sends) == 0, "a client that left still sent its request"
    assert len(sends) == (0 if held else _CLIENTS)


def test_a_server_stop_keeps_its_sentence_through_the_shutdown_that_follows() -> None:
    client = _fake_client()
    provider = _provider_with_clients({WorkerRole.EMBED: [client]})

    def closed_under_the_caller(_texts: list[str]) -> None:
        provider.stop_waiting()
        provider.shutdown()
        raise RuntimeError("Cannot send a request, as the client has been closed.")

    client.embed.side_effect = closed_under_the_caller

    with pytest.raises(ProviderError) as raised:
        provider.embed(["lanterns"])
    assert str(raised.value) == SERVER_STOPPING_MESSAGE


@pytest.mark.parametrize(
    ("stops", "sentence"), [(True, SERVER_STOPPING_MESSAGE), (False, PROVIDER_CLOSED_MESSAGE)]
)
def test_a_server_stop_during_a_reload_picks_the_sentence_of_the_server(
    stops: bool, sentence: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _fake_client()
    provider = _provider_with_clients({WorkerRole.EMBED: [client]})
    services = make_mock_services(provider=provider)

    def during_the_reload(_services: app_services.Services) -> None:
        if stops:
            app_services.answer_provider_waiters()

    monkeypatch.setattr(app_services.Services, "cancel_background_tasks", during_the_reload)
    set_services(services)
    monkeypatch.setattr(app_services, "_server_exit", app_services._ServerExit())

    app_services.reset_services()

    client.embed.side_effect = RuntimeError("the client has been closed")
    with pytest.raises(ProviderError) as raised:
        provider.embed(["lanterns"])
    assert str(raised.value) == sentence


@pytest.mark.parametrize("sentence", [SERVER_STOPPING_MESSAGE, PROVIDER_CLOSED_MESSAGE])
def test_a_rerank_that_a_stop_cuts_names_the_stop_as_the_cause(sentence: str) -> None:
    cut = ProviderError(sentence, kind=ProviderErrorKind.STARTING, public_message=sentence)

    warning = rerank_failure(cut)

    assert warning.message.endswith(sentence)
    assert "still starting" not in warning.message
    assert "in a moment" not in warning.remedy


def test_a_stop_ends_a_wait_on_the_fleet_work_with_a_sentence_for_the_client() -> None:
    provider = _provider_with_clients({})
    provider.stop_waiting()
    work = MagicMock()
    work.wait_unless_woken.return_value = False

    with pytest.raises(ProviderError) as raised:
        provider._join_fleet_work(work)
    assert raised.value.public_message == SERVER_STOPPING_MESSAGE


def test_the_fleet_work_does_not_take_the_stop_of_the_caller_that_starts_it() -> None:
    left = threading.Event()
    left.set()
    seen: list[bool] = []
    provider = _provider_with_clients({})
    provider._next_fleet_step = lambda: seen.append(wait_abandoned())  # type: ignore[method-assign]
    with stop_waits_on(left), provider._lock:
        work = provider._start_fleet_work()
    work.result()
    assert seen == [False]


def test_a_caller_that_left_sends_a_loaded_engine_nothing() -> None:
    sends: list[bool] = []
    loading = _Loading()
    loading.ready.set()
    left = threading.Event()
    client = _engine_client(loading, WorkerRole.EMBED, sends, left)
    client.embed(["lanterns"])
    left.set()

    with stop_waits_on(left), pytest.raises(TaskCancelledError):
        client.embed(["lanterns"])
    assert len(sends) == 1


def test_a_caller_that_asks_after_the_slot_clears_finds_the_failure() -> None:
    client = _engine_client(_Loading(), WorkerRole.EMBED, [], threading.Event())
    held: list[bool] = []

    def fail() -> None:
        raise ValueError("no verdict")

    with pytest.raises(ValueError, match="no verdict"):
        client._single_flight(
            ("k",), fail, on_failure=lambda _exc: held.append(("k",) in client._flights)
        )
    assert held == [True]


def test_the_intent_classification_takes_the_cancel_of_its_search(
    loading: _Loading, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cfg, "intent_routing", True)
    services = make_mock_services()
    services.embedder.embed_query.return_value = [0.5]
    services.store.search.return_value = []
    cancel = threading.Event()

    services.searcher.search_report("how many lanterns are there", cancel=cancel)

    classify = services.provider.chat.call_args_list[0]
    assert classify.kwargs["cancel"] is cancel


@pytest.mark.parametrize("stdin", ["stays open", "closes", "reply fails"])
def test_a_signalled_stdio_server_ends_with_the_status_of_its_signal(
    stdin: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(mcp_server, "_STOP_REPLY_S", 0.2 if stdin == "stays open" else _HELD_S)
    replied: list[bool] = []

    class _Server:
        calls_in_work = 1

        async def run_stdio_async(self) -> None:
            assert app_services.request_server_exit(143)
            await asyncio.sleep(0)
            replied.append(True)
            if stdin == "stays open":
                await asyncio.Event().wait()
            if stdin == "reply fails":
                raise ExceptionGroup("the client has gone", [BrokenPipeError()])

    with pytest.raises(SystemExit) as stopped:
        asyncio.run(_serve_within(_Server(), _HELD_S / 3))
    assert stopped.value.code == 143
    assert replied == [True]
    assert not app_services.request_server_exit(143)


async def _serve_within(server: object, seconds: float) -> None:
    """Serve *server* over stdio; fail when the server does not end in *seconds*."""
    await asyncio.wait_for(mcp_server._serve_stdio(server), seconds)  # type: ignore[arg-type]


def test_a_signalled_stdio_server_with_no_call_in_work_leaves_at_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(mcp_server, "_STOP_REPLY_S", _HELD_S)

    class _Server:
        calls_in_work = 0

        async def run_stdio_async(self) -> None:
            assert app_services.request_server_exit(143)
            await asyncio.Event().wait()

    with pytest.raises(SystemExit) as stopped:
        asyncio.run(_serve_within(_Server(), _HELD_S / 3))
    assert stopped.value.code == 143


def test_an_error_of_the_stdio_run_with_no_signal_before_it_keeps_its_message() -> None:
    class _Server:
        calls_in_work = 0

        async def run_stdio_async(self) -> None:
            raise ExceptionGroup("the run failed", [BrokenPipeError()])

    with pytest.raises(ExceptionGroup, match="the run failed"):
        asyncio.run(_serve_within(_Server(), _HELD_S))


@pytest.mark.parametrize("fails", [False, True])
def test_a_tool_call_counts_as_in_work_until_it_ends(fails: bool) -> None:
    server = mcp_server.LilbeeMCP("probe")
    seen: list[int] = []

    def probe() -> str:
        seen.append(server.calls_in_work)
        if fails:
            raise ValueError("no lanterns")
        return "lit"

    server.add_tool(probe)
    call = server.call_tool("probe", {})
    if fails:
        with pytest.raises(ToolError, match="Error executing tool probe"):
            asyncio.run(call)
    else:
        asyncio.run(call)
    assert seen == [1]
    assert server.calls_in_work == 0


def test_two_tool_calls_at_once_both_count_as_in_work() -> None:
    server = mcp_server.LilbeeMCP("probe")
    entered: list[None] = []

    async def drive() -> None:
        both, release = asyncio.Event(), asyncio.Event()

        async def probe() -> str:
            entered.append(None)
            if len(entered) == 2:
                both.set()
            await release.wait()
            return "lit"

        server.add_tool(probe)
        calls = [asyncio.create_task(server.call_tool("probe", {})) for _ in range(2)]
        await asyncio.wait_for(both.wait(), _HELD_S)
        assert server.calls_in_work == 2
        release.set()
        await asyncio.gather(*calls)

    asyncio.run(drive())
    assert server.calls_in_work == 0


@pytest.mark.parametrize("tool", ["sync", "add", "import", "rebuild"])
def test_a_sync_that_a_server_stop_cuts_replies_with_the_stop_sentence(
    tool: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cut = AsyncMock(side_effect=app_services.ServicesStoppingError())
    registered = MagicMock(reached_corpus=True, refused=[])
    monkeypatch.setattr("lilbee.data.ingest.sync", cut)
    monkeypatch.setattr("lilbee.app.dataset.import_from_path", cut)
    monkeypatch.setattr("lilbee.app.ingest.register_sources", lambda *_a, **_k: registered)
    calls = {
        "sync": (mcp_server.sync, "error"),
        "add": (lambda: mcp_server.add([str(tmp_path)]), "error"),
        "import": (lambda: mcp_server.import_dataset("pages.jsonl"), "error"),
        "rebuild": (lambda: mcp_server._rebuild_when(True), "rebuild_error"),
    }
    call, key = calls[tool]

    reply = asyncio.run(call())

    assert reply[key] == app_services.SERVICES_STOPPING_MESSAGE
    cut.assert_awaited_once()


def test_the_stdio_server_leaves_an_exit_that_run_main_keeps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    held: list[object] = []
    kept = asyncio.Event()

    def keep(stop: SystemExit) -> bool:
        held.append(stop.code)
        kept.set()
        return True

    monkeypatch.setattr(mcp_server, "_STOP_REPLY_S", 0.0)
    monkeypatch.setattr(mcp_server, "hold_exit", keep)

    survived: list[bool] = []

    class _Server:
        calls_in_work = 1

        async def run_stdio_async(self) -> None:
            assert app_services.request_server_exit(143)
            await asyncio.wait_for(kept.wait(), _HELD_S)
            await asyncio.sleep(0.05)
            survived.append(True)

    with pytest.raises(SystemExit) as stopped:
        asyncio.run(_serve_within(_Server(), _HELD_S))
    assert stopped.value.code == 143
    assert held == [143]
    assert survived == [True], "the exit that run_main keeps left the loop"


_STDIO_SERVER = """
import signal, sys, threading
from types import SimpleNamespace

# A test run in the background can start this process with these two ignored.
signal.signal(signal.SIGHUP, signal.SIG_DFL)
signal.signal(signal.SIGINT, signal.default_int_handler)

from lilbee import mcp_server
from lilbee.app.services import set_services
from lilbee.cli.app import app
from lilbee.providers.base import SERVER_STOPPING_MESSAGE, ProviderError

stopped = threading.Event()


def search_report(*_args, **_kwargs):
    print("waiting", file=sys.stderr, flush=True)
    stopped.wait(30)
    raise ProviderError(SERVER_STOPPING_MESSAGE, public_message=SERVER_STOPPING_MESSAGE)


set_services(
    SimpleNamespace(
        provider=SimpleNamespace(stop_waiting=stopped.set, shutdown=lambda: None),
        searcher=SimpleNamespace(search_report=search_report),
        store=SimpleNamespace(close=lambda: None),
        cancel_background_tasks=lambda: None,
    )
)
mcp_server._build_services = lambda: None
app(["mcp"])
"""


@pytest.mark.skipif(sys.platform == "win32", reason="Windows sends no SIGTERM to a process")
@pytest.mark.parametrize("client", ["reads", "has gone"])
@pytest.mark.parametrize("name", ["SIGTERM", "SIGINT", "SIGHUP"])
def test_a_stopped_mcp_server_ends_with_the_status_of_its_signal(
    name: str, client: str, tmp_path: Path
) -> None:
    script = tmp_path / "stdio_server.py"
    script.write_text(textwrap.dedent(_STDIO_SERVER), encoding="utf-8")
    server = subprocess.Popen(
        [sys.executable, str(script)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        env={**os.environ, "LILBEE_DATA": str(tmp_path / "data")},
    )
    waiting = threading.Event()
    errors: list[str] = []

    def read_errors() -> None:
        for line in server.stderr:  # type: ignore[union-attr]
            errors.append(line)
            if line.strip() == "waiting":
                waiting.set()

    threading.Thread(target=read_errors, daemon=True).start()

    def say(message: dict[str, Any]) -> None:
        server.stdin.write(json.dumps({"jsonrpc": "2.0", **message}) + "\n")  # type: ignore[union-attr]
        server.stdin.flush()  # type: ignore[union-attr]

    number = getattr(signal, name)
    try:
        info = {"name": "probe", "version": "1"}
        opening = {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": info}
        say({"id": 1, "method": "initialize", "params": opening})
        assert server.stdout.readline(), errors  # type: ignore[union-attr]
        say({"method": "notifications/initialized"})
        call = {"name": "search", "arguments": {"query": "lanterns"}}
        say({"id": 2, "method": "tools/call", "params": call})
        assert waiting.wait(60), errors
        if client == "has gone":
            server.stdout.close()  # type: ignore[union-attr]
        server.send_signal(number)
        if client == "has gone":
            server.stdin.close()  # type: ignore[union-attr]
        assert server.wait(60) == 128 + number, errors
        if client == "reads":
            assert SERVER_STOPPING_MESSAGE in server.stdout.read(), errors  # type: ignore[union-attr]
    finally:
        server.kill()
        server.wait()

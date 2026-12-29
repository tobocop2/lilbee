"""A failed turn names its reason in a response, and nothing a model server wrote."""

from __future__ import annotations

import json
import logging
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest
from litestar.testing import TestClient

from lilbee.app.services import build_services, get_services, set_services
from lilbee.cli.tui.screens import chat
from lilbee.core.client_text import UNEXPECTED_FAILURE_MESSAGE, for_client, full_text
from lilbee.core.config import cfg
from lilbee.providers.backends.liter_llm import errors as liter_errors
from lilbee.providers.base import ProviderError, ProviderErrorKind
from lilbee.providers.fleet import devices
from lilbee.providers.fleet.devices import require_clean_probe_exit
from lilbee.providers.fleet.swap_manager import SwapManager
from lilbee.providers.roles import WorkerRole
from lilbee.providers.warm_progress import WarmLease
from lilbee.retrieval.reasoning import StreamToken
from lilbee.runtime.cancellation import CancelSignal
from lilbee.server.app import create_app
from lilbee.server.auth import session_manager
from lilbee.server.chat_completions_api.errors import (
    response_message,
)
from tests._chat_turn_rig import (
    MODEL,
    SURFACES,
    OneEngineProvider,
    chat_client,
    engine,
    stream_frame,
)
from tests.test_added_server_chat import _add_server, _turn

_PATH = "/opt/engine/secret.gguf"
_TOKEN = "sk-planted0123456789abcdefghij"
_SERVER_TEXT = json.dumps({"error": {"message": f"bad {_PATH} key {_TOKEN}", "code": 500}})
_REFUSAL = json.dumps({"error": {"message": f"bad {_PATH} key {_TOKEN}", "code": 400}})
_WORD = stream_frame({"content": "Bed"})
_HTTP = [s for s in SURFACES if s.startswith(("api-", "completions", "messages"))]
_STREAMS = [s for s in _HTTP if s.endswith("-stream")]


def _assert_reason(shown: str, reason: str) -> None:
    assert reason in shown, shown
    assert _PATH not in shown and _TOKEN not in shown, shown
    assert "127.0.0.1" not in shown, shown


@pytest.mark.parametrize("surface", _STREAMS)
@pytest.mark.parametrize(
    ("frames", "reason"),
    [
        ((_WORD,), "the answer is cut"),
        ((), "stopped before it answered"),
        ((f"data: {_SERVER_TEXT}\n\n",), "reported an error"),
    ],
    ids=["cut", "before the first word", "error event"],
)
async def test_a_stream_names_why_it_failed(
    turn_env,
    surface: str,
    frames: tuple[str, ...],
    reason: str,
) -> None:
    with engine(*frames) as url:
        set_services(build_services(cfg, provider=OneEngineProvider(url)))
        shown = await _turn(surface)

    _assert_reason(shown, reason)


@pytest.mark.parametrize("surface", _HTTP)
async def test_a_refused_request_names_its_status(turn_env, surface: str) -> None:
    with engine(refusal=(400, _REFUSAL)) as url:
        set_services(build_services(cfg, provider=OneEngineProvider(url)))
        shown = await _turn(surface)

    _assert_reason(shown, "refused the request (HTTP 400)")


@pytest.mark.parametrize("surface", _HTTP)
@pytest.mark.parametrize(
    ("status", "reason"),
    [
        (404, "answered 404"),
        (422, "HTTP 422"),
        (418, "provider rejected the request for box/garden"),
    ],
)
async def test_an_added_server_that_refuses_is_named_without_its_address(
    server_env,
    surface: str,
    status: int,
    reason: str,
) -> None:
    with engine(listed=("garden",), refusal=(status, _REFUSAL)) as url:
        _add_server(url)
        set_services(build_services(cfg))
        shown = await _turn(surface)

    _assert_reason(shown, reason)


def _library_error(name: str, text: str, status: int = 400) -> Exception:
    """An error of the provider library, which lilbee knows by its class name."""
    error = type(name, (Exception,), {})(text)
    error.message, error.status = text, status
    return error


_LEAK = f"at {_PATH} key {_TOKEN} http://127.0.0.1:1"
_PRESET = liter_errors.PresetCall("http://127.0.0.1:1", WorkerRole.CHAT)
_LIBRARY_FAILURES = {
    "not found": (_library_error("NotFoundError", _LEAK), "answered 404", {"preset": _PRESET}),
    "422": (_library_error("BadRequestError", _LEAK, 422), "HTTP 422", {}),
    "unreadable": (_library_error("SerializationError", _LEAK), "could not read", {}),
    "schema": (
        _library_error("BadRequestError", f"bad json_schema {_LEAK}"),
        "refused the JSON schema",
        {"schema_requested": True},
    ),
    "unknown": (_library_error("Odd", _LEAK), "request to the server for box/garden failed", {}),
    # A connection failure: without its own words the response gets the general text.
    "network": (
        _library_error("NetworkError", _LEAK),
        "reach the provider",
        {},
    ),
}


@pytest.mark.parametrize("case", _LIBRARY_FAILURES)
def test_a_library_failure_gives_a_response_its_own_words(case: str) -> None:
    error, reason, options = _LIBRARY_FAILURES[case]

    failure = liter_errors._provider_error("Chat failed", error, "box/garden", **options)
    if case == "schema":
        assert "box/garden" in failure.client_message

    _assert_reason(response_message(failure), reason)


def test_an_engine_that_does_not_respond_is_named() -> None:
    from lilbee.providers.fleet.provider import _raise_no_healthy_replica

    with pytest.raises(ProviderError) as caught:
        _raise_no_healthy_replica(OSError(_LEAK))

    assert caught.value.public_message == str(caught.value)
    _assert_reason(response_message(caught.value), "not responding")


def test_an_engine_schema_refusal_leaves_the_engine_text_out_of_a_response() -> None:
    schema = {"type": "json_schema", "json_schema": {"name": "a", "schema": {}}}
    with (
        engine(refusal=(400, f"bad json_schema {_LEAK}")) as url,
        pytest.raises(ProviderError) as caught,
    ):
        chat_client(url).chat_result(
            [{"role": "user", "content": "Q"}], options={"response_format": schema}
        )

    _assert_reason(response_message(caught.value), "refused the JSON schema")


async def test_the_terminal_app_keeps_the_text_that_came_just_before_an_error(
    turn_env, monkeypatch
) -> None:
    # No timed flush: only the last one can put the word on the screen.
    monkeypatch.setattr("lilbee.cli.tui.screens.chat._STREAM_FLUSH_INTERVAL", 3600.0)
    with engine(_WORD, f"data: {_SERVER_TEXT}\n\n", "data: [DONE]\n\n") as url:
        set_services(build_services(cfg, provider=OneEngineProvider(url)))
        turn = SURFACES["tui"]()

        async with turn.ready():
            await turn.start("Where are the seedlings?")
            await turn.answer()
            rendered = turn._turn.widget._content_widget.source

    assert rendered.index("Bed") < rendered.index("stopped with an error")


@pytest.mark.parametrize(
    ("kind", "status"),
    [(ProviderErrorKind.BAD_REQUEST, 400), (ProviderErrorKind.ENGINE_MISSING, 503)],
)
def test_a_refusal_outside_the_chat_routes_gives_a_response_its_own_words(
    turn_env, monkeypatch, kind: ProviderErrorKind, status: int
) -> None:
    async def _refuse(*_args: object, **_kwargs: object) -> None:
        raise ProviderError(
            f"server said {_PATH}",
            kind=kind,
            public_message="The model server refused the request.",
        )

    monkeypatch.setattr("lilbee.server.handlers.search", _refuse)
    with TestClient(create_app()) as client:
        response = client.get(
            "/api/search?q=seeds",
            headers={"Authorization": f"Bearer {session_manager.token}"},
        )

    assert response.status_code == status
    assert response.json()["detail"] == "The model server refused the request."


_NON_STREAMS = ["api-chat", "api-ask", "mcp-ask"]


@pytest.mark.parametrize("surface", _NON_STREAMS)
async def test_the_log_holds_the_cause_of_a_refused_turn(turn_env, caplog, surface: str) -> None:
    caplog.set_level(logging.WARNING, logger="lilbee")
    refusal = (500, json.dumps({"error": {"message": "the seed store is corrupt"}}))
    with engine(refusal=refusal) as url:
        set_services(build_services(cfg, provider=OneEngineProvider(url)))

        shown = await _turn(surface)

    assert "seed store" not in shown
    records = [r for r in caplog.records if r.name.startswith("lilbee.")]
    assert any("seed store is corrupt" in str(r.exc_info[1]) for r in records if r.exc_info)


@pytest.mark.parametrize("surface", _NON_STREAMS)
@pytest.mark.parametrize("log_holds", ["output", ""], ids=["engine log", "empty engine log"])
async def test_a_dead_engine_puts_no_path_or_output_in_a_response(
    turn_env, tmp_path, surface: str, log_holds: str
) -> None:
    engine_log = tmp_path / "planted-engine.log"
    engine_log.write_text(log_holds, encoding="utf-8")
    died = f"upstream command exited prematurely: {_PATH} key {_TOKEN}"
    with engine(refusal=(502, died)) as url:
        provider = OneEngineProvider(url)
        for client in provider._clients[WorkerRole.CHAT]:
            client.engine_log = engine_log
        set_services(build_services(cfg, provider=provider))

        shown = await _turn(surface)

    assert "planted-engine.log" not in shown
    assert _PATH not in shown and _TOKEN not in shown
    assert "HTTP 502" in shown


@pytest.mark.parametrize("surface", ["api-chat", "api-ask", "mcp-ask"])
async def test_the_log_holds_a_failure_that_is_not_from_a_provider(
    turn_env, monkeypatch, caplog, surface: str
) -> None:
    caplog.set_level(logging.WARNING, logger="lilbee")

    def broken(*_args: object, **_kwargs: object) -> None:
        raise OSError("the seed store is gone")

    monkeypatch.setattr(OneEngineProvider, "chat", broken)
    with engine() as url:
        set_services(build_services(cfg, provider=OneEngineProvider(url)))
        shown = await _turn(surface)

    logged = [r for r in caplog.records if r.getMessage() == "Chat request failed"]
    assert any("seed store is gone" in str(r.exc_info[1]) for r in logged if r.exc_info)
    assert "seed store is gone" not in shown, shown
    assert UNEXPECTED_FAILURE_MESSAGE in shown, shown


_PUBLIC = "The seed box is closed. Open it and ask again."


def _lines_about(caplog, text: str) -> list[str]:
    """The log lines that carry the error with *text*."""
    return [
        record.getMessage()
        for record in caplog.records
        if record.exc_info and text in str(record.exc_info[1])
    ]


@pytest.mark.parametrize("surface", _NON_STREAMS)
@pytest.mark.parametrize(
    ("error", "line"),
    [
        (
            ProviderError(_PUBLIC, kind=ProviderErrorKind.CAPACITY, public_message=_PUBLIC),
            "Chat backend failure (capacity)",
        ),
        (for_client(RuntimeError(_PUBLIC)), "Chat request failed"),
    ],
    ids=["provider", "other"],
)
async def test_a_failed_turn_is_logged_when_the_reply_holds_its_whole_reason(
    turn_env, monkeypatch, caplog, surface: str, error: Exception, line: str
) -> None:
    caplog.set_level(logging.WARNING, logger="lilbee")

    def broken(*_args: object, **_kwargs: object) -> None:
        raise error

    monkeypatch.setattr(OneEngineProvider, "chat", broken)
    with engine() as url:
        set_services(build_services(cfg, provider=OneEngineProvider(url)))
        shown = await _turn(surface)

    assert _PUBLIC in shown, shown
    assert _lines_about(caplog, _PUBLIC) == [line]


@pytest.mark.parametrize("surface", ["api-chat-stream", "api-ask-stream"])
async def test_a_failed_stream_logs_its_cause_once(
    turn_env, monkeypatch, caplog, surface: str
) -> None:
    caplog.set_level(logging.WARNING, logger="lilbee")
    error = ProviderError(
        f"broken at {_PATH}", kind=ProviderErrorKind.CONNECTION, public_message=_PUBLIC
    )

    def broken(*_args: object, **_kwargs: object) -> None:
        raise error

    monkeypatch.setattr(OneEngineProvider, "chat", broken)
    with engine() as url:
        set_services(build_services(cfg, provider=OneEngineProvider(url)))
        shown = await _turn(surface)

    _assert_reason(shown, _PUBLIC)
    assert _lines_about(caplog, _PATH) == ["Chat backend failure (connection)"]


def test_a_search_that_waits_for_its_engine_logs_its_cause_once(
    turn_env, monkeypatch, caplog
) -> None:
    caplog.set_level(logging.WARNING, logger="lilbee")

    async def _refuse(*_args: object, **_kwargs: object) -> None:
        raise ProviderError(
            f"waits for {_PATH}", kind=ProviderErrorKind.STARTING, public_message=_PUBLIC
        )

    monkeypatch.setattr("lilbee.server.handlers.search", _refuse)
    with TestClient(create_app()) as client:
        response = client.get(
            "/api/search?q=seeds",
            headers={"Authorization": f"Bearer {session_manager.token}"},
        )

    assert (response.status_code, response.json()["detail"]) == (503, _PUBLIC)
    assert _lines_about(caplog, _PATH) == ["Search failed"]


def _dead_engine_provider(url: str, tmp_path: Path) -> OneEngineProvider:
    """A provider whose engine has a log that no response may name or quote."""
    provider = OneEngineProvider(url)
    engine_log = tmp_path / "planted-engine.log"
    engine_log.write_text("PLANTEDOUTPUT", encoding="utf-8")
    for client in provider._clients[WorkerRole.CHAT]:
        client.engine_log = engine_log
    return provider


def _assert_nothing_planted(shown: str) -> None:
    assert "planted-engine.log" not in shown and "PLANTEDOUTPUT" not in shown, shown
    assert _PATH not in shown and _TOKEN not in shown, shown


_DIED = f"upstream command exited prematurely: {_PATH} key {_TOKEN}"


def _load_on_the_request(monkeypatch) -> None:
    """Make the next chat request load its model, on the engine of the rig."""
    loading: list[None] = []

    def load(self: OneEngineProvider, _work: object) -> None:
        loading.append(None)
        self._warm_role_clients(WorkerRole.CHAT, self._clients[WorkerRole.CHAT])

    def switch(
        self: OneEngineProvider, wanted: str, deadline: float, cancel: CancelSignal | None = None
    ) -> object:
        return self._try_chat_model(wanted, MODEL, 0, deadline, cancel)

    stubs = {
        "_chat_serves": lambda *_a: bool(loading),
        "_role_launches": lambda *_a: [object()],
        "_await_chat_load": load,
        "_wait_chat_idle": lambda *_a: None,
        "_start_chat_trial": lambda self, trial, _writes: setattr(self, "_chat_trial", trial),
        "_end_chat_trial": lambda *_a: None,
        "_switch_chat_model": switch,
    }
    for name, stub in stubs.items():
        monkeypatch.setattr(OneEngineProvider, name, stub)


@pytest.mark.parametrize("surface", [*_HTTP, "mcp-ask"])
async def test_an_engine_that_dies_in_a_load_puts_nothing_of_it_in_a_response(
    turn_env, monkeypatch, tmp_path, caplog, surface: str
) -> None:
    caplog.set_level(logging.WARNING, logger="lilbee")
    with engine(refusal=(502, _DIED)) as url:
        provider = _dead_engine_provider(url, tmp_path)
        _load_on_the_request(monkeypatch)
        set_services(build_services(cfg, provider=provider))

        shown = await _turn(surface)

    _assert_nothing_planted(shown)
    assert "HTTP 502" in shown, shown
    # Only a request that names its model switches, and so reports the load itself.
    if surface.startswith(("completions", "messages")):
        assert "did not load" in shown, shown
    assert "planted-engine.log" in caplog.text


def test_a_failed_warm_names_its_reason_to_health_and_the_warm_stream(turn_env, tmp_path) -> None:
    with engine(refusal=(502, _DIED)) as url:
        provider = _dead_engine_provider(url, tmp_path)
        set_services(build_services(cfg, provider=provider))
        provider._warm_chat_role(provider._clients[WorkerRole.CHAT])

        with TestClient(create_app()) as client:
            auth = {"Authorization": f"Bearer {session_manager.token}"}
            health = client.get("/api/health", headers=auth).text
            stream = client.get("/api/warm/stream", headers=auth).text

    assert "event: warm" in stream, stream
    for shown in (health, stream):
        _assert_nothing_planted(shown)
        assert "did not load" in shown and "HTTP 502" in shown, shown
    local = provider.warm_progress()
    assert local is not None and "planted-engine.log" in full_text(local.error)


def test_a_failed_request_records_its_client_words_and_an_answer_drops_them(monkeypatch) -> None:
    provider = OneEngineProvider("http://127.0.0.1:1")
    monkeypatch.setattr(provider, "role_ready", lambda _role: False)
    failure = ProviderError(f"Log: {_PATH}", public_message="The engine stopped.")

    with pytest.raises(ProviderError), provider._load_recorded(WorkerRole.CHAT):
        raise failure

    record = provider._warm_errors[WorkerRole.CHAT]
    assert record.client_message == "The engine stopped."
    assert _PATH in str(record)
    provider._load_answered(WorkerRole.CHAT, str(cfg.chat_model))
    assert WorkerRole.CHAT not in provider._warm_errors


def test_an_answer_ends_the_failed_load_that_health_and_the_warm_stream_show(
    turn_env, tmp_path
) -> None:
    with engine(refusal=(502, _DIED)) as url:
        provider = _dead_engine_provider(url, tmp_path)
        set_services(build_services(cfg, provider=provider))
        provider._warm_chat_role(provider._clients[WorkerRole.CHAT])
        failed = provider.warm_progress()

        provider._load_answered(WorkerRole.CHAT, str(cfg.chat_model))

    assert failed is not None and "did not load" in str(failed.error)
    assert provider.warm_progress() is None
    assert WorkerRole.CHAT not in provider._warm_errors


def test_a_failed_lazy_warm_keeps_the_engine_output_from_a_client() -> None:
    provider = OneEngineProvider("http://127.0.0.1:1")
    provider._warm_tracker.begin(WarmLease(), MODEL)
    failure = ProviderError(f"Log: {_PATH}", public_message="The engine stopped.")

    provider._settle_lazy_warm(failure, [])

    snapshot = provider.warm_progress()
    assert snapshot is not None
    assert snapshot.error == "The engine stopped."
    assert _PATH in full_text(snapshot.error)


def test_a_failed_preload_names_no_engine_output_to_a_client() -> None:
    provider = OneEngineProvider("http://127.0.0.1:1")

    provider._fail_warm_unless_ready(OSError(f"cannot read {_PATH}"))

    snapshot = provider.warm_progress()
    assert snapshot is not None
    assert _PATH not in str(snapshot.error)


def test_a_failed_preload_gives_a_client_the_reason_of_the_engine() -> None:
    provider = OneEngineProvider("http://127.0.0.1:1")
    cause = ProviderError(f"cannot read {_PATH}", public_message="No GPU answered.")

    provider._fail_warm_unless_ready(cause)

    snapshot = provider.warm_progress()
    assert snapshot is not None
    assert "No GPU answered." in str(snapshot.error)


@pytest.mark.parametrize("path", ["/api/search?q=seeds", "mcp-search"])
async def test_a_search_on_a_dead_embedding_engine_puts_nothing_of_it_in_a_response(
    turn_env, tmp_path, path: str
) -> None:
    from lilbee.mcp_server import search

    with engine(refusal=(502, _DIED)) as url:
        provider = _dead_engine_provider(url, tmp_path)
        provider._clients[WorkerRole.EMBED] = provider._clients[WorkerRole.CHAT]
        set_services(build_services(cfg, provider=provider))
        services = get_services()
        services.searcher.search_report = lambda *_a, **_k: provider.embed(["seeds"])
        if path == "mcp-search":
            shown = str(search("seeds"))
        else:
            with TestClient(create_app()) as client:
                auth = {"Authorization": f"Bearer {session_manager.token}"}
                shown = client.get(path, headers=auth).text

    _assert_nothing_planted(shown)
    assert "error" in shown or "detail" in shown, shown


def test_an_engine_that_fails_to_start_keeps_its_output_out_of_a_response(
    tmp_path, monkeypatch
) -> None:
    manager = SwapManager.__new__(SwapManager)
    manager._log_path = tmp_path / "planted-engine.log"
    monkeypatch.setattr(manager, "shutdown", lambda: None)
    monkeypatch.setattr(manager, "_boot_log_tail", lambda: f"{_PATH} key {_TOKEN}")

    with pytest.raises(ProviderError) as caught:
        manager._fail("The local model engine did not start in time.")

    assert caught.value.kind is ProviderErrorKind.SERVER

    assert response_message(caught.value) == "The local model engine did not start in time."
    assert _PATH in str(caught.value)


@pytest.mark.parametrize("returncode", [-9, 3])
def test_a_failed_device_probe_keeps_its_output_out_of_a_response(returncode: int) -> None:
    with pytest.raises(ProviderError) as caught:
        require_clean_probe_exit(Path("llama-server"), returncode, f"{_PATH} key {_TOKEN}")

    shown = response_message(caught.value)
    assert "device probe (llama-server --list-devices)" in shown
    assert _PATH not in shown and _TOKEN not in shown
    assert _PATH in str(caught.value)


async def test_the_error_event_of_a_chat_stream_carries_its_detail(turn_env) -> None:
    with engine(refusal=(429, _REFUSAL)) as url:
        set_services(build_services(cfg, provider=OneEngineProvider(url)))
        shown = await _turn("api-chat-stream")

    busy = "The model is busy with too many requests. Try again in a moment."
    assert f'"detail": "{busy}"' in shown, shown


def test_a_device_probe_that_lacks_a_library_is_a_server_error(monkeypatch) -> None:
    monkeypatch.setattr(
        devices, "_run_list_devices", lambda *_a: ("", devices.STATUS_DLL_NOT_FOUND)
    )
    with pytest.raises(ProviderError) as caught:
        devices.probe_devices(Path("llama-server"))

    assert caught.value.kind is ProviderErrorKind.SERVER


def test_a_refused_placement_query_names_its_reason() -> None:
    from lilbee.mcp_server import _placement_guard

    def _refuse() -> dict[str, object]:
        raise for_client(ValueError("no such card"))

    assert "no such card" in str(_placement_guard(_refuse, (ValueError,)))


def _consume(monkeypatch, tokens: list[StreamToken], widget: object) -> None:
    """Run the terminal app's stream reader over *tokens*, painting on *widget*."""
    monkeypatch.setattr(chat, "call_from_thread", lambda _screen, paint, *args: paint(*args))
    screen = SimpleNamespace(
        _turn_stopped=lambda _turn: False, _buffer_token=chat.ChatScreen._buffer_token
    )
    screen._maybe_flush = partial(chat.ChatScreen._maybe_flush, screen)
    turn = SimpleNamespace(widget=widget)
    chat.ChatScreen._consume_stream(screen, iter(tokens), turn, [])


@pytest.mark.parametrize("interval", [0.0, 3600.0], ids=["each token", "at the end"])
def test_the_terminal_app_paints_the_reasoning_and_the_whole_answer(
    monkeypatch, interval: float
) -> None:
    monkeypatch.setattr(chat, "_STREAM_FLUSH_INTERVAL", interval)
    reasoning: list[str] = []
    answer: list[str] = []
    widget = SimpleNamespace(append_reasoning=reasoning.append, append_content=answer.append)
    tokens = [
        StreamToken(content="hm", is_reasoning=True),
        StreamToken(content="Bed ", is_reasoning=False),
        StreamToken(content="four", is_reasoning=False),
    ]

    _consume(monkeypatch, tokens, widget)

    assert ("".join(reasoning), "".join(answer)) == ("hm", "Bed four")


def test_a_bubble_that_cannot_paint_ends_the_stream_quietly(monkeypatch) -> None:
    painted: list[str] = []

    def _gone(text: str) -> None:
        painted.append(text)
        raise RuntimeError("the app is closing")

    widget = SimpleNamespace(append_content=_gone)
    monkeypatch.setattr(chat, "_STREAM_FLUSH_INTERVAL", 3600.0)

    _consume(monkeypatch, [StreamToken(content="Bed", is_reasoning=False)], widget)

    assert painted == ["Bed"]

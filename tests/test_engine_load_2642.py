"""An engine that loads slowly is waited for, a stalled one is reported, and the load is shown."""

from __future__ import annotations

import io
import json
import time
from collections.abc import Callable

import httpx
import pytest

from lilbee.providers.base import EngineStalledError, WarmTimeoutError
from lilbee.providers.fleet import client as client_mod
from lilbee.providers.fleet import launch_gate
from lilbee.providers.fleet.client import LlamaServerClient
from lilbee.providers.fleet.engines.tei import TEI
from lilbee.providers.fleet.launch_gate import STALL_MARKER
from lilbee.providers.roles import WorkerRole
from lilbee.runtime.progress import EngineLoadEvent, EventType, SyncDoneEvent

_MODEL = "m"


def _client(handler: Callable[[httpx.Request], httpx.Response]) -> LlamaServerClient:
    http = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://cpu0")
    return LlamaServerClient(
        "http://cpu0",
        _MODEL,
        http=http,
        timeout=240.0,
        profile=TEI.request_profile(WorkerRole.EMBED),
    )


def _running(state: str) -> httpx.Response:
    return httpx.Response(200, json={"running": [{"model": _MODEL, "state": state}]})


class TestAFirstRequestWaitsWhileTheEngineStarts:
    def test_a_timed_out_request_is_sent_again_until_the_engine_answers(self) -> None:
        sent: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/running":
                return _running("starting")
            sent.append(request.url.path)
            if len(sent) < 3:
                raise httpx.ReadTimeout("timed out", request=request)
            return httpx.Response(200, json=[[{"id": 1}, {"id": 2}]])

        client = _client(handler)

        assert client.count_tokens("hi") == 2
        assert sent == ["/upstream/m/tokenize"] * 3

    @pytest.mark.parametrize(
        "listing",
        [
            _running("ready"),
            httpx.Response(200, json={"running": []}),
            httpx.Response(200, json={"other": 1}),
            httpx.Response(200, content=b"not json"),
        ],
        ids=["ready", "not listed", "another shape", "not json"],
    )
    def test_a_timeout_while_the_engine_does_not_start_is_a_warm_timeout(
        self, listing: httpx.Response
    ) -> None:
        sent: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/running":
                return listing
            sent.append(request.url.path)
            raise httpx.ReadTimeout("timed out", request=request)

        with pytest.raises(WarmTimeoutError) as raised:
            _client(handler).count_tokens("hi")

        assert raised.value.wait_s == 240.0
        assert len(sent) == 1

    def test_a_closed_client_stops_the_wait_for_a_starting_engine(self) -> None:
        sent: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/running":
                return _running("starting")
            sent.append(request.url.path)
            client._closing.set()
            raise httpx.ReadTimeout("timed out", request=request)

        client = _client(handler)

        with pytest.raises(WarmTimeoutError):
            client.count_tokens("hi")

        assert len(sent) == 1

    def test_a_first_rerank_waits_while_the_engine_starts(self) -> None:
        sent: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/running":
                return _running("starting")
            if request.url.path.endswith("/info"):
                return httpx.Response(200, json={"max_input_length": 512})
            sent.append(request.url.path)
            if len(sent) == 1:
                raise httpx.ReadTimeout("timed out", request=request)
            body = json.loads(request.content)
            return httpx.Response(
                200, json=[{"index": i, "score": 0.5} for i in range(len(body["texts"]))]
            )

        http = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://cpu0")
        client = LlamaServerClient(
            "http://cpu0",
            _MODEL,
            http=http,
            timeout=720.0,
            profile=TEI.request_profile(WorkerRole.RERANK),
        )

        assert client.rerank("q", ["a", "b"]) == [0.5, 0.5]
        assert len(sent) == 2


def _premature_exit(monkeypatch: pytest.MonkeyPatch, tail: str) -> LlamaServerClient:
    monkeypatch.setattr(client_mod, "_upstream_failure_tail", lambda _resp: tail)
    return _client(
        lambda _request: httpx.Response(
            502, text='{"error": "upstream command exited prematurely"}'
        )
    )


class TestAStalledEngine:
    def test_the_marker_in_the_engine_output_names_a_stalled_load(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        client = _premature_exit(monkeypatch, f"Starting model\n{STALL_MARKER}: none for 120 s.\n")

        with pytest.raises(EngineStalledError) as raised:
            client.count_tokens("hi")

        assert str(raised.value) == (
            "The engine for the model stopped making progress while it loaded, so lilbee "
            "stopped it. Try again. If it happens again, check the engine log."
        )

    def test_a_marker_of_an_earlier_start_does_not_name_this_exit(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        client = _premature_exit(
            monkeypatch, f"{STALL_MARKER}: none for 120 s.\nerror: bad model file"
        )

        with pytest.raises(Exception) as raised:
            client.count_tokens("hi")

        assert not isinstance(raised.value, EngineStalledError)


def test_the_gate_reads_the_cards_of_the_host(monkeypatch: pytest.MonkeyPatch) -> None:
    card = object()
    monkeypatch.setattr("lilbee.providers.fleet.gpu_backends.nvidia.cards", lambda: [card])

    assert launch_gate.read_nvidia_cards() == [card]


_MESSAGE = "Loading the embedding model. This can take several minutes on a slow computer."
_EVENT = EngineLoadEvent(message=_MESSAGE)


def _done() -> SyncDoneEvent:
    return SyncDoneEvent(added=0, updated=0, removed=0, failed=0)


class TestTheLoadIsShown:
    @pytest.mark.parametrize(
        "build", ["build_add_progress_callback", "build_sync_progress_callback"]
    )
    def test_the_tui_task_bar_shows_it(self, build: str) -> None:
        from unittest import mock

        from lilbee.cli.tui.screens import chat_helpers
        from lilbee.cli.tui.widgets.task_bar_controller import ProgressReporter

        reporter = mock.MagicMock(spec=ProgressReporter)
        getattr(chat_helpers, build)(reporter)(EventType.ENGINE_LOAD, _EVENT)

        reporter.update.assert_called_once_with(
            0, "Loading the embedding model", indeterminate=True
        )

    def test_the_command_line_printer_prints_it(self) -> None:
        from lilbee.cli.sync import _sync_progress_printer
        from lilbee.runtime.console import PlainConsole

        out = io.StringIO()
        _sync_progress_printer(PlainConsole(file=out))(EventType.ENGINE_LOAD, _EVENT)

        assert out.getvalue().strip() == _MESSAGE

    def test_the_command_line_printer_refuses_another_event(self) -> None:
        from lilbee.cli.sync import _sync_progress_printer
        from lilbee.runtime.console import PlainConsole

        with pytest.raises(TypeError, match="Expected EngineLoadEvent"):
            _sync_progress_printer(PlainConsole())(EventType.ENGINE_LOAD, _done())

    def test_the_chat_status_line_shows_it(self) -> None:
        from lilbee.cli.sync import SyncStatus, _chat_sync_callback

        status = SyncStatus()
        _chat_sync_callback(status)(EventType.ENGINE_LOAD, _EVENT)

        assert status.text == f"⟳ {_MESSAGE}"

    def test_the_chat_status_line_refuses_another_event(self) -> None:
        from lilbee.cli.sync import SyncStatus, _chat_sync_callback

        with pytest.raises(TypeError, match="Expected EngineLoadEvent"):
            _chat_sync_callback(SyncStatus())(EventType.ENGINE_LOAD, _done())

    def test_a_json_or_piped_run_prints_it_on_stderr(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        from lilbee.cli.commands.ingest_sync import _wait_shown_on_stderr

        seen: list[EventType] = []
        _wait_shown_on_stderr(lambda event_type, _data: seen.append(event_type))(
            EventType.ENGINE_LOAD, _EVENT
        )

        captured = capsys.readouterr()
        assert (captured.out, captured.err.split()) == ("", _MESSAGE.split())
        assert seen == [EventType.ENGINE_LOAD]


class TestTheNoticeOfASlowCheck:
    async def test_a_check_that_takes_long_reports_the_load(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from lilbee.data.ingest import pipeline

        events: list[tuple[EventType, object]] = []
        monkeypatch.setattr(pipeline, "_ENGINE_LOAD_NOTICE_S", 0.01)
        monkeypatch.setattr(pipeline, "_require_embedding_model", lambda: time.sleep(0.3))

        await pipeline._await_embedding_model(lambda kind, data: events.append((kind, data)))

        assert events == [(EventType.ENGINE_LOAD, _EVENT)]

    async def test_a_check_that_answers_at_once_reports_nothing(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from lilbee.data.ingest import pipeline

        events: list[object] = []
        monkeypatch.setattr(pipeline, "_require_embedding_model", lambda: None)

        await pipeline._await_embedding_model(lambda _kind, data: events.append(data))

        assert events == []

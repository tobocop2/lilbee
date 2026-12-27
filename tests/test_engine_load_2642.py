"""An engine that loads slowly is waited for, a stalled one is reported, and the load is shown."""

from __future__ import annotations

import asyncio
import io
import json
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar
from unittest.mock import MagicMock

import httpx
import pytest
from typer.testing import CliRunner

from lilbee.app.services import set_services
from lilbee.cli import app as cli_app
from lilbee.cli import helpers
from lilbee.cli.commands import search_chat
from lilbee.core.config import cfg
from lilbee.data.ingest import pipeline
from lilbee.providers.base import (
    EngineStalledError,
    LLMProvider,
    ProviderError,
    WarmTimeoutError,
)
from lilbee.providers.fleet import client as client_mod
from lilbee.providers.fleet import launch_gate
from lilbee.providers.fleet.client import LlamaServerClient
from lilbee.providers.fleet.engines.tei import TEI
from lilbee.providers.fleet.launch_gate import STALL_MARKER
from lilbee.providers.roles import WorkerRole
from lilbee.providers.warm_progress import WarmPhase, WarmProgress
from lilbee.retrieval.embedder import Embedder
from lilbee.retrieval.reasoning import StreamToken
from lilbee.runtime.cancellation import stop_waits_on, wait_abandoned
from lilbee.runtime.progress import EngineLoadEvent, EventType, SyncDoneEvent
from lilbee.server.handlers.ingest import sync_stream
from tests._starting_engine import StartingEngine
from tests.conftest import make_mock_services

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

    def test_an_abandoned_wait_stops_the_resend(self) -> None:
        sent: list[str] = []
        abandoned = threading.Event()

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/running":
                return _running("starting")
            sent.append(request.url.path)
            abandoned.set()
            raise httpx.ReadTimeout("timed out", request=request)

        client = _client(handler)

        with stop_waits_on(abandoned), pytest.raises(WarmTimeoutError):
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


class TestALoadThatFailsWhileARequestWaits:
    def test_the_reason_a_client_gets_is_short_and_names_no_path(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.setattr(client_mod, "_upstream_failure_tail", lambda _resp: "error: bad file")
        sent: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/running":
                return _running("starting")
            sent.append(request.url.path)
            if len(sent) == 1:
                raise httpx.ReadTimeout("timed out", request=request)
            return httpx.Response(502, text='{"error": "upstream command exited prematurely"}')

        client = _client(handler)
        client.engine_log = tmp_path / "engine.log"

        with pytest.raises(ProviderError) as raised:
            client.count_tokens("hi")

        assert len(sent) == 2
        assert str(client.engine_log) in str(raised.value)
        public = raised.value.public_message
        assert public is not None
        assert str(tmp_path) not in public
        assert "HTTP 502" in public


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

    def test_the_stall_message_names_the_model(self, monkeypatch: pytest.MonkeyPatch) -> None:
        client = _premature_exit(monkeypatch, f"{STALL_MARKER}: none for 120 s.")
        client.model_ref = "org/embedder"

        with pytest.raises(EngineStalledError, match=r"^The engine for org/embedder stopped"):
            client.count_tokens("hi")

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
        events: list[tuple[EventType, object]] = []
        monkeypatch.setattr(pipeline, "ENGINE_LOAD_NOTICE_S", 0.01)
        monkeypatch.setattr(pipeline, "_require_embedding_model", lambda: time.sleep(0.3))

        await pipeline._await_embedding_model(lambda kind, data: events.append((kind, data)), None)

        assert events == [(EventType.ENGINE_LOAD, _EVENT)]

    async def test_a_check_that_answers_at_once_reports_nothing(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        events: list[object] = []
        monkeypatch.setattr(pipeline, "_require_embedding_model", lambda: None)

        await pipeline._await_embedding_model(lambda _kind, data: events.append(data), None)

        assert events == []

    async def test_a_check_that_ends_before_the_notice_time_reports_nothing(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        events: list[object] = []
        monkeypatch.setattr(pipeline, "ENGINE_LOAD_NOTICE_S", 60.0)
        monkeypatch.setattr(pipeline, "_require_embedding_model", lambda: time.sleep(0.5))

        await pipeline._await_embedding_model(lambda _kind, data: events.append(data), None)

        assert events == []


class TestACancelDuringTheLoad:
    @staticmethod
    def _slow_check(monkeypatch: pytest.MonkeyPatch) -> tuple[threading.Event, threading.Event]:
        """A model check that waits as the client does; returns (started, gave_up)."""
        started, gave_up = threading.Event(), threading.Event()

        def check() -> None:
            started.set()
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline:
                if wait_abandoned():
                    gave_up.set()
                    raise WarmTimeoutError("abandoned", wait_s=None)
                time.sleep(0.01)

        monkeypatch.setattr(pipeline, "_require_embedding_model", check)
        return started, gave_up

    async def test_a_set_cancel_flag_ends_the_sync_and_the_wait_of_its_thread(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        started, gave_up = self._slow_check(monkeypatch)
        cancel = threading.Event()
        waiting = asyncio.ensure_future(
            pipeline._await_embedding_model(lambda _type, _data: None, cancel)
        )
        assert await asyncio.to_thread(started.wait, 5)

        cancel.set()

        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(waiting, 5)
        assert await asyncio.to_thread(gave_up.wait, 5)

    async def test_a_cancel_ends_the_sync_while_a_request_is_still_in_flight(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        started, answered = threading.Event(), threading.Event()

        def check() -> None:
            started.set()
            answered.wait(30)

        monkeypatch.setattr(pipeline, "_require_embedding_model", check)
        cancel = threading.Event()
        waiting = asyncio.ensure_future(
            pipeline._await_embedding_model(lambda _type, _data: None, cancel)
        )
        assert await asyncio.to_thread(started.wait, 5)

        cancel.set()

        try:
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(asyncio.shield(waiting), 5)
            assert waiting.done()
        finally:
            answered.set()

    async def test_a_cancelled_task_ends_the_wait_of_its_thread(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        started, gave_up = self._slow_check(monkeypatch)
        waiting = asyncio.ensure_future(
            pipeline._await_embedding_model(lambda _type, _data: None, None)
        )
        assert await asyncio.to_thread(started.wait, 5)

        waiting.cancel()

        with pytest.raises(asyncio.CancelledError):
            await waiting
        assert await asyncio.to_thread(gave_up.wait, 5)

    async def test_the_cancel_flag_of_the_sync_reaches_the_model_check(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        started, gave_up = self._slow_check(monkeypatch)
        (tmp_path / "a.txt").write_text("Bees store nectar in wax cells.", encoding="utf-8")
        monkeypatch.setattr(cfg, "documents_dir", tmp_path)
        monkeypatch.setattr(pipeline, "plan_fanout", list)
        cancel = threading.Event()
        syncing = asyncio.ensure_future(pipeline.sync(quiet=True, cancel=cancel))
        assert await asyncio.to_thread(started.wait, 30)

        cancel.set()

        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(syncing, 5)
        assert await asyncio.to_thread(gave_up.wait, 5)


class TestAClosedSyncStreamDuringTheLoad:
    async def test_the_real_sync_ends_and_sends_no_more_requests(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        engine = StartingEngine()
        (tmp_path / "a.txt").write_text("Bees store nectar in wax cells.", encoding="utf-8")
        monkeypatch.setattr(cfg, "documents_dir", tmp_path)
        monkeypatch.setattr(pipeline, "_require_embedding_model", engine.check)
        monkeypatch.setattr(pipeline, "plan_fanout", list)
        monkeypatch.setattr(pipeline, "ENGINE_LOAD_NOTICE_S", 0.05)
        stream = sync_stream()

        async def until_the_load_is_announced() -> None:
            async for frame in stream:
                if frame.startswith(f"event: {EventType.ENGINE_LOAD}"):
                    return
            raise AssertionError("the stream ended without the notice")

        await asyncio.wait_for(until_the_load_is_announced(), 30)
        assert await asyncio.to_thread(engine.resent.wait, 5)

        await asyncio.wait_for(stream.aclose(), 10)

        assert await asyncio.to_thread(engine.sends_no_more)


_ANY_ENGINE = "An engine is still loading. This can take several minutes on a slow computer."
_CHAT_LOAD = "Loading the chat model. This can take several minutes on a slow computer."


class TestTheNoticeOfAQuery:
    @staticmethod
    def _engine(monkeypatch: pytest.MonkeyPatch, ready: list[bool]) -> None:
        provider = SimpleNamespace(role_ready=lambda _role: ready[0], warm_progress=lambda: None)
        set_services(SimpleNamespace(provider=provider))
        monkeypatch.setattr(helpers, "ENGINE_LOAD_NOTICE_S", 0.01)

    def test_a_slow_load_is_said_on_stderr(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        self._engine(monkeypatch, [False])

        with helpers.notice_while_embed_engine_loads(uses_embedder=True):
            time.sleep(0.2)

        shown = capsys.readouterr()
        assert " ".join(shown.err.split()) == _ANY_ENGINE
        assert shown.out == ""

    @pytest.mark.parametrize("ended", [WarmPhase.READY, WarmPhase.ERROR])
    def test_a_chat_load_that_ended_is_not_named(
        self,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
        ended: WarmPhase,
    ) -> None:
        snapshot = WarmProgress(phase=ended)
        provider = SimpleNamespace(role_ready=lambda _role: False, warm_progress=lambda: snapshot)
        set_services(SimpleNamespace(provider=provider))
        monkeypatch.setattr(helpers, "ENGINE_LOAD_NOTICE_S", 0.01)

        with helpers.notice_while_embed_engine_loads(uses_embedder=True):
            time.sleep(0.2)

        assert " ".join(capsys.readouterr().err.split()) == _ANY_ENGINE

    def test_a_quick_query_says_nothing(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        self._engine(monkeypatch, [False])
        monkeypatch.setattr(helpers, "ENGINE_LOAD_NOTICE_S", 60.0)

        with helpers.notice_while_embed_engine_loads(uses_embedder=True):
            pass

        assert capsys.readouterr().err == ""

    def test_an_engine_that_loaded_in_time_gets_no_notice(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        ready = [False]
        self._engine(monkeypatch, ready)

        with helpers.notice_while_embed_engine_loads(uses_embedder=True):
            ready[0] = True
            time.sleep(0.2)

        assert capsys.readouterr().err == ""

    @pytest.mark.parametrize(("ready", "uses_embedder"), [(True, True), (False, False)])
    def test_a_query_with_nothing_to_load_starts_no_timer(
        self, monkeypatch: pytest.MonkeyPatch, ready: bool, uses_embedder: bool
    ) -> None:
        self._engine(monkeypatch, [ready])
        monkeypatch.setattr(helpers.threading, "Timer", lambda *_a, **_k: pytest.fail("timer"))

        with helpers.notice_while_embed_engine_loads(uses_embedder=uses_embedder):
            pass


_ANSWER = SimpleNamespace(
    answer="In wax cells.",
    sources=[],
    cited_sources=[],
    retrieval_query=None,
    dropped_sources=[],
    degraded=[],
)


class TestAQueryCommandSaysTheModelLoads:
    @pytest.mark.parametrize("command", ["search", "ask"])
    def test_the_notice_is_on_stderr_and_the_json_stays_whole(
        self, monkeypatch: pytest.MonkeyPatch, command: str
    ) -> None:
        said = threading.Event()

        def slow(answer: object) -> object:
            said.wait(0.5)
            return answer

        searcher = SimpleNamespace(
            search_report=lambda *_args, **_kwargs: slow(SimpleNamespace(rows=[], degraded=[])),
            ask_raw=lambda *_args, **_kwargs: slow(_ANSWER),
            skip_retrieval=lambda: False,
            retrieval_embeds=lambda _question: True,
        )
        services = SimpleNamespace(
            searcher=searcher,
            embedder=SimpleNamespace(embedding_available=lambda: True),
            provider=SimpleNamespace(role_ready=lambda _role: False, warm_progress=lambda: None),
        )
        set_services(services)
        monkeypatch.setattr(search_chat, "_prepare_ask", lambda **_kwargs: None)
        monkeypatch.setattr(helpers, "ENGINE_LOAD_NOTICE_S", 0.01)
        monkeypatch.setattr(cfg, "json_mode", False)

        result = CliRunner().invoke(cli_app, ["--json", command, "Where is nectar?"])

        assert result.exit_code == 0, result.output
        assert json.loads(result.stdout)["command"] == command
        assert " ".join(result.stderr.split()) == _ANY_ENGINE


class TestAStalledEngineIsStartedOnceByAQuery:
    @pytest.mark.parametrize("command", ["search", "ask"])
    def test_the_command_asks_the_engine_once_and_reports_the_stall(
        self, monkeypatch: pytest.MonkeyPatch, command: str
    ) -> None:
        requests: list[str] = []

        def stalled(*_args: object, **_kwargs: object) -> object:
            requests.append(command)
            raise EngineStalledError("The engine stopped making progress.", wait_s=1.0)

        monkeypatch.setattr(Embedder, "embedding_available", lambda _self: True)
        monkeypatch.setattr(cfg, "json_mode", False)
        provider = MagicMock(spec=LLMProvider)
        provider.embed_token_cap.return_value = None
        provider.chat.return_value = SimpleNamespace(text="", content="")
        provider.role_ready.return_value = False
        provider.count_tokens.side_effect = stalled
        provider.embed.side_effect = stalled
        set_services(make_mock_services(provider=provider, embedder=Embedder(cfg, provider)))
        monkeypatch.setattr(search_chat, "_prepare_ask", lambda **_kwargs: None)

        result = CliRunner().invoke(cli_app, ["--json", command, "Where is nectar?"])

        assert result.exit_code == 1, f"{result.output}{result.exception!r}"
        assert "stopped making progress" in json.loads(result.stdout)["error"]
        assert len(requests) == 1


class TestAColdAskWhoseChatModelIsSlow:
    def test_the_notice_names_the_chat_model_not_the_embedding_model(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        chat_loads = WarmProgress(phase=WarmPhase.LOADING_ENGINE)
        said = threading.Event()

        def answer(*_args: object, **_kwargs: object) -> object:
            said.wait(0.5)
            return _ANSWER

        services = SimpleNamespace(
            searcher=SimpleNamespace(
                ask_raw=answer,
                skip_retrieval=lambda: False,
                retrieval_embeds=lambda _question: True,
            ),
            provider=SimpleNamespace(
                role_ready=lambda _role: False, warm_progress=lambda: chat_loads
            ),
        )
        set_services(services)
        monkeypatch.setattr(helpers, "ENGINE_LOAD_NOTICE_S", 0.01)
        monkeypatch.setattr(search_chat, "_prepare_ask", lambda **_kwargs: None)

        result = CliRunner().invoke(cli_app, ["--json", "ask", "Where is nectar?"])

        assert result.exit_code == 0, f"{result.output}{result.exception!r}"
        assert " ".join(result.stderr.split()) == _CHAT_LOAD


class _HeldTimer:
    """A timer that fires when the test says so, unless it was cancelled."""

    armed: ClassVar[list[_HeldTimer]] = []

    def __init__(self, _interval: float, function: Callable[[], None]) -> None:
        self.daemon = False
        self._function = function
        self._cancelled = False

    def start(self) -> None:
        self.armed.append(self)

    def cancel(self) -> None:
        self._cancelled = True

    def join(self) -> None:
        pass

    @classmethod
    def fire(cls) -> None:
        for timer in cls.armed:
            if not timer._cancelled:
                timer._function()


@pytest.fixture
def held_timer(monkeypatch: pytest.MonkeyPatch) -> type[_HeldTimer]:
    monkeypatch.setattr(_HeldTimer, "armed", [])
    monkeypatch.setattr(helpers.threading, "Timer", _HeldTimer)
    return _HeldTimer


class TestNoNoticeInsideAnAnswer:
    def test_the_notice_time_that_passes_after_the_first_token_says_nothing(
        self, monkeypatch: pytest.MonkeyPatch, held_timer: type[_HeldTimer]
    ) -> None:
        def stream(*_args: object, **_kwargs: object) -> Iterator[StreamToken]:
            yield StreamToken("Bees ", is_reasoning=False)
            held_timer.fire()
            yield StreamToken("store nectar.", is_reasoning=False)

        services = SimpleNamespace(
            searcher=SimpleNamespace(
                ask_stream=stream,
                skip_retrieval=lambda: False,
                retrieval_embeds=lambda _question: True,
            ),
            provider=SimpleNamespace(
                role_ready=lambda role: role is not WorkerRole.EMBED, warm_progress=lambda: None
            ),
        )
        set_services(services)
        monkeypatch.setattr(cfg, "json_mode", False)
        monkeypatch.setattr(search_chat, "_prepare_ask", lambda **_kwargs: None)
        monkeypatch.setattr(search_chat, "announce_cold_start", lambda _role, _model: None)

        result = CliRunner().invoke(cli_app, ["ask", "Where is nectar?"])

        assert result.exit_code == 0, f"{result.output}{result.exception!r}"
        assert "Bees store nectar." in result.stdout
        assert result.stderr == ""
        assert len(held_timer.armed) == 1


class TestATermQueryGetsNoEmbeddingNotice:
    @pytest.mark.parametrize("command", ["search", "ask"])
    def test_a_slow_keyword_search_says_nothing(
        self, monkeypatch: pytest.MonkeyPatch, held_timer: type[_HeldTimer], command: str
    ) -> None:
        def probe(*_args: object, **_kwargs: object) -> list[object]:
            held_timer.fire()
            return []

        monkeypatch.setattr(Embedder, "embedding_available", lambda _self: True)
        monkeypatch.setattr(cfg, "json_mode", False)
        provider = MagicMock(spec=LLMProvider)
        provider.role_ready.return_value = False
        provider.warm_progress.return_value = None
        provider.chat.return_value = SimpleNamespace(text="", content="")
        services = make_mock_services(provider=provider, embedder=Embedder(cfg, provider))
        services.store.bm25_probe.side_effect = probe
        set_services(services)
        monkeypatch.setattr(search_chat, "_prepare_ask", lambda **_kwargs: None)

        result = CliRunner().invoke(cli_app, ["--json", command, "term:nectar"])

        assert result.exit_code == 0, f"{result.output}{result.exception!r}"
        assert services.store.bm25_probe.called
        assert result.stderr == ""
        assert held_timer.armed == []


class TestTheTimerOfAQuery:
    @staticmethod
    def _engine(ready: Callable[[WorkerRole], bool]) -> None:
        provider = SimpleNamespace(role_ready=ready, warm_progress=lambda: None)
        set_services(SimpleNamespace(provider=provider))

    def test_a_notice_time_that_passes_after_the_query_says_nothing(
        self, held_timer: type[_HeldTimer], capsys: pytest.CaptureFixture[str]
    ) -> None:
        self._engine(lambda _role: False)

        with helpers.notice_while_embed_engine_loads(uses_embedder=True):
            pass
        held_timer.fire()

        assert len(held_timer.armed) == 1
        assert capsys.readouterr().err == ""

    def test_a_notice_that_runs_is_out_before_the_command_goes_on(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        main = threading.current_thread()
        printing = threading.Event()

        def ready(_role: WorkerRole) -> bool:
            if threading.current_thread() is not main:
                printing.set()
                time.sleep(0.3)
            return False

        self._engine(ready)
        monkeypatch.setattr(helpers, "ENGINE_LOAD_NOTICE_S", 0.01)

        with helpers.notice_while_embed_engine_loads(uses_embedder=True):
            assert printing.wait(5)

        assert " ".join(capsys.readouterr().err.split()) == _ANY_ENGINE

    @pytest.mark.parametrize(
        ("ready_role", "timers"), [(WorkerRole.EMBED, 0), (WorkerRole.CHAT, 1)]
    )
    def test_only_a_ready_embedding_engine_needs_no_timer(
        self, held_timer: type[_HeldTimer], ready_role: WorkerRole, timers: int
    ) -> None:
        self._engine(lambda role: role is ready_role)

        with helpers.notice_while_embed_engine_loads(uses_embedder=True):
            pass

        assert len(held_timer.armed) == timers

    @pytest.mark.parametrize("command", ["search", "ask"])
    def test_a_command_with_no_embedder_starts_no_timer(
        self, monkeypatch: pytest.MonkeyPatch, held_timer: type[_HeldTimer], command: str
    ) -> None:
        services = SimpleNamespace(
            searcher=SimpleNamespace(
                search_report=lambda *_args, **_kwargs: SimpleNamespace(rows=[], degraded=[]),
                ask_raw=lambda *_args, **_kwargs: _ANSWER,
                skip_retrieval=lambda: True,
                retrieval_embeds=lambda _question: True,
            ),
            embedder=SimpleNamespace(embedding_available=lambda: False),
            provider=SimpleNamespace(role_ready=lambda _role: False, warm_progress=lambda: None),
        )
        set_services(services)
        monkeypatch.setattr(search_chat, "_prepare_ask", lambda **_kwargs: None)

        result = CliRunner().invoke(cli_app, ["--json", command, "Where is nectar?"])

        assert result.exit_code == 0, f"{result.output}{result.exception!r}"
        assert held_timer.armed == []

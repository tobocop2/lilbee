"""POST /api/engines/install/stream and /api/engines/install/cancel.

The service install is the oracle for the done fields and for a refusal. The tests replace only
the download step of ``engine_service.install`` with a script that calls the same callbacks.
"""

from __future__ import annotations

import asyncio
import errno
import gc
import os
import threading
import time
from collections.abc import Callable
from typing import Any

import pytest

from lilbee.app import engine_service
from lilbee.app.engine_service import InstalledBuild
from lilbee.app.services import get_services, set_services
from lilbee.catalog.models import DownloadProgress
from lilbee.core.client_text import split_text
from lilbee.core.config import cfg
from lilbee.runtime.cancellation import CancelSignal, TaskCancelledError
from lilbee.runtime.progress import SseEvent
from lilbee.server.handlers.engines import (
    EngineInstallRunningError,
    _install_blocking,
    cancel_engine_install,
    engine_install_stream,
)
from lilbee.server.handlers.sse import SseEventQueue, SseStream
from lilbee.server.routes import engines as routes
from tests._litestar_test_client import create_test_client
from tests.conftest import make_mock_services
from tests.server.conftest import parse_sse_events
from tests.test_engine_surfaces import _isolated  # noqa: F401

ROUTES = [routes.engine_install_stream_route, routes.engine_install_cancel_route]
BUILD = InstalledBuild("llama.cpp", "1.2.3", "cpu", "a note")
Script = Callable[[Callable[..., Any], Callable[..., Any], CancelSignal], InstalledBuild]


@pytest.fixture(autouse=True)
def services():
    set_services(make_mock_services())
    yield get_services()
    set_services(None)


def _install_with(monkeypatch: pytest.MonkeyPatch, script: Script) -> None:
    def install(
        name: str,
        wheel: Any = None,
        on_update: Any = None,
        on_retry: Any = None,
        cancel: Any = None,
    ) -> InstalledBuild:
        return script(on_update, on_retry, cancel)

    monkeypatch.setattr(engine_service, "install", install)


def _held(name: str) -> bool:
    return name in get_services().engine_install_registry._stops


def _events(frames: list[str]) -> list[tuple[str, dict]]:
    return parse_sse_events("".join(frames).encode())


def _wait_for_cancel(cancel: CancelSignal, seconds: float = 5.0) -> None:
    """Block like a download that polls its cancel; raise as the download does."""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if cancel.is_set():
            raise TaskCancelledError
        time.sleep(0.005)
    raise AssertionError("the install never saw its cancel")


def _post(
    path: str, body: dict | None = None, *, settle: str | None = None
) -> tuple[int, Any, str]:
    """Post *body*; with *settle*, keep the app up until the engine of that name is freed."""
    with create_test_client(ROUTES, debug=False) as client:
        res = client.post(path, json=body)
        deadline = time.monotonic() + 5.0
        while settle is not None and _held(settle) and time.monotonic() < deadline:
            time.sleep(0.005)
        return res.status_code, res.text, res.headers.get("content-type", "")


async def _freed(name: str, seconds: float = 5.0) -> bool:
    """Wait for the end of the install of *name*; the registry frees the name on the loop."""
    deadline = time.monotonic() + seconds
    while _held(name) and time.monotonic() < deadline:
        await asyncio.sleep(0.005)
    return not _held(name)


class TestTheStream:
    def test_the_events_come_in_order_and_done_equals_the_service_build(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def script(on_update, on_retry, _cancel):
            on_update(DownloadProgress(percent=10.0, detail="1/10 MB", is_cache_hit=False))
            on_retry("The download failed (reset). Trying again, attempt 2 of 3.")
            on_update(DownloadProgress(percent=100.0, detail="10/10 MB", is_cache_hit=False))
            return BUILD

        _install_with(monkeypatch, script)
        code, text, media = _post(
            "/api/engines/install/stream", {"engine": "llama.cpp"}, settle="llama.cpp"
        )

        assert code == 200
        assert media.startswith("text/event-stream")
        events = parse_sse_events(text.encode())
        assert [name for name, _ in events] == ["progress", "retry", "progress", "done"]
        assert events[0][1] == {"percent": 10.0, "detail": "1/10 MB"}
        assert events[1][1] == {
            "message": "The download failed (reset). Trying again, attempt 2 of 3."
        }
        assert events[3][1] == {
            "engine": BUILD.engine,
            "version": BUILD.version,
            "backend": BUILD.backend,
            "note": BUILD.note,
            "not_run_on": list(BUILD.not_run_on),
            "engines_folder": str(engine_service.engines_folder()),
        }
        assert not _held("llama.cpp")

    def test_a_retry_event_holds_the_client_words_of_its_cause(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def script(_on_update, on_retry, _cancel):
            on_retry(split_text("https://x.example?sig=1 reset", "The transfer failed."))
            return BUILD

        _install_with(monkeypatch, script)
        _, text, _ = _post(
            "/api/engines/install/stream", {"engine": "llama.cpp"}, settle="llama.cpp"
        )

        [retry] = [data for name, data in parse_sse_events(text.encode()) if name == "retry"]
        assert retry == {"message": "The transfer failed."}

    def test_a_refusal_arrives_as_an_error_event_with_the_service_text(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def refuse(*_args: Any) -> InstalledBuild:
            raise engine_service.EngineInstallRefusedError("No pack for this computer.")

        _install_with(monkeypatch, refuse)
        code, text, _ = _post("/api/engines/install/stream", {"engine": "mlx"}, settle="mlx")

        assert code == 200
        assert parse_sse_events(text.encode()) == [
            ("error", {"message": "No pack for this computer.", "code": "engine_install_refused"})
        ]
        assert not _held("mlx")

    def test_an_unknown_engine_is_an_error_event_with_no_code(self) -> None:
        with pytest.raises(engine_service.EngineRefusedError) as refused:
            engine_service.install("nonesuch")
        code, text, _ = _post("/api/engines/install/stream", {"engine": "nonesuch"})

        assert code == 200
        assert parse_sse_events(text.encode()) == [("error", {"message": str(refused.value)})]

    def test_a_failure_of_the_download_is_an_error_event_with_no_code(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def fail(*_args: Any) -> InstalledBuild:
            raise OSError(errno.ENOSPC, "disk full", "/secret")

        _install_with(monkeypatch, fail)
        _, text, _ = _post(
            "/api/engines/install/stream", {"engine": "llama.cpp"}, settle="llama.cpp"
        )

        reason = f"{os.strerror(errno.ENOSPC)}. Check the server logs for details."
        assert parse_sse_events(text.encode()) == [("error", {"message": reason})]
        assert not _held("llama.cpp")

    def test_the_stream_refuses_while_allow_http_engines_is_off(self) -> None:
        cfg.allow_http_engines = False
        code, text, _ = _post("/api/engines/install/stream", {"engine": "llama.cpp"})

        assert code == 409
        assert engine_service.http_refused_message() in text
        assert not _held("llama.cpp")

    def test_a_wheel_in_the_body_is_refused(self) -> None:
        code, _, _ = _post(
            "/api/engines/install/stream", {"engine": "llama.cpp", "archive": "/tmp/x.tar.gz"}
        )

        assert code == 400
        assert not _held("llama.cpp")

    def test_a_start_while_the_engine_installs_answers_409_and_other_engines_start(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _install_with(monkeypatch, lambda *_args: BUILD)
        release = get_services().engine_install_registry.reserve("llama.cpp", lambda: None)

        busy, text, _ = _post("/api/engines/install/stream", {"engine": "llama.cpp"})
        other, _, _ = _post("/api/engines/install/stream", {"engine": "mlx"})
        release()
        again, _, _ = _post("/api/engines/install/stream", {"engine": "llama.cpp"})

        assert (busy, other, again) == (409, 200, 200)
        assert "llama.cpp" in text


class TestTheHandler:
    async def test_a_cancel_mid_stream_ends_with_done_cancelled_and_frees_the_engine(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def script(on_update, _on_retry, cancel):
            on_update(DownloadProgress(percent=5.0, detail="1/20 MB", is_cache_hit=False))
            _wait_for_cancel(cancel)

        _install_with(monkeypatch, script)
        stream = engine_install_stream("llama.cpp")
        assert _held("llama.cpp")

        frames: list[str] = []
        async for frame in stream:
            frames.append(frame)
            if frame.startswith("event: progress"):
                assert cancel_engine_install("llama.cpp") is True

        assert _events(frames) == [
            ("progress", {"percent": 5.0, "detail": "1/20 MB"}),
            ("done", {"cancelled": True}),
        ]
        assert await _freed("llama.cpp")
        assert cancel_engine_install("llama.cpp") is False

    async def test_a_cancel_of_an_engine_that_does_not_install_finds_nothing(self) -> None:
        assert cancel_engine_install("llama.cpp") is False

    async def test_an_add_that_runs_under_the_name_of_an_engine_does_not_block_its_install(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _install_with(monkeypatch, lambda *_args: BUILD)
        stops: list[int] = []
        release = get_services().add_registry.reserve("llama.cpp", lambda: stops.append(1))
        frames = [frame async for frame in engine_install_stream("llama.cpp")]
        assert await _freed("llama.cpp")
        found = cancel_engine_install("llama.cpp")
        release()

        assert [name for name, _ in _events(frames)] == ["done"]
        assert found is False
        assert stops == []

    async def test_a_second_stream_of_the_same_engine_is_refused_before_it_opens(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _install_with(monkeypatch, lambda *_args: BUILD)
        first = engine_install_stream("llama.cpp")
        with pytest.raises(EngineInstallRunningError, match=r"'llama\.cpp'"):
            engine_install_stream("llama.cpp")
        frames = [frame async for frame in first]

        assert [name for name, _ in _events(frames)] == ["done"]
        assert await _freed("llama.cpp")

    async def test_a_client_that_leaves_sets_the_cancel_and_ends_the_worker(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        started = threading.Event()
        ended = threading.Event()
        seen: list[bool] = []

        def script(on_update, _on_retry, cancel):
            on_update(DownloadProgress(percent=1.0, detail="x", is_cache_hit=False))
            started.set()
            try:
                _wait_for_cancel(cancel)
            finally:
                seen.append(cancel.is_set())
                ended.set()

        _install_with(monkeypatch, script)
        stream = engine_install_stream("llama.cpp")
        first = await anext(stream)
        assert first.startswith("event: progress")
        await stream.aclose()

        assert await asyncio.to_thread(ended.wait, 5.0)
        assert seen == [True]
        assert await _freed("llama.cpp")

    async def test_a_client_that_leaves_sets_the_cancel_before_the_drain_is_collected(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The cancel must not wait for the collection of the drain generator."""
        kept: list[Any] = []
        real_drain = SseStream.drain

        def keeping_drain(self: SseStream, task: Any, label: str) -> Any:
            drain = real_drain(self, task, label)
            kept.append(drain)
            return drain

        monkeypatch.setattr(SseStream, "drain", keeping_drain)
        ended = threading.Event()
        seen: list[bool] = []

        def script(on_update, _on_retry, cancel):
            on_update(DownloadProgress(percent=1.0, detail="x", is_cache_hit=False))
            try:
                _wait_for_cancel(cancel, seconds=2.0)
            finally:
                seen.append(cancel.is_set())
                ended.set()

        _install_with(monkeypatch, script)
        stream = engine_install_stream("llama.cpp")
        await anext(stream)
        await stream.aclose()

        assert await asyncio.to_thread(ended.wait, 5.0)
        assert kept
        assert seen == [True]

    async def test_the_progress_events_are_the_kind_the_queue_may_shed(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        queued: list[Any] = []
        real_put = SseEventQueue.put_event_nowait

        def spy(self: SseEventQueue, payload: str, event_type: Any) -> None:
            queued.append(event_type)
            real_put(self, payload, event_type)

        monkeypatch.setattr(SseEventQueue, "put_event_nowait", spy)

        def script(on_update, _on_retry, _cancel):
            on_update(DownloadProgress(percent=1.0, detail="x", is_cache_hit=False))
            return BUILD

        _install_with(monkeypatch, script)
        frames = [frame async for frame in engine_install_stream("llama.cpp")]

        assert queued == [SseEvent.PROGRESS]
        assert [name for name, _ in _events(frames)] == ["progress", "done"]

    async def test_the_worker_ends_its_queue_with_the_sentinel_after_its_last_frame(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _install_with(monkeypatch, lambda *_args: BUILD)
        sse = SseStream()
        await asyncio.to_thread(_install_blocking, "llama.cpp", sse)
        await asyncio.sleep(0)
        items: list[str | None] = []
        while not sse.queue.empty():
            items.append(sse.queue.get_nowait())

        assert len(items) == 2 and items[1] is None
        assert items[0] is not None and items[0].startswith("event: done")

    async def test_a_stream_that_is_never_read_stops_its_install_and_frees_the_engine(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _install_with(
            monkeypatch, lambda _update, _retry, cancel: _wait_for_cancel(cancel, seconds=3.0)
        )
        stream = engine_install_stream("llama.cpp")
        assert _held("llama.cpp")
        del stream
        gc.collect()
        assert await _freed("llama.cpp", seconds=1.5)

    async def test_a_stream_dropped_on_another_thread_frees_the_engine_on_the_loop_thread(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _install_with(
            monkeypatch, lambda _update, _retry, cancel: _wait_for_cancel(cancel, seconds=3.0)
        )
        registry = get_services().engine_install_registry
        real_reserve = registry.reserve
        threads: list[threading.Thread] = []

        def reserve(name: str, stop: Callable[[], None]) -> Callable[[], None]:
            release = real_reserve(name, stop)

            def spying_release() -> None:
                threads.append(threading.current_thread())
                release()

            return spying_release

        monkeypatch.setattr(registry, "reserve", reserve)
        kept = [engine_install_stream("llama.cpp")]
        await asyncio.to_thread(lambda: (kept.clear(), gc.collect()))

        assert await _freed("llama.cpp", seconds=1.5)
        assert threads == [threading.current_thread()]


class TestTheSchema:
    def test_the_schema_publishes_a_200_event_stream_for_the_stream_route(self) -> None:
        with create_test_client(ROUTES, debug=False) as client:
            paths = client.get("/schema/openapi.json").json()["paths"]

        stream = paths["/api/engines/install/stream"]["post"]["responses"]
        assert "200" in stream and "201" not in stream
        assert "200" in paths["/api/engines/install/cancel"]["post"]["responses"]


class TestTheCancelRoute:
    def test_a_cancel_stops_the_install_that_runs(self) -> None:
        stops: list[int] = []
        release = get_services().engine_install_registry.reserve(
            "llama.cpp", lambda: stops.append(1)
        )
        code, text, _ = _post("/api/engines/install/cancel", {"engine": "llama.cpp"})
        release()

        assert code == 200
        assert '"cancelling":true' in text.replace(" ", "")
        assert '"engine":"llama.cpp"' in text.replace(" ", "")
        assert stops == [1]

    def test_a_cancel_body_with_no_engine_is_refused(self) -> None:
        release = get_services().engine_install_registry.reserve("llama.cpp", lambda: None)
        code, _, _ = _post("/api/engines/install/cancel", {})
        release()

        assert code == 400

    def test_a_cancel_of_an_engine_that_does_not_install_answers_404(self) -> None:
        code, text, _ = _post("/api/engines/install/cancel", {"engine": "llama.cpp"})

        assert code == 404
        assert "llama.cpp" in text

    def test_a_cancel_refuses_while_allow_http_engines_is_off(self) -> None:
        cfg.allow_http_engines = False
        release = get_services().engine_install_registry.reserve("llama.cpp", lambda: None)
        code, text, _ = _post("/api/engines/install/cancel", {"engine": "llama.cpp"})
        release()

        assert code == 409
        assert engine_service.http_refused_message() in text

"""The engine install stream against a real download from a loopback release server.

The tests run the real ``engine_service.install``: the host gate, the pin, the download of the
pack and the store. Only the server is a stand-in, and it sends the pack slowly, so a cancel
arrives while bytes flow.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import stat
import threading
import time
import zipfile
from pathlib import Path
from typing import Any

import pytest
from huggingface_hub import constants as hub_constants

from lilbee.app import engine_service
from lilbee.app.services import get_services, set_services
from lilbee.core.config import cfg
from lilbee.providers.fleet.engine_store import engines_root
from lilbee.providers.fleet.engines import choice
from lilbee.runtime.cancellation import TaskCancelledError
from lilbee.server.handlers.engines import (
    EngineInstallRunningError,
    cancel_engine_install,
    engine_install_stream,
)
from tests._release_server import ReleaseServer
from tests.conftest import make_mock_services
from tests.server.conftest import parse_sse_events
from tests.test_engine_install import (  # noqa: F401
    ENGINE,
    VERSION,
    StandIn,
    _builds,
    _cell,
    _isolated,
    good,
    release,
)

PIECE = 64 * 1024
PACK_BYTES = 4 * 1024 * 1024
PIECE_SECONDS = 0.05
WAIT = 10.0


def _padded_wheel(path: Path, size: int) -> str:
    """A wheel with one executable, an MIT licence and *size* bytes of padding; its sha256."""
    package = "lilbee_engine_fx"
    with zipfile.ZipFile(path, "w") as archive:
        tool = zipfile.ZipInfo(f"{package}/bin/server")
        tool.external_attr = (stat.S_IFREG | 0o755) << 16
        archive.writestr(tool, "#!/bin/sh\n")
        archive.writestr(f"{package}/pad.bin", bytes(size))
        archive.writestr(f"{package}-1.dist-info/METADATA", "License-Expression: MIT\n")
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(autouse=True)
def services():
    set_services(make_mock_services())
    yield get_services()
    set_services(None)


@pytest.fixture
def slow_pack(
    release: ReleaseServer,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    """The pack of the engine on a server that sends one piece per tick; the whole takes seconds."""
    monkeypatch.setattr(hub_constants, "DOWNLOAD_CHUNK_SIZE", PIECE)
    wheel = tmp_path / "slow.whl"
    sha = _padded_wheel(wheel, PACK_BYTES)
    release.files["/fx.whl"] = wheel.read_bytes()
    release.pace = PIECE_SECONDS
    cells = _cell(f"{release.url}/fx.whl", sha, size=wheel.stat().st_size)
    monkeypatch.setitem(choice.ADAPTERS, ENGINE, StandIn(sha, cells=cells))  # type: ignore[arg-type]
    return release


@pytest.fixture
def unwind() -> threading.Event:
    """The worker waits on this after its install returns; a test clears it to hold the worker."""
    gate = threading.Event()
    gate.set()
    return gate


@pytest.fixture
def worker_ended(monkeypatch: pytest.MonkeyPatch, unwind: threading.Event) -> threading.Event:
    """Set when the real install returns or raises on the worker thread, after *unwind* opens."""
    ended = threading.Event()
    real = engine_service.install

    def install(*args: Any, **kwargs: Any) -> engine_service.InstalledBuild:
        try:
            return real(*args, **kwargs)
        finally:
            unwind.wait(WAIT)
            ended.set()

    monkeypatch.setattr(engine_service, "install", install)
    return ended


def _held() -> bool:
    return ENGINE.value in get_services().engine_install_registry._stops


async def _freed(seconds: float = WAIT) -> bool:
    deadline = time.monotonic() + seconds
    while _held() and time.monotonic() < deadline:
        await asyncio.sleep(0.005)
    return not _held()


def _events(frames: list[str]) -> list[tuple[str, dict]]:
    return parse_sse_events("".join(frames).encode())


def _nothing_is_left_in_the_store() -> bool:
    """No build and no scratch folder of a download."""
    root = engines_root(cfg.models_dir)
    return _builds() == [] and not list(root.glob(".download-*"))


class TestACancelWhileBytesFlow:
    async def test_without_a_cancel_the_download_installs_the_build(
        self, slow_pack: ReleaseServer, worker_ended: threading.Event
    ) -> None:
        slow_pack.pace = 0.0
        frames = [frame async for frame in engine_install_stream(ENGINE.value)]

        events = _events(frames)
        assert events[0][0] == "progress"
        assert events[-1][0] == "done" and "cancelled" not in events[-1][1]
        assert _builds() == [(ENGINE.value, VERSION, "cpu")]
        assert await _freed()

    async def test_a_cancel_after_the_first_progress_frame_ends_the_download(
        self, slow_pack: ReleaseServer, worker_ended: threading.Event
    ) -> None:
        frames: list[str] = []
        asked: float | None = None
        async for frame in engine_install_stream(ENGINE.value):
            frames.append(frame)
            if asked is None and frame.startswith("event: progress"):
                assert cancel_engine_install(ENGINE.value) is True
                asked = time.monotonic()
        assert asked is not None
        seconds = time.monotonic() - asked

        assert _events(frames)[-1] == ("done", {"cancelled": True})
        assert seconds < PACK_BYTES / PIECE * PIECE_SECONDS / 2
        assert await asyncio.to_thread(worker_ended.wait, WAIT)
        assert _nothing_is_left_in_the_store()
        assert await _freed()

    async def test_a_client_that_leaves_stops_the_download(
        self, slow_pack: ReleaseServer, worker_ended: threading.Event
    ) -> None:
        stream = engine_install_stream(ENGINE.value)
        assert (await anext(stream)).startswith("event: progress")
        left = time.monotonic()
        await stream.aclose()

        assert await asyncio.to_thread(worker_ended.wait, WAIT)
        assert time.monotonic() - left < PACK_BYTES / PIECE * PIECE_SECONDS / 2
        assert _nothing_is_left_in_the_store()
        assert await _freed()

    async def test_the_engine_stays_held_until_the_worker_ends_not_until_the_client_leaves(
        self, slow_pack: ReleaseServer, worker_ended: threading.Event, unwind: threading.Event
    ) -> None:
        unwind.clear()
        stream = engine_install_stream(ENGINE.value)
        await anext(stream)
        await stream.aclose()
        await asyncio.sleep(0.2)

        assert not worker_ended.is_set()
        with pytest.raises(EngineInstallRunningError):
            engine_install_stream(ENGINE.value)
        unwind.set()
        assert await asyncio.to_thread(worker_ended.wait, WAIT)
        assert await _freed()

        second = engine_install_stream(ENGINE.value)
        assert cancel_engine_install(ENGINE.value) is True
        frames = [frame async for frame in second]
        assert _events(frames)[-1] == ("done", {"cancelled": True})
        assert await _freed()


class TestACancelAfterTheBuildIsInstalled:
    @pytest.fixture
    def at_router(self, monkeypatch: pytest.MonkeyPatch) -> tuple[threading.Event, threading.Event]:
        """A router install that waits for the test, then reports one chunk of progress."""
        arrived, go = threading.Event(), threading.Event()

        def router(_tool: str, **signals: Any) -> Path:
            arrived.set()
            assert go.wait(WAIT)
            signals["on_progress"](1, 2)
            raise AssertionError("the router saw no cancel")

        monkeypatch.setattr(engine_service, "install_tool", router)
        return arrived, go

    def test_the_service_keeps_the_build_and_says_so(
        self,
        good: Path,  # noqa: F811
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        def router(_tool: str, **_signals: Any) -> Path:
            raise TaskCancelledError

        monkeypatch.setattr(engine_service, "install_tool", router)
        with pytest.raises(TaskCancelledError) as caught:
            engine_service.install(ENGINE.value, good)

        assert isinstance(caught.value, engine_service.ToolCancelledError)
        built = caught.value.built
        assert (built.engine, built.version, built.backend) == (ENGINE.value, VERSION, "cpu")
        assert _builds() == [(ENGINE.value, VERSION, "cpu")]

    async def test_the_stream_ends_with_done_and_a_note_that_the_router_is_missing(
        self,
        slow_pack: ReleaseServer,
        worker_ended: threading.Event,
        at_router: tuple[threading.Event, threading.Event],
    ) -> None:
        arrived, go = at_router
        slow_pack.pace = 0.0
        stream = engine_install_stream(ENGINE.value)
        assert await asyncio.to_thread(arrived.wait, WAIT)
        assert cancel_engine_install(ENGINE.value) is True
        go.set()
        frames = [frame async for frame in stream]

        name, body = _events(frames)[-1]
        assert name == "done" and "cancelled" not in body
        assert (body["engine"], body["version"], body["backend"]) == (ENGINE.value, VERSION, "cpu")
        assert body["note"] == (
            "The engine is installed. The router that starts it is not. Install again."
        )
        assert _builds() == [(ENGINE.value, VERSION, "cpu")]
        assert await _freed()

    async def test_a_client_that_leaves_at_the_router_gets_no_frame_and_the_build_stays(
        self,
        slow_pack: ReleaseServer,
        worker_ended: threading.Event,
        at_router: tuple[threading.Event, threading.Event],
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        arrived, go = at_router
        slow_pack.pace = 0.0
        stream = engine_install_stream(ENGINE.value)
        assert (await anext(stream)).startswith("event: progress")
        assert await asyncio.to_thread(arrived.wait, WAIT)
        with caplog.at_level(logging.INFO, logger="lilbee.server.handlers.engines"):
            await stream.aclose()
            go.set()
            assert await asyncio.to_thread(worker_ended.wait, WAIT)
            assert await _freed()

        assert "aborted: client disconnected" in caplog.text
        assert _builds() == [(ENGINE.value, VERSION, "cpu")]

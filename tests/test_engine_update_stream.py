"""POST /api/engines/update/stream and /api/engines/update/cancel.

The engine store is real; only the download and the host are stood in for.
"""

from __future__ import annotations

import asyncio
import json
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from lilbee.app import engine_service
from lilbee.app.services import get_services, set_services
from lilbee.catalog import download
from lilbee.core.config import cfg
from lilbee.providers.fleet import engine_store
from lilbee.providers.fleet.build_use import BuildHolds
from lilbee.server.handlers.engines import (
    EngineUpdateRunningError,
    cancel_engine_update,
    engine_update_stream,
)
from lilbee.server.routes import engines as routes
from tests import test_engine_update_store as store_tests
from tests._litestar_test_client import create_test_client
from tests.conftest import make_mock_services
from tests.server.conftest import parse_sse_events
from tests.test_engine_update_store import LABEL, NEW, OLD, World

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="the engine is a shell script")

world = store_tests.world
"""The real engine store with one installed build, from the update tests."""

STREAM = "/api/engines/update/stream"
CANCEL = "/api/engines/update/cancel"
ROUTES = [routes.engine_update_stream_route, routes.engine_update_cancel_route]


@pytest.fixture(autouse=True)
def services():
    set_services(make_mock_services())
    cfg.allow_http_engines = True
    yield get_services()
    set_services(None)


def _registry() -> Any:
    return get_services().engine_update_registry


def _post(path: str, body: dict) -> tuple[int, str, str]:
    """Post *body*, and keep the app up until no update holds a name."""
    with create_test_client(ROUTES, debug=False) as client:
        res = client.post(path, json=body)
        if res.headers.get("content-type", "").startswith("text/event-stream"):
            deadline = time.monotonic() + 5.0
            while _registry().running() and time.monotonic() < deadline:
                time.sleep(0.005)
        return res.status_code, res.text, res.headers.get("content-type", "")


def _events(frames: list[str]) -> list[tuple[str, dict]]:
    return parse_sse_events("".join(frames).encode())


async def _freed(seconds: float = 5.0) -> bool:
    deadline = time.monotonic() + seconds
    while _registry().running() and time.monotonic() < deadline:
        await asyncio.sleep(0.005)
    return not _registry().running()


def _download_with(
    monkeypatch: pytest.MonkeyPatch,
    world: World,
    before: Callable[[dict[str, Any], int], None],
) -> None:
    """A download that runs *before* with the hooks of the caller, then writes the pack."""

    def download(url: str, dest: Path, size: int, **kwargs: Any) -> Path:
        before(kwargs, size)
        dest.mkdir(parents=True, exist_ok=True)
        target = dest / url.rsplit("/", 1)[1]
        target.write_bytes(world.served[url])
        return target

    monkeypatch.setattr(engine_store, "download_url", download)


def _blocks_until_cancel(kwargs: dict[str, Any], size: int) -> None:
    """Report progress until the callback raises for the cancel, as a real download does."""
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        kwargs["on_progress"](size // 2, size)
        time.sleep(0.005)
    raise AssertionError("the update never saw its cancel")


@pytest.mark.parametrize("body", [{"engine": "tei"}, {}], ids=["named", "every"])
def test_the_stream_reports_progress_and_retry_then_done_as_the_blocking_route(
    world: World, monkeypatch: pytest.MonkeyPatch, body: dict
) -> None:
    world.publish()

    def before(kwargs: dict[str, Any], size: int) -> None:
        kwargs["on_retry"](2, 3, "reset")
        kwargs["on_progress"](size // 2, size)

    _download_with(monkeypatch, world, before)
    code, text, media = _post(STREAM, body)

    assert code == 200
    assert media.startswith("text/event-stream")
    events = parse_sse_events(text.encode())
    assert [name for name, _ in events] == ["retry", "progress", "done"]
    assert "reset" in events[0][1]["message"]
    assert set(events[1][1]) == {"percent", "detail"}
    assert events[1][1]["percent"] == pytest.approx(50.0, abs=1.0)
    assert events[2][1] == {"updated": [LABEL], "engines_folder": str(world.engines)}
    assert world.builds() == [f"{NEW}-cpu"]


def test_the_stream_with_nothing_newer_ends_done_with_no_change(world: World) -> None:
    world.publish()
    code, text, _ = _post(STREAM, {"engine": "mlx"})

    assert code == 200
    assert parse_sse_events(text.encode()) == [
        ("done", {"updated": [], "engines_folder": str(world.engines)})
    ]


def test_a_refusal_inside_the_update_is_an_error_event_with_no_code(world: World) -> None:
    world.publish(digest="f" * 64)
    code, text, _ = _post(STREAM, {"engine": "tei"})

    assert code == 200
    [(name, data)] = parse_sse_events(text.encode())
    assert name == "error"
    assert "does not match its pin" in data["message"]
    assert set(data) == {"message"}
    assert world.builds() == [f"{OLD}-cpu"]
    assert not _registry().running()


def test_an_engine_in_use_is_an_error_event_also_when_the_change_needs_confirm(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    world.publish()

    def needs_confirm(*_args: Any) -> None:
        raise engine_service.EmbedConfirmRequiredError("docs", 3)

    monkeypatch.setattr(engine_service, "_check_removal_keeps_embedder", needs_confirm)
    hold = BuildHolds([world.old_build])
    try:
        code, text, _ = _post(STREAM, {"engine": "tei"})
    finally:
        hold.close()

    assert code == 200
    [(name, data)] = parse_sse_events(text.encode())
    assert name == "error"
    assert "lilbee engine stop" in data["message"]


def test_an_embedder_change_answers_409_before_the_stream_opens(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    world.publish()

    def check(store: Any, engine: str, version: str, backend: str, confirmed: bool) -> None:
        if not confirmed:
            raise engine_service.EmbedConfirmRequiredError("docs", 3)

    monkeypatch.setattr(engine_service, "_check_removal_keeps_embedder", check)
    code, text, _ = _post(STREAM, {"engine": "tei"})

    assert code == 409
    refusal = json.loads(text)
    assert refusal["extra"] == {
        "code": "embed_engine_confirm_required",
        "library": "docs",
        "documents": 3,
    }
    assert refusal["detail"].endswith("Send confirm_embed_change: true to confirm.")
    assert world.downloads == []
    assert not _registry().running()

    code, text, _ = _post(STREAM, {"engine": "tei", "confirm_embed_change": True})
    assert code == 200
    assert [name for name, _ in parse_sse_events(text.encode())] == ["done"]
    assert world.builds() == [f"{NEW}-cpu"]


def test_the_check_before_the_stream_asks_about_the_installed_build_of_the_offer(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    world.publish()

    def check(store: Any, engine: str, version: str, backend: str, confirmed: bool) -> None:
        if (engine, version, backend) == ("tei", OLD, "cpu"):
            raise engine_service.EmbedConfirmRequiredError("docs", 3)

    monkeypatch.setattr(engine_service, "_check_removal_keeps_embedder", check)
    code, _, _ = _post(STREAM, {"engine": "tei"})

    assert code == 409
    assert world.downloads == []


def test_an_unknown_engine_answers_422_before_the_stream_opens(world: World) -> None:
    code, text, _ = _post(STREAM, {"engine": "nonesuch"})

    assert code == 422
    assert "nonesuch" in json.loads(text)["detail"]


@pytest.mark.parametrize("path", [STREAM, CANCEL])
def test_both_routes_refuse_while_allow_http_engines_is_off(path: str) -> None:
    cfg.allow_http_engines = False
    release = _registry().reserve("tei", lambda: None)
    code, text, _ = _post(path, {"engine": "tei"})
    release()

    assert code == 409
    assert engine_service.http_refused_message() in text


@pytest.mark.parametrize(
    ("held", "asked", "expected"),
    [
        ("tei", {"engine": "tei"}, 409),
        ("tei", {"engine": "mlx"}, 200),
        ("tei", {}, 409),
        ("", {"engine": "tei"}, 409),
        ("", {}, 409),
    ],
)
def test_a_start_is_refused_while_an_update_of_the_same_engine_runs(
    world: World, held: str, asked: dict, expected: int
) -> None:
    release = _registry().reserve(held, lambda: None)
    with create_test_client(ROUTES, debug=False) as client:
        code = client.post(STREAM, json=asked).status_code
    release()

    assert code == expected


def test_the_refusal_while_every_engine_updates_says_so(world: World) -> None:
    release = _registry().reserve("", lambda: None)
    with create_test_client(ROUTES, debug=False) as client:
        res = client.post(STREAM, json={"engine": "tei"})
    release()

    assert res.status_code == 409
    assert res.json()["detail"] == "An update of every engine is already running"


def test_a_running_install_of_the_engine_does_not_block_its_update(world: World) -> None:
    release = get_services().engine_install_registry.reserve("tei", lambda: None)
    code, _, _ = _post(STREAM, {"engine": "tei"})
    release()

    assert code == 200


@pytest.mark.parametrize("engine", ["tei", None], ids=["named", "every"])
async def test_a_cancel_mid_download_ends_done_cancelled_and_keeps_the_old_build(
    world: World, monkeypatch: pytest.MonkeyPatch, engine: str | None
) -> None:
    world.publish()
    _download_with(monkeypatch, world, _blocks_until_cancel)
    stream = engine_update_stream(engine, False)
    frames: list[str] = []
    async for frame in stream:
        frames.append(frame)
        if frame.startswith("event: progress") and len(frames) == 1:
            assert cancel_engine_update(engine) is True

    assert _events(frames)[-1] == ("done", {"cancelled": True})
    assert world.builds() == [f"{OLD}-cpu"]
    assert await _freed()
    assert cancel_engine_update(engine) is False


async def test_a_cancel_ends_the_wait_between_two_download_attempts(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    world.publish()

    def before(kwargs: dict[str, Any], size: int) -> None:
        kwargs["on_retry"](1, 3, "reset")
        download._backoff(2.0, kwargs["cancel"])

    _download_with(monkeypatch, world, before)
    frames: list[str] = []
    async for frame in engine_update_stream("tei", False):
        frames.append(frame)
        if frame.startswith("event: retry"):
            assert cancel_engine_update("tei") is True

    assert _events(frames)[-1] == ("done", {"cancelled": True})
    assert world.builds() == [f"{OLD}-cpu"]


async def test_a_cancel_after_the_download_does_not_stop_the_update(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    world.publish()
    loop = asyncio.get_running_loop()
    real_check = engine_service.start_check
    cancelled: list[bool] = []

    def check(*args: Any) -> None:
        async def cancel() -> bool:
            return cancel_engine_update("tei")

        cancelled.append(asyncio.run_coroutine_threadsafe(cancel(), loop).result(5.0))
        real_check(*args)

    monkeypatch.setattr(engine_service, "start_check", check)
    frames = [frame async for frame in engine_update_stream("tei", False)]

    assert cancelled == [True]
    assert _events(frames)[-1] == (
        "done",
        {"updated": [LABEL], "engines_folder": str(world.engines)},
    )
    assert world.builds() == [f"{NEW}-cpu"]


async def test_a_client_that_leaves_stops_the_download_and_holds_the_engine_until_it_ends(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    world.publish()
    hold_end = threading.Event()
    stopped = threading.Event()

    def before(kwargs: dict[str, Any], size: int) -> None:
        try:
            _blocks_until_cancel(kwargs, size)
        finally:
            stopped.set()
            hold_end.wait(5.0)

    _download_with(monkeypatch, world, before)
    stream = engine_update_stream("tei", False)
    assert (await anext(stream)).startswith("event: progress")
    await stream.aclose()

    assert await asyncio.to_thread(stopped.wait, 5.0)
    with pytest.raises(EngineUpdateRunningError, match="'tei'"):
        engine_update_stream("tei", False)
    hold_end.set()
    assert await _freed()
    assert world.builds() == [f"{OLD}-cpu"]


@pytest.mark.parametrize(
    ("held", "body"),
    [("tei", {"engine": "tei"}), ("", {}), ("", {"engine": None})],
)
def test_a_cancel_stops_the_update_that_runs(held: str, body: dict) -> None:
    stops: list[int] = []
    release = _registry().reserve(held, lambda: stops.append(1))
    code, text, _ = _post(CANCEL, body)
    release()

    assert code == 200
    assert json.loads(text) == {"engine": held or None, "cancelling": True}
    assert stops == [1]


@pytest.mark.parametrize(
    ("held", "body", "named"),
    [
        (None, {"engine": "tei"}, "the engine 'tei'"),
        ("", {"engine": "tei"}, "the engine 'tei'"),
        ("tei", {}, "every engine"),
    ],
)
def test_a_cancel_of_an_update_that_does_not_run_answers_404(
    held: str | None, body: dict, named: str
) -> None:
    release = _registry().reserve(held, lambda: None)
    code, text, _ = _post(CANCEL, body)
    release()

    assert code == 404
    assert f"No update of {named} is running" in text


def test_the_schema_publishes_a_200_event_stream_for_the_stream_route() -> None:
    with create_test_client(ROUTES, debug=False) as client:
        paths = client.get("/schema/openapi.json").json()["paths"]

    responses = paths[STREAM]["post"]["responses"]
    assert "201" not in responses
    assert list(responses["200"]["content"]) == ["text/event-stream"]
    assert "200" in paths[CANCEL]["post"]["responses"]

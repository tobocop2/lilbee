"""Opt-in ingest of the images a chat request carries, on both chat routes."""

from __future__ import annotations

import asyncio
import base64
import dataclasses
import hashlib
import logging
import threading
from collections.abc import AsyncGenerator, Callable
from typing import TYPE_CHECKING, Any
from unittest.mock import MagicMock

import pytest
from litestar import Litestar
from litestar.testing import AsyncTestClient

from lilbee.app.services import get_services, reset_services, reset_store, set_services
from lilbee.core.config import cfg
from lilbee.core.config.enums import SettingCaller
from lilbee.data.ingest import SyncResult
from lilbee.providers.base import ChatResult, FinishReason, byte_token_estimate
from lilbee.server import auth as _auth_mod
from lilbee.server.anthropic_api.routes import anthropic_router
from lilbee.server.chat_completions_api.routes import completions_router
from lilbee.server.chat_dispatch.concurrency import ChatBusyError, chat_gate

if TYPE_CHECKING:
    from lilbee.data.store import Store

REF = "vendor/Model-GGUF/model-Q4.gguf"
PNG_BYTES = b"first-agent-image"
OTHER_BYTES = b"second-agent-image"


def _b64(raw: bytes) -> str:
    return base64.b64encode(raw).decode()


def _name(raw: bytes, ext: str) -> str:
    return f"agent-images/{hashlib.sha256(raw).hexdigest()[:32]}.{ext}"


def _anthropic_image(raw: bytes, media: str = "image/png") -> dict[str, Any]:
    return {"type": "image", "source": {"type": "base64", "media_type": media, "data": _b64(raw)}}


def _chat_image(raw: bytes, media: str = "image/png") -> dict[str, Any]:
    return {"type": "image_url", "image_url": {"url": f"data:{media};base64,{_b64(raw)}"}}


def _messages_body(*content: dict[str, Any], stream: bool = False) -> dict[str, Any]:
    return {
        "model": REF,
        "max_tokens": 64,
        "stream": stream,
        "messages": [{"role": "user", "content": [{"type": "text", "text": "q"}, *content]}],
    }


def _chat_body(*content: dict[str, Any], stream: bool = False) -> dict[str, Any]:
    return {
        "model": REF,
        "stream": stream,
        "messages": [{"role": "user", "content": [{"type": "text", "text": "q"}, *content]}],
    }


def _tool_result_body(raw: bytes) -> dict[str, Any]:
    return {
        "model": REF,
        "max_tokens": 64,
        "messages": [
            {"role": "user", "content": "q"},
            {
                "role": "assistant",
                "content": [{"type": "tool_use", "id": "toolu_1", "name": "look", "input": {}}],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_1",
                        "content": [{"type": "text", "text": "seen"}, _anthropic_image(raw)],
                    }
                ],
            },
        ],
    }


def _index(filename: str, raw: bytes) -> None:
    """Add *filename* to the indexed sources, holding *raw*."""
    store = get_services().store
    store.get_sources.return_value = [
        *store.get_sources.return_value,
        {"filename": filename, "file_hash": hashlib.sha256(raw).hexdigest()},
    ]


def _headers() -> dict[str, str]:
    return {"Authorization": f"Bearer {_auth_mod.session_manager.token}"}


class Uploads:
    """The batches the chat routes hand to the upload path."""

    def __init__(self) -> None:
        self.batches: list[list[tuple[str, bytes]]] = []
        self.fail = False

    async def stream(self, files: list[tuple[str, bytes]]) -> AsyncGenerator[str, None]:
        _write(files)
        if self.fail:
            raise RuntimeError("upload failed")
        self.batches.append(files)
        for name, raw in files:
            _index(name, raw)
        yield "event: progress\ndata: {}\n\n"


def _write(files: list[tuple[str, bytes]]) -> None:
    """Write *files* into the documents folder, as the upload path does before its sync."""
    for name, raw in files:
        target = cfg.documents_dir / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)


@pytest.fixture
def uploads(monkeypatch) -> Uploads:
    seen = Uploads()
    monkeypatch.setattr("lilbee.server.chat_dispatch.image_ingest.add_uploads_stream", seen.stream)
    return seen


@pytest.fixture(autouse=True)
def _auth_token():
    previous = _auth_mod.session_manager.token
    previous_init = _auth_mod.session_manager._initialized
    _auth_mod.session_manager.token = "test-token-" + "x" * 40
    _auth_mod.session_manager._initialized = True
    chat_gate.cache_clear()
    yield
    _auth_mod.session_manager.token = previous
    _auth_mod.session_manager._initialized = previous_init
    chat_gate.cache_clear()


@pytest.fixture
def provider(monkeypatch, tmp_path) -> MagicMock:
    from tests.conftest import make_mock_services

    monkeypatch.setattr(cfg, "chat_model", REF)
    monkeypatch.setattr(cfg, "documents_dir", tmp_path / "documents")
    chat = MagicMock()
    chat.chat.return_value = ChatResult(
        text="hello", tool_calls=(), finish_reason=FinishReason.STOP
    )
    chat.supports_tools.return_value = False
    chat.max_concurrent_chats.return_value = 1
    chat.served_chat_ctx.return_value = None
    chat.get_capabilities.return_value = []
    chat.estimate_chat_tokens.side_effect = lambda text, *, model=None: byte_token_estimate(text)
    manifest = MagicMock()
    manifest.ref = REF
    manifest.task = "chat"
    manifest.downloaded_at = "2026-05-15T00:00:00+00:00"
    services = make_mock_services(provider=chat)
    services.registry.list_installed = MagicMock(return_value=[manifest])
    services.known_models.refs = MagicMock(return_value={REF})
    services.known_models.resolve = MagicMock(side_effect=lambda m: m if m == REF else None)
    store = services.store
    store.source_hashes.side_effect = lambda: {s["file_hash"] for s in store.get_sources()}
    set_services(services)
    yield chat
    set_services(None)


def _app() -> Litestar:
    return Litestar(route_handlers=[anthropic_router, completions_router], logging_config=None)


async def _post(path: str, body: dict[str, Any]) -> Any:
    async with AsyncTestClient(_app()) as client:
        resp = await client.post(path, json=body, headers=_headers())
        await _drain()
    return resp


async def _drain() -> None:
    """Wait for the background tasks the request started; they run on the app's own loop."""
    for _ in range(200):
        if not get_services().background_tasks:
            return
        await asyncio.sleep(0.025)
    raise AssertionError("a background task did not end")


@pytest.fixture
def setting_on(monkeypatch) -> None:
    monkeypatch.setattr(cfg, "ingest_chat_images", True)


class TestSettingOff:
    async def test_default_is_off(self):
        assert cfg.ingest_chat_images is False

    @pytest.mark.parametrize("path", ["/v1/messages", "/v1/chat/completions"])
    async def test_nothing_is_ingested_and_no_task_starts(self, provider, uploads, path):
        body = (
            _messages_body(_anthropic_image(PNG_BYTES))
            if path == "/v1/messages"
            else _chat_body(_chat_image(PNG_BYTES))
        )
        resp = await _post(path, body)
        assert resp.status_code == 200
        assert uploads.batches == []
        assert get_services().background_tasks == set()


@pytest.mark.usefixtures("setting_on")
class TestSettingOn:
    @pytest.mark.parametrize("vision", [True, False])
    async def test_a_messages_user_image_is_added_by_hash_name(self, provider, uploads, vision):
        provider.get_capabilities.return_value = ["vision"] if vision else []
        resp = await _post("/v1/messages", _messages_body(_anthropic_image(PNG_BYTES)))
        assert resp.status_code == 200
        assert uploads.batches == [[(_name(PNG_BYTES, "png"), PNG_BYTES)]]

    async def test_a_messages_tool_result_image_is_added(self, provider, uploads):
        resp = await _post("/v1/messages", _tool_result_body(PNG_BYTES))
        assert resp.status_code == 200
        assert uploads.batches == [[(_name(PNG_BYTES, "png"), PNG_BYTES)]]

    async def test_a_chat_completions_user_image_is_added(self, provider, uploads):
        resp = await _post("/v1/chat/completions", _chat_body(_chat_image(OTHER_BYTES)))
        assert resp.status_code == 200
        assert uploads.batches == [[(_name(OTHER_BYTES, "png"), OTHER_BYTES)]]

    async def test_a_streamed_request_is_added(self, provider, uploads):
        provider.chat.return_value = iter([])
        resp = await _post("/v1/messages", _messages_body(_anthropic_image(PNG_BYTES), stream=True))
        assert resp.status_code == 200
        assert uploads.batches == [[(_name(PNG_BYTES, "png"), PNG_BYTES)]]

    async def test_every_media_type_gets_its_extension(self, provider, uploads):
        media = {"image/png": "png", "image/jpeg": "jpg", "image/gif": "gif", "image/webp": "webp"}
        raws = {m: m.encode() for m in media}
        await _post("/v1/messages", _messages_body(*[_anthropic_image(raws[m], m) for m in media]))
        assert uploads.batches == [[(_name(raws[m], ext), raws[m]) for m, ext in media.items()]]

    async def test_equal_bytes_in_one_request_make_one_file_named_by_the_first_type(
        self, provider, uploads
    ):
        await _post(
            "/v1/messages",
            _messages_body(
                _anthropic_image(PNG_BYTES),
                _anthropic_image(PNG_BYTES, "image/jpeg"),
                _anthropic_image(OTHER_BYTES),
            ),
        )
        assert uploads.batches == [
            [(_name(PNG_BYTES, "png"), PNG_BYTES), (_name(OTHER_BYTES, "png"), OTHER_BYTES)]
        ]

    async def test_a_file_that_exists_is_skipped_whatever_its_type(self, provider, uploads):
        folder = cfg.documents_dir / "agent-images"
        folder.mkdir(parents=True)
        (folder / _name(PNG_BYTES, "png").split("/")[1]).write_bytes(PNG_BYTES)
        await _post(
            "/v1/messages",
            _messages_body(
                _anthropic_image(PNG_BYTES, "image/jpeg"), _anthropic_image(OTHER_BYTES)
            ),
        )
        assert uploads.batches == [[(_name(OTHER_BYTES, "png"), OTHER_BYTES)]]

    async def test_a_resend_of_a_removed_document_adds_nothing(self, provider, uploads):
        # Removing a document keeps its file and drops its index row.
        folder = cfg.documents_dir / "agent-images"
        folder.mkdir(parents=True)
        (folder / _name(PNG_BYTES, "png").split("/")[1]).write_bytes(PNG_BYTES)
        assert get_services().store.get_sources() == []
        resp = await _post("/v1/messages", _messages_body(_anthropic_image(PNG_BYTES)))
        assert resp.status_code == 200
        assert uploads.batches == []

    async def test_an_image_equal_to_an_indexed_library_file_is_not_added(self, provider, uploads):
        _index("mine/pic.png", PNG_BYTES)
        await _post("/v1/messages", _messages_body(_anthropic_image(PNG_BYTES)))
        assert uploads.batches == []

    async def test_a_library_file_with_the_same_bytes_stays_put(self, provider, monkeypatch):
        library_file = cfg.documents_dir / "mine" / "pic.png"
        library_file.parent.mkdir(parents=True)
        library_file.write_bytes(PNG_BYTES)
        _index("mine/pic.png", PNG_BYTES)

        async def sync(**_kwargs: Any) -> SyncResult:
            return SyncResult()

        monkeypatch.setattr("lilbee.data.ingest.sync", sync)
        await _post("/v1/messages", _messages_body(_anthropic_image(PNG_BYTES)))
        assert library_file.read_bytes() == PNG_BYTES
        assert not (cfg.documents_dir / "agent-images").exists()

    async def test_an_indexed_image_beside_a_new_one_adds_only_the_new_one(
        self, provider, uploads, caplog
    ):
        _index("mine/pic.png", PNG_BYTES)
        with caplog.at_level(logging.WARNING, logger="lilbee.server.chat_dispatch.image_ingest"):
            await _post(
                "/v1/messages",
                _messages_body(_anthropic_image(PNG_BYTES), _anthropic_image(OTHER_BYTES)),
            )
        assert uploads.batches == [[(_name(OTHER_BYTES, "png"), OTHER_BYTES)]]
        assert [r for r in caplog.records if r.name.endswith("image_ingest")] == []

    async def test_a_request_with_no_image_starts_no_upload(self, provider, uploads):
        resp = await _post("/v1/messages", _messages_body())
        assert resp.status_code == 200
        assert uploads.batches == []

    async def test_a_failed_upload_is_logged_and_the_answer_stands(self, provider, uploads, caplog):
        uploads.fail = True
        with caplog.at_level(logging.WARNING, logger="lilbee.server.chat_dispatch.image_ingest"):
            resp = await _post("/v1/messages", _messages_body(_anthropic_image(PNG_BYTES)))
        assert resp.status_code == 200
        assert resp.json()["content"][0]["text"] == "hello"
        assert "Adding the images of a chat request to the library failed" in caplog.text

    async def test_a_failed_upload_deletes_its_file_so_the_next_request_adds_it_again(
        self, provider, uploads
    ):
        uploads.fail = True
        await _post("/v1/messages", _messages_body(_anthropic_image(PNG_BYTES)))
        assert list((cfg.documents_dir / "agent-images").iterdir()) == []
        uploads.fail = False
        await _post("/v1/messages", _messages_body(_anthropic_image(PNG_BYTES)))
        assert uploads.batches == [[(_name(PNG_BYTES, "png"), PNG_BYTES)]]

    async def test_a_finished_upload_keeps_its_file(self, provider, uploads):
        await _post("/v1/messages", _messages_body(_anthropic_image(PNG_BYTES)))
        assert (cfg.documents_dir / _name(PNG_BYTES, "png")).read_bytes() == PNG_BYTES

    async def test_the_answer_does_not_wait_for_the_upload(self, provider, monkeypatch):
        release: list[bool] = []
        finished: list[bool] = []

        async def slow(_files: list[tuple[str, bytes]]) -> AsyncGenerator[str, None]:
            while not release:
                await asyncio.sleep(0.01)
            finished.append(True)
            yield "event"

        monkeypatch.setattr("lilbee.server.chat_dispatch.image_ingest.add_uploads_stream", slow)
        async with AsyncTestClient(_app()) as client:
            resp = await client.post(
                "/v1/messages", json=_messages_body(_anthropic_image(PNG_BYTES)), headers=_headers()
            )
            assert resp.status_code == 200
            assert finished == []
            assert len(get_services().background_tasks) == 1
            release.append(True)
            await _drain()
        assert finished == [True]
        assert get_services().background_tasks == set()


@pytest.mark.usefixtures("setting_on")
class TestNothingIsAddedFromARefusedRequest:
    async def test_a_bad_image_beside_a_good_one_is_a_400(self, provider, uploads):
        bad = {"type": "image", "source": {"type": "url", "url": "http://127.0.0.1:9/x.png"}}
        resp = await _post("/v1/messages", _messages_body(_anthropic_image(PNG_BYTES), bad))
        assert resp.status_code == 400
        assert uploads.batches == []

    async def test_images_only_for_a_model_without_vision_is_a_400(self, provider, uploads):
        body = _messages_body(_anthropic_image(PNG_BYTES))
        body["messages"][0]["content"] = body["messages"][0]["content"][1:]
        resp = await _post("/v1/messages", body)
        assert resp.status_code == 400
        assert uploads.batches == []

    async def test_a_busy_backend_is_a_429(self, provider, uploads, monkeypatch):
        async def busy(_limit):
            raise ChatBusyError

        monkeypatch.setattr(
            "lilbee.server.chat_completions_api.routes.acquire_chat_slot_or_busy", busy
        )
        resp = await _post("/v1/chat/completions", _chat_body(_chat_image(PNG_BYTES)))
        assert resp.status_code == 429
        assert uploads.batches == []

    async def test_an_unknown_model_is_a_404(self, provider, uploads):
        body = _messages_body(_anthropic_image(PNG_BYTES))
        body["model"] = "vendor/Missing-GGUF/missing.gguf"
        resp = await _post("/v1/messages", body)
        assert resp.status_code == 404
        assert uploads.batches == []

    async def test_count_tokens_never_ingests(self, provider, uploads):
        body = _messages_body(_anthropic_image(PNG_BYTES))
        del body["stream"]
        del body["max_tokens"]
        resp = await _post("/v1/messages/count_tokens", body)
        assert resp.status_code == 200
        assert uploads.batches == []

    async def test_assistant_and_tool_message_images_are_never_ingested(self, provider, uploads):
        call = {"id": "c1", "type": "function", "function": {"name": "look", "arguments": "{}"}}
        body = {
            "model": REF,
            "messages": [
                {"role": "user", "content": "q"},
                {"role": "assistant", "content": None, "tool_calls": [call]},
                {
                    "role": "tool",
                    "tool_call_id": "c1",
                    "content": [{"type": "text", "text": "seen"}, _chat_image(PNG_BYTES)],
                },
            ],
        }
        resp = await _post("/v1/chat/completions", body)
        assert resp.status_code == 200
        assert uploads.batches == []


@pytest.mark.usefixtures("setting_on")
class TestStoppingTheServices:
    async def test_a_stop_cancels_an_upload_in_flight(self, provider, monkeypatch):
        started = asyncio.Event()
        cancelled: list[bool] = []

        async def never_ends(_files: list[tuple[str, bytes]]) -> AsyncGenerator[str, None]:
            started.set()
            try:
                await asyncio.sleep(60)
            except asyncio.CancelledError:
                cancelled.append(True)
                raise
            yield "event"

        monkeypatch.setattr(
            "lilbee.server.chat_dispatch.image_ingest.add_uploads_stream", never_ends
        )
        async with AsyncTestClient(_app()) as client:
            resp = await client.post(
                "/v1/messages", json=_messages_body(_anthropic_image(PNG_BYTES)), headers=_headers()
            )
            assert resp.status_code == 200
            await asyncio.wait_for(started.wait(), timeout=5)
            tasks = get_services().background_tasks
            reset_services()
            for _ in range(200):
                if not tasks:
                    break
                await asyncio.sleep(0.025)
            assert cancelled == [True]
            assert tasks == set()

    async def test_a_stop_leaves_a_finished_task_alone(self, provider):
        done = asyncio.create_task(asyncio.sleep(0))
        await done
        get_services().background_tasks.add(done)
        get_services().cancel_background_tasks()
        assert done.cancelled() is False
        get_services().background_tasks.discard(done)


class _Hang:
    """An upload that writes its files, then waits until the task is cancelled.

    With ``index_in`` set, the first file is indexed in that store before the wait.
    """

    def __init__(self) -> None:
        self.started = 0
        self.cancelled = 0
        self.index_in: Store | None = None
        self.on_second_start: Callable[[], None] = lambda: None

    async def stream(self, files: list[tuple[str, bytes]]) -> AsyncGenerator[str, None]:
        _write(files)
        if self.index_in is not None:
            name, raw = files[0]
            self.index_in.upsert_source(name, hashlib.sha256(raw).hexdigest(), 1)
        self.started += 1
        if self.started == 2:
            self.on_second_start()
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            self.cancelled += 1
            raise
        yield "event"


class _AddOrderSet(set):
    """A set of tasks that iterates in the order they were added."""

    def __init__(self) -> None:
        super().__init__()
        self.added: list[asyncio.Task[None]] = []
        self.on_add: Callable[[asyncio.Task[None]], None] = lambda _: None

    def add(self, task: asyncio.Task[None]) -> None:
        self.added.append(task)
        super().add(task)
        self.on_add(task)

    def __iter__(self):
        return (task for task in self.added if task in self)


async def _wait_for(condition: Callable[[], bool]) -> None:
    for _ in range(200):
        if condition():
            return
        await asyncio.sleep(0.025)
    raise AssertionError("the condition never held")


@pytest.mark.usefixtures("setting_on")
class TestStoppingSeveralIngests:
    async def test_a_stop_cancels_every_upload_in_flight(self, provider, monkeypatch):
        hang = _Hang()
        monkeypatch.setattr(
            "lilbee.server.chat_dispatch.image_ingest.add_uploads_stream", hang.stream
        )
        async with AsyncTestClient(_app()) as client:
            for raw in (PNG_BYTES, OTHER_BYTES):
                resp = await client.post(
                    "/v1/messages", json=_messages_body(_anthropic_image(raw)), headers=_headers()
                )
                assert resp.status_code == 200
            await _wait_for(lambda: hang.started == 1)
            tasks = get_services().background_tasks
            assert len(tasks) == 2
            reset_services()
            await _wait_for(lambda: not tasks)
        assert hang.started == 1
        assert hang.cancelled == 1

    @pytest.mark.parametrize("store_rebuilt", [False, True])
    async def test_no_save_starts_between_the_cancels_of_a_stop(
        self, provider, monkeypatch, store_rebuilt
    ):
        monkeypatch.setattr("lilbee.app.services._new_store", lambda *args: MagicMock())
        hang = _Hang()
        monkeypatch.setattr(
            "lilbee.server.chat_dispatch.image_ingest.add_uploads_stream", hang.stream
        )
        tasks = _AddOrderSet()
        set_services(dataclasses.replace(get_services(), background_tasks=tasks))
        turn_over = threading.Event()
        forced: list[bool] = []
        async with AsyncTestClient(_app()) as client:
            for raw in (PNG_BYTES, OTHER_BYTES):
                resp = await client.post(
                    "/v1/messages", json=_messages_body(_anthropic_image(raw)), headers=_headers()
                )
                assert resp.status_code == 200
                await _wait_for(lambda: hang.started == 1)
            saving, waiting = tasks.added
            loop = saving.get_loop()
            hang.on_second_start = turn_over.set
            loop.call_soon_threadsafe(waiting.add_done_callback, lambda _: turn_over.set())
            post = loop.call_soon_threadsafe

            def post_then_wait(callback, *args):
                handle = post(callback, *args)
                if callback == saving.cancel:
                    # The second save starts or ends before its own cancel is posted.
                    forced.append(turn_over.wait(timeout=5))
                return handle

            monkeypatch.setattr(loop, "call_soon_threadsafe", post_then_wait)
            if store_rebuilt:
                reset_store()
            reset_services()
            await _wait_for(lambda: not tasks)
        assert forced == [True]
        assert hang.started == 1
        assert hang.cancelled == 1
        assert not (cfg.documents_dir / _name(OTHER_BYTES, "png")).exists()

    @pytest.mark.parametrize("store_rebuilt", [False, True])
    async def test_a_save_that_has_not_run_yet_does_not_start_after_a_stop(
        self, provider, monkeypatch, store_rebuilt
    ):
        monkeypatch.setattr("lilbee.app.services._new_store", lambda *args: MagicMock())
        hang = _Hang()
        monkeypatch.setattr(
            "lilbee.server.chat_dispatch.image_ingest.add_uploads_stream", hang.stream
        )
        tasks = _AddOrderSet()
        set_services(dataclasses.replace(get_services(), background_tasks=tasks))
        turn_over = threading.Event()
        first_cancel_posted = threading.Event()
        forced: list[bool] = []
        stops: list[threading.Thread] = []

        def stop_before_the_second_save_runs(second: asyncio.Task[None]) -> None:
            saving = tasks.added[0]
            if second is saving:
                return
            loop = second.get_loop()
            hang.on_second_start = turn_over.set
            second.add_done_callback(lambda _: turn_over.set())
            post = loop.call_soon_threadsafe

            def post_then_wait(callback, *args):
                handle = post(callback, *args)
                if callback == saving.cancel:
                    first_cancel_posted.set()
                    # The second save starts or ends before its own cancel is posted.
                    forced.append(turn_over.wait(timeout=5))
                return handle

            monkeypatch.setattr(loop, "call_soon_threadsafe", post_then_wait)
            if store_rebuilt:
                reset_store()
            stops.append(threading.Thread(target=reset_services))
            stops[0].start()
            # Holds the loop, so the second save takes its first step after the stop began.
            forced.append(first_cancel_posted.wait(timeout=5))

        tasks.on_add = stop_before_the_second_save_runs
        async with AsyncTestClient(_app()) as client:
            first = await client.post(
                "/v1/messages", json=_messages_body(_anthropic_image(PNG_BYTES)), headers=_headers()
            )
            assert first.status_code == 200
            await _wait_for(lambda: hang.started == 1)
            # The stop lands inside this request, so its answer is not under test.
            await client.post(
                "/v1/messages",
                json=_messages_body(_anthropic_image(OTHER_BYTES)),
                headers=_headers(),
            )
            await _wait_for(lambda: not tasks)
        stops[0].join(timeout=5)
        assert forced == [True, True]
        assert hang.started == 1
        assert hang.cancelled == 1
        assert not (cfg.documents_dir / _name(OTHER_BYTES, "png")).exists()

    def test_a_task_on_a_closed_loop_does_not_stop_the_shutdown(self, provider):
        loop = asyncio.new_event_loop()
        task = loop.create_task(asyncio.sleep(60))
        loop.run_until_complete(asyncio.sleep(0))
        loop.close()
        services = get_services()
        services.background_tasks.add(task)
        reset_services()
        provider.shutdown.assert_called_once()
        services.store.close.assert_called_once()


class _Sync:
    """A stand-in for the library sync that keeps its own index, so the store can answer from it.

    Each call takes the next mode from ``modes`` and then ``ok``. A mode that starts with
    ``hold-`` waits until ``release`` is set before it acts. The events are thread events:
    the app runs on its own loop, which an event of the test's loop cannot wake.
    """

    def __init__(self) -> None:
        self.index: dict[str, str] = {}
        self.modes: list[str] = []
        self.calls = 0
        self.started = threading.Event()
        self.release = threading.Event()

    def sources(self, *_args: Any, **_kwargs: Any) -> list[dict[str, str]]:
        return [{"filename": name, "file_hash": digest} for name, digest in self.index.items()]

    def _pending(self) -> dict[str, str]:
        folder = cfg.documents_dir / "agent-images"
        found = {}
        for path in sorted(folder.iterdir()) if folder.exists() else []:
            name = f"agent-images/{path.name}"
            if name not in self.index:
                found[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        return found

    async def __call__(self, **_kwargs: Any) -> SyncResult:
        self.calls += 1
        mode = self.modes.pop(0) if self.modes else "ok"
        if mode.startswith("hold-"):
            self.started.set()
            while not self.release.is_set():
                await asyncio.sleep(0.01)
            mode = mode.removeprefix("hold-")
        pending = self._pending()
        if mode == "raise":
            raise RuntimeError("sync failed")
        if mode == "fail":
            return SyncResult(failed=list(pending), reasons=dict.fromkeys(pending, "unreadable"))
        self.index.update(pending)
        if mode == "other-fail":
            return SyncResult(added=list(pending), failed=["notes/other.txt"])
        return SyncResult(added=list(pending))


@pytest.fixture
def sync(provider, monkeypatch) -> _Sync:
    fake = _Sync()
    monkeypatch.setattr("lilbee.data.ingest.sync", fake)
    get_services().store.get_sources.side_effect = fake.sources
    return fake


_ROUTES = [
    pytest.param("/v1/messages", id="messages"),
    pytest.param("/v1/chat/completions", id="chat-completions"),
]


def _route_body(route: str, raw: bytes) -> dict[str, Any]:
    if route == "/v1/messages":
        return _messages_body(_anthropic_image(raw))
    return _chat_body(_chat_image(raw))


def _agent_files() -> list[str]:
    folder = cfg.documents_dir / "agent-images"
    return sorted(path.name for path in folder.iterdir()) if folder.exists() else []


@pytest.mark.usefixtures("setting_on")
@pytest.mark.parametrize("route", _ROUTES)
class TestTheFileFollowsTheIndex:
    """The real upload stream runs; only the sync is a stand-in."""

    async def test_a_success_keeps_its_file(self, sync, route):
        await _post(route, _route_body(route, PNG_BYTES))
        assert _agent_files() == [_name(PNG_BYTES, "png").split("/")[1]]
        assert list(sync.index) == [_name(PNG_BYTES, "png")]
        assert sync.calls == 1

    async def test_a_stop_while_the_sync_runs_deletes_the_file_and_a_retry_indexes_it(
        self, sync, route
    ):
        sync.modes = ["hold-ok"]
        services = get_services()
        async with AsyncTestClient(_app()) as client:
            resp = await client.post(route, json=_route_body(route, PNG_BYTES), headers=_headers())
            assert resp.status_code == 200
            await _wait_for(sync.started.is_set)
            reset_services()
            await _wait_for(lambda: not services.background_tasks)
        assert _agent_files() == []
        assert sync.index == {}
        # The retry goes to a container the stop did not mark.
        set_services(dataclasses.replace(services, background_stopped=threading.Event()))
        await _post(route, _route_body(route, PNG_BYTES))
        assert list(sync.index) == [_name(PNG_BYTES, "png")]
        assert _agent_files() == [_name(PNG_BYTES, "png").split("/")[1]]

    async def test_a_done_frame_that_names_the_file_failed_deletes_it(self, sync, route):
        sync.modes = ["fail"]
        await _post(route, _route_body(route, PNG_BYTES))
        assert _agent_files() == []
        assert sync.index == {}
        await _post(route, _route_body(route, PNG_BYTES))
        assert list(sync.index) == [_name(PNG_BYTES, "png")]
        assert _agent_files() == [_name(PNG_BYTES, "png").split("/")[1]]

    async def test_a_sync_that_raises_deletes_the_file_and_a_retry_indexes_it(self, sync, route):
        sync.modes = ["raise"]
        await _post(route, _route_body(route, PNG_BYTES))
        assert _agent_files() == []
        await _post(route, _route_body(route, PNG_BYTES))
        assert list(sync.index) == [_name(PNG_BYTES, "png")]

    async def test_an_unrelated_failed_file_keeps_the_indexed_image(self, sync, route):
        sync.modes = ["other-fail"]
        await _post(route, _route_body(route, PNG_BYTES))
        assert _agent_files() == [_name(PNG_BYTES, "png").split("/")[1]]
        assert list(sync.index) == [_name(PNG_BYTES, "png")]

    async def test_a_request_during_a_failing_sync_adds_the_image_after_it(self, sync, route):
        sync.modes = ["hold-raise"]
        services = get_services()
        async with AsyncTestClient(_app()) as client:
            for _ in range(2):
                resp = await client.post(
                    route, json=_route_body(route, PNG_BYTES), headers=_headers()
                )
                assert resp.status_code == 200
                if not sync.started.is_set():
                    await _wait_for(sync.started.is_set)
            await asyncio.sleep(0.2)
            assert sync.calls == 1
            sync.release.set()
            await _wait_for(lambda: not services.background_tasks)
        assert list(sync.index) == [_name(PNG_BYTES, "png")]
        assert _agent_files() == [_name(PNG_BYTES, "png").split("/")[1]]

    async def test_a_request_during_a_good_sync_adds_nothing_more(self, sync, route):
        sync.modes = ["hold-ok"]
        services = get_services()
        async with AsyncTestClient(_app()) as client:
            for _ in range(2):
                resp = await client.post(
                    route, json=_route_body(route, PNG_BYTES), headers=_headers()
                )
                assert resp.status_code == 200
                if not sync.started.is_set():
                    await _wait_for(sync.started.is_set)
            await asyncio.sleep(0.2)
            sync.release.set()
            await _wait_for(lambda: not services.background_tasks)
        assert sync.calls == 1
        assert list(sync.index) == [_name(PNG_BYTES, "png")]


class _FailsAfterWriting:
    """An upload that writes its files, then fails; the flags set what the library holds by then."""

    def __init__(self) -> None:
        self.index_first = False
        self.drop_first = False
        self.swap_services: Callable[[], None] | None = None
        self.loop_thread = 0

    async def stream(self, files: list[tuple[str, bytes]]) -> AsyncGenerator[str, None]:
        self.loop_thread = threading.get_ident()
        _write(files)
        if self.index_first:
            _index(*files[0])
        if self.drop_first:
            (cfg.documents_dir / files[0][0]).unlink()
        if self.swap_services is not None:
            self.swap_services()
        raise RuntimeError("upload failed")
        yield "event"


@pytest.fixture
def failing(monkeypatch) -> _FailsAfterWriting:
    seen = _FailsAfterWriting()
    monkeypatch.setattr("lilbee.server.chat_dispatch.image_ingest.add_uploads_stream", seen.stream)
    return seen


def _two_images() -> dict[str, Any]:
    return _messages_body(_anthropic_image(PNG_BYTES), _anthropic_image(OTHER_BYTES))


@pytest.mark.usefixtures("setting_on")
class TestTheCleanupOfAFailedBatch:
    async def test_it_deletes_the_unindexed_file_and_keeps_the_indexed_one(self, provider, failing):
        failing.index_first = True
        await _post("/v1/messages", _two_images())
        assert _agent_files() == [_name(PNG_BYTES, "png").split("/")[1]]

    async def test_it_asks_the_store_the_ingest_began_with_even_after_a_swap(
        self, provider, failing
    ):
        from tests.conftest import make_mock_services

        began_with = get_services()
        failing.index_first = True
        failing.swap_services = lambda: set_services(make_mock_services(provider=provider))
        await _post("/v1/messages", _two_images())
        await _wait_for(lambda: not began_with.background_tasks)
        assert _agent_files() == [_name(PNG_BYTES, "png").split("/")[1]]

    async def test_a_file_already_gone_does_not_stop_the_other_deletes(self, provider, failing):
        failing.drop_first = True
        await _post("/v1/messages", _two_images())
        assert _agent_files() == []

    async def test_it_reads_the_store_off_the_event_loop(self, provider, failing):
        threads: list[int] = []

        def sources() -> list[dict[str, str]]:
            threads.append(threading.get_ident())
            return []

        get_services().store.get_sources.side_effect = sources
        await _post("/v1/messages", _two_images())
        assert len(threads) == 2
        assert failing.loop_thread not in threads


@pytest.mark.usefixtures("setting_on")
class TestAStopWithARealLibrary:
    async def test_the_library_stays_closed_and_the_file_goes(
        self, provider, monkeypatch, tmp_path
    ):
        from lilbee.data.store import Store

        hang = _Hang()
        monkeypatch.setattr(
            "lilbee.server.chat_dispatch.image_ingest.add_uploads_stream", hang.stream
        )
        store = Store(cfg.model_copy(update={"lancedb_dir": tmp_path / "lancedb"}))
        services = dataclasses.replace(get_services(), store=store)
        set_services(services)
        async with AsyncTestClient(_app()) as client:
            resp = await client.post(
                "/v1/messages", json=_messages_body(_anthropic_image(PNG_BYTES)), headers=_headers()
            )
            assert resp.status_code == 200
            await _wait_for(lambda: hang.started == 1)
            assert store.is_open
            reset_services()
            await _wait_for(lambda: not services.background_tasks)
        assert hang.cancelled == 1
        assert _agent_files() == []
        assert store.is_open is False

    async def test_a_file_the_library_indexed_stays_and_the_other_goes(
        self, provider, monkeypatch, tmp_path
    ):
        from lilbee.data.store import Store

        store = Store(cfg.model_copy(update={"lancedb_dir": tmp_path / "lancedb"}))
        hang = _Hang()
        hang.index_in = store
        monkeypatch.setattr(
            "lilbee.server.chat_dispatch.image_ingest.add_uploads_stream", hang.stream
        )
        services = dataclasses.replace(get_services(), store=store)
        set_services(services)
        async with AsyncTestClient(_app()) as client:
            resp = await client.post("/v1/messages", json=_two_images(), headers=_headers())
            assert resp.status_code == 200
            await _wait_for(lambda: hang.started == 1)
            reset_services()
            await _wait_for(lambda: not services.background_tasks)
        assert hang.cancelled == 1
        assert _agent_files() == [_name(PNG_BYTES, "png").split("/")[1]]
        assert store.is_open is False


class TestTheSettingIsWritable:
    def test_a_settings_write_turns_the_ingest_on(self, monkeypatch):
        from lilbee.app.settings import apply_settings_update

        monkeypatch.setattr(cfg, "ingest_chat_images", False)
        apply_settings_update({"ingest_chat_images": True}, caller=SettingCaller.HOST)
        assert cfg.ingest_chat_images is True

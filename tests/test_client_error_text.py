"""A client gets a plain reason, never raw engine text or a path of this computer."""

from __future__ import annotations

import ast
import asyncio
import copy
import errno
import gc
import json
import logging
import os
import re
import threading
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
from filelock import Timeout as FileLockTimeout
from litestar import get
from mcp.server.mcpserver.exceptions import UnexpectedToolError
from pydantic import BaseModel, ValidationError, field_validator
from typer.testing import CliRunner

from lilbee import mcp_server as mcp_mod
from lilbee.app import engine_service, placement, status
from lilbee.app import models as app_models
from lilbee.app.analyze import SavedProfile
from lilbee.app.dataset import DatasetError, exports_folder
from lilbee.app.ingest import AddRollback
from lilbee.app.placement import PlacementError
from lilbee.app.presets import client_failure_text
from lilbee.app.profiles import client_file_failure_message, file_failure_message
from lilbee.app.services import ServicesStoppingError, get_services, set_services
from lilbee.app.settings import (
    SettingsUpdateResult,
    client_config_failure_message,
    config_write_failure_message,
)
from lilbee.catalog.download import ListingFailedError
from lilbee.catalog.types import ModelSource, ModelTask
from lilbee.cli.app import app
from lilbee.core import client_text as client_text_mod
from lilbee.core import security
from lilbee.core.client_text import (
    CONFIG_UNREAD_MESSAGE,
    UNEXPECTED_FAILURE_MESSAGE,
    client_text,
    client_words,
    for_client,
    full_text,
    joined,
    split_text,
)
from lilbee.core.config import CONFIG_FILE_NAME, cfg
from lilbee.core.profile_files import ProfileFolder
from lilbee.core.settings import ConfigReadFailedError, ReadOnlyConfigError
from lilbee.crawler import bootstrap
from lilbee.crawler import events as page_events
from lilbee.crawler import task as crawl_task
from lilbee.crawler.backends.crawlberg import events as crawl_events
from lilbee.crawler.models import CrawlResult
from lilbee.data.extract.backends import caller as backend_caller
from lilbee.data.extract.backends import vision_ocr
from lilbee.data.extract.backends.embedding import provider_embedders
from lilbee.data.extract.xberg import ChunkEmbeddingError, ChunkingError
from lilbee.data.ingest import SyncResult, pipeline
from lilbee.data.ingest.errors import error_reason
from lilbee.data.ingest.fanout import ShardDone
from lilbee.data.ingest.pipeline import IngestWorkersError
from lilbee.data.store import HeldOut, HeldRecord
from lilbee.data.types import HELD_REASON_FOR_CLIENT, SkippedSource
from lilbee.providers.base import BACKEND_FAILURE_MESSAGE, ProviderError, ProviderErrorKind
from lilbee.providers.fleet import planning
from lilbee.providers.fleet import provider as fleet_provider
from lilbee.providers.fleet.build_use import BuildHolds, removing
from lilbee.providers.fleet.client import LlamaServerClient
from lilbee.providers.fleet.devices import _compose_visible
from lilbee.providers.fleet.engine_store import EngineFolderError
from lilbee.providers.fleet.engines import choice as engine_choice
from lilbee.providers.fleet.engines import lemonade
from lilbee.providers.fleet.engines.base import EngineName
from lilbee.providers.fleet.engines.choice import EngineChoice, NoEngineError, PinError
from lilbee.providers.fleet.engines.host_gate import HostGate
from lilbee.providers.fleet.swap_manager import SwapManager
from lilbee.providers.roles import WorkerRole
from lilbee.providers.server_registry import ConfigReadError
from lilbee.runtime.cancellation import TaskCancelledError
from lilbee.runtime.progress import CrawlPageFailedEvent, EventType, SetupDoneEvent
from lilbee.server import app as server_app
from lilbee.server.chat_completions_api.errors import classify_provider_error
from lilbee.server.chat_dispatch.dispatch import (
    ModelDoesNotSupportToolsError,
    ModelNotFoundError,
)
from lilbee.server.handlers import models as models_handlers
from lilbee.server.handlers.engines import engine_install_stream
from lilbee.server.handlers.sse import SseStream
from lilbee.server.models import (
    AnalyzeSavedResponse,
    ConfigUpdateResponse,
    PlacementResponse,
)
from lilbee.server.route_names import name_engine_list
from lilbee.server.routes.engines import engine_prefer_route
from lilbee.server.routes.general import config_reset_route, config_update_route
from lilbee.server.routes.placement import (
    gpus_route,
    placement_clear_route,
    placement_route,
)
from lilbee.server.routes.presets import presets_add_route
from lilbee.wiki.stats import BuildStats
from tests._litestar_test_client import create_test_client
from tests.conftest import make_mock_services

_LOG = "/home/someone/lilbee/logs/llama-swap-chat.log"
_OUTPUT = "PLANTEDENGINEOUTPUT"
_FULL = f"The engine did not start. {_OUTPUT}. The full engine output is in {_LOG}"
_SHORT = "The chat model server did not start."


class _LibraryError(Exception):
    """An error of a class that lilbee does not define."""


# The test module is not lilbee, as a library's is not.
_LibraryError.__module__ = "somelibrary"


class _UnmarkedError(ValueError):
    """A class of lilbee's own that says nothing about clients."""


_UnmarkedError.__module__ = "lilbee.anywhere"

_SECRET = f"{_OUTPUT} password=hunter2 {_LOG}"
_UNMARKED = [
    pytest.param(ValueError(_SECRET), id="value"),
    pytest.param(RuntimeError(_SECRET), id="runtime"),
    pytest.param(KeyError(_SECRET), id="key"),
    pytest.param(PermissionError(_SECRET), id="permission"),
    pytest.param(OSError(_SECRET), id="os"),
    pytest.param(_UnmarkedError(_SECRET), id="new-lilbee-class"),
    pytest.param(_LibraryError(_SECRET), id="library"),
    pytest.param(ProviderError(_SECRET), id="provider"),
]


def _start_error() -> ProviderError:
    return ProviderError(_FULL, kind=ProviderErrorKind.SERVER, public_message=_SHORT)


def _assert_plain(shown: str, reason: str) -> None:
    assert reason in shown, shown
    assert _LOG not in shown and _OUTPUT not in shown, shown


def _refusing_services(error: Exception) -> SimpleNamespace:
    """A running server whose fleet cannot apply a change."""

    def replan_fleet(*, wait: bool = False) -> None:
        raise error

    return SimpleNamespace(provider=SimpleNamespace(replan_fleet=replan_fleet))


@pytest.fixture
def writes(tmp_path, monkeypatch) -> Iterator[None]:
    """An isolated config that the HTTP and MCP engine and placement writes may change."""
    monkeypatch.setattr(cfg, "data_root", tmp_path)
    monkeypatch.setattr(cfg, "allow_http_engines", True)
    monkeypatch.setattr(cfg, "allow_http_placement", True)
    monkeypatch.setattr(cfg, "mcp_engines_enabled", True)
    monkeypatch.setattr(cfg, "preferred_engine", cfg.preferred_engine)
    monkeypatch.setattr(cfg, "placement", cfg.placement)
    monkeypatch.setattr(engine_service, "_check_embed_identity", lambda *_a: None)
    monkeypatch.setattr(placement, "_plan_for_write", lambda *_a: object())
    yield


def _refuse(monkeypatch, error: Exception) -> None:
    services = _refusing_services(error)
    monkeypatch.setattr(engine_service, "peek_services", lambda: services)
    monkeypatch.setattr(placement, "peek_services", lambda: services)


def _lines_with(caplog, text: str) -> list[str]:
    """The log lines that hold *text*, in their words or in the error they carry."""
    return [
        record.getMessage()
        for record in caplog.records
        if text in record.getMessage() or (record.exc_info and text in str(record.exc_info[1]))
    ]


_NOT_APPLIED = "The running server did not apply the engine choice: "
_APPLY_ERRORS = [
    pytest.param(_start_error(), _SHORT.rstrip("."), id="engine start"),
    pytest.param(OSError(f"cannot read {_LOG} {_OUTPUT}"), BACKEND_FAILURE_MESSAGE[:-1], id="os"),
]


@pytest.mark.parametrize(("error", "reason"), _APPLY_ERRORS)
def test_an_engine_route_that_cannot_apply_names_the_reason_only(
    writes, monkeypatch, caplog, error: Exception, reason: str
) -> None:
    caplog.set_level(logging.WARNING, logger="lilbee")
    _refuse(monkeypatch, error)
    with create_test_client([engine_prefer_route]) as client:
        response = client.put("/api/engines/preferred", json={"engine": "auto"})

    assert response.status_code == 503, response.text
    _assert_plain(response.text, reason)
    assert _lines_with(caplog, _LOG) == [f"{_NOT_APPLIED}{error}"]


@pytest.mark.parametrize(("error", "reason"), _APPLY_ERRORS)
def test_the_engine_tool_that_cannot_apply_names_the_reason_only(
    writes, monkeypatch, caplog, error: Exception, reason: str
) -> None:
    caplog.set_level(logging.WARNING, logger="lilbee")
    _refuse(monkeypatch, error)

    reply = mcp_mod.engine_prefer_tool("auto")

    assert reply["code"] == engine_service.NOT_APPLIED_CODE
    _assert_plain(reply["error"], reason)
    assert _lines_with(caplog, _LOG) == [f"{_NOT_APPLIED}{error}"]


@pytest.mark.parametrize(("error", "reason"), _APPLY_ERRORS)
def test_the_full_apply_error_stays_for_the_terminal(
    writes, monkeypatch, error: Exception, reason: str
) -> None:
    _refuse(monkeypatch, error)

    with pytest.raises(engine_service.EngineNotAppliedError, match=r"logs/llama-swap-chat\.log"):
        engine_service.prefer("auto")


@pytest.mark.parametrize(("error", "reason"), _APPLY_ERRORS)
def test_a_placement_route_that_cannot_apply_names_the_reason_only(
    writes, monkeypatch, error: Exception, reason: str
) -> None:
    _refuse(monkeypatch, error)
    with create_test_client([placement_clear_route]) as client:
        response = client.delete("/api/placement")

    assert response.status_code == 503, response.text
    _assert_plain(response.text, reason)


@pytest.mark.parametrize(("error", "reason"), _APPLY_ERRORS)
def test_the_placement_tool_that_cannot_apply_names_the_reason_only(
    writes, monkeypatch, error: Exception, reason: str
) -> None:
    _refuse(monkeypatch, error)

    reply = mcp_mod.clear_placement_tool()

    _assert_plain(reply["error"], reason)


def test_an_unreadable_config_is_not_reported_as_a_failed_probe(monkeypatch) -> None:
    def broken() -> None:
        raise ConfigReadFailedError(13, "access denied", "config.toml")

    async def broken_route() -> None:
        broken()

    monkeypatch.setattr(mcp_mod, "get_placement", broken)
    monkeypatch.setattr("lilbee.server.handlers.placement", broken_route)

    with create_test_client([placement_route]) as client:
        response = client.get("/api/placement")

    for shown in (response.text, mcp_mod.get_placement_tool()["error"]):
        assert CONFIG_UNREAD_MESSAGE in shown and "probe" not in shown, shown


_READ_ERRORS = [
    pytest.param(_start_error(), _SHORT, id="engine start"),
    pytest.param(OSError(f"cannot read {_LOG} {_OUTPUT}"), "Could not probe the GPUs", id="os"),
]


@pytest.mark.parametrize(("error", "reason"), _READ_ERRORS)
@pytest.mark.parametrize(
    ("route", "path", "read"),
    [
        (placement_route, "/api/placement", "placement"),
        (gpus_route, "/api/gpus", "gpus"),
    ],
)
def test_a_placement_read_that_fails_names_the_reason_only(
    monkeypatch, route, path: str, read: str, error: Exception, reason: str
) -> None:
    async def broken() -> None:
        raise error

    monkeypatch.setattr(f"lilbee.server.handlers.{read}", broken)
    with create_test_client([route]) as client:
        response = client.get(path)

    assert response.status_code == 503, response.text
    _assert_plain(response.text, reason)


@pytest.mark.parametrize(("error", "reason"), _READ_ERRORS)
@pytest.mark.parametrize(
    ("tool", "read"),
    [("get_placement_tool", "get_placement"), ("get_gpus_tool", "get_planned_placement")],
)
def test_a_placement_tool_that_cannot_read_names_the_reason_only(
    monkeypatch, tool: str, read: str, error: Exception, reason: str
) -> None:
    def broken() -> None:
        raise error

    monkeypatch.setattr(mcp_mod, read, broken)

    reply = getattr(mcp_mod, tool)()

    _assert_plain(reply["error"], reason)


_REFUSAL = "the address is not a web page"
_KINDS = [
    pytest.param(_start_error(), _SHORT, id="engine"),
    pytest.param(OSError(errno.EACCES, "denied", _LOG), os.strerror(errno.EACCES), id="os"),
    pytest.param(OSError(f"cannot read {_LOG}"), UNEXPECTED_FAILURE_MESSAGE, id="os-text"),
    pytest.param(_LibraryError(f"{_OUTPUT} {_LOG}"), UNEXPECTED_FAILURE_MESSAGE, id="library"),
    pytest.param(for_client(ValueError(_REFUSAL)), _REFUSAL, id="bad-input"),
    pytest.param(for_client(RuntimeError(_REFUSAL)), _REFUSAL, id="refusal"),
    pytest.param(for_client(FileNotFoundError(_REFUSAL)), _REFUSAL, id="not-found"),
    pytest.param(for_client(DatasetError(_REFUSAL)), _REFUSAL, id="lilbee"),
]


async def _stream_end(error: Exception) -> str:
    """The last frame of the add, import, crawl, sync and wiki streams."""

    async def fail() -> None:
        raise error

    stream = SseStream()
    task = asyncio.ensure_future(fail())
    await asyncio.wait([task])
    frame = stream.terminal_frame(task, lambda _: {})
    assert frame is not None
    return frame


async def _pull_stream(error: Exception) -> str:
    with mock.patch.object(models_handlers, "pull_wire_fields", side_effect=error):
        return "".join([f async for f in models_handlers.models_pull("org/model")])


async def _install_stream(error: Exception) -> str:
    with mock.patch.object(engine_service, "install", side_effect=error):
        return "".join([f async for f in engine_install_stream("llama.cpp")])


async def _external_models(error: Exception) -> str:
    models_handlers._external_cache.clear()
    with mock.patch.object(get_services().provider, "list_models", side_effect=error):
        return (await models_handlers.list_external_models()).error or ""


@pytest.fixture
def services() -> Iterator[None]:
    svc = make_mock_services()
    set_services(svc)
    yield
    set_services(None)


@pytest.mark.parametrize("surface", [_stream_end, _pull_stream, _install_stream, _external_models])
@pytest.mark.parametrize(("error", "reason"), _KINDS)
async def test_every_task_surface_picks_the_client_text_by_the_kind(
    services, surface, error: Exception, reason: str
) -> None:
    _assert_plain(await surface(error), reason)


async def _search_tool(error: Exception) -> str:
    with mock.patch.object(get_services().searcher, "search_report", side_effect=error):
        return json.dumps(mcp_mod.search("seeds"), default=str)


async def _rebuild(error: Exception) -> str:
    with mock.patch("lilbee.data.ingest.sync", side_effect=error):
        return str((await mcp_mod._rebuild_when(True))["rebuild_error"])


@pytest.mark.parametrize("surface", [_stream_end, _search_tool, _rebuild])
@pytest.mark.parametrize(
    ("error", "shown", "lines"),
    [
        pytest.param(
            ProviderError(_SHORT, kind=ProviderErrorKind.CAPACITY, public_message=_SHORT),
            _SHORT,
            ["Chat backend failure (capacity)"],
            id="public words",
        ),
        pytest.param(_start_error(), _SHORT, ["Chat backend failure (server)"], id="shorter words"),
        pytest.param(
            ProviderError(_FULL, kind=ProviderErrorKind.SERVER),
            BACKEND_FAILURE_MESSAGE,
            ["Chat backend failure (server)"],
            id="hidden words",
        ),
        pytest.param(for_client(ProviderError(_SHORT)), _SHORT, [], id="own words"),
    ],
)
async def test_a_provider_failure_in_a_reply_is_logged_once_with_its_kind(
    services, caplog, surface, error: Exception, shown: str, lines: list[str]
) -> None:
    caplog.set_level(logging.WARNING, logger="lilbee")

    assert shown in await surface(error)
    assert _lines_with(caplog, str(error)) == lines


async def test_a_failed_model_list_is_logged_once(services, caplog) -> None:
    caplog.set_level(logging.WARNING, logger="lilbee")

    await _external_models(RuntimeError(_FULL))

    assert _lines_with(caplog, _FULL) == [f"Failed to list external models: {_FULL}"]


async def test_a_failed_crawl_is_logged_once(monkeypatch, caplog) -> None:
    caplog.set_level(logging.WARNING, logger="lilbee")

    async def fail(*_a: object, **_k: object) -> None:
        raise RuntimeError(_FULL)

    monkeypatch.setattr(crawl_task, "crawl_and_save", fail)
    task = crawl_task.CrawlTask(task_id="t", url="https://example.com", depth=0, max_pages=None)
    await crawl_task.run_crawl(task)

    assert _lines_with(caplog, _FULL) == [f"Crawl failed: {task.shown_url}: {_FULL}"]


def test_a_failed_fan_out_names_no_log_to_a_client() -> None:
    failure = ShardDone(kind="done", index=0, result=None, error=f"boom, see {_LOG}")
    spec = SimpleNamespace(config=SimpleNamespace(data_root=Path("/home/someone")))
    error = IngestWorkersError(
        pipeline._worker_failure_message([failure], [spec]), public_message="1 failed."
    )

    assert client_text(error) == "1 failed."
    assert _LOG in str(error)


def _no_secret(shown: str) -> None:
    assert "hunter2" not in shown and _LOG not in shown and _OUTPUT not in shown, shown


@pytest.mark.parametrize("surface", [_stream_end, _pull_stream, _install_stream, _external_models])
@pytest.mark.parametrize("error", _UNMARKED)
async def test_no_task_surface_sends_an_unmarked_error(services, surface, error: Exception) -> None:
    _no_secret(await surface(error))


@pytest.mark.parametrize("error", _UNMARKED)
def test_a_sync_reason_holds_no_unmarked_text(error: Exception) -> None:
    _no_secret(error_reason(error))


@pytest.mark.parametrize("error", _UNMARKED)
async def test_the_crawl_status_holds_no_unmarked_text(monkeypatch, error: Exception) -> None:
    async def fail(*_a: object, **_k: object) -> None:
        raise error

    monkeypatch.setattr(crawl_task, "crawl_and_save", fail)
    task = crawl_task.CrawlTask(task_id="t", url="https://example.com", depth=0, max_pages=None)
    await crawl_task.run_crawl(task)

    assert _OUTPUT in full_text(task.error or "")
    _no_secret(task.error or "")


async def test_a_setup_event_gives_a_client_its_own_words() -> None:
    stream = SseStream()
    stream._build_callback()(
        EventType.SETUP_DONE,
        SetupDoneEvent(component="chromium", success=False, error=split_text(_SECRET, "Failed.")),
    )

    frame = await asyncio.wait_for(stream.queue.get(), 1)

    _no_secret(frame)
    assert "Failed." in frame


async def test_a_failed_chromium_runner_keeps_its_text_off_the_stream(monkeypatch) -> None:
    def broken() -> None:
        raise bootstrap.CrawlerBrowserError(_SECRET)

    monkeypatch.setattr(bootstrap, "_resolve_playwright_runner", broken)
    events: list[object] = []

    with pytest.raises(bootstrap.CrawlerBrowserError):
        await bootstrap._install_chromium(lambda _kind, data: events.append(data))

    done = events[-1]
    assert isinstance(done, SetupDoneEvent)
    assert full_text(done.error) == _SECRET
    assert done.error == UNEXPECTED_FAILURE_MESSAGE


def test_a_wrapped_error_keeps_its_lead_and_loses_the_cause() -> None:
    try:
        try:
            raise _LibraryError(_SECRET)
        except _LibraryError as exc:
            raise for_client(RuntimeError(f"The pack is damaged ({exc}).")) from exc
    except RuntimeError as wrapped:
        shown = client_text(wrapped)

    assert shown == f"The pack is damaged ({UNEXPECTED_FAILURE_MESSAGE.rstrip('.')})."


def test_words_that_differ_from_the_error_are_logged_whole(caplog) -> None:
    caplog.set_level(logging.WARNING, logger=client_text_mod.__name__)

    client_text(ValueError(_SECRET))

    assert _SECRET in caplog.text


async def test_a_failed_fan_out_raises_the_short_words(monkeypatch) -> None:
    failed = ShardDone(kind="done", index=0, result=None, error=f"boom, see {_LOG}")

    async def workers(*_a: object, **_k: object) -> list[ShardDone]:
        return [failed]

    monkeypatch.setattr(pipeline, "run_workers", workers)
    monkeypatch.setattr(pipeline, "_forget_missing_in_wiki", lambda: None)
    spec = SimpleNamespace(config=SimpleNamespace(data_root=Path("/home/someone")))

    with pytest.raises(IngestWorkersError) as raised:
        await pipeline._sync_across_workers(
            [spec], mock.MagicMock(), options=mock.MagicMock(), quiet=True,
            on_progress=lambda *_a: None, cancel=None,
        )  # fmt: skip

    shown = client_text(raised.value)
    assert shown.startswith("1 ingest worker(s) failed.") and "someone" not in shown, shown


def test_the_rebuild_of_the_command_line_keeps_the_whole_reason(monkeypatch) -> None:
    result = SyncResult(failed=["a.md"], reasons={"a.md": split_text(_SECRET, "no")})
    monkeypatch.setattr("lilbee.cli.commands.ingest_sync.run_rebuild", lambda: result)

    ran = CliRunner().invoke(app, ["--json", "rebuild"])

    assert _OUTPUT in ran.output, ran.output


def test_a_stopped_engine_says_so_to_a_client() -> None:
    manager = SwapManager.__new__(SwapManager)
    manager._port = None

    with pytest.raises(ProviderError) as raised:
        manager.endpoint()

    assert client_text(raised.value) == "The local model engine is not running."


def test_a_restarted_engine_says_so_to_a_client() -> None:
    error = fleet_provider._EngineRestartedError("The engine restarted.")

    assert client_text(error) == "The engine restarted."


def test_a_build_being_removed_is_named_to_a_client(tmp_path) -> None:
    build = tmp_path / "fx" / "2-cpu"
    build.mkdir(parents=True)

    with removing(build), pytest.raises(ProviderError) as raised:
        BuildHolds([build])

    assert client_text(raised.value).startswith("Engine fx 2 (cpu) is being removed.")


def test_a_card_outside_the_visible_list_is_named_to_a_client() -> None:
    with pytest.raises(ProviderError) as raised:
        _compose_visible([1], "CUDA_VISIBLE_DEVICES", "0")

    assert client_text(raised.value).startswith("Card index 1 is outside CUDA_VISIBLE_DEVICES='0'.")


_SURFACE_MODULES = ["mcp_server.py", "server", "app"]
_LOG_METHODS = {"debug", "info", "warning", "error", "exception"}
# Words that only choose an error code; the reply takes its own words elsewhere.
_CLASSIFIERS = {"classify_load_error", "client_text"}
# The functions of app/ whose full text is for the terminal. No surface module may name one.
_TERMINAL_TEXTS = {
    "export_failure_text",
    "failure_text",
    "file_failure_message",
    "config_write_failure_message",
    "config_read_failure_message",
}
_TERMINAL_ONLY = _TERMINAL_TEXTS | {"_config_failure_message"}
_EXCEPTION_TYPE = re.compile(r"\w*(Error|Exception)\b")


def _exception_names(tree: ast.Module) -> set[str]:
    """The names that hold an error: caught, passed as one, or read off a task."""
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ExceptHandler) and node.name:
            names.add(node.name)
        elif isinstance(node, ast.arg) and node.annotation is not None:
            if _EXCEPTION_TYPE.search(ast.unparse(node.annotation)):
                names.add(node.arg)
        elif (
            isinstance(node, ast.Assign)
            and isinstance(node.value, ast.Call)
            and ast.unparse(node.value.func).endswith(".exception")
        ):
            names.update(ast.unparse(target) for target in node.targets)
    return names | _aliases(tree, names)


def _aliases(tree: ast.Module, names: set[str]) -> set[str]:
    """The names that a plain assignment gives to an error of *names*."""
    held = set(names)
    copies = [
        (target.id, node.value.id)
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Name)
        for target in node.targets
        if isinstance(target, ast.Name)
    ]
    while added := {name for name, source in copies if source in held} - held:
        held |= added
    return held - names


def _texts_of(node: ast.AST) -> list[ast.expr]:
    """The expressions that *node* turns into text."""
    if isinstance(node, ast.FormattedValue):
        return [node.value]
    if isinstance(node, ast.Attribute) and node.attr == "args":
        return [node.value]
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mod):
        return node.right.elts if isinstance(node.right, ast.Tuple) else [node.right]
    if isinstance(node, ast.Call):
        formats = isinstance(node.func, ast.Attribute) and node.func.attr == "format"
        if formats or ast.unparse(node.func) in {"str", "repr"}:
            return [*node.args, *(keyword.value for keyword in node.keywords)]
    return []


def _quiet_nodes(tree: ast.Module, *, in_app: bool) -> set[int]:
    """The nodes whose text reaches no client, or takes its client words elsewhere."""
    quiet: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            logs = isinstance(node.func, ast.Attribute) and node.func.attr in _LOG_METHODS
            named = isinstance(node.func, ast.Name) and node.func.id in _CLASSIFIERS
            silent = logs or named
        elif isinstance(node, ast.Assign):
            silent = ast.unparse(node.targets[0]) == "raw"
        elif isinstance(node, ast.Raise):
            # A raise in app/ takes its client words from the rule at the surface.
            silent = in_app
        else:
            silent = isinstance(node, ast.FunctionDef) and node.name in _TERMINAL_ONLY and in_app
        if silent:
            quiet.update(id(child) for child in ast.walk(node))
    return quiet


def _raw_texts(tree: ast.Module, *, in_app: bool) -> list[int]:
    """Lines that turn an error into text outside a log call."""
    quiet = _quiet_nodes(tree, in_app=in_app)
    caught = _exception_names(tree)
    lines = []
    for node in ast.walk(tree):
        if id(node) in quiet:
            continue
        shown = {value.id for value in _texts_of(node) if isinstance(value, ast.Name)}
        if shown & caught:
            lines.append(node.lineno)
    return lines


def _surface_files() -> list[tuple[str, ast.Module]]:
    root = Path(mcp_mod.__file__).parent
    files: list[Path] = []
    for name in _SURFACE_MODULES:
        files += [root / name] if name.endswith(".py") else sorted((root / name).rglob("*.py"))
    return [
        (path.relative_to(root).as_posix(), ast.parse(path.read_text(encoding="utf-8")))
        for path in files
    ]


def test_no_surface_module_turns_an_error_into_text() -> None:
    files = _surface_files()

    found = [
        f"{name}:{line}"
        for name, tree in files
        for line in _raw_texts(tree, in_app=name.startswith("app/"))
    ]

    assert len(files) > 40
    assert found == []


def test_no_server_or_tool_module_names_a_terminal_text() -> None:
    found = [
        f"{name}:{node.lineno}"
        for name, tree in _surface_files()
        if not name.startswith("app/")
        for node in ast.walk(tree)
        if (isinstance(node, ast.Name) and node.id in _TERMINAL_TEXTS)
        or (isinstance(node, ast.Attribute) and node.attr in _TERMINAL_TEXTS)
    ]

    assert found == []


@pytest.mark.parametrize(
    "source",
    [
        "try:\n    pass\nexcept OSError as exc:\n    reply = str(exc)\n",
        "try:\n    pass\nexcept OSError as exc:\n    reply = f'Not saved: {exc}'\n",
        "def notice(error: OSError) -> str:\n    return str(error)\n",
        "failure = task.exception()\nreply = f'{failure}'\n",
        "try:\n    pass\nexcept OSError as exc:\n    reply = exc.args[0]\n",
        "try:\n    pass\nexcept OSError as exc:\n    reply = '{}'.format(exc)\n",
        "try:\n    pass\nexcept OSError as exc:\n    reply = '{why}'.format(why=exc)\n",
        "try:\n    pass\nexcept OSError as exc:\n    reply = '%s' % exc\n",
        "try:\n    pass\nexcept OSError as exc:\n    reply = '%s: %s' % ('a', exc)\n",
        "try:\n    pass\nexcept OSError as exc:\n    held = exc\n    last = held\n"
        "    reply = str(last)\n",
    ],
    ids=[
        "str",
        "f-string",
        "parameter",
        "task",
        "args",
        "format",
        "format-keyword",
        "percent",
        "percent-tuple",
        "alias",
    ],
)
def test_the_census_finds_each_way_to_send_an_error(source: str) -> None:
    assert _raw_texts(ast.parse(source), in_app=True)


@pytest.mark.parametrize(
    ("folder", "inside"),
    [
        pytest.param(exports_folder, True, id="exports folder"),
        pytest.param(lambda: exports_folder().parent, False, id="data folder"),
        pytest.param(
            lambda: exports_folder().with_name("exports-old"), False, id="beside the exports folder"
        ),
        pytest.param(lambda: Path("/elsewhere"), False, id="elsewhere"),
    ],
)
def test_an_export_names_a_refused_path_only_in_the_exports_folder(
    monkeypatch, folder: Callable[[], Path], inside: bool
) -> None:
    refused = str(folder() / "out.jsonl")

    def refuse(*_a: object, **_k: object) -> None:
        raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), refused)

    monkeypatch.setattr("lilbee.app.dataset.export_to_new_file", refuse)

    shown = mcp_mod.export_dataset("out.jsonl")["error"]

    assert os.strerror(errno.EACCES) in shown, shown
    assert (refused in shown) is inside, shown


def test_the_no_server_reply_drops_the_path_of_a_missing_engine() -> None:
    """The reply keeps the lead; the log and the terminal keep the whole text."""
    provider = fleet_provider.FleetProvider()
    cause = OSError(errno.ENOENT, "No such file or directory", _LOG)
    missing = for_client(ProviderError(f"llama-server binary not found. {cause}"))
    missing.__cause__ = cause
    with (
        mock.patch.object(provider, "_engine_problem", return_value=missing),
        pytest.raises(ProviderError) as raised,
    ):
        provider._raise_no_clients(WorkerRole.CHAT)
    assert _LOG in str(raised.value)
    reply = client_text(raised.value)
    assert "llama-server binary not found" in reply
    assert _LOG not in reply


def test_a_plan_refusal_keeps_its_path_for_the_terminal_only(monkeypatch) -> None:
    """The reason of a refused role reaches a client without the path, after a copy too."""
    full = f"No model file at {_LOG}"

    def refuse(*_a: object) -> None:
        raise for_client(ProviderError(full), "No model file.")

    @dataclass
    class _Placement:
        instances: tuple

    monkeypatch.setattr(planning, "gates", lambda *_a: True)
    monkeypatch.setattr(planning.canary, "require_pass", refuse)
    monkeypatch.setattr(planning.engine_params, "resolve_model_path", lambda ref: ref)
    instance = SimpleNamespace(role=WorkerRole.CHAT, target=None)
    engines = {WorkerRole.CHAT: SimpleNamespace(name="llama.cpp")}

    _, refused = planning._without_failed_canaries(
        _Placement((instance,)), {WorkerRole.CHAT: "m"}, engines
    )
    provider = fleet_provider.FleetProvider()
    provider._refused_roles = copy.deepcopy(refused)
    with pytest.raises(ProviderError) as raised:
        provider._raise_no_clients(WorkerRole.CHAT)

    assert str(raised.value) == full
    assert client_text(raised.value) == "No model file."


def test_a_listing_error_is_client_text_only_where_it_is_raised_marked() -> None:
    """The class gives no mark: a new raise site that embeds engine text stays private."""
    error = ListingFailedError(f"Cannot query files for org/model: {_LOG}")

    assert client_text(error) == UNEXPECTED_FAILURE_MESSAGE


def test_a_quoted_cause_that_redaction_changes_stays_hidden() -> None:
    """The message is redacted when built, so the quoted cause is matched before that."""
    cause = RuntimeError(f"url https://user:hunter2@host/v1?api_key=hunter2 log {_LOG}")
    try:
        raise for_client(ProviderError(f"Chat failed: {cause}")) from cause
    except ProviderError as exc:
        shown = client_text(exc)

    assert shown == f"Chat failed: {UNEXPECTED_FAILURE_MESSAGE.rstrip('.')}"


@pytest.mark.parametrize(
    ("raised", "shown"),
    [
        (for_client(ValueError("Use 1.")), "count: Use 1."),
        (ValueError(_SECRET), f"count: {UNEXPECTED_FAILURE_MESSAGE}"),
    ],
    ids=["marked", "unmarked"],
)
def test_a_validator_error_reaches_a_client_only_when_marked(raised, shown) -> None:
    class Counted(BaseModel):
        count: int

        @field_validator("count")
        @classmethod
        def refuse(cls, value: int) -> int:
            raise raised

    with pytest.raises(ValidationError) as caught:
        Counted(count=2)

    assert client_text(caught.value) == shown


def test_a_refused_engines_folder_with_no_engine_names_no_path() -> None:
    error = EngineFolderError(Path(_LOG).parent, "")

    assert _LOG not in error.client_message and "on the server" in error.client_message
    assert str(Path(_LOG).parent) in str(error)


class _ShortNotInstalled(ModelNotFoundError):
    public_message = "No such model."


class _ShortNoTools(ModelDoesNotSupportToolsError):
    public_message = "No tool calls."


@pytest.mark.parametrize(
    ("error", "shown"),
    [
        (_ShortNotInstalled(_LOG), "No such model."),
        (_ShortNoTools(_LOG), "No tool calls."),
        (ConfigReadError(_SECRET), UNEXPECTED_FAILURE_MESSAGE),
    ],
    ids=["not-installed", "no-tools", "config"],
)
def test_a_chat_completions_refusal_takes_its_words_from_the_one_rule(error, shown) -> None:
    classified = classify_provider_error(error)

    assert classified is not None
    assert classified.message == shown


class _ShortStopping(ServicesStoppingError):
    public_message = "Stopping."


@pytest.mark.parametrize(
    ("error", "shown"),
    [
        (_ShortStopping(), "Stopping."),
        (ConfigReadError(_SECRET), UNEXPECTED_FAILURE_MESSAGE),
    ],
    ids=["stopping", "config"],
)
def test_a_503_of_the_app_takes_its_words_from_the_one_rule(error, shown) -> None:
    handlers = {
        ServicesStoppingError: server_app._services_stopping_response,
        ConfigReadError: server_app._config_unreadable_response,
    }

    @get("/fails")
    async def fails() -> None:
        raise error

    with create_test_client([fails], exception_handlers=handlers) as client:
        response = client.get("/fails")

    assert response.status_code == 503
    assert shown in response.text
    _no_secret(response.text)


# A folder name that no client may read: it stands for the home of the user.
_HOME = "plantedperson"
_UNWRITABLE = "config.toml is read-only"


def _read_only(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("top_k = 5\n", encoding="utf-8")
    path.chmod(0o400)


@pytest.fixture
def read_only_config(writes, tmp_path, monkeypatch) -> Iterator[Path]:
    """A config.toml under a home folder that its owner made read-only."""
    root = tmp_path / _HOME
    monkeypatch.setattr(cfg, "data_root", root)
    path = root / CONFIG_FILE_NAME
    _read_only(path)
    # A user with every permission writes a read-only file too, so the check is planted.
    monkeypatch.setattr(os, "access", lambda *_a, **_k: False)
    yield path


def _no_home(shown: str) -> None:
    assert _HOME not in shown, shown
    _no_secret(shown)


@pytest.mark.parametrize(
    ("route", "method", "url", "body"),
    [
        (config_update_route, "PATCH", "/api/config", {"top_k": 3}),
        (config_reset_route, "POST", "/api/config/reset", {"keys": ["top_k"]}),
        (
            presets_add_route,
            "POST",
            "/api/presets",
            {"name": "p", "url": "http://127.0.0.1:1/v1", "roles": ["chat"]},
        ),
    ],
)
def test_a_refused_config_write_names_no_folder_to_an_http_client(
    services, read_only_config, route, method: str, url: str, body: dict[str, object]
) -> None:
    handlers = {ReadOnlyConfigError: server_app._config_read_only_response}
    with create_test_client([route], exception_handlers=handlers) as client:
        response = client.request(method, url, json=body)

    assert response.status_code >= 400, response.text
    _no_home(response.text)


@pytest.mark.parametrize(
    ("tool", "args"), [("settings_set", {"top_k": 3}), ("settings_reset", ["top_k"])]
)
def test_a_refused_config_write_names_no_folder_to_an_mcp_client(
    services, read_only_config, tool: str, args: object
) -> None:
    shown = str(getattr(mcp_mod, tool)(args))

    assert _UNWRITABLE in shown, shown
    _no_home(shown)


@pytest.mark.parametrize("code", [errno.EACCES, errno.ENOSPC, None])
def test_a_failed_config_write_keeps_its_cause_from_a_client(code: int | None, caplog) -> None:
    where = f"/home/{_HOME}/{CONFIG_FILE_NAME}"
    error = OSError(where) if code is None else OSError(code, "refused", where)
    caplog.set_level(logging.WARNING, logger="lilbee")

    shown = client_config_failure_message(error)

    _no_home(shown)
    assert shown.startswith(f"Could not write {CONFIG_FILE_NAME}"), shown
    assert code is None or os.strerror(code) in shown, shown
    assert _HOME in caplog.text
    assert _HOME in config_write_failure_message(error)


@pytest.mark.parametrize(
    "error",
    [
        PermissionError(errno.EACCES, "denied", f"/home/{_HOME}/profiles/a.toml"),
        OSError(f"cannot write /home/{_HOME}/profiles/a.toml"),
    ],
)
def test_a_refused_profile_write_names_no_folder_to_a_client(error: OSError) -> None:
    def refuse() -> None:
        raise error

    _no_home(str(mcp_mod._profile_call(refuse)))
    _no_home(client_file_failure_message(error))
    assert _HOME in file_failure_message(error)


def test_a_refused_preset_value_reaches_a_client_without_an_unmarked_text() -> None:
    _no_secret(client_failure_text(ValueError(_SECRET)))


@pytest.mark.parametrize(
    "error",
    [
        PermissionError(errno.EACCES, "denied", f"/home/{_HOME}/config.toml"),
        RuntimeError(f"{_SECRET} /home/{_HOME}"),
    ],
)
def test_a_role_that_a_pull_cannot_fill_keeps_the_cause_from_a_client(
    monkeypatch, error: Exception
) -> None:
    def refuse(*_a: object, **_k: object) -> None:
        raise error

    manifest = SimpleNamespace(ref="org/model", task=ModelTask.CHAT)
    monkeypatch.setattr(app_models, "_installed_model", lambda _ref: manifest)
    monkeypatch.setattr(app_models, "empty_model_field", lambda _task: "chat_model")
    monkeypatch.setattr("lilbee.app.settings.apply_settings_update", refuse)

    notice = app_models.adopted_pull("org/model", ModelSource.REMOTE, "Downloaded.").notice

    assert notice is not None
    assert "org/model is not set as chat_model" in notice
    _no_home(notice)
    assert str(error) in full_text(notice)


async def test_a_pull_stream_sends_the_client_words_of_the_notice(monkeypatch) -> None:
    notice = split_text(f"Not set: {_SECRET}", "Not set.")
    adopted = app_models.RoleAdoption(notice=notice)
    monkeypatch.setattr(models_handlers, "adopted_pull", lambda *_a: adopted)
    monkeypatch.setattr(models_handlers, "pull_wire_fields", lambda *_a: {})
    monkeypatch.setattr(
        models_handlers, "repeat_pull_result", lambda *_a, **_k: SimpleNamespace(warning=None)
    )

    frames = "".join([f async for f in models_handlers.models_pull("org/model")])

    assert "Not set." in frames, frames
    _no_secret(frames)


async def test_the_pull_tool_sends_the_client_words_of_the_notice(monkeypatch) -> None:
    notice = split_text(f"Not set: {_SECRET}", "Not set.")
    result = app_models.PullResult(model="org/model", source="native", status="ok")
    adopted = result.model_copy(update={"warning": notice})
    monkeypatch.setattr(app_models, "pull_model_data", lambda *_a, **_k: result)
    monkeypatch.setattr(app_models, "with_role_adopted", lambda _result: adopted)

    reply = await mcp_mod.model_pull("org/model")

    assert reply["warning"] == "Not set."


@pytest.mark.parametrize(
    "engine",
    [
        EngineName.TEI,
        EngineName.MISTRAL,
        EngineName.MLX,
        EngineName.IK_LLAMA,
        EngineName.OVMS,
        EngineName.OPENVINO,
    ],
)
def test_an_engine_that_is_not_installed_keeps_the_advice_cause_from_a_client(
    monkeypatch, engine: EngineName
) -> None:
    adapter = engine_choice.ADAPTERS[engine]
    advice = split_text(f"Cannot install: {_SECRET}", "Cannot install.")
    monkeypatch.setattr(engine_choice, "install_advice", lambda *_a: advice)
    monkeypatch.setattr(engine_choice, "store_tool", lambda *_a: None)
    replaced = {
        EngineName.TEI: {"_record": lambda *_a: None},
        EngineName.IK_LLAMA: {"pick_build": lambda *_a: SimpleNamespace(backend="cpu")},
        EngineName.OVMS: {
            "pin_record": lambda *_a: {"sha256": "0" * 64},
            "user_binary": lambda *_a: None,
        },
        EngineName.OPENVINO: {"_installed_tool": lambda *_a: None},
    }
    for name, stand_in in replaced.get(engine, {}).items():
        monkeypatch.setattr(type(adapter), name, stand_in)

    with pytest.raises(ProviderError) as raised:
        adapter.binary()

    assert client_text(raised.value).endswith("is not installed. Cannot install.")
    _no_secret(client_text(raised.value))


def _engine_with_check(refusal: str) -> LlamaServerClient:
    """A client whose engine answers its device and load checks with *refusal*."""
    engine = LlamaServerClient.__new__(LlamaServerClient)
    engine._profile = SimpleNamespace(
        device_check=object(), load_failure_check=object(), label="Engine"
    )
    engine._read_check = lambda _check: refusal
    return engine


def test_a_load_failure_gives_a_client_no_engine_text() -> None:
    engine = _engine_with_check(split_text(f"No device. {_SECRET}", "No device."))

    with pytest.raises(ProviderError) as raised:
        engine.explain_load_failure(ProviderError(_SECRET))

    assert client_text(raised.value).startswith("No device. ")
    _no_secret(client_text(raised.value))
    assert _LOG in str(raised.value)


def test_a_stored_device_refusal_keeps_its_cause_from_a_client() -> None:
    engine = _engine_with_check(split_text(f"Wrong device. {_SECRET}", "Wrong device."))
    engine._device_ok = False
    engine._device_checker = None
    engine._device_checking = False
    engine._device_refusal = None
    engine._device_cond = threading.Condition()
    engine._closing = threading.Event()
    engine._load = None
    engine.reserve = engine.release = engine.unload_upstream = lambda: None

    for _attempt in ("the check", "a later request"):
        with pytest.raises(ProviderError) as raised:
            engine.ensure_device()
        assert client_text(raised.value) == "Wrong device."
        assert _LOG in str(raised.value)


def test_a_pin_that_cannot_be_installed_keeps_its_cause_from_a_client(monkeypatch) -> None:
    def broken(_pin: object) -> None:
        raise PinError(_SECRET)

    adapter = engine_choice.ADAPTERS[EngineName.TEI]
    monkeypatch.setattr(engine_choice, "install_answer", lambda *_a: HostGate(True, ""))
    monkeypatch.setattr(engine_choice, "pin_lock", broken)

    advice = engine_choice.install_advice(adapter, mock.Mock())

    assert advice.startswith("Engine tei cannot be installed: ")
    _no_secret(advice)
    assert _LOG in full_text(advice)


@pytest.mark.parametrize(
    "failure",
    [
        FileLockTimeout("held"),
        PermissionError(errno.EACCES, "Permission denied", _LOG),
        OSError(f"the share at {_LOG} is gone"),
    ],
    ids=["held", "refused", "no-errno"],
)
def test_a_lock_that_cannot_be_taken_names_no_folder(
    monkeypatch, tmp_path, failure: Exception
) -> None:
    def refuse(*_a: object, **_k: object) -> None:
        raise failure

    monkeypatch.setattr(security.FileLock, "acquire", refuse)
    target = tmp_path / "private" / "config.toml"

    with (
        pytest.raises(security.FileLockUnavailableError) as raised,
        security.file_lock(target, 1.0),
    ):
        pass

    shown = client_config_failure_message(raised.value)
    assert "config.toml" in shown
    assert str(tmp_path) not in shown
    _no_secret(shown)


async def test_a_settings_notice_reaches_a_client_in_its_client_words(monkeypatch) -> None:
    notice = split_text(_SECRET, "No engine runs it.")
    result = SettingsUpdateResult(updated=[], reindex_required=False, warnings=(notice,))
    monkeypatch.setattr(models_handlers, "_require_model_for_task", lambda model, _task: model)
    monkeypatch.setattr(models_handlers, "apply_settings_update", lambda _new, caller: result)
    saved = SavedProfile("mine", ProfileFolder.PROJECT, Path("mine.toml"), True, (notice,))

    picked = await models_handlers.set_embedding_model("some/model.gguf")
    analyzed = AnalyzeSavedResponse.from_saved(saved)

    assert picked.warnings == ["No engine runs it."]
    assert analyzed.warnings == ["No engine runs it."]


def _lemonade_health(device: str) -> dict[str, object]:
    return {"all_models_loaded": [{"model_name": "m", "device": device}]}


@pytest.mark.parametrize(
    "refusal",
    [
        lambda: lemonade.npu_refusal(_lemonade_health(_SECRET), "m"),
        lambda: lemonade.no_npu_refusal(
            {
                "recipes": {
                    "flm": {"backends": {"npu": {"state": "unsupported", "message": _SECRET}}}
                }
            }
        ),
    ],
    ids=["device", "message"],
)
def test_the_words_of_a_lemonade_server_stay_with_the_terminal(refusal) -> None:
    full = refusal()

    assert full is not None
    terminal = full_text(full).upper()
    assert _OUTPUT in terminal or "HUNTER2" in terminal, terminal
    shown = str(full)
    assert "NPU" in shown
    assert _OUTPUT not in shown.upper() and "HUNTER2" not in shown.upper(), shown


def test_a_lemonade_device_that_lilbee_knows_is_named_to_a_client() -> None:
    shown = lemonade.npu_refusal(_lemonade_health("gpu"), "m")

    assert shown is not None and "on the GPU" in shown


def _held_record(client: str) -> HeldRecord:
    return HeldRecord(HeldOut.FAILED, "h", _SECRET, client_reason=client)


@pytest.mark.parametrize(
    ("client", "shown"), [("Not read.", "Not read."), ("", HELD_REASON_FOR_CLIENT)]
)
def test_a_held_file_gives_a_client_its_own_words(client: str, shown: str) -> None:
    held = SkippedSource.held("a.md", _held_record(client))

    assert full_text(held.reason) == _SECRET
    assert held.model_dump()["reason"] == shown


def test_the_status_reply_holds_no_stored_engine_text(monkeypatch) -> None:
    store = SimpleNamespace(held_records=lambda: {"a.md": _held_record("Not read.")})
    monkeypatch.setattr(status, "get_services", lambda: SimpleNamespace(store=store))

    shown, _total = status.held_out_sources()

    assert [s.model_dump()["reason"] for s in shown] == ["Not read."]


@pytest.mark.parametrize(
    "error",
    [
        _SECRET,
        f"robots_unreachable: {_SECRET}",
        f"robots_unreachable: ssrf_policy_violation: {_SECRET}",
        f"{_SECRET} error while loading shared libraries: /home/{_HOME}/libx.so: gone",
    ],
    ids=["page", "robots", "ssrf", "library"],
)
def test_a_failed_page_keeps_the_crawler_words_from_a_client(monkeypatch, error: str) -> None:
    monkeypatch.setattr(crawl_events, "install_deps_command", lambda: f"/home/{_HOME}/python x")
    result = CrawlResult(
        url="https://example.com", success=False, error=crawl_events._error_text(error)
    )
    seen: list[CrawlPageFailedEvent] = []

    page_events._emit_page_failure(lambda _kind, data: seen.append(data), result)

    assert _OUTPUT in full_text(seen[0].reason)
    _no_home(seen[0].reason)


def test_a_browser_library_with_no_install_command_keeps_the_crawler_words(monkeypatch) -> None:
    def none() -> str:
        raise bootstrap.CrawlerBrowserError("no runner")

    monkeypatch.setattr(crawl_events, "install_deps_command", none)

    text = crawl_events._error_text(f"{_SECRET} error while loading shared libraries: libx.so: x")

    assert _OUTPUT in full_text(text) and "libx.so" in text
    _no_secret(text)


async def test_a_page_failure_frame_carries_the_client_reason() -> None:
    stream = SseStream()
    stream._build_callback()(
        EventType.CRAWL_PAGE_FAILED,
        CrawlPageFailedEvent(url="u", reason=split_text(_SECRET, "Not fetched.")),
    )

    frame = await asyncio.wait_for(stream.queue.get(), 1)

    assert "Not fetched." in frame
    _no_secret(frame)


def test_a_wiki_summary_gives_a_client_no_model_text() -> None:
    stats = BuildStats()
    stats.record_model_call(split_text(f"{_SECRET}. ", "The model failed. "))

    failure = stats.as_dict()["last_model_failure"]

    assert _OUTPUT in full_text(failure)
    assert json.loads(json.dumps(failure)) == "The model failed"


def test_an_interrupted_add_records_both_texts() -> None:
    rollback = AddRollback()
    rollback.note_error(RuntimeError(_SECRET))

    assert rollback.error is not None and _OUTPUT in full_text(rollback.error)
    _no_secret(rollback.error)


def test_settings_warnings_and_placement_refusals_take_the_client_words() -> None:
    warning = split_text(_SECRET, "No engine.")
    update = SettingsUpdateResult(updated=["top_k"], reindex_required=False, warnings=(warning,))

    assert ConfigUpdateResponse.from_result(update).warnings == ["No engine."]

    view = placement.PlacementView(
        gpus=(), roles=(), unplaceable=(), manual=False, spec_json=None, refusal=warning
    )
    assert PlacementResponse.from_view(view).refusal == "No engine."


def test_an_engine_list_notice_takes_the_client_words() -> None:
    payload = {"notice": split_text(_SECRET, "Old."), "server_build": None, "damaged": []}

    assert name_engine_list(payload, str)["notice"] == "Old."


def test_an_engine_refusal_notice_keeps_the_cause_from_a_client() -> None:
    choice = EngineChoice(None, split_text(_SECRET, "No engine runs it."))

    with pytest.raises(NoEngineError) as raised:
        choice.require()

    assert client_text(raised.value) == "No engine runs it."


class _Typed(BaseModel):
    top_k: int
    ports: list[int]


def test_a_field_of_the_wrong_type_is_named_to_a_client() -> None:
    with pytest.raises(ValidationError) as raised:
        _Typed(top_k="many", ports=[1, "two"])

    assert client_text(raised.value) == (
        "top_k: Input should be a valid integer, unable to parse string as an integer; "
        "ports.1: Input should be a valid integer, unable to parse string as an integer"
    )


_REFUSED_BY_ENGINE = [
    *_UNMARKED,
    pytest.param(for_client(engine_service.EngineRefusedError(_SECRET), "No."), id="refused"),
    pytest.param(for_client(PlacementError(_SECRET), "No."), id="placement"),
]


@pytest.mark.parametrize("error", _REFUSED_BY_ENGINE)
async def test_no_engine_or_placement_reply_sends_an_unmarked_error(
    writes, monkeypatch, error: Exception
) -> None:
    def refuse(*_a: object, **_k: object) -> None:
        raise error

    async def refuse_read() -> None:
        raise error

    monkeypatch.setattr(engine_service, "prefer", refuse)
    monkeypatch.setattr("lilbee.server.handlers.placement", refuse_read)
    monkeypatch.setattr("lilbee.server.handlers.placement_clear", refuse_read)
    monkeypatch.setattr(mcp_mod, "get_placement", refuse)
    monkeypatch.setattr(cfg, "allow_http_placement", True)

    handlers = {Exception: server_app._unhandled_error_response}
    routes = [engine_prefer_route, placement_route, placement_clear_route]
    with create_test_client(routes, exception_handlers=handlers) as client:
        replies = [
            client.put("/api/engines/preferred", json={"engine": "auto"}),
            client.get("/api/placement"),
            client.delete("/api/placement"),
        ]
    for reply in replies:
        assert reply.status_code >= 400, reply.text
        _no_secret(reply.text)
    # The tool answers an error that it catches; the MCP library names only the tool for others.
    for tool, args in (("engine_prefer", {"engine": "auto"}), ("get_placement", {})):
        try:
            shown = str(await mcp_mod.build_mcp_server().call_tool(tool, args))
        except UnexpectedToolError as exc:
            shown = str(exc)
        assert "error" in shown.lower() or "No." in shown, shown
        _no_secret(shown)


def test_a_marked_provider_error_built_from_parts_keeps_each_part_from_a_client() -> None:
    error = for_client(ProviderError(joined("Not installed. ", split_text(_SECRET, "Refused."))))

    assert client_text(error) == "Not installed. Refused."
    _no_secret(client_text(error))
    assert _LOG in str(error)


def _words_of_a_failed_embed(error: ProviderError) -> str | None:
    """The advice an extraction reads after its embed raised *error*."""
    provider = mock.MagicMock()
    provider.embed.side_effect = error
    with provider_embedders.failures() as failed, pytest.raises(ProviderError):
        provider_embedders._embedder(provider, None)(["a page"])
    return failed.words_about("a page")


def test_a_chunking_error_with_the_default_advice_keeps_it_for_a_client() -> None:
    error = ChunkEmbeddingError()

    assert client_words(error) == str(error)


def test_a_chunking_error_keeps_the_output_of_the_provider_from_a_client() -> None:
    cause = ProviderError(f"the server at {_LOG} is gone", kind=ProviderErrorKind.CONNECTION)
    error = ChunkEmbeddingError(_words_of_a_failed_embed(cause))

    assert _LOG in str(error)
    assert client_words(error).endswith(f"was not indexed. {BACKEND_FAILURE_MESSAGE}")


def test_a_chunking_error_gives_a_client_the_words_of_the_provider() -> None:
    words = "Model org/gone is not installed. Pull it first."
    cause = ProviderError(f"{words} {_LOG}", kind=ProviderErrorKind.NOT_FOUND, public_message=words)
    error = ChunkEmbeddingError(_words_of_a_failed_embed(cause))

    assert client_words(error).endswith(f"was not indexed. {words}")


def test_a_text_that_cannot_be_split_says_so_to_a_client() -> None:
    error = ChunkingError()

    assert client_words(error) == str(error)


def test_a_call_after_its_instance_is_gone_says_so_to_a_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    held = [mock.MagicMock()]
    monkeypatch.setattr(backend_caller, "library_config", lambda: cfg)
    monkeypatch.setattr(backend_caller, "caller_services", lambda: held[0])
    bound = backend_caller.bind_caller(lambda: None)
    held.clear()
    gc.collect()

    with pytest.raises(RuntimeError) as raised:
        bound()

    assert str(raised.value) == "The lilbee instance that made this request is gone."
    assert client_words(raised.value) == f"{raised.value} Send the request again."


def test_a_page_of_an_ended_request_says_so_to_a_client() -> None:
    view = SimpleNamespace(names_a_request=True, request_token="ended")

    with pytest.raises(TaskCancelledError) as raised:
        vision_ocr._context_of(view)

    assert client_words(raised.value) == str(raised.value)


@pytest.mark.parametrize("quote", [str.upper, str.capitalize, str.lower])
def test_a_cause_in_another_letter_case_stays_hidden(quote) -> None:
    error = for_client(RuntimeError(f"Not saved: {quote(_SECRET)}."))
    error.__cause__ = ValueError(_SECRET)

    assert client_words(error) == f"Not saved: {UNEXPECTED_FAILURE_MESSAGE}"


def test_a_provider_cause_quoted_in_another_letter_case_is_not_repeated() -> None:
    cause = for_client(ProviderError("engine at /srv/x stopped"), "The engine stopped.")
    error = for_client(ProviderError("Not embedded: Engine at /srv/x stopped."))
    error.__cause__ = cause

    assert client_words(error) == "Not embedded: The engine stopped."

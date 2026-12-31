"""Whole replies whose text has two sides: a client reads the short one, HTTP and MCP alike."""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import pytest
from litestar.testing import TestClient

from lilbee import mcp_server
from lilbee.app import engine_service, profiles
from lilbee.app.engine_service import BuildView, InstalledBuild, ToolCancelledError
from lilbee.app.profiles import ActiveProfile, ProfileStatus
from lilbee.app.services import set_services
from lilbee.catalog.models import CatalogResult
from lilbee.catalog.types import READ_FAILURE_TEXT, HubReadError, ReadFailure
from lilbee.core.client_text import FULL_SIDE, client_words, full_text, split_text
from lilbee.core.config import cfg
from lilbee.core.health_warnings import HealthWarning, WarningCode, warnings_payload
from lilbee.core.profile_files import ProfileEntry, ProfileFolder
from lilbee.data.extract.backends import vision_ocr
from lilbee.data.extract.xberg import ChunkEmbeddingError
from lilbee.providers.base import ProviderErrorKind
from lilbee.providers.fleet.engines import choice
from lilbee.providers.fleet.engines.host_gate import HostGate
from lilbee.retrieval.query.searcher import ingest_failed_message
from lilbee.runtime.cancellation import TaskCancelledError
from lilbee.server import auth
from lilbee.server.app import create_app
from lilbee.server.handlers import engines as engines_handler
from lilbee.server.handlers import models as models_handler
from tests.conftest import make_mock_services

_FULL = "ggml_abort: /home/someone/models/kernel.cu:12 failed."
_SHOWN = "The model server failed."
_REASON = split_text(_FULL, _SHOWN)
_BUILD = BuildView("tei", "1.9.4", "cpu")
_BAD_TOML = '[values]\nchunk_size = "/home/someone/secret\n'
_BAD_TOML_FOR_CLIENT = r"Not valid TOML at line 2, column \d+\. Correct the text, then try again\."
_CHUNK_LEAD = "The text could not be split into chunks by meaning, so the file was not indexed. "


def test_a_health_warning_gives_the_full_side_only_to_a_dump_that_asks_for_it() -> None:
    warning = HealthWarning(code=WarningCode.RERANK_FAILED, message=_REASON, remedy="Try again.")
    shown = {"code": "rerank_failed", "message": _SHOWN, "remedy": "Try again."}

    assert warnings_payload([warning]) == [shown]
    assert warnings_payload([warning], FULL_SIDE) == [{**shown, "message": _FULL}]


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[TestClient[Any]]:
    monkeypatch.setattr(cfg, "data_root", tmp_path)
    monkeypatch.setattr(cfg, "models_dir", tmp_path / "models")
    monkeypatch.setattr(cfg, "mcp_engines_enabled", True)
    monkeypatch.setattr(cfg, "mcp_profiles_enabled", True)
    set_services(make_mock_services())
    auth.session_manager.disable()
    yield TestClient(create_app())
    auth.session_manager.cleanup()
    set_services(None)


@pytest.fixture
def one_build(monkeypatch: pytest.MonkeyPatch) -> None:
    """An engine list of one build that the pin matches, with no note of its own."""
    for name, value in {
        "builds": [_BUILD],
        "not_installed": [],
        "damaged_folders": [],
        "server_build": None,
        "configured_server_refusal": None,
        "_missing_library_line": None,
        "_runs_another_pack": False,
    }.items():
        monkeypatch.setattr(engine_service, name, lambda *_a, _value=value: _value)


def _notices(client: TestClient[Any]) -> list[str]:
    """The notice of the engine list, as each client reads it."""
    return [client.get("/api/engines").json()["notice"], mcp_server.engine_list_tool()["notice"]]


@pytest.mark.usefixtures("one_build")
def test_the_advice_for_an_old_build_in_the_engine_list(
    client: TestClient[Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(engine_service, "not_installed", lambda: ["tei"])
    monkeypatch.setattr(choice, "install_advice", lambda *_a: _REASON)
    lead = "The installed tei build is not the one this lilbee uses. "

    assert _notices(client) == [f"{lead}{_SHOWN}"] * 2
    assert full_text(engine_service.engine_list().notice or "") == f"{lead}{_FULL}"


@pytest.mark.usefixtures("one_build")
def test_the_reason_a_build_cannot_run_in_the_engine_list(
    client: TestClient[Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    on_disk = SimpleNamespace(engine="tei", version="1.9.4", backend="cpu")
    monkeypatch.setattr(engine_service.EngineStore, "installed", lambda _store: [on_disk])
    monkeypatch.setattr(choice, "host_answer", lambda *_a: HostGate(False, _REASON))
    lead = f"{_BUILD.plain_label} is installed but cannot run on this computer. "

    assert _notices(client) == [f"{lead}{_SHOWN}"] * 2
    assert full_text(engine_service.engine_list().notice or "") == f"{lead}{_FULL}"


def test_a_broken_active_profile(
    client: TestClient[Any], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    entry = ProfileEntry("mine", ProfileFolder.GLOBAL, tmp_path / "mine.toml", None, _REASON)
    broken = ActiveProfile("mine", {}, ProfileStatus.BROKEN, (), _REASON, entry)
    monkeypatch.setattr(profiles, "active", lambda _store: broken)

    replies = [client.get("/api/profiles/active").json(), mcp_server.profile_list()["active"]]

    assert [(r["error"], r["profile"]["error"]) for r in replies] == [(_SHOWN, _SHOWN)] * 2


async def test_a_profile_text_that_is_not_toml(client: TestClient[Any]) -> None:
    body = {"content": _BAD_TOML, "filename": "mine.toml"}
    over_http = client.post("/api/profiles/validate", json=body).json()
    over_mcp = await mcp_server.profile_manage(mcp_server.ProfileAction.VALIDATE, **body)

    for reply in (over_http, over_mcp):
        [problem] = reply["problems"]
        assert re.fullmatch(_BAD_TOML_FOR_CLIENT, problem)

    [problem] = profiles.validate_content(_BAD_TOML, "mine.toml", ProfileFolder.GLOBAL).problems
    assert full_text(problem).startswith("Not valid TOML: ")


def test_an_install_that_stops_before_its_tool(monkeypatch: pytest.MonkeyPatch) -> None:
    built = InstalledBuild("tei", "1.9.4", "cpu", note=_REASON)
    monkeypatch.setattr(engine_service, "install", mock.Mock(side_effect=ToolCancelledError(built)))
    sent: list[str | None] = []
    sse = SimpleNamespace(put_threadsafe=sent.append, cancel=None, stopped_by_user=True)

    engines_handler._install_blocking("tei", sse)

    frame, end = sent
    assert end is None
    assert json.loads(str(frame).split("data: ", 1)[1])["note"] == (
        f"{_SHOWN} The engine is installed. A tool that it needs is not. Install again."
    )


def test_a_library_with_failed_and_retried_files() -> None:
    answer = ingest_failed_message(1, _REASON, 1)
    head = "Nothing is indexed: 2 documents failed to ingest."
    steps = "Run `lilbee sync` to try again. Run `lilbee status` to see why the others failed."

    assert answer == f"{head} The error was: {_SHOWN} {steps}"
    assert full_text(answer) == f"{head} The error was: {_FULL} {steps}"
    assert ingest_failed_message(0, "gone", 1).startswith("Nothing is indexed: 1 document failed")


def test_a_chunking_error_names_its_remedy_and_kind() -> None:
    error = ChunkEmbeddingError()

    assert error.kind is ProviderErrorKind.CONNECTION
    assert client_words(error) == (
        f"{_CHUNK_LEAD}Check that the embedding model is installed and running, then sync again."
    )


@pytest.mark.usefixtures("client")
@pytest.mark.parametrize("with_hosted", [True, False])
async def test_a_hub_failure_beside_hosted_rows(
    monkeypatch: pytest.MonkeyPatch, with_hosted: bool
) -> None:
    hosted = mock.Mock(spec=models_handler.CatalogEntryResponse)
    failed = CatalogResult(
        total=0, limit=20, offset=0, models=[], read_failure=ReadFailure.UNREACHABLE
    )
    collected = mock.AsyncMock(return_value=[hosted] if with_hosted else [])
    monkeypatch.setattr(models_handler, "_collect_hosted_entries", collected)
    monkeypatch.setattr(models_handler, "get_catalog", lambda **_k: failed)
    monkeypatch.setattr(models_handler, "ModelsCatalogResponse", SimpleNamespace)

    if with_hosted:
        assert (await models_handler.models_catalog()).models == [hosted]
        return
    with pytest.raises(HubReadError) as raised:
        await models_handler.models_catalog()
    assert client_words(raised.value) == READ_FAILURE_TEXT[ReadFailure.UNREACHABLE]


class TestAPageOfAnEndedRequest:
    """A page whose request has ended gives a client the sentence that says so."""

    def test_the_request_is_unknown(self) -> None:
        view = SimpleNamespace(names_a_request=True, request_token="gone")

        with pytest.raises(TaskCancelledError) as raised:
            vision_ocr._context_of(view)

        assert client_words(raised.value) == vision_ocr._ENDED_REQUEST

    def test_the_request_ends_while_the_page_waits_for_its_slot(self) -> None:
        read = mock.Mock()
        with vision_ocr.ocr_request() as request:

            def limit() -> int:
                request.ended.set()
                return 1

            backend = vision_ocr.VisionOcrBackend(
                ocr_fn=read, model_ref_fn=lambda: "org/ocr", slot_limit_fn=limit
            )
            with pytest.raises(TaskCancelledError) as raised:
                backend._read(b"PNG", "Read it.", request)

        assert client_words(raised.value) == vision_ocr._ENDED_REQUEST
        read.assert_not_called()

"""The terminal shows the full side of each text that a client gets shorter."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from lilbee.app import engine_service
from lilbee.app.engine_service import EngineListView, InstalledBuild, RoleView
from lilbee.app.model_facts import ModelFacts
from lilbee.app.placement import SkippedNoEngine
from lilbee.cli import model as model_commands
from lilbee.cli import placement as placement_commands
from lilbee.cli.commands import analyze as analyze_commands
from lilbee.cli.commands import profile as profile_commands
from lilbee.cli.engine import engine_app
from lilbee.cli.helpers import announce_degraded, sync_result_to_json
from lilbee.cli.tui import engine_commands
from lilbee.cli.tui.screens import chat_helpers, model_info, profile_library
from lilbee.core.client_text import split_text
from lilbee.core.config import cfg
from lilbee.core.health_warnings import HealthWarning, WarningCode
from lilbee.core.profile_files import ProfileEntry, ProfileFolder
from lilbee.data.types import SyncResult
from lilbee.providers.roles import WorkerRole
from lilbee.server.models import (
    AnalyzeFailureResponse,
    ProfileEntryResponse,
    ProfileValidationResponse,
)

_FULL = "ggml_abort: /models/kernel.cu:12 failed"
_SHOWN = "The model server failed."
_REASON = split_text(_FULL, _SHOWN)
_NO_ENGINE = SkippedNoEngine(WorkerRole.CHAT, "org/m", _REASON)
_BROKEN = ProfileEntry("mine", ProfileFolder.GLOBAL, Path("mine.toml"), None, _REASON)


@pytest.fixture
def engines(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """An engine service whose every notice has two sides."""
    view = RoleView(WorkerRole.CHAT, "org/m", "gguf", None, _REASON)
    listed = EngineListView([], [], [], tmp_path, notice=_REASON, has_unrunnable=True)
    built = InstalledBuild("tei", "1", "cpu", note=_REASON)
    monkeypatch.setattr(engine_service, "roles", lambda: [view])
    monkeypatch.setattr(engine_service, "engine_list", lambda: listed)
    monkeypatch.setattr(engine_service, "install", lambda *_a, **_k: built)


def _is_full(text: str) -> bool:
    shown = " ".join(text.split())
    return _FULL in shown and _SHOWN not in shown


@pytest.mark.usefixtures("engines")
@pytest.mark.parametrize("as_json", [False, True])
@pytest.mark.parametrize("args", [["roles"], ["list"], ["install", "tei"]])
def test_an_engine_command(monkeypatch: pytest.MonkeyPatch, args: list[str], as_json: bool) -> None:
    monkeypatch.setattr(cfg, "json_mode", as_json)

    result = CliRunner().invoke(engine_app, args)

    assert result.exit_code == 0
    assert _is_full(result.output)


@pytest.mark.usefixtures("engines")
@pytest.mark.parametrize("line", ["roles", "list", "install tei"])
def test_an_engine_command_in_the_app(line: str) -> None:
    assert _is_full(engine_commands.run_engine_command(line).text)


def _placement(**fields: object) -> SimpleNamespace:
    empty = dict.fromkeys(("size_unknown", "tight", "low_memory", "skipped_no_engine"), ())
    return SimpleNamespace(**{**empty, "pins_dropped": "", "clear_instruction": "", **fields})


def _failed_analysis() -> SimpleNamespace:
    failed = [AnalyzeFailureResponse(file="a.pdf", error=_REASON)]
    return SimpleNamespace(unreadable_folders=[], failed=failed)


@pytest.mark.parametrize(
    "show",
    [
        pytest.param(
            lambda: profile_commands._render_entry(ProfileEntryResponse.from_entry(_BROKEN)),
            id="profile",
        ),
        pytest.param(
            lambda: profile_commands._render_validation(
                ProfileValidationResponse(name="mine", valid=False, problems=[_REASON])
            ),
            id="profile-validate",
        ),
        pytest.param(
            lambda: analyze_commands._render_failures(_failed_analysis()),
            id="analyze",
        ),
        pytest.param(
            lambda: announce_degraded(
                [HealthWarning(code=WarningCode.RERANK_FAILED, message=_REASON, remedy="Wait.")]
            ),
            id="warning",
        ),
        pytest.param(
            lambda: placement_commands._render_model_notices(
                _placement(skipped_no_engine=[_NO_ENGINE])
            ),
            id="placement-role",
        ),
        pytest.param(
            lambda: placement_commands._render_rejected(_placement(refusal=_REASON)),
            id="placement-refusal",
        ),
    ],
)
def test_a_text_that_a_command_prints(
    show: Callable[[], None], capsys: pytest.CaptureFixture[str]
) -> None:
    show()

    out, err = capsys.readouterr()
    assert _is_full(out + err)


def test_the_facts_of_a_model() -> None:
    facts = ModelFacts(ref="org/m", name="m", engine_problem=_REASON)

    assert _is_full("\n".join(model_commands._fact_lines(facts)))
    assert _is_full(model_info.engine_section(facts).plain)


def test_the_tag_of_a_broken_profile_in_the_app() -> None:
    assert _is_full(profile_library._tag_text(_BROKEN))


def test_the_result_of_a_sync() -> None:
    reasons = {"a.pdf": _REASON, "b.pdf": _REASON}
    result = SyncResult(failed=["a.pdf"], skipped=["b.pdf"], reasons=reasons)

    report = chat_helpers.ingest_report(result)

    assert (report.failed, report.skipped) == ({"a.pdf": _FULL}, {"b.pdf": _FULL})
    assert _is_full(json.dumps(sync_result_to_json(result)))

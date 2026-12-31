"""A text with a side for the client keeps its remedies, and the app reads its full side."""

from __future__ import annotations

from types import SimpleNamespace
from unittest import mock

import pytest
from pydantic import BaseModel

from lilbee.app import engine_choice as app_choice
from lilbee.app import engine_service, model_facts, settings
from lilbee.app.status import ServingStatus
from lilbee.catalog.types import ModelFormat, ModelTask
from lilbee.cli.tui import messages as msg
from lilbee.cli.tui.screens.analyze_report import _short_reason
from lilbee.cli.tui.screens.chat import ChatScreen
from lilbee.cli.tui.screens.chat_helpers import ingest_report
from lilbee.cli.tui.screens.model_info import engine_section
from lilbee.cli.tui.screens.profile_library import _tag_text
from lilbee.cli.tui.widgets import task_bar_controller
from lilbee.core.client_text import (
    FULL_SIDE,
    ClientFacing,
    SplitText,
    TwoSided,
    full_text,
    joined,
    rewritten,
    sentence,
    split_text,
    without_period,
)
from lilbee.core.config.load_warnings import collecting
from lilbee.core.config.model import ignore_not_settings
from lilbee.core.health_warnings import HealthWarning, WarningCode
from lilbee.core.profile_files import ProfileFolder
from lilbee.core.remedy import Step, Worded, remedy
from lilbee.data.types import SkippedSource, SyncResult
from lilbee.providers.base import ProviderError
from lilbee.providers.fleet.client import LlamaServerClient
from lilbee.providers.fleet.engines import choice
from lilbee.providers.fleet.engines.base import EngineName
from lilbee.providers.fleet.engines.host_gate import PASS, HostGate
from lilbee.providers.fleet.host_caps import HostCaps, collect
from lilbee.providers.roles import WorkerRole
from lilbee.providers.warm_progress import WarmPhase, WarmProgress
from lilbee.retrieval.query.searcher import ingest_failed_message
from lilbee.retrieval.reasoning import StreamToken
from lilbee.runtime.progress import types as progress
from tests._lilbee_app_test_host import LilbeeAppHost
from tests._toasts import posted_toasts

_SHARED = "Run lilbee sync"
_CAUSE = "disk /srv/x failed"
_CLIENT = "The disk failed."


def _worded() -> Worded:
    return "Run " + remedy(Step.SYNC, "lilbee sync")


def _split() -> str:
    """A cause with a path that a client does not get, and a step at its end."""
    return split_text(f"{_CAUSE}. " + _worded(), _CLIENT)


def _assert_worded(text: str) -> None:
    """The full side still carries the remedy, so the app shows its own words for it."""
    assert _SHARED in full_text(text)
    assert "Run /sync" in msg.in_app(text)
    assert _SHARED not in msg.in_app(text)


def _assert_both(text: str) -> None:
    """The app reads the full cause in its words, and a client reads neither of them."""
    _assert_worded(text)
    assert _CAUSE in msg.in_app(text)
    assert _CAUSE not in str(text)
    assert _CLIENT.rstrip(".") in str(text)


def _host() -> HostCaps:
    return collect(system="Linux", machine="x86_64", cpu_info={"flags": ["avx2"]}, nvidia=None)


class _Report(BaseModel):
    text: TwoSided


def test_joining_keeps_the_remedies_and_both_sides() -> None:
    text = joined("Head.", _worded(), _split(), "Tail.", separator=" ")

    assert str(text) == f"Head. {_SHARED} {_CLIENT} Tail."
    assert full_text(text) == f"Head. {_SHARED} {_CAUSE}. {_SHARED} Tail."
    assert msg.in_app(text) == f"Head. Run /sync {_CAUSE}. Run /sync Tail."


def test_joining_plain_texts_gives_a_plain_text() -> None:
    assert type(joined("a", "b", separator="-")) is str
    assert joined("a", "b", separator="-") == "a-b"
    assert joined() == ""


def test_the_app_reads_the_full_side_in_its_own_words() -> None:
    assert msg.in_app(_split()) == f"{_CAUSE}. Run /sync"
    assert msg.in_app(SplitText("full", "short")) == "full"
    assert msg.STREAM_ERROR.format(error=_split()) == f"\n\n*Error: {_CAUSE}. Run /sync*"


def test_the_app_reads_the_full_side_of_an_error_in_its_own_words() -> None:
    class Refused(ClientFacing, Exception):
        pass

    assert msg.STREAM_ERROR.format(error=Refused(_split())) == f"\n\n*Error: {_CAUSE}. Run /sync*"


def test_a_model_field_keeps_a_remedy_and_dumps_the_shared_text() -> None:
    _assert_worded(_Report(text=_worded()).text)
    _assert_both(_Report(text=_split()).text)

    assert _Report(text=_worded()).model_dump_json() == f'{{"text":"{_SHARED}"}}'
    assert _Report(text=_split()).model_dump() == {"text": _CLIENT}
    assert _Report(text=_split()).model_dump(context=FULL_SIDE) == {"text": f"{_CAUSE}. {_SHARED}"}


@pytest.mark.parametrize(
    "change",
    [
        lambda text: rewritten("  " + text + "  ", str.strip),
        lambda text: rewritten(text, lambda side: side.replace("Run", "Now run")),
        lambda text: rewritten(text, lambda side: side),
        lambda text: without_period(text + "."),
        sentence,
    ],
    ids=["strip", "replace", "same", "without period", "sentence"],
)
def test_a_rewritten_text_keeps_the_remedy_whose_words_stay(change) -> None:
    assert "/sync" in msg.in_app(change(_worded()))


def test_a_rewritten_text_drops_a_remedy_whose_words_are_gone() -> None:
    text = rewritten(_worded(), lambda side: side.replace("lilbee sync", "[hidden]"))

    assert msg.in_app(text) == "Run [hidden]"


def test_a_rewritten_text_never_words_the_same_command_of_another_writer() -> None:
    text = rewritten("lilbee sync.md failed. " + _worded(), lambda side: f"{side}!")

    assert msg.in_app(text) == f"lilbee sync.md failed. {_SHARED}!"


def test_a_failure_around_another_one_keeps_the_remedy_and_hides_the_cause() -> None:
    error = ProviderError.around("Not applied: ", ValueError(f"{_CAUSE}. " + _worded()), ". Retry.")

    assert msg.in_app(str(error)) == f"Not applied: {_CAUSE}. Run /sync. Retry."
    assert _CAUSE not in error.client_message


@pytest.fixture
def advice(monkeypatch: pytest.MonkeyPatch) -> None:
    """The install advice of each engine names a command."""
    monkeypatch.setattr(choice, "install_advice", lambda _adapter, _host: _worded())


_IK_ONLY = frozenset({EngineName.IK_LLAMA})


@pytest.mark.usefixtures("advice")
@pytest.mark.parametrize(
    "build",
    [
        lambda: choice._unlisted_notice(_IK_ONLY, {}, None, "", _host, None),
        lambda: choice.listing_advice(_IK_ONLY, {}, _host(), None),
        lambda: choice._format_advice(ModelFormat.SAFETENSORS, {}, None, frozenset(), _host),
        lambda: choice._format_advice(ModelFormat.GGUF, {}, None, _IK_ONLY, _host),
        lambda: choice.server_advice([EngineName.IK_LLAMA], _host()),
        lambda: choice.outdated_advice(EngineName.IK_LLAMA, _host()),
    ],
    ids=["unlisted", "listing", "format", "format outdated", "server", "outdated"],
)
def test_each_piece_of_engine_advice_keeps_its_remedy(build) -> None:
    _assert_worded(build())


@pytest.mark.usefixtures("advice")
def test_the_advice_for_a_computer_that_installs_no_engine_keeps_its_remedy(monkeypatch) -> None:
    monkeypatch.setattr(choice, "install_offered", lambda _name, _host: False)

    _assert_worded(choice.server_advice([EngineName.IK_LLAMA], _host()))


@pytest.mark.usefixtures("advice")
@pytest.mark.parametrize("role", [None, WorkerRole.CHAT])
@pytest.mark.parametrize(
    "asked",
    [
        {"override": None},
        {"override": None, "listed": _IK_ONLY},
        {"override": EngineName.IK_LLAMA.value, "outdated": _IK_ONLY},
        {"override": EngineName.IK_LLAMA.value, "listed": _IK_ONLY},
    ],
    ids=["no engine", "unlisted", "outdated", "asked and unlisted"],
)
def test_a_choice_with_no_engine_keeps_the_remedy(asked, role) -> None:
    chosen = choice.choose_engine(
        fmt=ModelFormat.GGUF, host=_host, installed={}, preferred="auto", role=role, **asked
    )

    assert chosen.name is None
    assert chosen.notice is not None
    _assert_worded(chosen.notice)


@pytest.mark.parametrize("runs", [True, False], ids=["advice", "computer"])
def test_a_refused_engine_choice_keeps_both_sides_of_its_reason(monkeypatch, runs) -> None:
    gate = PASS if runs else HostGate(False, _split())
    monkeypatch.setattr(app_choice, "_listing_engines", lambda *_args: _IK_ONLY)
    monkeypatch.setattr(app_choice, "host_answer", lambda _name, _host: gate)
    monkeypatch.setattr(app_choice, "listing_advice", lambda *_args: _split())

    _assert_both(app_choice.refusal_for(mock.Mock(), "a/b", EngineName.LLAMA, WorkerRole.CHAT, {}))


def test_the_note_of_a_running_pack_names_the_slash_command() -> None:
    note = engine_service._running_pack_differs("b1", "cpu")

    assert msg.in_app(note).endswith("Run /engine install llama.cpp to replace it.")


@pytest.mark.parametrize("held", [1, 0])
def test_an_answer_about_a_failed_sync_keeps_the_steps_and_both_sides(held: int) -> None:
    text = ingest_failed_message(held, SplitText(f"{_CAUSE}.", _CLIENT), retried=1)

    assert f"{_CAUSE}. Run /sync to try again." in msg.in_app(text)
    assert ("Run /status to see why the others failed." in msg.in_app(text)) is bool(held)
    assert _CAUSE not in str(text)
    assert _CLIENT in str(text)


def test_each_typed_report_keeps_the_remedy_and_both_sides() -> None:
    warning = HealthWarning(code=WarningCode.FTS_UNAVAILABLE, message=_split(), remedy=_worded())
    warm = WarmProgress(phase=WarmPhase.ERROR, detail=_worded(), error=_split())

    _assert_both(warning.line)
    _assert_worded(warm.detail or "")
    _assert_both(warm.error or "")
    _assert_both(SkippedSource(filename="a.pdf", reason=_split()).reason)
    status = ServingStatus(
        role=WorkerRole.CHAT, model="a/b", engine="", version="", notice=_split()
    )
    _assert_both(status.notice or "")
    _assert_both(progress.SetupDoneEvent(component="c", success=False, error=_split()).error or "")


def test_a_refused_model_setting_names_the_slash_command() -> None:
    with pytest.raises(ValueError, match="dedicated model route") as raised:
        settings._refuse_model_roles(["chat_model"])

    assert "(on the command line, /models)" in msg.in_app(str(raised.value))


def test_a_failed_load_keeps_the_remedy_of_the_reason_and_of_the_failure() -> None:
    host = SimpleNamespace(
        _profile=SimpleNamespace(load_failure_check=object(), label="The engine"),
        _read_check=lambda _check: _split(),
    )

    with pytest.raises(ProviderError) as raised:
        LlamaServerClient.explain_load_failure(host, ProviderError(_worded()))

    assert msg.in_app(str(raised.value)).count("Run /sync") == 2
    assert _CAUSE not in raised.value.client_message


def test_the_model_dialog_shows_the_full_engine_problem_in_app_words() -> None:
    # The two spaces make the cleaning change each side.
    spaced = rewritten(_split(), lambda side: side.replace(" failed", "  failed"))
    facts = model_facts.ModelFacts(ref="a/b", name="b", engine_problem=spaced)
    model_facts._clean_values(facts)

    shown = engine_section(facts).plain

    assert _CAUSE in shown
    assert "Run /sync" in shown


def test_the_answer_pane_shows_the_full_side_and_the_history_keeps_the_shared_text() -> None:
    shown: list[str] = []
    saved: list[str] = []

    ChatScreen._buffer_token(StreamToken(content=_split(), is_reasoning=False), [], shown, saved)

    assert shown == [f"{_CAUSE}. Run /sync"]
    assert saved == [_CLIENT]


def test_the_report_of_a_sync_shows_the_full_reason_in_app_words() -> None:
    result = SyncResult(failed=["a.pdf"], reasons={"a.pdf": _split()})

    assert f"a.pdf: {_CAUSE}. Run /sync" in msg.task_report_text(ingest_report(result))


def test_a_broken_profile_and_an_unread_file_show_the_full_reason_in_app_words() -> None:
    entry = SimpleNamespace(folder=ProfileFolder.GLOBAL, shadowed_by=None, error=_split())

    assert f"{_CAUSE}. Run /sync" in _tag_text(entry)
    assert _short_reason(msg.in_app(_split())) == f"{_CAUSE}. Run /sync"


def test_a_retried_download_keeps_the_remedy_of_its_cause(monkeypatch) -> None:
    reporter = mock.Mock()

    def pull(*_args, on_retry, **_kwargs):
        on_retry(_split())
        raise RuntimeError("stop")

    monkeypatch.setattr("lilbee.app.models.pull_model_data", pull)
    model = SimpleNamespace(pull_ref="a/b", display_name="b", task=ModelTask.CHAT)
    with pytest.raises(RuntimeError, match="stop"):
        task_bar_controller._download_target(reporter, model)

    detail = reporter.update.call_args.args[1]
    assert msg.in_app(detail) == f"b: {_CAUSE}. Run /sync"


async def test_a_toast_shows_the_full_side_in_app_words() -> None:
    app = LilbeeAppHost()
    async with app.run_test() as pilot:
        app.notify(_split())
        await pilot.pause()
        shown = [toast.message for toast in posted_toasts()]

    assert shown == [f"{_CAUSE}. Run /sync"]


def test_a_removed_setting_names_the_engine_command_of_each_surface() -> None:
    with collecting() as found:
        assert ignore_not_settings("config.toml", ["choose_engine_on_pick"])
    (warning,) = found
    assert "with `lilbee engine use`" in warning
    assert "with /engine use" in msg.in_app(warning)

"""Each reader of the terminal and the log takes the full side of a two-sided text."""

from __future__ import annotations

import ast
import io
import logging
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import pytest
from rich.console import Console
from textual.app import App

import lilbee
from lilbee.app import engine_service, placement
from lilbee.app.config_follow import ConfigFileFollower
from lilbee.app.engine_service import EngineListView, InstalledBuild, RoleView
from lilbee.app.placement import SkippedNoEngine
from lilbee.app.services import set_services
from lilbee.app.status import StatusConfig, StatusResult
from lilbee.catalog import hf_client
from lilbee.catalog.types import ModelSource
from lilbee.cli import helpers
from lilbee.cli import model as model_commands
from lilbee.cli.commands import _shared, search_chat
from lilbee.cli.tui import app as tui_app
from lilbee.cli.tui.screens import (
    analyze_report,
    chat,
    profile_library,
    settings_engines,
    status,
)
from lilbee.cli.tui.widgets import fleet_body, model_bar
from lilbee.core import profile_files
from lilbee.core.client_text import client_words, for_client, full_text, split_text
from lilbee.core.profile_files import ProfileEntry, ProfileFileError, ProfileFolder
from lilbee.crawler import bootstrap, events
from lilbee.crawler.models import CrawlResult
from lilbee.data.types import SkippedSource, SyncResult
from lilbee.modelhub import models
from lilbee.providers import routing_provider
from lilbee.providers.base import ProviderError
from lilbee.providers.fleet import planning
from lilbee.providers.fleet import provider as fleet_provider
from lilbee.providers.fleet.devices import FleetDevice
from lilbee.providers.fleet.host_caps import HostOS
from lilbee.providers.fleet.placement import Placement
from lilbee.providers.fleet.placement_spec import PlacementError, TargetRefusedError
from lilbee.providers.roles import WorkerRole
from lilbee.providers.warm_progress import WarmPhase
from lilbee.runtime.progress import CrawlPageFailedEvent, EventType
from lilbee.wiki.stats import BuildStats, WikiBuildError
from tests._fleet_engines import CardEngine, Role, engines_for_all_roles, prepare_host

_FULL = "ggml_abort: /models/kernel.cu:12 failed"
_SHOWN = "The model server failed."
_REASON = split_text(_FULL, _SHOWN)
_HELD = SkippedSource(filename="a.pdf", reason=_REASON)


def _only_full(text: str) -> bool:
    return _FULL in text and _SHOWN not in text


def _calls(widget: mock.MagicMock) -> str:
    """Every call that *widget* got, as text."""
    return " ".join(map(str, widget.mock_calls))


# A dump that holds no two-sided text, so the terminal and a client get the same one.
_PLAIN_DUMPS = {
    "commands/analyze.py:_hide_tip",
    "commands/dataset.py:export_cmd",
    "commands/dataset.py:import_cmd",
    "commands/ingest_sync.py:rebuild",
    "commands/meta.py:reset",
}


def _client_dumps() -> Iterator[str]:
    """The function of each dump in the CLI that does not ask for the full side."""
    root = Path(lilbee.__file__).parent / "cli"
    for path in root.rglob("*.py"):
        for function in ast.parse(path.read_text(encoding="utf-8")).body:
            for call in ast.walk(function):
                if not isinstance(call, ast.Call):
                    continue
                name = ast.unparse(call.func).split(".")[-1]
                given = [*call.args, *(keyword.value for keyword in call.keywords)]
                if name in {"model_dump", "warnings_payload"} and "FULL_SIDE" not in map(
                    ast.unparse, given
                ):
                    yield f"{path.relative_to(root).as_posix()}:{getattr(function, 'name', '')}"


def test_each_dump_of_the_cli_asks_for_the_full_side() -> None:
    assert set(_client_dumps()) == _PLAIN_DUMPS


class TestTheCommands:
    def test_a_line(self, capsys) -> None:
        _shared.line(_REASON)

        assert _only_full(capsys.readouterr().out)

    def test_a_printed_detail(self) -> None:
        assert helpers._printed(_REASON) == _FULL

    def test_the_held_out_table_of_status(self) -> None:
        config = StatusConfig(documents_dir="", data_dir="", chat_model="", embedding_model="")
        shown = StatusResult(
            config=config,
            sources=[],
            document_count=0,
            total_chunks=0,
            skipped=[_HELD],
            skipped_total=1,
        )
        console = Console(file=io.StringIO(), width=200)

        for part in helpers.render_status_result(shown):
            console.print(part)

        assert _only_full(console.file.getvalue())

    def test_a_held_out_file_in_the_summary_of_a_sync(self) -> None:
        assert _only_full(str(SyncResult(held_out=[_HELD])))

    def test_an_answer_token(self, capsys) -> None:
        token = SimpleNamespace(is_reasoning=False, content=_REASON)

        search_chat._print_answer_stream([token], lambda: None)

        assert _only_full(capsys.readouterr().out)

    def test_the_warning_of_a_model_that_is_set(self, monkeypatch, capsys) -> None:
        result = SimpleNamespace(model="org/m", warnings=[_REASON])
        monkeypatch.setattr(model_commands, "_apply_catalog_overrides", lambda **_k: None)
        monkeypatch.setattr(model_commands, "run_or_fail", lambda *_a: result)

        model_commands.use_cmd(WorkerRole.CHAT, "org/m", None, False)

        assert _only_full(capsys.readouterr().out)

    def test_the_retry_line_of_a_pull(self, monkeypatch, capsys) -> None:
        def pull(_ref, _src, _on_update, *, on_retry, allow_unsupported):
            on_retry(_REASON)
            return SimpleNamespace(status=None, model="org/m", role_set=None, warning=None)

        monkeypatch.setattr(model_commands, "_run_pull", pull)

        model_commands._pull_interactive_progress(
            "org/m", ModelSource.REMOTE, allow_unsupported=False
        )

        assert _only_full(capsys.readouterr().err)


class TestTheModelDownload:
    @pytest.fixture
    def progress(self, monkeypatch) -> mock.MagicMock:
        """The progress bar of a download that retries once and gives one notice."""

        def pull(*_args, on_notice, on_retry, **_kwargs):
            on_retry(1, 3, _REASON)
            on_notice(_REASON)

        services = mock.MagicMock()
        services.model_manager.pull.side_effect = pull
        set_services(services)
        monkeypatch.setattr("lilbee.app.models.ensure_vision_projector", lambda *_a, **_k: None)
        shown = mock.MagicMock()
        monkeypatch.setattr(models, "live_progress", shown)
        return shown.return_value.__enter__.return_value

    def test_the_retry_detail_and_the_notice(self, progress) -> None:
        console = models.PlainConsole(file=io.StringIO(), width=200)

        models.pull_with_progress("org/m", console=console, describe=repr)

        assert _only_full(_calls(progress.update))
        assert _only_full(console.file.getvalue())

    def test_a_model_that_no_engine_loads(self, monkeypatch) -> None:
        choice = SimpleNamespace(name=None, notice=_REASON)
        monkeypatch.setattr(models, "_registry_chat_refs", lambda: ["org/m"])
        monkeypatch.setattr(models, "installed_engines", dict)
        monkeypatch.setattr(models, "outdated_engines", lambda _installed: ())
        monkeypatch.setattr(models, "choose_engine", lambda **_k: choice)

        with pytest.raises(RuntimeError) as raised:
            models._refuse_a_model_with_no_engine()

        assert str(raised.value) == _FULL


class TestTheApp:
    @pytest.fixture
    def screen(self) -> mock.MagicMock:
        """A widget whose children record what they show."""
        return mock.MagicMock()

    @pytest.fixture(autouse=True)
    def engines(self, monkeypatch, tmp_path) -> None:
        view = RoleView(WorkerRole.CHAT, "org/m", "gguf", None, _REASON)
        listed = EngineListView([], [], [], tmp_path, notice=_REASON)
        monkeypatch.setattr(engine_service, "roles", lambda: [view])
        monkeypatch.setattr(engine_service, "engine_list", lambda: listed)
        monkeypatch.setattr(engine_service, "engine_rows", lambda **_k: [])
        monkeypatch.setattr(engine_service, "offered_engines", list)

    def test_a_toast(self, monkeypatch) -> None:
        toast = mock.Mock()
        monkeypatch.setattr(App, "notify", toast)

        tui_app.LilbeeApp.notify(tui_app.LilbeeApp.__new__(tui_app.LilbeeApp), _REASON)

        assert _only_full(_calls(toast))

    def test_the_log_line_of_a_toast(self, monkeypatch, screen, caplog) -> None:
        monkeypatch.setattr(tui_app, "call_from_thread", mock.Mock())

        with caplog.at_level(logging.WARNING):
            tui_app.LilbeeApp._warn_with_toast(screen, _REASON)

        assert _only_full(caplog.text)

    def test_the_engine_notice_of_the_model_bar(self, screen) -> None:
        model_bar.ModelBar.refresh_engines(screen)

        assert _only_full(_calls(screen))

    def test_the_engine_notice_of_the_fleet(self, screen) -> None:
        fleet_body.FleetBody._paint_engines(screen)

        assert _only_full(_calls(screen.query_one.return_value))

    @pytest.mark.parametrize(
        "fields",
        [
            {"skipped_no_engine": [SkippedNoEngine(WorkerRole.CHAT, "org/m", _REASON)]},
            {"refusal": _REASON},
        ],
        ids=["role", "refusal"],
    )
    def test_the_placement_lines_of_the_fleet(self, screen, fields: dict[str, Any]) -> None:
        empty = {
            "skipped_not_installed": [],
            "skipped_no_engine": [],
            "size_unknown": [],
            "tight": [],
            "low_memory": [],
            "refusal": None,
            "pins_dropped": "",
            "clear_instruction": "",
            "hidden_note": None,
        }

        fleet_body.FleetBody._render_skipped(screen, SimpleNamespace(**{**empty, **fields}))

        assert _only_full(_calls(screen))

    def test_the_held_out_table(self, screen) -> None:
        docs = SimpleNamespace(held_out=[_HELD], held_out_total=1)

        status.StatusScreen._load_held_out(screen, docs)

        assert _only_full(_calls(screen))

    def test_the_problem_of_a_profile(self, screen) -> None:
        broken = ProfileEntry("mine", ProfileFolder.GLOBAL, Path("mine.toml"), None, _REASON)

        profile_library.ProfileLibrary._show_detail(screen, broken)

        assert _only_full(_calls(screen))

    def test_the_notes_of_the_engine_settings(self, screen) -> None:
        _rows, _offered, notes = settings_engines.EnginesPane._read_engines(screen)

        assert notes == [_FULL]

    def test_a_failed_file_of_analyze(self, monkeypatch, screen) -> None:
        table = mock.MagicMock()
        monkeypatch.setattr(analyze_report, "_table", lambda *_columns: table)
        monkeypatch.setattr(analyze_report, "Static", mock.MagicMock())
        screen._report.signals.unreadable_folders = []
        screen._report.signals.failed = [SimpleNamespace(file="a.pdf", error=_REASON)]

        list(analyze_report.AnalyzeReportScreen._compose_failures(screen))

        assert list(table.add_rows.call_args.args[0]) == [("a.pdf", _FULL)]

    def test_a_page_that_a_crawl_cannot_read(self, monkeypatch, screen) -> None:
        def crawl(url, *, on_progress, **_options):
            failed = CrawlPageFailedEvent(url=url, reason=_REASON)
            on_progress(EventType.CRAWL_PAGE_FAILED, failed)
            return []

        monkeypatch.setattr("lilbee.crawler.crawl_and_save", crawl)
        monkeypatch.setattr(chat.asyncio_loop, "run", lambda paths: paths)
        monkeypatch.setattr(chat, "call_from_thread", mock.Mock())

        chat.ChatScreen._do_crawl(screen, "https://example.com", 0, 1, mock.MagicMock())

        assert _only_full(_calls(chat.call_from_thread))

    def test_an_answer_token(self) -> None:
        shown: list[str] = []
        kept: list[str] = []
        token = SimpleNamespace(is_reasoning=False, content=_REASON)

        chat.ChatScreen._buffer_token(token, [], shown, kept)

        assert (shown, kept) == ([_FULL], [_SHOWN])


class TestTheLog:
    def test_a_warning_of_a_changed_config_file(self, monkeypatch, caplog) -> None:
        follower = ConfigFileFollower(frozenset(), long_running=True, keeper="the server")
        taken = SimpleNamespace(updated=["top_k"], reindex_required=False, warnings=[_REASON])
        monkeypatch.setattr(follower, "check", lambda: (True, taken))

        with caplog.at_level(logging.WARNING):
            follower.take_now()

        assert _only_full(caplog.text)

    def test_a_page_with_no_content(self, caplog) -> None:
        page = CrawlResult("https://example.com", success=False, error=_REASON)

        with caplog.at_level(logging.WARNING):
            events._emit_page_failure(None, page)

        assert _only_full(caplog.text)


class TestTheFleetLog:
    """The fleet logs why a role gets no server, or not the engine or the card asked for."""

    @pytest.fixture(autouse=True)
    def level(self, caplog) -> None:
        caplog.set_level(logging.WARNING)

    @staticmethod
    def _run(monkeypatch, *, missing: dict[WorkerRole, str], plans: list[object]) -> dict[Any, str]:
        """The reasons of a placement whose missing cards and whose plans are given."""
        monkeypatch.setattr(planning, "_roles_on_missing_cards", lambda *_a: missing)
        monkeypatch.setattr(planning, "_placement_or_auto", mock.Mock(side_effect=plans))
        _placed, _applied, refused, _why = planning._placement_that_runs(
            None,
            [],
            {},
            [],
            engines={},
            unified_budget=None,
            host_cards=mock.Mock(),
            unpinned=mock.Mock(),
        )
        return refused

    def test_a_role_on_a_missing_card(self, monkeypatch, caplog) -> None:
        reasons = {WorkerRole.CHAT: _REASON}

        assert self._run(monkeypatch, missing=reasons, plans=[(None, True, "")]) == reasons

        assert _only_full(caplog.text)

    def test_a_role_whose_target_is_refused(self, monkeypatch, caplog) -> None:
        reasons = {WorkerRole.CHAT: _REASON}
        plans = [TargetRefusedError(reasons), (None, True, "")]

        assert self._run(monkeypatch, missing={}, plans=plans) == reasons

        assert _only_full(caplog.text)

    def test_a_placement_that_automatic_replaces(self, monkeypatch, caplog) -> None:
        plans = mock.Mock(side_effect=[PlacementError(_REASON), "automatic"])
        monkeypatch.setattr(planning, "_resolve_placement", plans)
        monkeypatch.setattr(planning, "dropped_pins_sentence", lambda *_a: "")

        planning._placement_or_auto(
            mock.Mock(),
            [],
            {},
            [],
            engines={},
            unified_budget=None,
            host_cards=mock.Mock(),
            unpinned=lambda: ([], {}),
        )

        assert f"does not fit this hardware ({_FULL})" in caplog.text

    def test_a_role_with_no_room(self, monkeypatch, caplog) -> None:
        reasons = {WorkerRole.CHAT: _REASON}
        monkeypatch.setattr(planning, "_unplaceable_reasons", lambda *_a, **_k: reasons)

        planning._log_refused_roles(
            mock.Mock(), {}, {}, [], [], mock.Mock(), unified_budget=None, capacity={}
        )

        assert _only_full(caplog.text)

    def test_a_role_that_does_not_launch(self, monkeypatch, tmp_path, caplog) -> None:
        chat = (Role(WorkerRole.CHAT, 1),)
        card = FleetDevice("CUDA", 0, "NVIDIA GeForce GTX 1650 Ti", 4 << 30, 4 << 30)
        prepare_host(monkeypatch, tmp_path, chat, 64 << 30)
        engine = CardEngine("engine-a", tmp_path / "engine-server", chat, [card])
        placed = Placement(instances=(), unplaceable_roles=())
        refused = ((), {WorkerRole.CHAT: _REASON}, placed)
        monkeypatch.setattr(planning, "_launches_and_refusals", lambda *_a, **_k: refused)

        planning.plan_launches(None, {0: card}, [card], engines=engines_for_all_roles(engine))

        assert _only_full(caplog.text)

    def test_a_role_that_fits_no_card(self, monkeypatch, caplog) -> None:
        plan = SimpleNamespace(
            launches=[SimpleNamespace(role=WorkerRole.CHAT, settings={})],
            skipped_not_installed={},
            refused_roles={},
        )
        monkeypatch.setattr(planning, "plan_all_launches", lambda **_k: plan)
        monkeypatch.setattr(planning, "role_model_placeable", lambda *_a, **_k: False)
        monkeypatch.setattr(planning, "role_unplaceable_reason", lambda *_a, **_k: _REASON)
        monkeypatch.setattr(planning, "placeable_total_vram", lambda _engine: 1)
        monkeypatch.setattr(fleet_provider, "_configured_model_for", lambda _role: "org/m")
        engines = dict.fromkeys(WorkerRole, mock.Mock())

        fleet_provider._placeable_demand(mock.Mock(), engines, [WorkerRole.CHAT])

        assert _only_full(caplog.text)

    def test_a_role_that_did_not_get_its_engine(self, monkeypatch, caplog) -> None:
        chosen = SimpleNamespace(choices={WorkerRole.CHAT: SimpleNamespace(notice=_REASON)})
        monkeypatch.setattr(routing_provider, "resolve_engines", lambda _config: chosen)

        routing_provider.RoutingProvider._warn_once(SimpleNamespace(_noticed={}), WorkerRole.CHAT)

        assert _only_full(caplog.text)


def _refused(call: Callable[[], object]) -> engine_service.EngineRefusedError:
    with pytest.raises(engine_service.EngineRefusedError) as raised:
        call()
    return raised.value


class TestTheSourcesOfAText:
    """A text that joins or records a reason keeps its full side for these readers."""

    @pytest.fixture
    def gate(self) -> SimpleNamespace:
        return SimpleNamespace(ok=False, known=True, reason=_REASON)

    def test_an_engine_that_is_not_installed(self, monkeypatch, gate) -> None:
        monkeypatch.setattr(engine_service, "installed_engines", dict)
        monkeypatch.setattr(engine_service, "_install_gate", lambda _name: gate)

        error = _refused(lambda: engine_service._require_installed("tei", {}))

        head = "Engine tei is not installed, and this computer cannot run it."
        assert str(error) == f"{head} {_FULL}"
        assert client_words(error) == f"{head} {_SHOWN}"

    def test_an_engine_that_cannot_be_installed(self, monkeypatch, gate) -> None:
        monkeypatch.setattr(engine_service, "refresh_session_host", mock.Mock())
        monkeypatch.setattr(engine_service.choice, "install_answer", lambda *_a: gate)
        monkeypatch.setattr(engine_service.choice, "has_store_build", lambda *_a: False)
        adapter = SimpleNamespace(bundled=False, name="tei")

        error = _refused(
            lambda: engine_service._install_adapter(adapter, "tei", None, None, None, None)
        )

        assert _only_full(str(error))
        assert _SHOWN in client_words(error)
        assert _FULL not in client_words(error)

    def test_the_note_of_a_build_with_a_missing_library(self, monkeypatch) -> None:
        built = InstalledBuild("tei", "1", "cpu", note=_REASON)
        found = SimpleNamespace(engine="tei", version="1", backend="cpu", binary=Path("tei"))
        store = SimpleNamespace(installed=lambda: [found])
        linux = SimpleNamespace(os=HostOS.LINUX)
        monkeypatch.setattr(engine_service.runnable, "session_host", lambda: linux)
        monkeypatch.setattr(engine_service, "EngineStore", lambda _root: store)
        monkeypatch.setattr(engine_service, "missing_libraries", lambda *_a: ["libx.so"])
        adapter = SimpleNamespace(runtime_env=lambda _server: {})

        note = engine_service._missing_library_note(adapter, built).note

        assert full_text(note).startswith(f"{_FULL} This computer does not have the library")
        assert note.startswith(f"{_SHOWN} This computer does not have the library")

    def test_the_refusal_of_a_placement(self, monkeypatch) -> None:
        reasons = {WorkerRole.CHAT: _REASON, WorkerRole.EMBED: _REASON}
        resolved = SimpleNamespace(spec_applied=True, refused_roles=reasons)
        monkeypatch.setattr(placement, "_active_spec", mock.Mock())
        monkeypatch.setattr(placement, "_resolve", lambda *_a, **_k: resolved)
        monkeypatch.setattr(placement, "_view", lambda *_a, **fields: fields["refusal"])

        refusal = placement._read_placement(SimpleNamespace(adapters={}))

        assert (full_text(refusal), refusal) == (f"{_FULL} {_FULL}", f"{_SHOWN} {_SHOWN}")

    def test_the_roles_that_did_not_start(self) -> None:
        resolved = mock.MagicMock(
            devices=(),
            instances=(),
            unlaunched_roles={WorkerRole.CHAT: _REASON},
            unplaceable_reasons={WorkerRole.EMBED: _REASON},
        )

        view = placement._view(resolved, {}, manual=False, spec_json=None)

        assert (full_text(view.refusal), view.refusal) == (f"{_FULL} {_FULL}", f"{_SHOWN} {_SHOWN}")

    def test_the_refusal_of_a_device_target(self) -> None:
        error = TargetRefusedError({WorkerRole.CHAT: _REASON, WorkerRole.EMBED: _REASON})

        assert (str(error), client_words(error)) == (f"{_FULL} {_FULL}", f"{_SHOWN} {_SHOWN}")

    def test_two_engine_notices_with_one_client_side(self) -> None:
        other = split_text("ggml_abort: /models/other.cu:3 failed", _SHOWN)
        choices = {
            WorkerRole.CHAT: SimpleNamespace(notice=_REASON),
            WorkerRole.EMBED: SimpleNamespace(notice=other),
            WorkerRole.VISION: SimpleNamespace(notice=_REASON),
        }
        provider = SimpleNamespace(reload_notice=lambda: None)

        warnings = routing_provider.RoutingProvider._engine_fallbacks(
            provider, SimpleNamespace(choices=choices)
        )

        assert [full_text(w.message) for w in warnings] == [_FULL, full_text(other)]

    def test_a_wiki_run_whose_model_calls_all_fail(self) -> None:
        stats = BuildStats()
        stats.record_model_call(_REASON)

        with pytest.raises(WikiBuildError) as raised:
            stats.raise_if_nothing_written(0)

        assert f"Last error: {_FULL}. Check" in str(raised.value)
        assert client_words(raised.value) == (
            "No wiki pages were written because every model call failed (1). "
            "Check that the chat model is available, then run the command again."
        )

    def test_an_error_whose_full_side_quotes_its_cause(self) -> None:
        cause = ProviderError(_FULL, public_message=_SHOWN)
        error = ProviderError(split_text(f"The chat failed: {_FULL}", "The chat failed."))
        error.__cause__ = cause

        assert client_words(for_client(error)) == "The chat failed."

    def test_a_failed_warm(self, monkeypatch) -> None:
        failed = SimpleNamespace(phase=WarmPhase.ERROR, error=_REASON)
        services = SimpleNamespace(provider=SimpleNamespace(warm_progress=lambda: failed))
        monkeypatch.setattr(placement, "peek_services", lambda: services)

        assert str(placement.chat_warm_error()) == _FULL

    def test_a_profile_file_that_cannot_be_read(self, monkeypatch) -> None:
        unread = for_client(ProfileFileError(_FULL), _SHOWN)
        monkeypatch.setattr(profile_files, "read_profile_text", mock.Mock(side_effect=unread))

        [problem] = profile_files.validate_file(Path("mine.toml"), ProfileFolder.GLOBAL).problems

        assert (full_text(problem), problem) == (_FULL, _SHOWN)

    def test_a_weights_file_with_no_header(self, monkeypatch) -> None:
        info = SimpleNamespace(siblings=[SimpleNamespace(rfilename="m.gguf", size=1)])
        monkeypatch.setattr(hf_client, "HfApi", mock.Mock())
        hf_client.HfApi.return_value.model_info.return_value = info
        header = SimpleNamespace(architecture="")
        monkeypatch.setattr(hf_client, "file_header", lambda *_a: header)

        with pytest.raises(hf_client.HubReadError) as raised:
            hf_client.HfClient.weights_arch(mock.Mock(), "org/m")

        unread = "The header of its model file could not be read."
        assert str(raised.value) == unread
        assert client_words(raised.value) == f"{unread} Try again, or pick another model."

    async def test_a_browser_that_does_not_install(self, monkeypatch) -> None:
        process = SimpleNamespace(
            stdout=mock.Mock(), stderr=mock.Mock(), wait=mock.AsyncMock(return_value=7)
        )

        async def read_errors(_stream, tail: list[str]) -> None:
            tail.append(_FULL)

        start = mock.AsyncMock(return_value=process)
        monkeypatch.setattr(bootstrap, "_resolve_playwright_runner", lambda: (["runner"], {}))
        monkeypatch.setattr(bootstrap.asyncio, "create_subprocess_exec", start)
        monkeypatch.setattr(bootstrap, "_drain_stdout_to_progress", mock.AsyncMock())
        monkeypatch.setattr(bootstrap, "_drain_stderr", read_errors)
        monkeypatch.setattr(bootstrap, "_terminate_process", mock.AsyncMock())
        reported: list[Any] = []

        with pytest.raises(bootstrap.CrawlerBrowserError):
            await bootstrap._install_chromium(lambda _kind, data: reported.append(data))

        words = "Chromium bootstrap failed (exit 7). Check the server logs for details."
        assert (full_text(reported[-1].error), reported[-1].error) == (_FULL, words)

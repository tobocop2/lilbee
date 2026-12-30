"""The app words the steps lilbee's own messages name, and changes no other text."""

from __future__ import annotations

import ast
import pickle
import re
from pathlib import Path
from string import Formatter
from types import SimpleNamespace
from unittest import mock
from unittest.mock import AsyncMock

import pytest
from litestar.exceptions import HTTPException
from litestar.testing import TestClient
from textual.widgets import DataTable, Static

import lilbee
from lilbee.app import engine_service, models, placement
from lilbee.app.model_facts import ModelFacts
from lilbee.app.profiles import ANALYZE_DESCRIPTION
from lilbee.app.settings_map import SettingDef, SettingGroup
from lilbee.catalog import download
from lilbee.catalog.card_text import clean_value
from lilbee.catalog.types import ModelFormat, ModelTask
from lilbee.cli.tui import engine_commands, engine_install_flow
from lilbee.cli.tui import messages as msg
from lilbee.cli.tui.screens.chat import ChatScreen, _stream_error_text
from lilbee.cli.tui.screens.model_info import engine_section
from lilbee.cli.tui.screens.settings_widgets import help_content
from lilbee.cli.tui.screens.task_detail import TaskDetailModal
from lilbee.cli.tui.screens.wiki_drafts import WikiDraftsScreen
from lilbee.cli.tui.task_queue import Task, TaskReport, TaskStatus, TaskType
from lilbee.cli.tui.widgets.task_row import TaskRow
from lilbee.core.client_text import joined
from lilbee.core.health_warnings import HealthWarning, WarningCode
from lilbee.core.remedy import Remedy, Step, Worded, engine_command, remedy
from lilbee.data.store.types import (
    EmbeddingEngineChangedError,
    EmbeddingModelMismatchError,
    IndexMismatch,
)
from lilbee.data.types import SkippedSource
from lilbee.modelhub.role_validator import _not_installed
from lilbee.providers import roles
from lilbee.providers.base import ProviderError, ProviderErrorKind
from lilbee.providers.fleet import (
    binary,
    client,
    engine_install,
    planning,
    provider,
    tool_install,
)
from lilbee.providers.fleet.engines import choice as engine_choice
from lilbee.providers.fleet.engines import llama_build, mistral
from lilbee.providers.fleet.engines.base import EngineName
from lilbee.providers.fleet.engines.choice import LIST_HINT
from lilbee.providers.fleet.swap_manager import SwapManager
from lilbee.providers.roles import EngineBackend, RoleTarget, WorkerRole
from lilbee.retrieval.query.intent import AggregateQuery, IntentKind
from lilbee.retrieval.query.searcher import EMPTY_LIBRARY, Searcher, ingest_failed_message
from lilbee.retrieval.reasoning import StreamToken
from lilbee.runtime.progress import types as progress
from lilbee.server.app import create_app
from lilbee.server.auth import session_manager
from lilbee.wiki import drafts as drafts_mod
from tests._async_wait import wait_until
from tests._lilbee_app_test_host import LilbeeAppHost
from tests._toasts import posted_toasts

_SOURCE = Path(lilbee.__file__).parent
# Surfaces whose text never reaches the app: the command line, the servers and their launchers.
_OTHER_SURFACES = (
    "cli/commands/",
    "cli/launchers/",
    "cli/app.py",
    "cli/engine.py",
    "cli/helpers.py",
    "cli/model.py",
    "cli/sync.py",
    "server/",
    "acp_server.py",
    "mcp_server.py",
)
# Text that names lilbee without sending the user to a shell.
_DESCRIBES_ONLY = (
    "lilbee version",
    "lilbee server",
    "lilbee serve",
    "before `lilbee ask`",
    "before lilbee ask",
    "lilbee settings (TUI /settings)",
)
# Text the app never shows: log lines, the refusals an agent gets and the command line's texts.
_NEVER_SHOWN = frozenset(
    {
        "CMD_WIKI_GENERATE_NO_EVIDENCE",
        "_PRUNE_SKIPPED",
        "_MISSING_ROLE_WARNING",
        "_LOOSE_FILE_ROLE_WARNING",
        "_NOT_FROM_ENV",
        "_person_way",
        "_refuse_caller",
    }
)
_REMEDY_CALLS = frozenset({"Remedy", "remedy", "engine_command"})
_SHELL_COMMAND = re.compile(
    r"\blilbee (engine|model|add|sync|rebuild|setup|status|settings|analyze|login|remove|"
    r"wiki|placement|use-embedder|pull|search|init|crawl|chat|ask|serve|server|version)\b"
)


def _is_docstring(node: ast.AST) -> bool:
    return isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)


def _text_of(node: ast.AST) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        return "".join(
            str(part.value) if isinstance(part, ast.Constant) else "{}" for part in node.values
        )
    return None


def _is_exempt(node: ast.AST) -> bool:
    """True for a node whose strings either carry a remedy or are never shown in the app."""
    if isinstance(node, ast.Call):
        name = ast.unparse(node.func)
        return name in _REMEDY_CALLS or name.startswith("log.")
    if isinstance(node, ast.FunctionDef):
        return node.name in _NEVER_SHOWN
    if isinstance(node, (ast.Assign, ast.AnnAssign)):
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        return any(ast.unparse(target) in _NEVER_SHOWN for target in targets)
    return False


def _bare_commands(node: ast.AST) -> list[str]:
    """Each string under *node* that names a command and has no remedy for the app."""
    if _is_docstring(node) or _is_exempt(node):
        return []
    text = _text_of(node)
    if text is None:
        return [found for child in ast.iter_child_nodes(node) for found in _bare_commands(child)]
    shown = text
    for phrase in _DESCRIBES_ONLY:
        shown = shown.replace(phrase, "")
    return [text] if _SHELL_COMMAND.search(shown.replace("`", "")) else []


def _trees() -> list[tuple[str, ast.Module]]:
    """The source of every module whose text the app can show."""
    trees = []
    for path in sorted(_SOURCE.rglob("*.py")):
        relative = path.relative_to(_SOURCE).as_posix()
        if not relative.startswith(_OTHER_SURFACES):
            trees.append((relative, ast.parse(path.read_text(encoding="utf-8"))))
    return trees


def test_every_shared_message_that_names_a_command_has_words_for_the_app() -> None:
    bare = [(name, text) for name, tree in _trees() for text in _bare_commands(tree)]
    assert bare == []


def test_the_source_reader_finds_a_bare_command_in_each_form() -> None:
    source = ast.parse(
        "A = 'Run lilbee sync.'\n"
        "B = f'Run `lilbee model pull {ref}`.'\n"
        "C = 'Run ' + remedy(Step.SYNC, 'lilbee sync')\n"
        "log.warning('Run lilbee sync')\n"
        "D = 'the lilbee version'\n"
    )
    assert _bare_commands(source) == ["Run lilbee sync.", "Run `lilbee model pull {}`."]


def test_each_step_has_app_words_that_name_no_shell_command() -> None:
    assert set(msg.APP_REMEDIES) == set(Step)
    assert [w for w in msg.APP_REMEDIES.values() if _SHELL_COMMAND.search(w)] == []


def test_each_step_is_asked_for_by_some_message() -> None:
    asked = {
        ast.unparse(node)
        for _, tree in _trees()
        for node in ast.walk(tree)
        if isinstance(node, ast.Attribute) and ast.unparse(node.value) == "Step"
    }
    # engine_command names ENGINE for its callers.
    assert asked == {f"Step.{step.name}" for step in Step}


# Text lilbee did not write: file names, diff lines, errors from outside, words of the user.
_FOREIGN = (
    "my lilbee sync notes [v2] *draft*/lilbee add-on guide.md",
    "-Run `lilbee wiki build` nightly.",
    "+The lilbee status page lists lilbee add-ons.",
    "lilbee sync notes.md",
    "unexpected tag 'lilbee add' at line 3",
    "server said: run lilbee rebuild",
    "'lilbee sync'",
    "/srv/lilbee add/x",
    "[bold]lilbee sync[/] [@click=app.quit]lilbee rebuild[/]",
    "line one\nRun `lilbee rebuild`",
    "org/lilbee model pull/model.gguf",
    "Lancez lilbee sync pour réessayer / 运行 lilbee rebuild",
    ("lilbee engine install " * 500).strip(),
)


@pytest.mark.parametrize("foreign", _FOREIGN)
def test_text_lilbee_did_not_write_is_shown_as_it_is(foreign: str) -> None:
    assert msg.in_app(foreign) == foreign
    assert msg.STREAM_ERROR.format(error=RuntimeError(foreign)) == f"\n\n*Error: {foreign}*"
    assert msg.ENGINE_LOAD_FAILED.format(error=foreign).endswith(foreign)
    assert _stream_error_text(RuntimeError(foreign)) == f"\n\n*Error: {foreign}*"
    report = TaskReport(failed={foreign: foreign})
    assert f"  {foreign}: {foreign}" in msg.task_report_text(report)


@pytest.mark.parametrize("foreign", _FOREIGN)
def test_a_message_that_holds_foreign_text_words_only_its_own_remedy(foreign: str) -> None:
    text = ingest_failed_message(1, foreign)

    shown = msg.in_app(text)

    assert f"The error was: {foreign.rstrip('.')}. Run /sync to try again." in shown
    assert shown.endswith("Run /status to see why the others failed.")


def test_the_shared_text_is_the_text_of_the_other_surfaces() -> None:
    message = "Run " + remedy(Step.SYNC, "`lilbee sync`") + " to try again."

    assert message == "Run `lilbee sync` to try again."
    assert f"{message}" == "Run `lilbee sync` to try again."
    assert str(message) is message
    assert str(RuntimeError(message)) is message
    assert msg.in_app(message) == "Run /sync to try again."


def test_joining_messages_keeps_each_remedy() -> None:
    message = joined(
        "Stop.", remedy(Step.SYNC, "lilbee sync"), engine_command("list"), separator=" "
    )
    message += "."

    assert message == "Stop. lilbee sync lilbee engine list."
    assert msg.in_app(message) == "Stop. /sync /engine list."
    assert [p.step for p in message.parts if isinstance(p, Remedy)] == [Step.SYNC, Step.ENGINE]


def test_a_message_keeps_its_remedies_from_a_child_process() -> None:
    sent = pickle.dumps("Run " + remedy(Step.REBUILD, "lilbee rebuild"))
    message = pickle.loads(sent)  # noqa: S301 - bytes this test just made

    assert isinstance(message, Worded)
    assert msg.in_app(message) == "Run /rebuild"


@pytest.mark.parametrize(
    ("shared", "shown"),
    [
        (LIST_HINT, "Run /engine list to see the installed engines."),
        (
            client._broken_model_file_message("org/m.gguf"),
            "The model file for org/m.gguf is incomplete or damaged. "
            "Run /remove org/m.gguf, then download it again from /models.",
        ),
        (
            str(_not_installed("a/b")),
            "Model 'a/b' is not installed. Install it from /models before assigning it to a role.",
        ),
        (
            EMPTY_LIBRARY,
            "Your library is empty, so there's nothing to search yet. "
            "Add a folder with `/add <folder>`, then ask again. "
            "Press F3 to switch to Chat mode and ask without documents.",
        ),
        (ANALYZE_DESCRIPTION, "Recommended by /analyze for this corpus."),
    ],
)
def test_a_shared_message_reads_as_keys_and_slash_commands(shared: str, shown: str) -> None:
    assert msg.in_app(shared) == shown


def test_a_provider_error_keeps_its_remedy_unless_it_hides_a_credential() -> None:
    plain = ProviderError("Run " + remedy(Step.SYNC, "lilbee sync"))
    hidden = ProviderError("api_key=sk-abcdefghijklmnop123456 " + remedy(Step.SYNC, "lilbee sync"))

    assert msg.in_app(str(plain)) == "Run /sync"
    assert "sk-abcdefghijklmnop123456" not in str(hidden)
    assert str(hidden).endswith("lilbee sync")


def test_a_health_warning_keeps_its_remedy_and_serializes_the_shared_text() -> None:
    warning = HealthWarning(
        code=WarningCode.FTS_UNAVAILABLE,
        message="The index is old.",
        remedy="Run " + remedy(Step.REBUILD, "`lilbee rebuild`") + ".",
    )

    assert msg.in_app(warning.line) == "The index is old. Run /rebuild."
    assert warning.model_dump()["remedy"] == "Run `lilbee rebuild`."


@pytest.mark.parametrize(
    "error",
    [
        EmbeddingModelMismatchError(
            persisted_model="a", persisted_dim=384, current_model="b", current_dim=768
        ),
        EmbeddingEngineChangedError(model="a", dim=384, distance=0.5, verified=True),
    ],
)
def test_a_store_error_reads_as_a_slash_command_in_the_app(error: Exception) -> None:
    assert "lilbee rebuild" in str(error)
    shown = msg.in_app(str(error))
    assert "/rebuild" in shown
    assert not _SHELL_COMMAND.search(shown)


async def test_a_toast_and_a_dialog_word_the_remedy_and_leave_foreign_text() -> None:
    app = LilbeeAppHost()
    async with app.run_test() as pilot:
        app.notify("Run " + remedy(Step.SYNC, "lilbee sync"))
        app.notify("server said: run lilbee rebuild")
        await pilot.pause()

        shown = [toast.message for toast in posted_toasts()]

    assert shown == ["Run /sync", "server said: run lilbee rebuild"]


async def test_a_task_row_words_the_remedy_of_its_detail() -> None:
    task = Task(
        task_id="t1",
        name="demo",
        task_type=TaskType.DOWNLOAD,
        fn=lambda: None,
        status=TaskStatus.FAILED,
        detail="Run " + remedy(Step.LOGIN, "`lilbee login`") + " first.",
    )
    app = LilbeeAppHost()
    async with app.run_test(size=(120, 40)) as pilot:
        row = TaskRow(task.task_id)
        await app.screen.mount(row)
        row.update(task, 0)
        await pilot.pause()
        shown = " ".join(str(part.render()) for part in row.query("*"))

    assert "Run /login, or set the HF_TOKEN variable" in shown


@pytest.mark.parametrize(
    "open_dialog",
    [
        lambda app, reason: app.offer_rebuild(reason),
        lambda app, reason: app.push_screen(
            TaskDetailModal("sync", TaskReport(failed={"lilbee sync notes.md": reason}))
        ),
    ],
    ids=["rebuild offer", "task report"],
)
async def test_a_dialog_words_the_remedy_and_keeps_the_file_name(open_dialog) -> None:
    app = LilbeeAppHost()
    async with app.run_test(size=(120, 40)) as pilot:
        open_dialog(app, "Run " + remedy(Step.REBUILD, "lilbee rebuild") + ".")
        await pilot.pause()
        shown = " ".join(str(part.render()) for part in app.screen.query("*"))

    assert "Run /rebuild." in shown
    assert "lilbee rebuild" not in shown


def test_settings_help_words_the_command_and_the_table_keeps_the_shared_text() -> None:
    help_text = "Root that " + remedy(Step.SYNC, "lilbee sync") + " ingests"
    defn = SettingDef(str, nullable=False, group=SettingGroup.SYSTEM, help_text=help_text)

    assert str(help_content("documents_dir", defn)) == "Root that /sync ingests"
    assert defn.help_text == "Root that lilbee sync ingests"


def test_an_engine_refusal_keeps_its_remedy_through_the_service() -> None:
    refusal = engine_service.EngineRefusedError("Engine x is not installed. " + LIST_HINT)

    assert msg.in_app(str(refusal)).endswith("Run /engine list to see the installed engines.")
    assert EngineName.LLAMA.value in msg.APP_REMEDIES[Step.ENGINE].format(
        command=f"install {EngineName.LLAMA.value}"
    )


def test_the_server_answers_with_the_shared_text_of_a_remedy() -> None:
    detail = "Run " + remedy(Step.SYNC, "lilbee sync")
    error = HTTPException(status_code=409, detail=detail)
    session_manager.disable()
    client = TestClient(create_app(), raise_server_exceptions=False)

    try:
        with mock.patch("lilbee.server.handlers.health", new_callable=AsyncMock, side_effect=error):
            response = client.get("/api/health")
    finally:
        session_manager.cleanup()

    assert response.status_code == 409
    assert response.json()["detail"].startswith("Run lilbee sync")


_TEMPLATES = [
    "ANALYZE_FAILED",
    "ANALYZE_PICKED",
    "CATALOG_DELETE_FAILED",
    "CATALOG_HIDDEN_LINE",
    "CHAT_STACK_FAILED",
    "CHAT_START_FAILED",
    "CMD_CRAWL_PAGES_FAILED",
    "CMD_REMOVE_FAILED",
    "CMD_RESET_FAILED",
    "CMD_SET_INVALID",
    "CRAWL_DIALOG_INVALID_LOGIN",
    "CRAWL_DIALOG_INVALID_URL",
    "EMBED_ADOPT_FAILED",
    "ENGINES_LOAD_FAILED",
    "ENGINE_CONFIRM_REFUSED",
    "ENGINE_LOAD_FAILED",
    "EXPORT_CHAT_FAILED",
    "FLEET_GPU_PROBE_FAILED",
    "FLEET_ROLE_WITHOUT_ENGINE",
    "FORK_FAILED",
    "MEMORIES_DELETE_FAILED",
    "MEMORIES_FLAG_FAILED",
    "MEMORIES_LOAD_FAILED",
    "MODEL_ASSIGN_REJECTED",
    "MODEL_CLI_PIN_UNUSABLE",
    "MODEL_ENV_PIN_UNUSABLE",
    "MODEL_FALLBACK_FAILED",
    "MODEL_FALLBACK_NOTICE",
    "MODEL_REGISTRY_UNREADABLE",
    "MODEL_SWAP_FAILED",
    "MODEL_SWAP_REPLACED",
    "MODEL_SWAP_STUCK",
    "MODEL_UNUSABLE_NO_FALLBACK",
    "PROFILE_LIBRARY_BROKEN",
    "PROFILE_SCAN_FAILED",
    "SESSIONS_SAVE_FAILED",
    "SETTINGS_INVALID_VALUE",
    "SETTINGS_LIST_EDITOR_INVALID_REGEX",
    "STARTUP_FAILED",
    "STREAM_ERROR",
    "TASKBAR_WARM_LINE",
    "WIKI_DRAFTS_ACCEPT_FAILED",
    "WIKI_DRAFTS_DIFF_FAILED",
    "WIKI_DRAFTS_LOAD_FAILED",
    "WIKI_DRAFTS_REJECT_FAILED",
    "WIKI_LOAD_FAILED",
    "WIKI_READ_FAILED",
    "WIKI_STUB_FAILED",
]


def test_the_list_of_templates_is_complete() -> None:
    assert set(_TEMPLATES) == {n for n, v in vars(msg).items() if type(v) is msg.Template}


@pytest.mark.parametrize("name", _TEMPLATES)
def test_a_template_words_the_remedy_of_what_it_shows(name: str) -> None:
    template = getattr(msg, name)
    fields = {field for _, field, _, _ in Formatter().parse(template) if field}

    shown = template.format(**dict.fromkeys(fields, remedy(Step.SYNC, "lilbee sync")))

    assert "/sync" in shown
    assert "lilbee sync" not in shown


def test_each_notice_about_a_model_keeps_its_remedy() -> None:
    notice = "Run " + remedy(Step.SYNC, "lilbee sync")
    results = [
        models.PullResult(
            model="a/b", source="native", status=models.PullStatus.OK, warning=notice
        ).warning,
        models.AdoptResult(model="a/b", status=models.AdoptStatus.ADOPTED, warning=notice).warning,
        models.PullProgressEvent(model="a/b", percent=1.0, detail=notice, cache_hit=False).detail,
        models.join_warnings(None, notice),
    ]

    assert [msg.in_app(shown) for shown in results] == ["Run /sync"] * 4


def test_a_pulled_model_that_cannot_be_set_says_why_in_app_words(monkeypatch) -> None:
    installed = SimpleNamespace(ref="a/b", task=ModelTask.CHAT)
    monkeypatch.setattr(models, "_installed_model", lambda ref: installed)
    monkeypatch.setattr(models, "empty_model_field", lambda task: "chat_model")
    refused = mock.Mock(side_effect=ValueError(LIST_HINT))
    monkeypatch.setattr("lilbee.app.settings.apply_settings_update", refused)

    notice = models.adopt_pulled_model("a/b").notice

    assert msg.in_app(notice).endswith("Run /engine list to see the installed engines.")


def test_the_download_refusals_name_keys_and_slash_commands() -> None:
    gated = download.gated_repo_message("org/x")
    weights = download._no_gguf_message("org/x", ["model.safetensors"])

    assert "/login" in msg.in_app(gated)
    assert "lilbee login" not in msg.in_app(gated)
    assert "lilbee model pull" not in msg.in_app(weights)


def test_a_placement_that_needs_a_model_names_the_slash_command() -> None:
    shown = msg.in_app(placement._preview_needs_a_model([WorkerRole.CHAT, WorkerRole.EMBED]))

    assert "lilbee" not in shown
    assert "/models" in shown


def test_the_engine_command_words_every_notice_it_joins(monkeypatch) -> None:
    role = engine_service.RoleView(WorkerRole.CHAT, "a/b", "gguf", None, LIST_HINT)
    listed = engine_service.EngineListView(
        builds=[], damaged=[], not_installed=[], folder=Path("engines"), notice=LIST_HINT
    )
    built = SimpleNamespace(label="llama.cpp", note=LIST_HINT)
    monkeypatch.setattr(engine_service, "roles", lambda: [role])
    monkeypatch.setattr(engine_service, "engine_list", lambda: listed)
    monkeypatch.setattr(engine_service, "install", lambda *args, **kwargs: built)
    monkeypatch.setattr(engine_service, "engines_folder", lambda: Path("engines"))
    installed = engine_commands._store_verb("install", [], ["llama.cpp"])

    texts = [engine_commands._roles_text(), engine_commands._builds_text(), installed.text]

    assert all("Run /engine list to see" in msg.in_app(text) for text in texts)


def test_a_failed_install_from_a_task_keeps_the_remedies(monkeypatch) -> None:
    refused = mock.Mock(side_effect=engine_service.EngineRefusedError(LIST_HINT))
    monkeypatch.setattr(engine_service, "install", refused)
    app = mock.MagicMock()
    engine_install_flow.install_then(
        app, "llama.cpp", lambda: None, "Then " + remedy(Step.SYNC, "lilbee sync")
    )
    target = app.task_bar.start_task.call_args.args[2]

    with pytest.raises(engine_service.EngineRefusedError) as raised:
        target(mock.MagicMock())

    assert msg.in_app(str(raised.value)) == (
        "Run /engine list to see the installed engines. Then /sync"
    )


def test_the_saved_answer_keeps_the_shared_wording_and_the_screen_has_the_apps() -> None:
    shown: list[str] = []
    saved: list[str] = []

    ChatScreen._buffer_token(
        StreamToken(content=EMPTY_LIBRARY, is_reasoning=False), [], shown, saved
    )

    assert saved == [EMPTY_LIBRARY]
    assert shown == [msg.in_app(EMPTY_LIBRARY)]


def test_the_backend_line_names_shell_commands_to_the_shell_and_slash_commands_to_the_app() -> None:
    line = msg.backend_line(EngineBackend.UNKNOWN, EngineName.LLAMA)

    assert line.endswith(
        "Run `lilbee engine list`. Then run `lilbee engine install` to repair the engine."
    )
    assert msg.in_app(line).endswith(
        "Run /engine list. Then run /engine install llama.cpp to repair the engine."
    )


_SENTINEL_SHARED = "Run lilbee sync"


def _sentinel() -> Worded:
    return "Run " + remedy(Step.SYNC, "lilbee sync")


def _assert_app_words(text: object) -> None:
    """*text* still carries its remedy: the app reads it as a slash command."""
    shown = msg.in_app(str(text))
    assert "Run /sync" in shown
    assert _SENTINEL_SHARED not in shown
    assert _SENTINEL_SHARED in str(text)


@pytest.fixture
def no_engine_on_disk(monkeypatch):
    """Every engine lookup finds nothing, and its install advice is the sentinel."""
    monkeypatch.setattr(binary, "_find_llama_server", lambda _lookup: None)
    monkeypatch.setattr(binary, "engine_install_hint", _sentinel)
    monkeypatch.setattr(client, "engine_install_hint", _sentinel)
    monkeypatch.setattr(engine_choice, "install_advice", lambda _adapter, _host: _sentinel())
    monkeypatch.setattr(engine_choice, "store_tool", lambda *_args: None)


@pytest.mark.parametrize(
    "name", [n for n in EngineName if n is not EngineName.LLAMA], ids=lambda n: n.value
)
def test_a_missing_engine_keeps_the_remedy_of_its_advice(
    no_engine_on_disk, monkeypatch, name: EngineName
) -> None:
    adapter = engine_choice.ADAPTERS[name]
    for attribute in ("user_binary", "_installed_tool", "_record"):
        if hasattr(adapter, attribute):
            monkeypatch.setattr(type(adapter), attribute, lambda _self: None)
    if hasattr(adapter, "pin_record"):
        monkeypatch.setattr(type(adapter), "pin_record", lambda _self: {"sha256": "x"})
    if name is EngineName.IK_LLAMA:
        build = SimpleNamespace(backend="cpu")
        monkeypatch.setattr(type(adapter), "pick_build", lambda _self, _host: build)

    with pytest.raises(ProviderError) as raised:
        adapter.binary()

    _assert_app_words(raised.value)


@pytest.mark.parametrize("lookup", ["launch", "error text"])
def test_a_missing_llama_server_keeps_the_remedy_of_its_advice(
    no_engine_on_disk, lookup: str
) -> None:
    with pytest.raises(ProviderError) as raised:
        if lookup == "launch":
            binary.resolve_engine_tool(binary.EngineTool.LLAMA_SERVER)
        else:
            binary.installed_llama_server()

    _assert_app_words(raised.value)


def test_a_refused_tool_install_keeps_the_remedy_of_the_refusal(monkeypatch) -> None:
    monkeypatch.setattr(binary, "engine_install_hint", _sentinel)
    monkeypatch.setattr(binary, "refused_by_offline_mode", lambda _exc: False)

    error = binary._refused(binary.EngineTool.LLAMA_SERVER, ValueError(_sentinel()))

    assert msg.in_app(str(error)).count("Run /sync") == 2


def test_the_install_hint_keeps_the_remedy_of_its_download_advice(monkeypatch) -> None:
    monkeypatch.setattr(engine_install, "no_engine_for_computer", lambda: None)
    monkeypatch.setattr(engine_install, "_download_advice", _sentinel)

    _assert_app_words(engine_install.engine_install_hint(bundled=False))


def test_a_missing_engine_program_keeps_the_remedy_of_its_hint(no_engine_on_disk) -> None:
    _assert_app_words(client._missing_engine_message("org/model"))


def test_a_load_hint_keeps_the_remedies_of_the_message_and_of_the_hint() -> None:
    host = SimpleNamespace(_profile=SimpleNamespace(load_hint=_sentinel))

    message = client.LlamaServerClient._with_load_hint(host, _sentinel(), ProviderErrorKind.SERVER)

    assert msg.in_app(message) == "Run /sync Run /sync"


def test_a_start_failure_with_a_boot_log_keeps_the_remedy() -> None:
    host = SimpleNamespace(_boot_log_tail=lambda: "boot line", _log_path=Path("engine.log"))

    with pytest.raises(ProviderError) as raised:
        SwapManager._fail(host, _sentinel())

    _assert_app_words(raised.value)


def test_no_server_keeps_the_remedy_of_its_reason() -> None:
    _assert_app_words(provider._no_server_message(WorkerRole.CHAT, _sentinel()))


def test_a_plan_with_no_engine_keeps_the_remedy_of_the_advice(monkeypatch) -> None:
    monkeypatch.setattr(planning, "_planned_engines", lambda _engines: {})
    monkeypatch.setattr(planning, "install_any_advice", lambda _host: _sentinel())

    with pytest.raises(ProviderError) as raised:
        planning.distinct_engines({})

    _assert_app_words(raised.value)


def test_a_device_read_failure_keeps_the_remedy_of_the_error() -> None:
    engine = SimpleNamespace(name=EngineName.TEI)

    _assert_app_words(planning._engine_read_error(engine, ValueError(_sentinel())))


def test_an_older_engine_keeps_the_remedy_in_each_of_its_sentences() -> None:
    build = llama_build.ServerBuild(
        binary.EngineSource.PATH,
        Path("llama-server"),
        llama_build.BuildState.OLDER,
        "b1",
        "b2",
        _sentinel(),
    )

    _assert_app_words(build.message)
    _assert_app_words(build.failed_load_sentence)


def _index_notice(text: str) -> str:
    return IndexMismatch(
        persisted_model="a",
        persisted_dim=1,
        current_model="b",
        current_dim=1,
        adoptable=True,
        message=text,
    ).message


@pytest.mark.parametrize(
    "notice",
    [
        _index_notice,
        lambda text: SkippedSource(filename="a.pdf", reason=text).reason,
        lambda text: progress.SyncWaitEvent(message=text).message,
        lambda text: progress.EngineLoadEvent(message=text).message,
        lambda text: (
            progress.SetupProgressEvent(component="c", downloaded_bytes=0, detail=text).detail
        ),
        lambda text: progress.SetupDoneEvent(component="c", success=False, error=text).error,
    ],
    ids=["index", "skipped", "sync wait", "engine load", "setup step", "setup end"],
)
def test_a_typed_notice_keeps_the_remedy_of_its_message(notice) -> None:
    _assert_app_words(notice(_sentinel()))


def test_a_route_that_returns_a_remedy_serves_the_shared_text() -> None:
    session_manager.disable()
    test_client = TestClient(create_app(), raise_server_exceptions=False)

    try:
        with mock.patch(
            "lilbee.server.handlers.health",
            new_callable=AsyncMock,
            return_value={"detail": _sentinel()},
        ):
            response = test_client.get("/api/health")
    finally:
        session_manager.cleanup()

    assert response.status_code == 200
    assert response.json() == {"detail": _SENTINEL_SHARED}


@pytest.mark.parametrize("tail", [".", "..", " ", ""])
def test_trimming_a_message_keeps_the_text_of_str_and_the_remedy(tail) -> None:
    for message in ("A. " + _sentinel() + tail, _sentinel() + tail):
        trimmed = message.rstrip(". ")

        assert str(trimmed) == str.rstrip(message, ". ")
        _assert_app_words(trimmed)
    assert str(Worded("..").rstrip(".")) == ""
    assert str(("A." + remedy(Step.SYNC, "..")).rstrip(".")) == "A"


def test_a_remedy_that_ends_with_a_full_stop_is_trimmed_in_both_wordings() -> None:
    message = "A. " + remedy(Step.SYNC, "Run lilbee sync.")

    assert str(message.rstrip(".")) == "A. Run lilbee sync"
    assert "/sync" in msg.in_app(message.rstrip("."))


def test_a_cleaned_value_keeps_the_remedy_of_text_it_does_not_change() -> None:
    _assert_app_words(clean_value(_sentinel()))
    assert clean_value("a\nb") == "a b"


def test_a_chat_model_that_cannot_start_keeps_the_remedy_of_its_reason() -> None:
    reason = _sentinel() + "."

    _assert_app_words(roles.chat_switch_refused_message("a/b", "c/d", reason))
    _assert_app_words(roles.chat_model_kept_message("a/b", "c/d", reason))


def test_a_refused_projector_listing_keeps_the_remedy_of_its_refusal(monkeypatch) -> None:
    def _refuse(*_args: object, **_kwargs: object) -> list[str]:
        raise PermissionError(_sentinel() + ".")

    monkeypatch.setattr(download, "_repo_sibling_files", _refuse)

    with pytest.raises(download.ProjectorListingError) as raised:
        download._resolve_mmproj_filename("a/b", "*mmproj*")

    _assert_app_words(raised.value)


def _refusing_services() -> SimpleNamespace:
    def _refuse(**_kwargs: object) -> None:
        raise ProviderError(_sentinel() + ".")

    return SimpleNamespace(provider=SimpleNamespace(replan_fleet=_refuse))


def test_a_saved_placement_that_cannot_apply_keeps_the_remedy() -> None:
    with pytest.raises(ProviderError) as raised:
        placement._apply_to_running(_refusing_services())

    _assert_app_words(raised.value)


def test_a_saved_engine_choice_that_cannot_apply_keeps_the_remedy(monkeypatch) -> None:
    services = _refusing_services()
    monkeypatch.setattr(engine_service, "peek_services", lambda: services)

    with pytest.raises(engine_service.EngineNotAppliedError) as raised:
        engine_service._apply_to_running()

    _assert_app_words(raised.value)


def test_a_refused_router_install_keeps_the_remedy_of_the_refusal(monkeypatch) -> None:
    def _refuse(*_args: object, **_kwargs: object) -> None:
        raise tool_install.ToolDownloadError(_sentinel())

    monkeypatch.setattr(engine_service, "install_tool", _refuse)

    with pytest.raises(engine_service.EngineRefusedError) as raised:
        engine_service._install_tools("llama.cpp", None, None, None, None)

    _assert_app_words(raised.value)


def test_the_model_dialog_words_why_no_engine_loads_the_model() -> None:
    facts = ModelFacts(ref="a/b", name="b")
    facts.engine_problem = "No engine. " + _sentinel()

    shown = str(engine_section(facts))

    assert "/sync" in shown
    assert "lilbee sync" not in shown


@pytest.mark.parametrize(
    ("role", "to_install", "outdated"),
    [
        (WorkerRole.CHAT, [EngineName.TEI], []),
        (WorkerRole.CHAT, [], [EngineName.LLAMA]),
        (None, [], [EngineName.LLAMA]),
    ],
    ids=["install-a-server", "outdated-for-a-role", "outdated"],
)
def test_no_engine_by_default_keeps_the_remedy_of_its_advice(
    monkeypatch, role, to_install, outdated
) -> None:
    monkeypatch.setattr(engine_choice, "_default", lambda *_args: None)
    monkeypatch.setattr(engine_choice, "_candidates", lambda *_args: [])
    monkeypatch.setattr(engine_choice, "_refused", lambda *_args: [])
    monkeypatch.setattr(engine_choice, "_servers_to_install", lambda *_args: to_install)
    monkeypatch.setattr(engine_choice, "install_advice", lambda _adapter, _host: _sentinel())

    chosen = engine_choice._by_default(ModelFormat.GGUF, lambda: None, {}, role, None, "", outdated)

    _assert_app_words(chosen.notice)


def _damaged_blob(monkeypatch) -> None:
    monkeypatch.setattr(mistral, "snapshot_entry_of_blob", lambda path: path)
    monkeypatch.setattr(mistral, "is_hf_cache_blob", lambda _path: True)


def _reads_as_removing_the_model(error: ProviderError) -> None:
    shown = msg.in_app(str(error))
    assert "lilbee model" in str(error)
    assert "lilbee model" not in shown


def test_a_damaged_model_that_cannot_launch_keeps_the_remedy(monkeypatch) -> None:
    _damaged_blob(monkeypatch)
    spec = SimpleNamespace(role=WorkerRole.CHAT)
    request = SimpleNamespace(binary=Path("m"), target=RoleTarget.CPU, model_path=Path("x"))

    with pytest.raises(ProviderError) as raised:
        mistral.MISTRAL.launch_argv(spec, request)

    _reads_as_removing_the_model(raised.value)


def test_a_damaged_model_that_cannot_split_keeps_the_remedy(monkeypatch) -> None:
    _damaged_blob(monkeypatch)
    monkeypatch.setattr(
        type(mistral.MISTRAL), "pick_build", lambda _self, _host: SimpleNamespace(backend="cuda")
    )

    with pytest.raises(ProviderError) as raised:
        mistral.MISTRAL.check_split(Path("x"), (1, 1))

    _reads_as_removing_the_model(raised.value)


def test_a_count_answer_keeps_the_term_of_the_user() -> None:
    searcher = mock.MagicMock()
    searcher._store.count_term_mentions.return_value = (3, 2)
    question = AggregateQuery(kind=IntentKind.TERM_MENTIONS, term="lilbee sync")
    answer = Searcher._answer_aggregate(searcher, question)
    shown: list[str] = []
    saved: list[str] = []

    ChatScreen._buffer_token(StreamToken(content=answer, is_reasoning=False), [], shown, saved)

    assert "mention 'lilbee sync', across 3 passages" in answer
    assert shown == saved == [answer]


async def test_the_wiki_diff_shows_each_line_as_it_is(tmp_path, monkeypatch) -> None:
    diff = "-Run `lilbee wiki build` nightly.\n+The lilbee status page lists lilbee add-ons."
    draft = drafts_mod.DraftInfo(
        slug="summaries/demo",
        path=tmp_path / "demo.md",
        drift_ratio=0.2,
        faithfulness_score=0.9,
        bad_title=False,
        published_path=None,
        mtime=0.0,
    )
    monkeypatch.setattr("lilbee.cli.tui.screens.wiki_drafts.list_drafts", lambda _root: [draft])
    monkeypatch.setattr("lilbee.cli.tui.screens.wiki_drafts.diff_draft", lambda *_: diff)
    monkeypatch.setattr(
        "lilbee.cli.tui.screens.wiki_drafts.get_services",
        lambda: SimpleNamespace(store=object()),
    )
    app = LilbeeAppHost()
    async with app.run_test(size=(120, 40)) as pilot:
        screen = WikiDraftsScreen()
        await app.push_screen(screen)
        pane = screen.query_one("#wiki-drafts-diff", Static)
        table = screen.query_one("#wiki-drafts-table", DataTable)
        assert await wait_until(pilot, lambda: table.row_count == 1)
        assert await wait_until(pilot, lambda: str(pane.render()) == diff), str(pane.render())

"""A new user reads the next step on the first screen, after `/add`, and from an empty library."""

from __future__ import annotations

from unittest import mock

import pytest
from textual.app import ComposeResult

from conftest import TEST_EMBED_REF, TEST_LOCAL_REF, make_mock_services
from lilbee.app.services import set_services
from lilbee.cli.tui import messages as msg
from lilbee.cli.tui.screens.catalog import CatalogScreen
from lilbee.cli.tui.screens.catalog_utils import TAB_EMBED
from lilbee.cli.tui.screens.chat import ChatScreen, ChatWelcome
from lilbee.cli.tui.task_queue import TaskType
from lilbee.cli.tui.widgets.chat_input import ChatInput
from lilbee.cli.tui.widgets.message import UserMessage
from lilbee.cli.tui.widgets.task_bar import TaskBar
from lilbee.core.config import cfg
from lilbee.core.remedy import Worded
from lilbee.data.ingest.errors import NoEmbeddingModelError
from lilbee.data.ingest.pipeline import _require_embedding_model
from lilbee.retrieval.query.searcher import EMPTY_LIBRARY, Searcher
from tests._async_wait import wait_until
from tests._lilbee_app_test_host import LilbeeAppHost
from tests._toasts import posted_toasts

_PICK = msg.CHAT_STEP_PICK_MODEL
_EMBED = msg.CHAT_STEP_PICK_EMBEDDING
_ADD = msg.CHAT_STEP_ADD_FOLDER
_ASK = msg.CHAT_STEP_ASK


class _ChatHost(LilbeeAppHost):
    def compose(self) -> ComposeResult:
        yield from ()

    def on_mount(self) -> None:
        self.push_screen(ChatScreen())


class _InstalledChatHost(LilbeeAppHost):
    """Chat installed under its name, as the app does, so a view switch comes back to it."""

    def compose(self) -> ComposeResult:
        yield from ()

    def on_mount(self) -> None:
        self.install_screen(ChatScreen(), name="chat")
        self.push_screen("chat")


@pytest.fixture
def services():
    cfg.chat_model = TEST_LOCAL_REF
    cfg.embedding_model = TEST_EMBED_REF
    cfg.lancedb_dir.mkdir(parents=True, exist_ok=True)
    built = make_mock_services()
    set_services(built)
    with (
        mock.patch("lilbee.cli.tui.app.chat_ready", return_value=True),
        mock.patch("lilbee.cli.tui.app.embedding_ready", return_value=True),
        mock.patch("lilbee.cli.tui.screens.chat.ChatScreen._embedding_ready", return_value=True),
    ):
        yield built
    set_services(None)


def _welcome(app: LilbeeAppHost) -> str:
    return str(app.screen.query_one("#chat-welcome", ChatWelcome).render())


def _steps(*steps: str) -> str:
    lines = [f"{number}. {step}" for number, step in enumerate(steps, 1)]
    return "\n".join([msg.CHAT_WELCOME_STEPS_HEADING, *lines])


@pytest.mark.parametrize("size", [(80, 24), (120, 40)])
@pytest.mark.parametrize(
    ("ready", "embedder", "expected"),
    [
        (False, False, _steps(_PICK, _EMBED, _ADD, _ASK)),
        (True, False, _steps(_EMBED, _ADD, _ASK)),
        (False, True, _steps(_PICK, _ADD, _ASK)),
        (True, True, _steps(_ADD, _ASK)),
    ],
)
async def test_the_embedding_step_shows_while_no_embedding_model_is_set(
    services, size: tuple[int, int], ready: bool, embedder: bool, expected: str
) -> None:
    services.store.has_chunks.return_value = False
    app = _ChatHost()
    async with app.run_test(size=size) as pilot:
        await pilot.pause()
        app.chat_is_ready = ready
        app.embedding_is_ready = embedder
        assert await wait_until(pilot, lambda: _welcome(app).endswith(expected)), _welcome(app)
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert _welcome(app).endswith(expected)
        app.embedding_is_ready = True
        assert await wait_until(pilot, lambda: _EMBED not in _welcome(app)), _welcome(app)


async def test_the_embedding_step_follows_the_readiness_answer_of_the_app(services) -> None:
    app = _ChatHost()
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        for ready, shown in ((False, True), (True, False)):
            with mock.patch("lilbee.cli.tui.app.embedding_ready", return_value=ready):
                app.refresh_readiness()
                await wait_until(pilot, lambda shown=shown: (_EMBED in _welcome(app)) is shown)
                assert (_EMBED in _welcome(app)) is shown, _welcome(app)


@pytest.mark.parametrize("size", [(80, 24), (120, 40)])
async def test_the_keys_of_the_embedding_step_lead_from_the_chat_box_to_the_embed_tab(
    services, size: tuple[int, int]
) -> None:
    app = _ChatHost()
    async with app.run_test(size=size) as pilot:
        await pilot.pause()
        app.embedding_is_ready = False
        assert await wait_until(pilot, lambda: _EMBED in _welcome(app)), _welcome(app)
        assert "press Esc, then m, then 3 (Embed)" in _EMBED
        assert isinstance(app.focused, ChatInput)
        await pilot.press("escape", "m")
        assert await wait_until(pilot, lambda: isinstance(app.screen, CatalogScreen))
        await pilot.press("3")
        assert await wait_until(pilot, lambda: app.screen._active_tab_id() == TAB_EMBED)


@pytest.mark.parametrize(
    ("ref", "found", "advice"),
    [
        ("", "None is configured: ", "pull one and set embedding_model."),
        (
            "gone/model",
            "'gone/model' is not available: ",
            "pull it, or add its server again, or set a different embedding_model.",
        ),
    ],
)
async def test_an_add_with_no_embedding_model_says_why_in_the_chat(
    services, tmp_path, ref: str, found: str, advice: str
) -> None:
    cfg.embedding_model = ref
    services.embedder.validate_model.return_value = False
    with pytest.raises(NoEmbeddingModelError) as raised:
        _require_embedding_model()
    reason = "Ingest needs an embedding model. " + found
    assert str(raised.value) == reason + advice

    async def _refused(**_kwargs: object) -> None:
        _require_embedding_model()

    note = tmp_path / "note.md"
    note.write_text("lighthouse", encoding="utf-8")
    app = _ChatHost()
    with mock.patch("lilbee.data.ingest.sync", _refused):
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            await pilot.press(*f"/add {note}", "enter")
            said = reason + "press Esc, then m, then 3 to pick one."
            assert await wait_until(
                pilot, lambda: said in [str(toast.message) for toast in posted_toasts()]
            ), [str(toast.message) for toast in posted_toasts()]
            assert isinstance(app.screen, ChatScreen)
            await app.workers.wait_for_complete()


@pytest.mark.parametrize("ready", [True, False])
async def test_the_task_line_says_escape_first_while_the_chat_box_has_the_focus(
    services, ready: bool
) -> None:
    app = _ChatHost()
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        app.chat_is_ready = ready
        await pilot.pause()
        bar = app.screen.query_one(TaskBar)
        assert isinstance(app.focused, ChatInput)
        assert bar._hint_copy() == msg.TASKBAR_HINT_INPUT
        assert bar._pending_sync_template(1) == msg.TASKBAR_SYNC_PENDING_ONE_INPUT
        assert bar._pending_sync_template(2) == msg.TASKBAR_SYNC_PENDING_PLURAL_INPUT
        await pilot.press("escape")
        assert bar._hint_copy() == msg.TASKBAR_HINT
        assert bar._pending_sync_template(1) == msg.TASKBAR_SYNC_PENDING_ONE
        assert bar._pending_sync_template(2) == msg.TASKBAR_SYNC_PENDING_PLURAL


@pytest.mark.parametrize("size", [(80, 24), (120, 40)])
@pytest.mark.parametrize(
    ("ready", "documents", "expected"),
    [
        (False, False, _steps(_PICK, _ADD, _ASK)),
        (True, False, _steps(_ADD, _ASK)),
        (False, True, _steps(_PICK, _ASK)),
        (True, True, msg.CHAT_WELCOME_HINT),
    ],
)
async def test_the_first_screen_lists_the_open_steps(
    services, size: tuple[int, int], ready: bool, documents: bool, expected: str
) -> None:
    services.store.has_chunks.return_value = documents
    app = _ChatHost()
    async with app.run_test(size=size) as pilot:
        await pilot.pause()
        app.chat_is_ready = ready
        assert await wait_until(pilot, lambda: _welcome(app).endswith(expected)), _welcome(app)
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert _welcome(app).endswith(expected)


async def test_the_keys_of_the_model_step_open_the_catalog(services) -> None:
    app = _ChatHost()
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        app.chat_is_ready = False
        assert await wait_until(pilot, lambda: _PICK in _welcome(app)), _welcome(app)
        assert "press Esc, then m" in _PICK
        assert "Press Esc, then m" in msg.CHAT_INPUT_NO_MODEL
        await pilot.press("escape", "m")
        assert await wait_until(pilot, lambda: isinstance(app.screen, CatalogScreen))


async def test_a_slash_command_runs_with_no_chat_model(services) -> None:
    app = _ChatHost()
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        app.chat_is_ready = False
        assert await wait_until(pilot, lambda: _PICK in _welcome(app)), _welcome(app)
        await pilot.press(*"/add", "enter")
        assert await wait_until(pilot, lambda: msg.CMD_ADD_USAGE in _toasts()), _toasts()


async def test_a_question_with_no_chat_model_keeps_its_draft_and_says_why(services) -> None:
    app = _ChatHost()
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        app.chat_is_ready = False
        assert await wait_until(pilot, lambda: _PICK in _welcome(app)), _welcome(app)
        await pilot.press(*"why", "enter")
        assert await wait_until(pilot, lambda: msg.CHAT_SUBMIT_NO_MODEL in _toasts())
        assert app.screen.query_one("#chat-input", ChatInput).value == "why"
        assert not app.screen.query(UserMessage)


async def test_the_library_is_not_read_once_the_welcome_is_gone(services) -> None:
    app = _ChatHost()
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        await app.workers.wait_for_complete()
        chat = app.screen
        await chat.query_one("#chat-welcome").remove()
        services.store.has_chunks.reset_mock()
        chat._read_library_state()
        await app.workers.wait_for_complete()
        services.store.has_chunks.assert_not_called()


async def test_a_library_read_before_the_services_exist_ends_cleanly(services, monkeypatch) -> None:
    monkeypatch.setattr("lilbee.cli.tui.screens.chat.peek_services", lambda: None)
    app = _ChatHost()
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        app.screen._read_library_state()
        await app.workers.wait_for_complete()
        assert _ADD not in _welcome(app)


def _toasts() -> list[str]:
    return [str(toast.message) for toast in posted_toasts()]


async def test_the_folder_step_shows_once_the_services_are_built(services, monkeypatch) -> None:
    services.store.has_chunks.return_value = False
    monkeypatch.setattr("lilbee.cli.tui.screens.chat.peek_services", lambda: None)
    app = _ChatHost()
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert _ADD not in _welcome(app)
        monkeypatch.undo()
        app.chat_is_ready = False
        assert await wait_until(pilot, lambda: _ADD in _welcome(app)), _welcome(app)


async def test_a_closed_chat_stops_listening_for_the_end_of_work(services) -> None:
    app = _ChatHost()
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        chat = app.screen
        with mock.patch.object(app.task_bar, "unsubscribe_work_end") as unsubscribe:
            await app.pop_screen()
            await pilot.pause()
        unsubscribe.assert_any_call(chat._read_library_state)


async def test_the_folder_step_goes_when_the_add_ends(services) -> None:
    services.store.has_chunks.return_value = False
    app = _ChatHost()
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        app.chat_is_ready = True
        assert await wait_until(pilot, lambda: _ADD in _welcome(app))
        task_id = app.task_bar.add_task("add", TaskType.ADD)
        services.store.has_chunks.return_value = True
        app.task_bar.complete_task(task_id)
        assert await wait_until(pilot, lambda: _ADD not in _welcome(app)), _welcome(app)


async def test_the_folder_step_is_read_again_on_the_way_back_to_chat(services) -> None:
    services.store.has_chunks.return_value = False
    app = _InstalledChatHost()
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        app.chat_is_ready = True
        assert await wait_until(pilot, lambda: _ADD in _welcome(app))
        chat = app.screen
        app.switch_view("Status")
        assert await wait_until(pilot, lambda: app.screen is not chat)
        services.store.has_chunks.return_value = True
        app.switch_view(msg.DEFAULT_VIEW)
        assert await wait_until(pilot, lambda: app.screen is chat)
        assert await wait_until(pilot, lambda: _ADD not in _welcome(app)), _welcome(app)


async def test_add_with_no_path_shows_how_to_use_it(services) -> None:
    app = _ChatHost()
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        screen = app.screen
        assert isinstance(screen, ChatScreen)
        screen._chat_input.value = "/add"
        screen._chat_input.focus()
        await pilot.press("enter")
        usage = msg.CMD_ADD_USAGE
        assert await wait_until(
            pilot, lambda: usage in [str(toast.message) for toast in posted_toasts()]
        )


async def test_the_empty_library_answer_in_the_chat_names_add_and_chat_mode(services) -> None:
    services.store.has_chunks.return_value = False
    searcher = mock.MagicMock()
    searcher.ask_stream = lambda *_a, **_kw: Searcher.ask_stream(_empty_library(), "q")
    app = _ChatHost()
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        services.searcher.ask_stream = searcher.ask_stream
        screen = app.screen
        assert isinstance(screen, ChatScreen)
        screen._chat_input.value = "what is in my documents?"
        screen._chat_input.focus()
        await pilot.press("enter")

        def _answer() -> str:
            shown = screen.query("AssistantMessage *")
            return " ".join(str(widget.render()) for widget in shown)

        assert await wait_until(
            pilot,
            lambda: "/add <folder>" in _answer() and "F3 to switch to Chat mode" in _answer(),
            timeout=10.0,
        ), _answer()


def _empty_library() -> mock.MagicMock:
    """A searcher whose retrieval ends before any model: the library is empty."""
    searcher = mock.MagicMock()
    searcher.search_unavailable.return_value = False
    searcher.skip_retrieval.return_value = False
    searcher.pre_retrieval_answer.return_value = EMPTY_LIBRARY
    return searcher


def test_the_stream_marks_the_empty_library_answer_as_lilbees_own() -> None:
    (token,) = Searcher.ask_stream(_empty_library(), "q")
    assert isinstance(token.content, Worded)
    assert token.content == EMPTY_LIBRARY

"""The Engines tab of the Settings screen: the preferred engine and one row per engine."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

from rich.text import Text
from textual import on, work
from textual.app import ComposeResult
from textual.containers import VerticalScroll
from textual.content import Content
from textual.widgets import Checkbox, DataTable, Select, Static

from lilbee.app import engine_service
from lilbee.app.engine_service import EngineOption, EngineRow, EngineState
from lilbee.cli.tui import messages as msg
from lilbee.cli.tui.engine_commands import (
    ENGINE_SETTING_KEYS,
    EngineCommandResult,
    announce,
    publish_engines_changed,
)
from lilbee.cli.tui.engine_install_flow import confirm_and_install
from lilbee.cli.tui.engine_mark import engine_mark, format_size
from lilbee.cli.tui.mount_guard import GuardedSelect, MountWhenAttached
from lilbee.cli.tui.thread_safe import call_from_thread
from lilbee.cli.tui.widgets.confirm_dialog import ConfirmDialog
from lilbee.config_meta import MODEL_ROLE_FIELDS
from lilbee.core.client_text import full_text
from lilbee.core.config import cfg
from lilbee.core.config.enums import EngineSetting

if TYPE_CHECKING:
    from lilbee.cli.tui.app import LilbeeApp

ENGINES_PANE_ID = "settings-tab-engines"
TABLE_ID = "engines-table"
PREFERRED_ID = "engines-preferred"
CHOOSE_ID = "engines-choose-on-pick"
CHOOSE_KEY = "choose_engine_on_pick"

_COLUMNS = (
    msg.ENGINES_COL_ENGINE,
    msg.ENGINES_COL_VERSION,
    msg.ENGINES_COL_BACKEND,
    msg.ENGINES_COL_SIZE,
    msg.ENGINES_COL_STATE,
    msg.ENGINES_COL_USED_BY,
    msg.ENGINES_COL_ACTION,
)
_STATE_TEXT = {
    EngineState.BUNDLED: msg.ENGINE_STATE_BUNDLED,
    EngineState.INSTALLED: msg.ENGINE_STATE_INSTALLED,
    EngineState.USER_INSTALLED: msg.ENGINE_STATE_INSTALLED,
    EngineState.NOT_INSTALLED: msg.ENGINE_STATE_NOT_INSTALLED,
    EngineState.DIFFERS_FROM_PIN: msg.ENGINE_STATE_DIFFERS_FROM_PIN,
}
_ACTION_TEXT = {
    EngineState.BUNDLED: "",
    EngineState.INSTALLED: msg.ENGINES_ACTION_REMOVE,
    EngineState.USER_INSTALLED: "",
    EngineState.NOT_INSTALLED: msg.ENGINES_ACTION_INSTALL,
    EngineState.DIFFERS_FROM_PIN: msg.ENGINES_ACTION_REMOVE,
}
# The rows of a build on disk: they show its size and offer Remove.
_ON_DISK = frozenset({EngineState.INSTALLED, EngineState.DIFFERS_FROM_PIN})


def _row_key(row: EngineRow) -> str:
    return f"{row.engine}|{row.version}|{row.backend}|{row.state}"


def _size_text(row: EngineRow) -> str:
    """The size of a row: the word bundled, the size on disk or of the download, or a dash."""
    if row.state is EngineState.BUNDLED:
        return msg.ENGINE_STATE_BUNDLED
    size = row.size_bytes if row.state in _ON_DISK else row.download_bytes
    if size is not None:
        return format_size(size)
    return msg.ENGINES_NO_VALUE


def _backend_text(row: EngineRow) -> str:
    """The backend of a row, marked experimental when its cell has a device with no record."""
    if not row.backend:
        return msg.ENGINES_NO_VALUE
    if engine_service.BuildView(row.engine, row.version, row.backend).not_run_on:
        return f"{row.backend} ({msg.ENGINES_EXPERIMENTAL})"
    return row.backend


def _action_text(row: EngineRow) -> str:
    """The action of a row."""
    return _ACTION_TEXT[row.state]


def _build_label(row: EngineRow) -> str:
    return engine_service.BuildView(row.engine, row.version, row.backend).label


class EnginesPane(MountWhenAttached, VerticalScroll):
    """The preferred engine, and a table of the engines with an Install or Remove action."""

    app: LilbeeApp  # type: ignore[assignment]

    def __init__(self, *, id: str | None = None) -> None:
        super().__init__(id=id)
        self._rows: dict[str, EngineRow] = {}

    def compose(self) -> ComposeResult:
        yield Static(msg.ENGINES_PREFERRED_LABEL, id="engines-preferred-label", markup=False)
        # The stored value is the one option until the engine list is read.
        stored = cfg.preferred_engine.value
        yield GuardedSelect([(stored, stored)], value=stored, allow_blank=False, id=PREFERRED_ID)
        yield Checkbox(
            msg.ENGINES_CHOOSE_ON_PICK_LABEL, value=cfg.choose_engine_on_pick, id=CHOOSE_ID
        )
        yield Static(msg.ENGINES_TABLE_TITLE, id="engines-title", markup=False)
        table: DataTable[Text] = DataTable(id=TABLE_ID, cursor_type="row")
        table.add_columns(*_COLUMNS)
        yield table
        yield Static(msg.ENGINES_HINT, id="engines-hint", markup=False)

    def on_mount(self) -> None:
        self.app.settings_changed_signal.subscribe(self, self._on_settings_changed)
        self.reload()

    def _on_settings_changed(self, payload: tuple[str, object]) -> None:
        # The table names the roles each engine serves, so a model change moves them too.
        if payload[0] in ENGINE_SETTING_KEYS | MODEL_ROLE_FIELDS:
            self.reload()

    @work(exclusive=True, group="engines-load")
    async def reload(self) -> None:
        """Read the engine rows off the event loop, then show them.

        A newer reload cancels this task at the await, so an older read is never shown.
        """
        try:
            rows, offered, notes = await asyncio.to_thread(self._read_engines)
        except OSError as exc:
            self.app.notify(msg.ENGINES_LOAD_FAILED.format(error=exc), severity="error")
            return
        # Textual removes the children first and cancels this task only after that.
        if self._stays():
            self._show(rows, offered, notes)

    def _read_engines(self) -> tuple[list[EngineRow], list[str], list[str]]:
        """The engine rows, the offered engines and the notes. Blocking."""
        listed = engine_service.engine_list()
        rows = engine_service.engine_rows(listed=listed)
        offered = [str(name) for name in engine_service.offered_engines()]
        notes = [str(error) for error in listed.damaged]
        build = listed.server_build
        if build is not None and build.message:
            notes.append(build.message)
        if listed.notice:
            notes.append(full_text(listed.notice))
        return rows, offered, notes

    def _show(self, rows: list[EngineRow], offered: list[str], notes: list[str]) -> None:
        self.query_one("#engines-hint", Static).update("\n".join([*notes, msg.ENGINES_HINT]))
        self._rows = {_row_key(row): row for row in rows}
        table = self.query_one(f"#{TABLE_ID}", DataTable)
        table.clear()
        for row in rows:
            table.add_row(*self._cells(row), key=_row_key(row))
        self._show_preferred(offered)
        self._show_choose()

    def _cells(self, row: EngineRow) -> list[Text]:
        used = msg.ENGINES_USED_BY.format(roles=", ".join(row.roles)) if row.roles else ""
        return [
            self._styled(engine_mark(row.engine)),
            Text(row.version or msg.ENGINES_NO_VALUE),
            Text(_backend_text(row)),
            Text(_size_text(row)),
            Text(_STATE_TEXT[row.state]),
            Text(used),
            Text(_action_text(row)),
        ]

    def _styled(self, content: Content) -> Text:
        """A table cell cannot resolve a theme variable, so resolve the mark color here."""
        text = Text()
        for part, style in content.render(end=""):
            text.append(part, style.rich_style)
        return text

    def _show_preferred(self, offered: list[str]) -> None:
        """Offer ``auto`` and each engine the service offers, as the preference check does."""
        current = cfg.preferred_engine.value
        names = [EngineSetting.AUTO.value, *offered]
        if current not in names:
            names.append(current)
        select = self.query_one(f"#{PREFERRED_ID}", Select)
        with self.prevent(Select.Changed):
            select.set_options((name, name) for name in names)
            select.value = current

    def _show_choose(self) -> None:
        """Show the stored value of the setting without saving it again."""
        box = self.query_one(f"#{CHOOSE_ID}", Checkbox)
        with self.prevent(Checkbox.Changed):
            box.value = cfg.choose_engine_on_pick

    @on(Checkbox.Changed, f"#{CHOOSE_ID}")
    def _on_choose_changed(self, event: Checkbox.Changed) -> None:
        """Save the setting; a refused write puts the box back to the stored value."""
        event.stop()
        if not self.app.set_setting(CHOOSE_KEY, event.value, ask_rebuild=False):
            self._show_choose()

    @on(Select.Changed, f"#{PREFERRED_ID}")
    def _on_preferred_changed(self, event: Select.Changed) -> None:
        event.stop()
        name = str(event.value)
        if name != cfg.preferred_engine.value:
            self._prefer(name)

    @work(thread=True, group="engines-prefer")
    def _prefer(self, name: str, confirmed: bool = False) -> None:
        """Store the preference off the UI thread; ask first when it can orphan the vectors."""
        try:
            engine_service.prefer(name, confirmed)
        except engine_service.EmbedConfirmRequiredError as exc:
            call_from_thread(self, self._confirm_prefer, name, exc)
            return
        except engine_service.WRITE_FAILURES as exc:
            call_from_thread(self, self._finish, EngineCommandResult(False, str(exc)))
            return
        text = msg.ENGINE_PREFER_DONE.format(engine=name)
        done = EngineCommandResult(True, text, engine_service.PREFERRED_KEY)
        call_from_thread(self, self._finish, done)

    def _finish(self, result: EngineCommandResult) -> None:
        announce(self.app, result)
        self.reload()

    def _confirm_prefer(self, name: str, asked: engine_service.EmbedConfirmRequiredError) -> None:
        dialog = ConfirmDialog(
            msg.ENGINE_EMBED_CONFIRM_TITLE,
            msg.ENGINE_EMBED_CONFIRM_MESSAGE.format(
                library=asked.library, documents=asked.documents
            ),
        )

        def answered(yes: bool | None) -> None:
            if yes:
                self._prefer(name, True)
            else:
                self._finish(EngineCommandResult(False, msg.ENGINE_EMBED_CANCELLED))

        self.app.push_screen(dialog, answered)

    @on(DataTable.RowSelected, f"#{TABLE_ID}")
    def _on_row_selected(self, event: DataTable.RowSelected) -> None:
        event.stop()
        row = self._rows[str(event.row_key.value)]
        if row.state is EngineState.NOT_INSTALLED:
            option = EngineOption(
                row.engine,
                installed=False,
                backend=row.backend,
                download_bytes=row.download_bytes,
            )
            confirm_and_install(self.app, option, self.reload, use_for_model=False)
        elif row.state in _ON_DISK:
            self._ask_remove(row)

    def _ask_remove(self, row: EngineRow) -> None:
        """Ask before the removal; when a role uses the engine, name the roles."""
        build = _build_label(row)
        title = msg.ENGINE_REMOVE_TITLE.format(build=build)

        def answered(yes: bool | None) -> None:
            if yes:
                self._remove(row)

        if row.roles:
            text = msg.ENGINE_REMOVE_IN_USE_MESSAGE.format(build=build, roles=", ".join(row.roles))
        else:
            text = msg.ENGINE_REMOVE_MESSAGE.format(build=build)
        self.app.push_screen(ConfirmDialog(title, text), answered)

    def _confirm_remove(
        self, row: EngineRow, asked: engine_service.EmbedConfirmRequiredError
    ) -> None:
        dialog = ConfirmDialog(
            msg.ENGINE_EMBED_CONFIRM_TITLE,
            msg.ENGINE_REMOVE_EMBED_MESSAGE.format(
                build=_build_label(row), library=asked.library, documents=asked.documents
            ),
        )

        def answered(yes: bool | None) -> None:
            if yes:
                self._remove(row, True)
            else:
                self._finish(EngineCommandResult(False, msg.ENGINE_EMBED_CANCELLED))

        self.app.push_screen(dialog, answered)

    @work(thread=True, group="engines-remove")
    def _remove(self, row: EngineRow, confirmed: bool = False) -> None:
        """Remove the build off the UI thread; ask first when it changes the embedding engine."""
        try:
            label = engine_service.remove_build(
                row.engine, row.version, row.backend, confirmed=confirmed
            )
        except engine_service.EmbedConfirmRequiredError as exc:
            call_from_thread(self, self._confirm_remove, row, exc)
            return
        except engine_service.EngineRefusedError as exc:
            call_from_thread(self.app, self.app.notify, str(exc), severity="error")
            return
        call_from_thread(self.app, self.app.notify, engine_service.REMOVE_DONE.format(build=label))
        call_from_thread(self.app, publish_engines_changed, self.app)
        call_from_thread(self, self.reload)

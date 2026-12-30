"""Settings screen. Grouped, type-aware configuration editor."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar

from textual import on, work
from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Container, Horizontal, VerticalGroup, VerticalScroll
from textual.message import Message
from textual.screen import Screen
from textual.widget import AwaitMount, Widget
from textual.widgets import (
    Button,
    Checkbox,
    Collapsible,
    DataTable,
    Input,
    Select,
    Static,
    TabbedContent,
    TabPane,
    TextArea,
)

from lilbee.app.settings import (
    OCR_SETTING_KEYS,
    chunk_limit_loosened,
    list_setting_value,
    reindex_values,
    reindex_values_differ,
    setting_sources,
)
from lilbee.app.settings_map import SETTINGS_MAP, SettingDef, SettingGroup
from lilbee.app.status import held_out_sources
from lilbee.cli.tui import messages as msg
from lilbee.cli.tui.browse_bindings import BROWSE_LIST_BINDINGS, browse_back_bindings
from lilbee.cli.tui.mount_guard import MountWhenAttached
from lilbee.cli.tui.screens.profile_tab import ProfileSnapshot, ProfileTab, load_snapshot
from lilbee.cli.tui.screens.settings_engines import ENGINES_PANE_ID, EnginesPane
from lilbee.cli.tui.screens.settings_engines import TABLE_ID as ENGINES_TABLE_ID
from lilbee.cli.tui.screens.settings_presets import PRESETS_PANE_ID, PresetsPane
from lilbee.cli.tui.screens.settings_widgets import (
    ADVANCED_COLLAPSIBLE_CLASS,
    ADVANCED_COLLAPSIBLE_ID_PREFIX,
    API_KEYS_GROUP,
    API_KEYS_WARNING_CLASS,
    EDITOR_ID_PREFIX,
    EDITOR_KINDS,
    GATED_ROWS,
    LIST_ERROR_ID_PREFIX,
    LIST_ERROR_VISIBLE_CLASS,
    LIST_RESTORE_PREFIX,
    MODEL_PICKER_BUTTON_PREFIX,
    RESET_BUTTON_ID_PREFIX,
    RESET_BUTTON_LABEL,
    ROW_ID_PREFIX,
    SettingEditor,
    SettingRow,
    active_profile_name,
    advanced_title,
    config_toml_path,
    displayed_text,
    editor_choices,
    effective_value,
    group_settings,
    help_content,
    list_editor_text,
    make_editor,
    model_field_to_picker_scope,
    model_picker_label,
    picker_scope_to_task,
    row_visible,
    select_shown_value,
    set_widget_value,
    title_content,
)
from lilbee.cli.tui.widgets.list_text_area import ListTextArea
from lilbee.cli.tui.widgets.model_pick import STORE_ERRORS, apply_model_pick
from lilbee.cli.tui.widgets.profile_line import ProfileLine, ProfileLinePill
from lilbee.core.config import cfg
from lilbee.core.config.enums import SettingSource

if TYPE_CHECKING:
    from lilbee.cli.tui.app import LilbeeApp
    from lilbee.cli.tui.screens.model_picker import PickerScope
    from lilbee.cli.tui.widgets.model_bar import ModelOption

log = logging.getLogger(__name__)

PROFILE_PANE_ID = "settings-tab-profile"


@dataclass(frozen=True)
class _PaneGroup:
    """One settings tab: pane id, group label, ordered settings."""

    pane_id: str
    group_name: SettingGroup
    items: list[tuple[str, SettingDef]]


class _LazyGroupBody(VerticalScroll, can_focus=False):
    """Pane-body that mounts rows on first activation; scrolls when taller than viewport."""

    class Filled(Message):
        """Every row of *body*, with the widgets inside it, has mounted."""

        def __init__(self, body: _LazyGroupBody) -> None:
            super().__init__()
            self.body = body

    def __init__(self, *, id: str | None = None, keys: Iterable[str] = ()) -> None:
        super().__init__(id=id)
        self.keys = frozenset(keys)
        self.populated = False
        self.filled = False
        # Keys that changed while the rows mounted.
        self.stale_keys: set[str] = set()

    def populate(self, build: Callable[[], list[Widget]]) -> None:
        """Build and mount this pane's row widgets exactly once."""
        if not self.populated:
            self.populated = True
            self._report_filled(self.mount_all(build()))

    @work
    async def _report_filled(self, fill: AwaitMount) -> None:
        await fill
        self.filled = True
        self.post_message(self.Filled(self))


class SettingsScreen(MountWhenAttached, Screen[None]):
    """Interactive settings viewer with grouped, type-aware editors."""

    app: LilbeeApp  # type: ignore[assignment]

    CSS_PATH = "settings.tcss"
    # Target the TabbedContent's inner Tabs strip rather than the outer
    # #settings-scroll Container -- Container can't accept focus, so on
    # mount focus would otherwise stay at None and downstream Tab-cycling
    # has nowhere to start. The Tabs widget is the canonical entry point.
    AUTO_FOCUS = "#settings-tabs Tabs"
    HELP = (
        "Browse and edit configuration.\n\n"
        "Tab / Shift+Tab move between fields, > and < jump between groups, "
        "j / k scroll and g / G jump to the top / bottom, "
        "Ctrl+R resets the focused field and Ctrl+Shift+R resets every "
        "setting, and q or Escape goes back. In a value field the keys type, "
        "so press Escape to leave the field first; then > and < work again."
    )

    # < and > are one action in two directions, so a single "Tabs" label still
    # says what both keys do. Keys that do different things get their own cell
    # or move to the help panel.
    _TAB_GROUP = Binding.Group("Tabs", compact=True)

    BINDINGS: ClassVar[list[BindingType]] = [
        # In a value field Escape leaves the field; check_action keeps Back off then, so the
        # second Escape, from the row, goes back. Priority, so the app's priority Escape
        # does not take the footer cell; that one skips when no help panel is open.
        Binding("escape", "leave_field", msg.SETTINGS_LEAVE_FIELD, show=True, priority=True),
        *browse_back_bindings(),
        # Tab cycles editors inside the active pane and rolls over to the
        # next group tab when you Tab past the last editor (and the
        # previous group tab on shift+Tab past the first editor). Use
        # > / < to jump straight to the next / previous group tab.
        Binding("tab", "next_field_or_pane", "Next field", show=False),
        Binding("shift+tab", "prev_field_or_pane", "Prev field", show=False),
        # Direct tab cycling, mirrored from CatalogScreen. priority=True so the keys win
        # over the screen's other bindings; a focused text field still keeps its characters.
        Binding(
            "less_than_sign",
            "cycle_pane(-1)",
            "Prev tab",
            show=True,
            priority=True,
            group=_TAB_GROUP,
        ),
        Binding(
            "greater_than_sign",
            "cycle_pane(1)",
            "Next tab",
            show=True,
            priority=True,
            group=_TAB_GROUP,
        ),
        # Resetting the focused setting is what this screen is for, so it keeps
        # a cell. Reset-all is a rarer, wider-reaching action and lives in help;
        # the two are different actions, so they must not share one label.
        Binding("ctrl+r", "reset_focused", "Reset", show=True),
        Binding("ctrl+shift+r", "reset_all", "Reset all", show=False),
        *BROWSE_LIST_BINDINGS,
    ]

    def __init__(self) -> None:
        super().__init__()
        # Group definitions by pane id; a pane fills on first activation.
        self._pane_groups: dict[str, _PaneGroup] = {}
        self._pane_ids: list[str] = [PROFILE_PANE_ID]
        self._eagerly_populate = PROFILE_PANE_ID
        # What each editor showed when last built or refreshed; a save acts on a change from it.
        self._mount_display: dict[str, str] = {}
        # Keys whose field lost focus and whose save on blur has not run yet.
        self._saves_pending: set[str] = set()
        self._stale_source_keys: set[str] = set()
        # The index-changing values in force when the user came in; None while away.
        self._index_values: dict[str, Any] | None = None

    def compose(self) -> ComposeResult:
        from lilbee.cli.tui.widgets.bottom_bars import BottomBars
        from lilbee.cli.tui.widgets.stable_footer import StableFooter
        from lilbee.cli.tui.widgets.status_bar import ViewTabs
        from lilbee.cli.tui.widgets.task_bar import TaskBar
        from lilbee.cli.tui.widgets.top_bars import TopBars

        with TopBars():
            yield ViewTabs()
        yield ProfileLine(id="profile-line")
        # A Container, not a VerticalScroll: each tab body scrolls, and nested scrollables tear.
        with Container(id="settings-scroll"), TabbedContent(id="settings-tabs"):
            yield TabPane(
                msg.PROFILE_TAB_LABEL,
                _LazyGroupBody(id=f"{PROFILE_PANE_ID}-body"),
                id=PROFILE_PANE_ID,
            )
            yield from self._compose_group_tabs()
        with BottomBars():
            yield TaskBar()
            yield StableFooter()

    def _compose_group_tabs(self) -> ComposeResult:
        """Yield one TabPane per setting group, Engines after Models, then Presets."""
        for group_name, items in group_settings().items():
            pane_id = f"settings-tab-{group_name.lower().replace('-', '_')}"
            self._pane_groups[pane_id] = _PaneGroup(
                pane_id=pane_id, group_name=group_name, items=items
            )
            self._pane_ids.append(pane_id)
            yield TabPane(
                group_name,
                _LazyGroupBody(id=f"{pane_id}-body", keys=(key for key, _ in items)),
                id=pane_id,
            )
            if group_name == SettingGroup.MODELS:
                self._pane_ids.append(ENGINES_PANE_ID)
                yield TabPane(
                    msg.SETTINGS_ENGINES_TAB,
                    EnginesPane(id=f"{ENGINES_PANE_ID}-body"),
                    id=ENGINES_PANE_ID,
                )
        self._pane_ids.append(PRESETS_PANE_ID)
        yield TabPane(
            msg.SETTINGS_PRESETS_TAB,
            PresetsPane(id=f"{PRESETS_PANE_ID}-body"),
            id=PRESETS_PANE_ID,
        )

    def on_mount(self) -> None:
        """Defer first-pane content mount until after the screen has painted.

        ``_populate_pane`` calls ``mount_all`` for ~25 editor widgets which
        triggers a full Textual layout pass; running it inside ``on_mount``
        adds that pass to the screen-switch latency budget. ``call_after_refresh``
        moves it to the next event-loop tick so the user sees the empty pane
        skeleton immediately and the rows hydrate one frame later.
        """
        self.app.settings_changed_signal.subscribe(self, self._on_setting_changed)
        # The first pane is the one TabbedContent activates by default; populate
        # it eagerly so Settings shows content on first paint.
        self.call_after_refresh(self._populate_pane, self._eagerly_populate)

    def on_screen_resume(self) -> None:
        """Take setting changes and rescan the profiles: another shell may have changed both.

        The first resume only opens the screen: the Profile tab loads its own state on mount.
        """
        file_changed = self.app.adopt_external_settings()
        if file_changed or self._pane_is_populated(PROFILE_PANE_ID):
            self.reload_profile()
        # A dialog closing resumes the screen too; only a visit takes the values.
        if self._index_values is None:
            self.take_index_values()

    def on_screen_suspend(self) -> None:
        """Offer one rebuild for the edits of this visit once another view replaces the screen.

        A dialog on top suspends the screen too, but leaves it on the stack.
        """
        if self not in self.app.screen_stack and (message := self.leave()):
            self.app.offer_rebuild(message)

    def take_index_values(self, keys: Iterable[str] | None = None) -> None:
        """Count the values in force of *keys*, or of all when None, as the ones the index holds.

        Leaving asks about the values changed after this. Only a visit in progress moves for *keys*.
        """
        values = reindex_values()
        if keys is None:
            self._index_values = values
        elif self._index_values is not None:
            self._index_values.update({key: values[key] for key in keys if key in values})

    def leave(self) -> str | None:
        """End the visit; the rebuild question its edits leave, or None when they leave none.

        A rebuild is owed when the index was built with other values, or when a looser
        chunk limit now admits files it held out: a rebuild retries those files.
        """
        before, self._index_values = self._index_values, None
        if before is None:
            return None
        retry = chunk_limit_loosened(before) and held_out_sources()[1] > 0
        return msg.settings_rebuild_text(reindex_values_differ(before), retry)

    def _on_setting_changed(self, change: tuple[str, object]) -> None:
        """Queue the changed key's source pill and editor, and the profile state, for a refresh."""
        key, _value = change
        if not self._stale_source_keys:
            self.call_after_refresh(self._refresh_changed_rows)
        self._stale_source_keys.add(key)

    def _refresh_changed_rows(self) -> None:
        """Repaint each queued row's title and editor in the tabs that are filled.

        A tab that still fills keeps its keys until it reports that it is filled.
        """
        keys, self._stale_source_keys = self._stale_source_keys, set()
        rows = self._take_filled_rows(keys)
        sources = setting_sources()
        profile_name = active_profile_name()
        sections: dict[str, Collapsible] = {}
        for key in keys:
            row = rows.get(f"{ROW_ID_PREFIX}{key}")
            if row is None:
                continue
            for ancestor in row.ancestors:
                if isinstance(ancestor, Collapsible) and ancestor.has_class(
                    ADVANCED_COLLAPSIBLE_CLASS
                ):
                    sections[ancestor.id or ""] = ancestor
            for title in row.query_children(".setting-title").results(Static):
                title.update(title_content(key, SETTINGS_MAP[key], sources[key], profile_name))
            self._sync_editor(row, key)
        for section in sections.values():
            pane_id = (section.id or "").removeprefix(ADVANCED_COLLAPSIBLE_ID_PREFIX)
            advanced = [k for k, defn in self._pane_groups[pane_id].items if defn.advanced]
            section.title = advanced_title(advanced, sources)
        if self._is_visible():
            self.reload_profile()

    def _take_filled_rows(self, keys: set[str]) -> dict[str | None, Widget]:
        """The rows of the filled tabs. A tab that still fills keeps its *keys* for later."""
        rows: dict[str | None, Widget] = {}
        for body in self.query(_LazyGroupBody):
            if body.filled:
                rows.update({row.id: row for row in body.query(".setting-row")})
            elif body.populated:
                body.stale_keys |= keys & body.keys
        return rows

    @on(_LazyGroupBody.Filled)
    def _on_body_filled(self, event: _LazyGroupBody.Filled) -> None:
        """Repaint the rows that changed while the tab filled."""
        if event.body.stale_keys:
            self._stale_source_keys |= event.body.stale_keys
            self._refresh_changed_rows()

    def _is_visible(self) -> bool:
        """Whether the user sees this screen: it is on top, or the top screen is see-through."""
        top = self.app.screen
        return top is self or top.styles.background.a < 1

    def _sync_editor(self, row: Widget, key: str) -> None:
        """Show cfg's value in the editor in *row*, unless the user is typing in it.

        A field whose save on blur has not run yet keeps its text too: that save
        must find what the user typed, not cfg's value.
        """
        if key in model_field_to_picker_scope():
            for button in row.query(f"#{MODEL_PICKER_BUTTON_PREFIX}{key}").results(Button):
                button.label = model_picker_label(key)
            return
        editor = row.query(f"#{EDITOR_ID_PREFIX}{key}")
        if editor and not editor.first().has_focus_within and key not in self._saves_pending:
            self._show_editor_value(key, editor.first(), getattr(cfg, key))

    def watch_focused(self, old: Widget | None, _new: Widget | None) -> None:
        """Mark the field focus just left as waiting for its save on blur.

        Focus moves at once, but the save runs later from the field's Blurred message.
        Every Input and ListTextArea named after a setting is a field that saves on blur.
        """
        name = old.name if isinstance(old, Input | ListTextArea) else None
        if name is not None and name in SETTINGS_MAP:
            self._saves_pending.add(name)

    @work(exclusive=True, group="profile-load", exit_on_error=False)
    async def reload_profile(self) -> None:
        """Load the profile state off the loop, then show it on the line and the Profile tab.

        Only the read runs on a thread. A newer load cancels this task at the await,
        and a cancelled thread worker would still deliver its old snapshot. A quit
        during the read leaves the screen detached, so nothing is shown then.
        """
        try:
            result: ProfileSnapshot | OSError = await asyncio.to_thread(load_snapshot)
        except OSError as exc:
            result = exc
        if not self.is_attached:
            return
        if isinstance(result, OSError):
            self._show_profile_failure(str(result))
        else:
            self._show_profile(result)

    def _mounted_profile_tabs(self) -> list[ProfileTab]:
        """The tabs that can take a snapshot: filling one before it mounts raises.

        Textual marks a tab mounted even when the exiting app skipped its children, so it must
        also be attached: a detached tab has nothing to query.
        """
        return [tab for tab in self.query(ProfileTab) if tab.is_mounted and tab.is_attached]

    def _show_profile_failure(self, reason: str) -> None:
        for tab in self._mounted_profile_tabs():
            tab.show_failure(reason)

    def _show_profile(self, snapshot: ProfileSnapshot) -> None:
        self.query_one(ProfileLine).show(snapshot)
        for tab in self._mounted_profile_tabs():
            tab.show(snapshot)

    @on(ProfileTab.Stale)
    def _on_profile_stale(self) -> None:
        self.reload_profile()

    @on(ProfileLinePill.Jump)
    def _on_profile_jump(self) -> None:
        self.show_profile_tab()

    def request_profile_tab(self) -> None:
        """Show the Profile tab after the next refresh, also when asked before the screen mounts.

        The screen's queue holds the call until Compose and Mount have run.
        """
        self.call_after_refresh(self._show_requested_tab, self.show_profile_tab)

    def request_engines_tab(self) -> None:
        """Show the Engines tab after the next refresh, also when asked before the screen mounts."""
        self.call_after_refresh(self._show_requested_tab, self.show_engines_tab)

    def _show_requested_tab(self, show: Callable[[], None]) -> None:
        # A quit after the request leaves the screen running but detached.
        if self.is_attached:
            show()

    def show_engines_tab(self) -> None:
        """Activate the Engines tab and put focus on its table."""
        self.query_one("#settings-tabs", TabbedContent).active = ENGINES_PANE_ID
        self.call_after_refresh(self._focus_engines_table)

    def _focus_engines_table(self) -> None:
        for table in self.query(f"#{ENGINES_TABLE_ID}").results(DataTable):
            if table.is_attached:
                table.focus()

    def show_profile_tab(self) -> None:
        """Activate the Profile tab and put focus on its dropdown."""
        self.query_one("#settings-tabs", TabbedContent).active = PROFILE_PANE_ID
        self._populate_pane(PROFILE_PANE_ID)
        self.call_after_refresh(self._focus_profile_select)

    def _focus_profile_select(self) -> None:
        # Focus can land before the tab's own Mount settles, so it needs attached, not mounted.
        for tab in self.query(ProfileTab):
            if tab.is_attached:
                tab.focus_select()

    @on(TabbedContent.TabActivated)
    def _on_tab_activated(self, event: TabbedContent.TabActivated) -> None:
        """Populate the activated pane's body on first activation, and take outside changes.

        A config.toml change another process wrote reloads the profile line on any tab.
        """
        pane = event.pane
        if pane is None or pane.id is None:
            return
        file_changed = self.app.adopt_external_settings()
        revisit = pane.id == PROFILE_PANE_ID and self._pane_is_populated(pane.id)
        self._populate_pane(pane.id)
        if revisit or file_changed:
            self.reload_profile()

    def _pane_is_populated(self, pane_id: str) -> bool:
        """Whether *pane_id*'s body already built its rows; a new body loads its own state."""
        return any(
            body.populated for body in self.query(f"#{pane_id}-body").results(_LazyGroupBody)
        )

    def _populate_pane(self, pane_id: str) -> None:
        """Populate a pane's body if known and the body widget is mounted."""
        build = self._pane_builder(pane_id)
        if build is None:
            return
        try:
            body = self.query_one(f"#{pane_id}-body", _LazyGroupBody)
        except Exception:
            log.debug("pane body %s not yet mounted", pane_id, exc_info=True)
            return
        body.populate(build)

    def _pane_builder(self, pane_id: str) -> Callable[[], list[Widget]] | None:
        """The function that builds *pane_id*'s body widgets, or None for an unknown pane."""
        if pane_id == PROFILE_PANE_ID:
            return lambda: [ProfileTab()]
        group = self._pane_groups.get(pane_id)
        return None if group is None else lambda: self._build_pane_widgets(group)

    def _build_pane_widgets(self, group: _PaneGroup) -> list[Widget]:
        """Return the body widgets for one settings tab.

        Advanced settings are folded into one collapsed section at the
        bottom, after every regular row.
        """
        widgets: list[Widget] = []
        if group.group_name == API_KEYS_GROUP:
            widgets.append(
                Static(
                    msg.SETTINGS_API_KEYS_WARNING.format(path=config_toml_path()),
                    classes=API_KEYS_WARNING_CLASS,
                )
            )
        sources = setting_sources()
        profile_name = active_profile_name()
        basic = [(key, defn) for key, defn in group.items if not defn.advanced]
        advanced = [(key, defn) for key, defn in group.items if defn.advanced]
        for key, defn in basic:
            widgets.append(self._build_setting_row(key, defn, sources[key], profile_name))
        if advanced:
            rows = [
                self._build_setting_row(key, defn, sources[key], profile_name)
                for key, defn in advanced
            ]
            widgets.append(
                self._build_advanced_section(group.pane_id, [k for k, _ in advanced], rows, sources)
            )
        return widgets

    def _build_advanced_section(
        self,
        pane_id: str,
        keys: list[str],
        rows: list[VerticalGroup],
        sources: Mapping[str, SettingSource],
    ) -> Collapsible:
        """One collapsed section holding every advanced row for a tab."""
        title = advanced_title(keys, sources)
        return Collapsible(
            *rows,
            title=title,
            collapsed=True,
            id=f"{ADVANCED_COLLAPSIBLE_ID_PREFIX}{pane_id}",
            classes=ADVANCED_COLLAPSIBLE_CLASS,
        )

    def _build_setting_row(
        self, key: str, defn: SettingDef, source: SettingSource, profile_name: str | None
    ) -> VerticalGroup:
        """Construct one setting row with its title, help, editor, and reset."""
        title = Static(title_content(key, defn, source, profile_name), classes="setting-title")
        help_widget = Static(help_content(key, defn), classes="setting-help")
        children: list[Widget] = [title, help_widget]
        if key in model_field_to_picker_scope():
            children.append(self._build_model_picker_row(key))
        elif defn.writable:
            editor = make_editor(key, defn)
            self._mount_display[key] = self._mount_baseline(key, defn, editor)
            editor_row = Horizontal(
                editor,
                Button(
                    RESET_BUTTON_LABEL,
                    id=f"{RESET_BUTTON_ID_PREFIX}{key}",
                    classes="setting-reset-button",
                    tooltip=msg.SETTINGS_RESET_TO_DEFAULT_TOOLTIP,
                ),
                classes="setting-editor-row",
            )
            children.append(editor_row)
        row = SettingRow(
            *children,
            classes="setting-row",
            id=f"{ROW_ID_PREFIX}{key}",
        )
        row.display = row_visible(key)
        return row

    @staticmethod
    def _mount_baseline(key: str, defn: SettingDef, editor: Collapsible | SettingEditor) -> str:
        """The text a freshly built editor will show once mounted."""
        # A list setting's editor is a Collapsible that holds the text area.
        if isinstance(editor, Collapsible):
            return list_editor_text(key)
        if editor_choices(defn):
            return select_shown_value(defn, effective_value(key))
        return displayed_text(editor)

    def _build_model_picker_row(self, key: str) -> Horizontal:
        """A button-style row that opens the same ModelPickerModal as the chat bar."""
        return Horizontal(
            Button(
                model_picker_label(key),
                id=f"{MODEL_PICKER_BUTTON_PREFIX}{key}",
                classes="setting-model-picker-button",
            ),
            classes="setting-editor-row",
        )

    @on(Input.Submitted, ".setting-editor")
    @on(Input.Blurred, ".setting-editor")
    def _on_input_save(self, event: Input.Submitted | Input.Blurred) -> None:
        """Save string/number input on submit or blur, but only if it changed."""
        name = event.input.name
        if name is None:
            return
        self._saves_pending.discard(name)
        defn = SETTINGS_MAP.get(name)
        if defn is None:
            return
        raw = event.value.strip()
        # The untrimmed text too: a stored value with outer spaces is not an edit.
        if self._mount_display.get(name) in (event.value, raw):
            return
        if self._persist_value(name, defn, raw):
            self._mount_display[name] = raw

    @on(ListTextArea.Blurred, ".setting-multiline-editor")
    def _on_multiline_save(self, event: ListTextArea.Blurred) -> None:
        """Save multi-line string settings (system prompts) on blur, but only if changed."""
        ta = event.control
        name = ta.name
        if name is None:
            return
        self._saves_pending.discard(name)
        defn = SETTINGS_MAP.get(name)
        if defn is None:
            return
        raw = ta.text
        if self._mount_display.get(name) == raw:
            return
        if self._persist_value(name, defn, raw):
            self._mount_display[name] = raw

    @on(Checkbox.Changed, ".setting-editor")
    def _on_checkbox_save(self, event: Checkbox.Changed) -> None:
        """Save boolean on toggle, but only if it still differs from the last saved value."""
        name = event.checkbox.name
        if name is None:
            return
        defn = SETTINGS_MAP.get(name)
        if defn is None:
            return
        value = str(event.checkbox.value)
        if self._mount_display.get(name) == value:
            return
        if self._persist_value(name, defn, value):
            self._mount_display[name] = value

    @on(Select.Changed, ".setting-editor")
    def _on_select_save(self, event: Select.Changed) -> None:
        """Save select choice on change, but only if it differs from the mount baseline."""
        name = event.select.name
        if name is None:
            return
        defn = SETTINGS_MAP.get(name)
        if defn is None:
            return
        value = str(event.value) if event.value is not Select.NULL else ""
        if self._mount_display.get(name) == value:
            return
        if self._persist_value(name, defn, value):
            self._mount_display[name] = value

    def _persist_value(self, key: str, defn: SettingDef, raw: str) -> bool:
        """Parse, apply, and persist a setting value. Returns whether it succeeded.

        Success is silent; a parse or apply error toasts and returns False.
        """
        try:
            parsed = self._parse_value(defn, raw)
            if not self.app.set_setting(key, parsed, ask_rebuild=False):
                return False
            self._refresh_help(key, defn)
            return True
        except (ValueError, TypeError) as exc:
            self.notify(msg.SETTINGS_INVALID_VALUE.format(error=exc), severity="error")
            return False

    def _parse_value(self, defn: SettingDef, raw: str) -> object:
        """Convert a raw string to the setting's target type."""
        if defn.nullable and raw.lower() in ("none", "null", ""):
            return None
        if defn.type is bool:
            # The text goes to the shared write, which refuses what it cannot read.
            return raw
        if defn.type is list:
            return list_setting_value(raw)
        return defn.type(raw)

    @staticmethod
    def _validate_regex_list(lines: list[str]) -> tuple[int, str] | None:
        """Return the 1-indexed line number and reason for the first pattern the crawler refuses."""
        from lilbee.core.crawl_patterns import refused_exclude_patterns

        refused = refused_exclude_patterns(lines)
        return (refused[0][0] + 1, refused[0][1]) if refused else None

    @on(ListTextArea.Blurred, ".setting-list-editor")
    def _on_list_blur_save(self, event: ListTextArea.Blurred) -> None:
        """Validate and save list values when a ListTextArea loses focus, but only if changed."""
        ta = event.control
        key = ta.name
        if key is None:
            return
        self._saves_pending.discard(key)
        defn = SETTINGS_MAP.get(key)
        if defn is None:
            return
        raw = ta.text
        if self._mount_display.get(key) == raw:
            return
        parsed = self._parse_value(defn, raw)
        assert isinstance(parsed, list)  # noqa: S101 -- mypy narrowing, defn.type is list above
        err = self._validate_regex_list(parsed) if defn.validate_regex else None
        error_widget = self.query_one(f"#{LIST_ERROR_ID_PREFIX}{key}", Static)
        if err is not None:
            line_no, err_text = err
            error_widget.update(
                msg.SETTINGS_LIST_EDITOR_INVALID_REGEX.format(n=line_no, error=err_text)
            )
            error_widget.add_class(LIST_ERROR_VISIBLE_CLASS)
            return
        error_widget.remove_class(LIST_ERROR_VISIBLE_CLASS)
        if self._persist_value(key, defn, raw):
            self._mount_display[key] = raw
        self._refresh_list_title(key, len(parsed))

    @on(Button.Pressed, ".setting-list-restore")
    def _on_list_restore(self, event: Button.Pressed) -> None:
        """Reset a list setting."""
        btn_id = event.button.id
        if btn_id is None or not btn_id.startswith(LIST_RESTORE_PREFIX):
            return
        key = btn_id.removeprefix(LIST_RESTORE_PREFIX)
        if SETTINGS_MAP.get(key) is None or not self._reset_keys([key]):
            return
        error_widget = self.query_one(f"#{LIST_ERROR_ID_PREFIX}{key}", Static)
        error_widget.remove_class(LIST_ERROR_VISIBLE_CLASS)
        self._refresh_list_title(key, len(getattr(cfg, key)))

    def _refresh_list_title(self, key: str, count: int) -> None:
        """Update the Collapsible title to reflect the current line count."""
        try:
            collapsible = self.query_one(f"#collapsible-{key}", Collapsible)
            collapsible.title = msg.SETTINGS_LIST_EDITOR_TITLE.format(key=key, count=count)
        except Exception:
            log.debug("Failed to refresh collapsible title for %s", key, exc_info=True)

    def _refresh_help(self, key: str, defn: SettingDef) -> None:
        """Update the help text after a value change; an OCR key refreshes every OCR row."""
        if key not in OCR_SETTING_KEYS:
            self._update_help_row(key, defn)
            return
        for ocr_key in OCR_SETTING_KEYS:
            self._update_help_row(ocr_key, SETTINGS_MAP[ocr_key])
        for gated_key in GATED_ROWS:
            self._update_row_visibility(gated_key)

    def _update_row_visibility(self, key: str) -> None:
        """Show or hide a gated row; an unpopulated pane applies the gate when it builds."""
        try:
            self.query_one(f"#{ROW_ID_PREFIX}{key}", VerticalGroup).display = row_visible(key)
        except Exception:
            log.debug("No row to show or hide for %s", key, exc_info=True)

    def _update_help_row(self, key: str, defn: SettingDef) -> None:
        """Re-render one row's help text."""
        try:
            row = self.query_one(f"#{ROW_ID_PREFIX}{key}", VerticalGroup)
            help_widget = row.query_one(".setting-help", Static)
            help_widget.update(help_content(key, defn))
        except Exception:
            log.debug("Failed to refresh help for %s", key, exc_info=True)

    @on(Button.Pressed, ".setting-reset-button")
    def _on_reset_pressed(self, event: Button.Pressed) -> None:
        """Handle the small reset button embedded in each writable row."""
        button_id = event.button.id
        if button_id is None or not button_id.startswith(RESET_BUTTON_ID_PREFIX):
            return
        key = button_id[len(RESET_BUTTON_ID_PREFIX) :]
        self._reset_to_default(key)

    @on(Button.Pressed, ".setting-model-picker-button")
    def _on_model_picker_pressed(self, event: Button.Pressed) -> None:
        """Open ModelPickerModal for the model field this button represents."""
        button_id = event.button.id
        if button_id is None or not button_id.startswith(MODEL_PICKER_BUTTON_PREFIX):
            return
        key = button_id[len(MODEL_PICKER_BUTTON_PREFIX) :]
        scope = model_field_to_picker_scope().get(key)
        if scope is None:
            return
        self._discover_then_open_picker(key, scope)

    @work(thread=True, exit_on_error=False)
    def _discover_then_open_picker(self, key: str, scope: PickerScope) -> None:
        """Discover installed models off the UI thread, then push the picker.

        ``classify_installed_models_full`` probes the native registry,
        Ollama (HTTP), and SDK provider lists. Running it on the
        event loop blocks paint for hundreds of ms; the chat-bar uses
        the same worker pattern.
        """
        from lilbee.cli.tui.thread_safe import call_from_thread
        from lilbee.cli.tui.widgets.model_bar import classify_installed_models_full

        task = picker_scope_to_task(scope)
        try:
            buckets = classify_installed_models_full()
        except OSError as exc:
            call_from_thread(self, self._registry_unreadable, exc)
            return
        options = list(buckets.get(task, []))
        call_from_thread(self, self._push_model_picker, key, scope, options)

    def _registry_unreadable(self, error: OSError) -> None:
        """Say why no picker opens: an empty one would read as "nothing installed"."""
        self.notify(msg.MODEL_REGISTRY_UNREADABLE.format(error=error), severity="error")

    def _push_model_picker(self, key: str, scope: PickerScope, options: list[ModelOption]) -> None:
        """Push ModelPickerModal once the worker has resolved options."""
        from lilbee.cli.tui.screens.model_picker import ModelPickerModal
        from lilbee.cli.tui.widgets.model_bar import ModelOption

        # Bail out if the user navigated away from Settings while the
        # discovery worker was still running; otherwise we'd push the
        # modal onto whatever screen is now on top.
        if not self.is_mounted:
            return
        if not options:
            options = [ModelOption(label=msg.MODEL_VALUE_NONE, ref="")]
        # Nullable model fields (vision_model, reranker_model) need an
        # explicit "disable this model" pick. The picker's empty-input
        # cancel returns None; this row returns "" so the dismiss
        # handler can distinguish "cancel" from "set to none".
        defn = SETTINGS_MAP.get(key)
        if defn is not None and defn.nullable:
            options = [
                ModelOption(label=msg.MODEL_PICKER_DISABLE_LABEL, ref=""),
                *options,
            ]
        self.app.push_screen(
            ModelPickerModal(scope=scope, options=options),
            lambda ref: self._on_model_picker_dismissed(key, ref),
        )

    def _on_model_picker_dismissed(self, key: str, ref: str | None) -> None:
        """Persist the picker selection, refresh the button, and reload the role's server."""
        # apply_model_pick owns the reload (off the event loop in a worker); the
        # on_done callback only repaints the button once the swap is applied.
        apply_model_pick(self, key=key, ref=ref, on_done=lambda: self._after_model_pick(key))

    def _after_model_pick(self, key: str) -> None:
        """Refresh the help row after a swap.

        The role reload is owned by ``apply_model_pick`` (it runs off the event
        loop in a worker), so this on_done only repaints the row. Reloading
        here too would double the fleet restart AND block the UI on the main
        thread, which is the freeze this path is meant to avoid.
        """
        self._refresh_help(key, SETTINGS_MAP[key])

    def action_reset_all(self) -> None:
        """Bound to Ctrl+Shift+R; opens the destructive-confirm dialog."""
        from lilbee.cli.tui.widgets.confirm_dialog import ConfirmDialog

        self.app.push_screen(
            ConfirmDialog(
                title=msg.SETTINGS_RESET_ALL_CONFIRM_TITLE,
                message=msg.SETTINGS_RESET_ALL_CONFIRM_MESSAGE,
            ),
            self._on_reset_all_confirmed,
        )

    def _on_reset_all_confirmed(self, confirmed: bool | None) -> None:
        """Reset every writable setting in one batch."""
        if not confirmed:
            return

        writable = [key for key, defn in SETTINGS_MAP.items() if defn.writable]
        if self._reset_keys(writable, skip_unresettable=True):
            self.notify(msg.SETTINGS_RESET_ALL_SUCCESS)

    def action_reset_focused(self) -> None:
        """Reset the setting whose row holds focus."""
        focused = self.focused
        if focused is None:
            return
        for ancestor in focused.ancestors_with_self:
            ancestor_id = getattr(ancestor, "id", None)
            if ancestor_id and ancestor_id.startswith(ROW_ID_PREFIX):
                key = ancestor_id[len(ROW_ID_PREFIX) :]
                self._reset_to_default(key)
                return

    def _reset_to_default(self, key: str) -> None:
        """Reset one writable setting."""
        defn = SETTINGS_MAP.get(key)
        if defn is None or not defn.writable:
            return
        self._reset_keys([key])

    def _reset_keys(self, keys: list[str], *, skip_unresettable: bool = False) -> bool:
        """Reset *keys*, then show each one's resolved value. Returns whether it succeeded."""
        try:
            reset = self.app.reset_and_publish(keys, skip_unresettable=skip_unresettable)
        except STORE_ERRORS as exc:
            self.notify(msg.SETTINGS_INVALID_VALUE.format(error=exc), severity="error")
            return False
        for key in reset:
            defn = SETTINGS_MAP[key]
            self._refresh_editor(key, defn, getattr(cfg, key))
            self._refresh_help(key, defn)
        return True

    def _refresh_editor(self, key: str, defn: SettingDef, value: object) -> None:
        """Update the editor widget to reflect a new value (e.g. after reset)."""
        try:
            widget = self.query_one(f"#{EDITOR_ID_PREFIX}{key}")
        except Exception:
            log.debug("Failed to refresh editor for %s", key, exc_info=True)
            return
        # An editor still mounting takes no value; its tab repaints it once filled.
        if widget.is_mounted:
            self._show_editor_value(key, widget, value)

    def _show_editor_value(self, key: str, widget: Widget, value: object) -> None:
        """Put *value* in *key*'s editor *widget* and make it the save baseline."""
        # prevent() only covers a Changed message this call posts, not one already queued.
        # Checkbox and Select save on Changed, so a sync must not post either one.
        with widget.prevent(Checkbox.Changed, Select.Changed):
            set_widget_value(widget, value)
        # A key absent from _mount_display has no baseline; the isinstance narrows for mypy.
        if key in self._mount_display and isinstance(widget, EDITOR_KINDS):
            self._mount_display[key] = displayed_text(widget)

    def _focused_field_row(self) -> SettingRow | None:
        """The row of the value field that has focus, or None when focus is not in one."""
        focused = self.focused
        if not isinstance(focused, Input | TextArea):
            return None
        return next((a for a in focused.ancestors if isinstance(a, SettingRow)), None)

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        """In a value field only Leave field applies; the field keeps every character."""
        in_field = self._focused_field_row() is not None
        if action == "leave_field":
            return in_field
        if action in ("go_back", "cycle_pane"):
            return not in_field
        return True

    def action_leave_field(self) -> None:
        """Move focus from the value field to its row, where the tab and view keys work."""
        if (row := self._focused_field_row()) is not None:
            row.focus()

    def action_go_back(self) -> None:
        self.app.go_back()

    def _active_pane_body(self) -> _LazyGroupBody | None:
        """Resolve the currently-active settings tab body (a VerticalScroll).

        j/k/g/G key actions scroll this body directly because the outer
        ``#settings-scroll`` is a Container, not a scroller -- one column
        of scrolling per screen, the active tab's pane.
        """
        try:
            tabs = self.query_one("#settings-tabs", TabbedContent)
        except Exception:
            return None
        active = tabs.active
        if not active:
            return None
        try:
            return self.query_one(f"#{active}-body", _LazyGroupBody)
        except Exception:
            return None

    def action_cursor_down(self) -> None:
        if (body := self._active_pane_body()) is not None:
            body.scroll_down()

    def action_cursor_up(self) -> None:
        if (body := self._active_pane_body()) is not None:
            body.scroll_up()

    def action_jump_top(self) -> None:
        if (body := self._active_pane_body()) is not None:
            body.scroll_home()

    def action_jump_bottom(self) -> None:
        if (body := self._active_pane_body()) is not None:
            body.scroll_end()

    def action_next_field_or_pane(self) -> None:
        """Tab inside a pane; on overflow advance to the next group tab."""
        self._move_focus_within_pane(direction=1)

    def action_prev_field_or_pane(self) -> None:
        """Shift+Tab inside a pane; on underflow retreat to the previous group tab."""
        self._move_focus_within_pane(direction=-1)

    def action_cycle_pane(self, delta: int) -> None:
        """Step the active settings tab by *delta*, wrapping around the strip.

        Shortcut for users who don't want to Tab through every field to
        reach the next group. Mirrors CatalogScreen.action_cycle_tab. A
        focused Input/TextArea consumes printable keys before even priority
        bindings see them, so < and > type into a text field; Escape leaves it.
        """
        try:
            tabs = self.query_one("#settings-tabs", TabbedContent)
        except Exception:
            return
        pane_ids = self._pane_ids
        try:
            current = pane_ids.index(tabs.active)
        except ValueError:
            current = 0
        next_id = pane_ids[(current + delta) % len(pane_ids)]
        if tabs.active != next_id:
            # TabbedContent activates the pane that holds the focused widget, so focus left in
            # the old pane would pull the tab straight back.
            self.query_one("#settings-tabs Tabs").focus()
            tabs.active = next_id

    def _focus_adjacent(self, direction: int) -> None:
        """Move focus to the next/previous widget app-wide (direction 1 / -1)."""
        if direction == 1:
            self.app.action_focus_next()
        else:
            self.app.action_focus_previous()

    def _move_focus_within_pane(self, *, direction: int) -> None:
        focused = self.app.focused
        tabs = self.query_one("#settings-tabs", TabbedContent)
        active_pane_id = tabs.active
        try:
            body = self.query_one(f"#{active_pane_id}-body", VerticalScroll)
        except Exception:
            self._focus_adjacent(direction)
            return
        focusables = self._focus_stops(body)
        if not focusables or focused is None or focused not in focusables:
            self._focus_adjacent(direction)
            return
        index = focusables.index(focused)
        next_index = index + direction
        if 0 <= next_index < len(focusables):
            focusables[next_index].focus()
            return
        # At the boundary: advance to the next/previous pane.
        pane_ids = self._pane_ids
        if active_pane_id not in pane_ids:
            return
        target_index = (pane_ids.index(active_pane_id) + direction) % len(pane_ids)
        target_pane = pane_ids[target_index]
        # Drop focus first: a widget focused in the hiding pane gets focus back and reverts the tab.
        self.set_focus(None)
        tabs.active = target_pane
        self._populate_pane(target_pane)
        # Park focus on the first/last field of the new pane so the next
        # Tab keeps moving in the same direction.
        self.call_after_refresh(self._focus_pane_edge, target_pane, direction)

    def _focus_pane_edge(self, pane_id: str, direction: int) -> None:
        try:
            body = self.query_one(f"#{pane_id}-body", VerticalScroll)
        except Exception:
            return
        focusables = self._focus_stops(body)
        if not focusables:
            return
        focusables[0 if direction == 1 else -1].focus()

    def _focus_stops(self, body: VerticalScroll) -> list[Widget]:
        """The widgets in *body* that Tab can reach, without the hidden ones."""
        return [
            w for w in self.focus_chain if body in w.ancestors and not isinstance(w, SettingRow)
        ]

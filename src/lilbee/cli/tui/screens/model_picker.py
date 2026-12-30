"""Modal picker for chat / embedding model selection.

Replaces the flat ``Select`` widgets in ModelBar. Opens with focus on a
search input that filters a virtualized ``ModelList`` body. Returns the
selected ref via ``dismiss``; the caller routes it through
``apply_active_model`` so the persistence path is unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, ClassVar, Literal

from textual import events, on
from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Vertical
from textual.timer import Timer
from textual.widgets import Input, Label, Static

from lilbee.app import engine_service
from lilbee.app.engine_choice import engine_for_ref
from lilbee.catalog.refs import model_format
from lilbee.catalog.types import ModelCompat
from lilbee.cli.tui import messages as msg
from lilbee.cli.tui.engine_install_flow import choose_for_model
from lilbee.cli.tui.screens.catalog_utils import (
    CatalogRow,
    EngineTag,
    LocalCatalogRow,
)
from lilbee.cli.tui.screens.engine_picker import open_engine_picker
from lilbee.cli.tui.widgets.dialog import CancelButton, Dialog, DialogFooter
from lilbee.cli.tui.widgets.model_bar import ModelOption
from lilbee.cli.tui.widgets.model_list import ModelList, ModelListSection
from lilbee.cli.tui.widgets.model_pick import config_key_for_scope
from lilbee.core.config import cfg
from lilbee.core.config.enums import EngineSetting
from lilbee.providers.fleet.engines.choice import NoEngineError, loadable_refs
from lilbee.providers.model_ref import routes_to_native_model
from lilbee.providers.roles import MODEL_FIELD_TO_ROLE

if TYPE_CHECKING:
    from lilbee.cli.tui.app import LilbeeApp

PickerScope = Literal["chat", "embed", "vision", "rerank"]

# Sentinel ref returned by the picker when the user picks the "Browse catalog
# to download" row. apply_model_pick intercepts it and navigates to the
# Catalog focused on the role's task tab; it is never persisted as a real ref.
BROWSE_CATALOG_REF = "__browse_catalog__"


def _picker_title(scope: PickerScope) -> str:
    """Return the modal heading for the requested scope."""
    if scope == "embed":
        return msg.MODEL_PICKER_TITLE_EMBED
    if scope == "vision":
        return msg.MODEL_PICKER_TITLE_VISION
    if scope == "rerank":
        return msg.MODEL_PICKER_TITLE_RERANK
    return msg.MODEL_PICKER_TITLE_CHAT


def _browse_catalog_row() -> CatalogRow:
    """The 'Browse catalog' action row appended to every picker."""
    return LocalCatalogRow(
        name=msg.MODEL_PICKER_BROWSE_CATALOG,
        task="",
        params="--",
        size="--",
        quant="--",
        downloads="--",
        featured=False,
        installed=False,
        sort_downloads=0,
        sort_size=0.0,
        ref=BROWSE_CATALOG_REF,
        backend="",
        compat=ModelCompat.SUPPORTED,
    )


def _engine_of(ref: str) -> tuple[str | None, EngineTag | None]:
    """The engine that runs *ref* now, and the word the row puts after it.

    The engine is None for a row that has no engine to show (a remote model or an action
    row), and "" when no engine can load the model.
    """
    if not ref or not routes_to_native_model(ref):
        return None, None
    try:
        name = str(engine_for_ref(ref, cfg).name)
    except NoEngineError:
        return "", None
    return name, _engine_tag(ref, name)


def _engine_tag(ref: str, name: str) -> EngineTag | None:
    """DEFAULT when *ref* runs the engine it gets with no saved one, PICK for another engine.

    A preferred engine is a setting of the user, so a row under one gets no word
    unless the model has a saved engine of its own.
    """
    if engine_service.saved_engine(ref) is None:
        return EngineTag.DEFAULT if cfg.preferred_engine is EngineSetting.AUTO else None
    try:
        default = engine_for_ref(ref, cfg.model_copy(update={"engine_choices": None})).name
    except NoEngineError:
        return EngineTag.PICK
    return EngineTag.DEFAULT if str(default) == name else EngineTag.PICK


def _display_labels(options: list[ModelOption]) -> dict[str, str]:
    """The label of each option; a model in two formats names its format after the name."""
    formats: dict[str, set[str]] = {}
    for option in options:
        formats.setdefault(option.label, set()).add(str(model_format(option.ref)))
    return {
        option.ref: f"{option.label} ({model_format(option.ref)})"
        if len(formats[option.label]) > 1
        else option.label
        for option in options
    }


@dataclass
class _PickerOptions:
    """Bridge from the dropdown's ``ModelOption`` shape to ``CatalogRow``."""

    options: list[ModelOption]
    labels: dict[str, str] = field(init=False)
    engines: dict[str, tuple[str | None, EngineTag | None]] = field(init=False)

    def __post_init__(self) -> None:
        self.labels = _display_labels(self.options)
        self.refresh_engines()

    def refresh_engines(self) -> None:
        """Read the engine of every row again, after a choice changed one."""
        self.engines = {option.ref: _engine_of(option.ref) for option in self.options}

    def to_sections(self, search: str) -> list[ModelListSection]:
        rows = [
            _option_to_row(o, self.labels[o.ref], *self.engines[o.ref])
            for o in self.options
            if _matches(o, search)
        ]
        # The browse-catalog action row is always present (filter-agnostic) so
        # the on-ramp is reachable even when the search box is empty AND when
        # it has narrowed the list to zero installed matches.
        rows.append(_browse_catalog_row())
        return [ModelListSection(heading=None, rows=rows)]


def _option_to_row(
    option: ModelOption, label: str, engine: str | None, engine_tag: EngineTag | None
) -> CatalogRow:
    # Picker options are already-available models; mark SUPPORTED so the list
    # doesn't tag every row with the "?" unknown-compat indicator.
    return LocalCatalogRow(
        name=label,
        task="",
        params="--",
        size="--",
        quant="--",
        downloads="--",
        featured=False,
        installed=False,
        sort_downloads=0,
        sort_size=0.0,
        ref=option.ref,
        backend="",
        compat=ModelCompat.SUPPORTED,
        engine=engine,
        engine_tag=engine_tag,
        engine_choosable=engine == "" and bool(loadable_refs([option.ref])),
    )


def _matches(option: ModelOption, search: str) -> bool:
    if not search:
        return True
    needle = search.lower()
    return needle in option.label.lower() or needle in option.ref.lower()


class ModelPickerModal(Dialog[str | None]):
    """Searchable model list. Returns the selected ref, or None on cancel.

    Enter returns the model and never asks for an engine; ``e`` and ``ctrl+l`` change
    the engine of the highlighted model.
    """

    CSS_PATH: ClassVar[str] = "model_picker.tcss"

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("escape", "dismiss(None)", "Cancel", show=True),
        Binding("slash", "focus_search", "Search", show=True),
        Binding("e", "change_engine", "Engine", show=True),
        # The search field takes the plain letter and keeps ctrl+e for the end of the line,
        # so ctrl+l reaches the engine step from there and after a search.
        Binding("ctrl+l", "change_engine", "Engine", show=False, priority=True),
        # Arrow keys reach the list even while the search input has focus, so
        # open -> arrows -> Enter works without knowing about Tab. When the
        # list itself is focused its own cursor bindings win.
        Binding("down", "list_cursor_down", "Next", show=False),
        Binding("up", "list_cursor_up", "Prev", show=False),
    ]

    app: LilbeeApp  # type: ignore[assignment]

    _SEARCH_DEBOUNCE_SECONDS = 0.08

    def __init__(self, *, scope: PickerScope, options: list[ModelOption]) -> None:
        super().__init__()
        self._scope: PickerScope = scope
        self._options = _PickerOptions(options=options)
        self._search_timer: Timer | None = None

    def compose(self) -> ComposeResult:
        with Vertical(id="picker-root"):
            yield Label(_picker_title(self._scope), id="picker-title")
            # No select-all on focus: a letter typed on the list goes on after the search text.
            yield Input(
                placeholder=msg.MODEL_PICKER_SEARCH_PLACEHOLDER,
                id="picker-search",
                select_on_focus=False,
            )
            yield ModelList(id="picker-list")
            with DialogFooter(id="picker-footer"):
                yield Static(msg.MODEL_PICKER_HINT, id="picker-hint")
                yield CancelButton()

    def on_resize(self, event: events.Resize) -> None:
        self.query_one("#picker-root").styles.max_height = min(event.size.height * 4 // 5, 30)

    def on_mount(self) -> None:
        self._refresh_list("")
        self.query_one("#picker-search", Input).focus()

    def _refresh_list(self, search: str) -> None:
        ml = self.query_one("#picker-list", ModelList)
        sections = self._options.to_sections(search)
        ml.set_rows(sections)
        # A default highlight makes Enter select the first match immediately.
        # The ever-present browse-catalog action row is not a match, so Enter
        # with no real matches stays a no-op instead of jumping to the catalog.
        has_match = any(
            row.ref != BROWSE_CATALOG_REF for section in sections for row in section.rows
        )
        ml.highlighted = 0 if has_match else None

    @on(Input.Changed, "#picker-search")
    def _on_search_changed(self, event: Input.Changed) -> None:
        # Debounce: rapid typing collapses to one rebuild after the user pauses.
        # Without this, each keystroke remounts every option (~50 ms each at 500 rows).
        if self._search_timer is not None:
            self._search_timer.stop()
        search = event.value.strip()
        self._search_timer = self.set_timer(
            self._SEARCH_DEBOUNCE_SECONDS, lambda: self._refresh_list(search)
        )

    @on(Input.Submitted, "#picker-search")
    def _on_search_submitted(self) -> None:
        ml = self.query_one("#picker-list", ModelList)
        if ml.option_count:
            ml.action_select()

    @on(ModelList.Selected)
    def _on_model_list_selected(self, event: ModelList.Selected) -> None:
        event.stop()
        self._pick_now(event.row.ref)

    def _pick_now(self, ref: str) -> None:
        """Return the model *ref*; a pick that still waits on its engine loses to it."""
        if ref != BROWSE_CATALOG_REF:
            self.app.model_picks.take(config_key_for_scope(self._scope), ref)
        self.dismiss(ref)

    def _open_engine_picker(self, ref: str) -> None:
        """Open the engine picker for *ref* when two engines can be chosen; see the opener.

        The saved engine, or the default when none is saved, is the highlighted row. Esc
        leaves the picker and the model list stays as it was.
        """
        native = bool(ref) and routes_to_native_model(ref)

        def answered(option: engine_service.EngineOption | None) -> None:
            if option is not None:
                self._save_engine(ref, option)

        open_engine_picker(
            self.app,
            title=msg.MODEL_INFO_PICKER_TITLE,
            subtitle=self._options.labels.get(ref, ref),
            model=ref,
            current=self._options.engines.get(ref, (None, None))[0] or None,
            options=engine_service.engine_options(
                ref, role=MODEL_FIELD_TO_ROLE[config_key_for_scope(self._scope)]
            )
            if native
            else [],
            picked=answered,
            notice=msg.MODEL_INFO_NO_ENGINE_CHOICE,
        )

    def action_change_engine(self) -> None:
        """Open the engine picker for the highlighted model; the model stays unchanged."""
        row = self.query_one("#picker-list", ModelList).highlighted_row()
        self._open_engine_picker(row.ref if row is not None else "")

    def _save_engine(self, ref: str, option: engine_service.EngineOption) -> None:
        choose_for_model(self.app, ref, option, self._repaint)

    def _repaint(self) -> None:
        """Show the new engines in the rows and keep the highlight where it was."""
        if not self.is_attached:
            return
        ml = self.query_one("#picker-list", ModelList)
        highlighted = ml.highlighted
        self._options.refresh_engines()
        self._refresh_list(self.query_one("#picker-search", Input).value.strip())
        ml.highlighted = highlighted

    def on_key(self, event: events.Key) -> None:
        """A character typed on the list goes on into the search field.

        `/` keeps its binding. `e` opens the engine step only while the search field is
        empty; after the user starts to type, it is a letter of the search.
        """
        search = self.query_one("#picker-search", Input)
        if not event.is_printable or event.key == "slash" or self.app.focused is search:
            return
        if event.key == "e" and not search.value:
            return
        event.stop()
        event.prevent_default()
        search.focus()
        search.cursor_position = len(search.value)
        search.insert_text_at_cursor(event.character or "")

    def action_focus_search(self) -> None:
        self.query_one("#picker-search", Input).focus()

    def action_list_cursor_down(self) -> None:
        ml = self.query_one("#picker-list", ModelList)
        ml.action_cursor_down()
        ml.focus()

    def action_list_cursor_up(self) -> None:
        ml = self.query_one("#picker-list", ModelList)
        ml.action_cursor_up()
        ml.focus()

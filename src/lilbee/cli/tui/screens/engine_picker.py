"""Modal that lists the engines a model can run on and returns the one picked."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, ClassVar

from textual.app import App, ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Vertical
from textual.content import Content
from textual.widgets import OptionList, Static
from textual.widgets.option_list import Option

from lilbee.app.engine_service import EngineOption, InstallRoute, saved_engine
from lilbee.cli.tui import messages as msg
from lilbee.cli.tui.engine_mark import engine_mark, format_size
from lilbee.cli.tui.widgets.dialog import CancelButton, Dialog, DialogFooter
from lilbee.providers.fleet.engines.choice import AUTO

_DETAIL_SEP = " · "
# The picker opens only when at least this many engines can be chosen.
_CHOICES_TO_ASK = 2


def option_detail(option: EngineOption) -> Content:
    """The state, docs link and backend of *option*, in the muted style the picker rows use."""
    parts = (state_text(option), option.docs_url, option.backend)
    text = _DETAIL_SEP.join(part for part in parts if part)
    return Content.styled(text, "$text-muted")


def state_text(option: EngineOption) -> str:
    """Where the engine of *option* stands: bundled, installed, or the size to download."""
    if option.bundled:
        return msg.ENGINE_STATE_BUNDLED
    if option.installed:
        return msg.ENGINE_STATE_INSTALLED
    if option.route is InstallRoute.NO_PACK:
        return msg.ENGINE_STATE_NO_DOWNLOAD
    if option.route is InstallRoute.BY_HAND:
        return msg.ENGINE_STATE_BY_HAND
    if option.download_bytes is None:
        return msg.ENGINE_STATE_NOT_INSTALLED
    return msg.ENGINE_STATE_DOWNLOAD.format(size=format_size(option.download_bytes))


def engine_picker_open(app: App[Any]) -> bool:
    """True while an engine picker is on the screen stack."""
    return any(isinstance(screen, EnginePickerModal) for screen in app.screen_stack)


def open_engine_picker(
    app: App[Any],
    *,
    title: str,
    subtitle: str,
    model: str,
    current: str | None,
    options: list[EngineOption],
    picked: Callable[[EngineOption | None], None],
    notice: str | None,
) -> bool:
    """Open the engine picker only when two engines can be chosen; True while a picker is open.

    With one engine to choose, *picked* gets that row and no picker opens. With none, the
    user sees *notice* when the model has no engine row, else the reason of each engine row.
    A *notice* of None marks a model pick that is not an engine request: with fewer than
    two engines to choose it opens nothing, says nothing and returns False.
    """
    if engine_picker_open(app):
        return True
    engines = [option for option in options if option.name != AUTO]
    live = [option for option in engines if option.selectable]
    if len(live) >= _CHOICES_TO_ASK:
        app.push_screen(EnginePickerModal(title, subtitle, model, current, options), picked)
        return True
    if notice is None:
        return False
    if live:
        picked(live[0])
    elif engines:
        reasons = ", ".join(f"{option.name} ({state_text(option)})" for option in engines)
        app.notify(msg.ENGINE_PICKER_NONE_SELECTABLE.format(reasons=reasons), severity="warning")
    else:
        app.notify(notice, severity="warning")
    return False


class EnginePickerModal(Dialog[EngineOption | None]):
    """One engine per row; Enter returns its option, Esc returns None.

    The list opens on the engine saved for the model, or on auto when none is saved,
    so Enter alone keeps the saved choice.
    """

    CSS_PATH: ClassVar[str] = "engine_picker.tcss"
    AUTO_FOCUS: ClassVar[str] = "#engine-picker-list"

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("escape", "dismiss(None)", "Cancel", show=True),
    ]

    def __init__(
        self,
        title: str,
        subtitle: str,
        model: str,
        current: str | None,
        options: list[EngineOption],
    ) -> None:
        super().__init__()
        self._title = title
        self._subtitle = subtitle
        self._current = current
        self._saved = saved_engine(model) or AUTO
        self._options = {option.name: option for option in options}

    def _label(self, option: EngineOption) -> Content:
        if option.name == AUTO:
            text = (
                msg.ENGINE_PICKER_AUTO_NOW.format(engine=option.auto_now)
                if option.auto_now
                else msg.ENGINE_PICKER_AUTO
            )
            return Content(text)
        head = engine_mark(option.name)
        if option.name == self._current:
            head = Content.assemble(head, " (now)")
        return Content.assemble(head, "  ", option_detail(option))

    def compose(self) -> ComposeResult:
        option_list = OptionList(
            *[
                Option(
                    self._label(option),
                    id=name,
                    disabled=not option.selectable,
                )
                for name, option in self._options.items()
            ],
            id="engine-picker-list",
        )
        names = list(self._options)
        option_list.highlighted = names.index(self._saved) if self._saved in names else 0
        with Vertical(id="engine-picker-root"):
            yield Static(self._title, id="engine-picker-title")
            yield Static(self._subtitle, id="engine-picker-model", markup=False)
            yield Static(msg.ENGINE_PICKER_NOTE, id="engine-picker-note")
            yield option_list
            with DialogFooter(id="engine-picker-footer"):
                yield Static(msg.ENGINE_PICKER_HINT, id="engine-picker-hint")
                yield CancelButton()

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        event.stop()
        self.dismiss(self._options[str(event.option.id)])

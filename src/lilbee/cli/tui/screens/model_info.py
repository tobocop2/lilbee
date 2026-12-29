"""Modal showing the catalog row's HuggingFace metadata."""

from __future__ import annotations

import contextlib
import logging
from typing import TYPE_CHECKING, ClassVar
from urllib.parse import urlsplit

from textual import on, work
from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Vertical, VerticalScroll
from textual.content import Content
from textual.widgets import Markdown, Static
from textual.worker import Worker, WorkerState, get_current_worker

from lilbee.app import engine_service
from lilbee.app.engine_choice import engine_for_ref
from lilbee.app.model_description import ModelDescription, hub_repo, read_description
from lilbee.app.model_facts import ModelFacts, model_facts
from lilbee.app.services import get_services
from lilbee.catalog import find_pick
from lilbee.catalog.card_text import (
    bound_blocks,
    clean_value,
    code_span,
    drawing_parser,
    shown_name,
)
from lilbee.catalog.runnable import TASK_ROLE
from lilbee.catalog.types import DescriptionState, ModelTask
from lilbee.cli.tui import messages as msg
from lilbee.cli.tui.engine_install_flow import choose_for_model
from lilbee.cli.tui.engine_mark import engine_mark
from lilbee.cli.tui.screens.catalog_utils import LocalCatalogRow
from lilbee.cli.tui.screens.engine_picker import (
    open_engine_picker,
    option_detail,
)
from lilbee.cli.tui.widgets.dialog import CancelButton, Dialog, DialogFooter
from lilbee.core.client_text import full_text
from lilbee.core.config import cfg
from lilbee.providers.fleet.engines.choice import NoEngineError
from lilbee.providers.roles import WorkerRole

if TYPE_CHECKING:
    from lilbee.cli.tui.app import LilbeeApp

log = logging.getLogger(__name__)
_SEPARATOR = ", "
# The schemes a link of a description may open; a stranger wrote the description.
_LINK_SCHEMES = frozenset({"http", "https"})
_STATE_TEXT: dict[DescriptionState, str] = {
    DescriptionState.AVAILABLE: "",
    DescriptionState.NONE: msg.MODEL_INFO_DESCRIPTION_NONE,
    DescriptionState.OFFLINE: msg.MODEL_INFO_DESCRIPTION_OFFLINE,
    DescriptionState.ACCOUNT_NEEDED: msg.MODEL_INFO_DESCRIPTION_ACCOUNT,
    DescriptionState.TOO_SLOW: msg.MODEL_INFO_DESCRIPTION_TOO_SLOW,
}


def _row_role(row: LocalCatalogRow) -> WorkerRole | None:
    """The role of the row's task, or ``None`` for a row that names no task."""
    return TASK_ROLE.get(ModelTask(row.task)) if row.task else None


def _current_engine(ref: str) -> str | None:
    """The engine a run of *ref* would use now, or None when no engine can load it."""
    try:
        return engine_for_ref(ref, cfg).name
    except NoEngineError:
        return None


def engine_section(facts: ModelFacts) -> Content:
    """The Engine section of model info: the current engine, then the others that load it."""
    heading = Content.styled(msg.MODEL_INFO_ENGINE_HEADING, "bold")
    if facts.engine_problem:
        return Content.assemble(heading, "\n", full_text(facts.engine_problem))
    lines = [heading]
    if facts.engine is not None:
        lines.append(
            Content.assemble(engine_mark(facts.engine.name), "  ", option_detail(facts.engine))
        )
    others = [
        Content.assemble(engine_mark(o.name), " ", option_detail(o)) for o in facts.other_engines
    ]
    if others:
        label = Content.styled(msg.MODEL_INFO_ENGINE_OTHERS + " ", "$text-muted")
        lines.append(Content.assemble(label, Content(_SEPARATOR).join(others)))
    return Content("\n").join(lines)


def _row_facts(row: LocalCatalogRow) -> ModelFacts:
    """The facts of the model on *row*, from what the catalog already holds."""
    known = row.catalog_model
    if known is None and row.remote_model is None:
        known = find_pick(row.ref, hf_client=get_services().hf_client)
    return model_facts(
        row.ref, known=known, remote=row.remote_model, installed_elsewhere=row.installed
    )


def _markdown_parts(facts: ModelFacts) -> tuple[str, str]:
    """The fields before the Engine section (up to Status) and the fields after it."""
    head: list[str] = []
    head.append("**Task:** " + (facts.task or "-"))
    if facts.parameters:
        head.append("**Parameters:** " + facts.parameters)
    if facts.size_gb is not None:
        approximate = "~" if facts.size_estimated else ""
        head.append(f"**Download size:** {approximate}{facts.size_gb:.1f} GB")
    if facts.min_ram_gb is not None:
        head.append(f"**Recommended RAM:** {facts.min_ram_gb:g} GB")
    if facts.quantization:
        head.append("**Quantization:** " + facts.quantization)
    if facts.downloads is not None:
        head.append(f"**Downloads:** {facts.downloads:,}")
    if facts.installed:
        head.append("**Status:** installed")
    tail: list[str] = []
    if facts.file:
        tail.append("**GGUF file:** " + code_span(shown_name(facts.file)))
    tail.append("")
    if facts.link:
        tail.append(msg.MODEL_INFO_HF_LINK.format(url=clean_value(facts.link)))
    # A backslash ends a line, so each field stays on its own.
    fields = "\\\n".join(head)
    summary = f"{facts.summary}\n\n" if facts.summary else ""
    return summary + fields, "\n".join(tail)


class ModelInfoModal(Dialog[None]):
    """Read-only modal showing what we know about one catalog model."""

    CSS_PATH: ClassVar[str] = "model_info.tcss"

    app: LilbeeApp  # type: ignore[assignment]

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("escape", "dismiss(None)", "Close", show=True),
        Binding("q", "dismiss(None)", "Close", show=False),
        Binding("i", "dismiss(None)", "Close", show=False),
        Binding("e", "pick_engine", "Engine", show=False),
        # Ahead of the focused button, which would take Space as a press.
        Binding("space", "page(1)", "Next page", show=False, priority=True),
        Binding("b", "page(-1)", "Previous page", show=False),
    ]

    def __init__(self, row: LocalCatalogRow) -> None:
        super().__init__()
        self._row = row
        # None for a model from anywhere else, which has no description to show.
        self._repo = None if row.remote_model is not None else hub_repo(row.ref)

    def compose(self) -> ComposeResult:
        facts = _row_facts(self._row)
        head, tail = _markdown_parts(facts)
        with Vertical(id="info-root"):
            yield Static(clean_value(self._row.name), id="info-title", markup=False)
            yield Static(shown_name(facts.ref), id="info-ref", markup=False)
            with VerticalScroll(id="info-body"):
                yield Markdown(head, id="info-md", open_links=False, parser_factory=drawing_parser)
                engine = Static(engine_section(facts), id="info-engine")
                # A server model has no engine of ours to name.
                engine.display = bool(facts.engine or facts.other_engines or facts.engine_problem)
                yield engine
                yield Markdown(
                    tail, id="info-md-tail", open_links=False, parser_factory=drawing_parser
                )
                if self._repo is not None:
                    yield Static(msg.MODEL_INFO_DESCRIPTION_HEADING, id="info-card-heading")
                    yield Static(msg.MODEL_INFO_DESCRIPTION_LOADING, id="info-card-state")
                    yield Markdown(id="info-card", open_links=False, parser_factory=drawing_parser)
            yield Static(id="info-page")
            with DialogFooter():
                yield Static(msg.MODEL_INFO_HINT, id="info-hint")
                yield CancelButton(msg.DIALOG_CLOSE_LABEL)

    def on_mount(self) -> None:
        body = self.query_one("#info-body", VerticalScroll)
        self.watch(body, "scroll_y", self._show_page)
        self.watch(body, "virtual_size", self._show_page)
        if self._repo is not None:
            self._load_description()

    def on_resize(self) -> None:
        self.call_after_refresh(self._show_page)

    @work(thread=True, exit_on_error=False)
    def _load_description(self) -> None:
        worker = get_current_worker()
        description = read_description(self._row.ref, cancelled=lambda: worker.is_cancelled)
        if description is not None and not worker.is_cancelled:
            text, cut = bound_blocks(description.text)
            bounded = {"text": text, "truncated": description.truncated or cut}
            drawn = description.model_copy(update=bounded)
            self.app.call_from_thread(self._show_description, drawn)

    def _show_description(self, description: ModelDescription) -> None:
        if not self.is_attached:
            return
        note = _STATE_TEXT[description.state]
        if description.truncated:
            note = msg.MODEL_INFO_DESCRIPTION_CUT
        state = self.query_one("#info-card-state", Static)
        state.update(Content(note))
        state.display = bool(note)
        self.query_one("#info-card", Markdown).update(description.text)

    def on_worker_state_changed(self, event: Worker.StateChanged) -> None:
        """Say that the description could not be loaded; the window stays open."""
        if event.state != WorkerState.ERROR:
            return
        log.warning(
            "Could not load the description of %s", self._row.ref, exc_info=event.worker.error
        )
        state = self.query_one("#info-card-state", Static)
        state.update(Content(msg.MODEL_INFO_DESCRIPTION_FAILED))
        state.display = True

    def _show_page(self) -> None:
        """Say which page of the body is on screen; nothing when it all fits."""
        body = self.query_one("#info-body", VerticalScroll)
        height = body.scrollable_content_region.height
        total = body.virtual_size.height
        label = self.query_one("#info-page", Static)
        label.display = 0 < height < total
        if not label.display:
            return
        pages = -(-total // height)
        page = pages if body.scroll_y >= body.max_scroll_y else int(body.scroll_y // height) + 1
        label.update(msg.MODEL_INFO_PAGE.format(page=page, pages=pages))

    def action_page(self, direction: int) -> None:
        """Move the body one screenful down (1) or up (-1)."""
        body = self.query_one("#info-body", VerticalScroll)
        if direction > 0:
            body.scroll_page_down(animate=False)
        else:
            body.scroll_page_up(animate=False)

    @on(Markdown.LinkClicked)
    def _on_link(self, event: Markdown.LinkClicked) -> None:
        """Open a web address the user clicked; any other link does nothing."""
        event.stop()
        # A malformed address opens nothing.
        with contextlib.suppress(ValueError):
            if urlsplit(event.href).scheme.lower() in _LINK_SCHEMES:
                self.app.open_url(event.href)

    def action_pick_engine(self) -> None:
        """Open the engine picker for this model."""
        ref = self._row.ref
        open_engine_picker(
            self.app,
            title=msg.MODEL_INFO_PICKER_TITLE,
            subtitle=shown_name(ref),
            model=ref,
            current=_current_engine(ref),
            options=engine_service.engine_options(ref, role=_row_role(self._row)),
            picked=self._on_engine_picked,
            notice=msg.MODEL_INFO_NO_ENGINE_CHOICE,
        )

    def _on_engine_picked(self, option: engine_service.EngineOption | None) -> None:
        if option is None:
            return
        choose_for_model(self.app, self._row.ref, option, self._repaint_engine)

    def _repaint_engine(self) -> None:
        if not self.is_attached:
            return
        self.query_one("#info-engine", Static).update(engine_section(_row_facts(self._row)))

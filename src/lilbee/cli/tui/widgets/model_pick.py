"""Shared picker-dismiss logic for the model rail and settings screen."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, cast

from lilbee.app import engine_service
from lilbee.app.models import empty_model_field
from lilbee.app.services import get_services
from lilbee.app.settings import (
    UpdateReceipt,
    embed_pick_needs_rebuild,
    index_has_chunks,
    restore_settings,
)
from lilbee.app.settings_map import SETTINGS_MAP
from lilbee.catalog.types import ModelTask
from lilbee.cli.tui import messages as msg
from lilbee.cli.tui.app import apply_active_model, with_listed_ref
from lilbee.cli.tui.engine_install_flow import confirm_and_install
from lilbee.cli.tui.pick_order import Pick, Turn
from lilbee.cli.tui.thread_safe import call_from_thread
from lilbee.core.config import cfg
from lilbee.modelhub.role_validator import MODEL_FIELD_TO_TASK
from lilbee.providers.model_ref import canonical_model_ref
from lilbee.providers.roles import MODEL_FIELD_TO_ROLE

if TYPE_CHECKING:
    from textual.message_pump import MessagePump

    from lilbee.cli.tui.app import LilbeeApp
    from lilbee.cli.tui.screens.model_picker import PickerScope

log = logging.getLogger(__name__)

# Name for the thread worker that reloads a non-chat role off the event loop
# (the chat scope has its own worker in chat.py).
_PERSIST_WORKER_NAME = "model_swap_persist"
# What LanceDB raises from a read or a write, and what config.toml raises from a write.
STORE_ERRORS = (ValueError, OSError, RuntimeError)


def config_key_for_scope(scope: PickerScope) -> str:
    """Inverse of ``model_field_to_picker_scope``: scope -> config attribute name."""
    from lilbee.cli.tui.screens.settings_widgets import model_field_to_picker_scope

    for key, sc in model_field_to_picker_scope().items():
        if sc == scope:
            return key
    raise KeyError(scope)


@dataclass(frozen=True)
class _Assignment:
    """One model to put in a role, now or after the download of its engine."""

    host: MessagePump
    key: str
    ref: str
    on_done: Callable[[], None]
    reload_worker: bool
    # None when lilbee assigns the model itself.
    pick: Pick | None

    @property
    def app(self) -> LilbeeApp:
        return cast("LilbeeApp", self.host.app)


def apply_model_pick(
    host: MessagePump,
    *,
    key: str,
    ref: str | None,
    on_done: Callable[[], None],
    reload_worker: bool = True,
) -> None:
    """Put a model the user picked in its role and reload the affected worker.

    ``ref is None`` means the user cancelled (Esc); leave the field alone.
    ``ref == ""`` for a nullable field means the user picked the explicit
    "disabled" row; clear the field. ``ref == BROWSE_CATALOG_REF`` is the
    on-ramp action: open the Catalog focused on the role's task tab.
    An embedding-model swap against a populated store asks one question
    before anything changes: the swap needs a rebuild of the index. Yes
    applies the swap and starts the rebuild; No changes nothing. A swap with
    no question offers the rebuild after it when the write reports a stale
    index. ``on_done`` runs after a successful write and reload, never after a
    cancel, a refused write, a failed reload or the catalog jump.

    A pick that waits for an engine to download goes in the role after the install
    unless a newer pick of the user is there. While a newer pick loads, it waits for
    the end of that load.

    Pass ``reload_worker=False`` when the caller resets the worker another
    way (the chat screen cancels its stream and resets services on a chat
    swap, so reloading the chat role here too would tear that work down twice).
    """
    if ref is None:
        return
    from lilbee.cli.tui.screens.model_picker import BROWSE_CATALOG_REF

    if ref == BROWSE_CATALOG_REF:
        _open_catalog_for_key(host, key)
        return
    defn = SETTINGS_MAP.get(key)
    if not ref and (defn is None or not defn.nullable):
        return
    pick = cast("LilbeeApp", host.app).model_picks.add(key)
    _put_in_role(_Assignment(host, key, ref, on_done, reload_worker, pick))


def assign_downloaded_model(
    host: MessagePump, *, key: str, ref: str, on_done: Callable[[], None]
) -> None:
    """Put a downloaded model in the role *key* while nothing sets that role.

    This is lilbee's own assignment, so it never beats a pick of the user. The chat
    worker is not reloaded here: the caller starts it.
    """
    _put_in_role(_Assignment(host, key, ref, on_done, reload_worker=False, pick=None))


def _has_turn(assignment: _Assignment, resume: Callable[[], None]) -> bool:
    """Whether *assignment* goes in its role now; a pick that lost to another model says so.

    *resume* runs later when the pick has to wait for the load of a newer one.
    """
    key, ref = assignment.key, assignment.ref
    if assignment.pick is None:
        return empty_model_field(ModelTask(MODEL_FIELD_TO_TASK[key])) is not None
    turn = assignment.app.model_picks.turn(assignment.pick, resume)
    if turn is Turn.NEVER and getattr(cfg, key) != canonical_model_ref(ref):
        skipped = msg.MODEL_PICKER_LATE_PICK_SKIPPED.format(model=ref)
        assignment.app.notify(skipped, severity="warning")
    return turn is Turn.NOW


def _put_in_role(assignment: _Assignment) -> None:
    """Get the engine and the rebuild answer the model needs, then write it."""
    if not _has_turn(assignment, partial(_put_in_role, assignment)):
        return
    app, key, ref = assignment.app, assignment.key, assignment.ref
    if offer_missing_engine(app, key, ref, partial(_put_in_role, assignment), reloads=ref):
        return
    if key == "embedding_model" and ref != cfg.embedding_model:
        try:
            ask = index_has_chunks() and embed_pick_needs_rebuild(ref)
        except STORE_ERRORS as exc:
            app.notify(msg.MODEL_ASSIGN_REJECTED.format(error=exc), severity="error")
            return
        if ask:
            _ask_embed_swap(assignment)
            return
    _swap(assignment, asked=False)


def offer_missing_engine(
    app: LilbeeApp,
    key: str,
    ref: str,
    then: Callable[[], object],
    failure_hint: str | None = msg.ENGINE_PICK_NOT_SAVED,
    reloads: str | None = None,
) -> bool:
    """Ask to download the engine that *ref* needs; True when asked, and *then* runs after it."""
    role = MODEL_FIELD_TO_ROLE.get(key)
    missing = None if role is None else engine_service.engine_to_install(ref, role)
    if missing is None:
        return False
    confirm_and_install(app, missing, then, failure_hint=failure_hint, reloads=reloads)
    return True


def _ask_embed_swap(assignment: _Assignment) -> None:
    """Ask before an embedder swap that needs a rebuild; only Yes changes anything."""
    from lilbee.cli.tui.widgets.confirm_dialog import ConfirmDialog

    def _answered(rebuild: bool | None) -> None:
        if rebuild:
            _swap_after_yes(assignment)

    assignment.app.push_screen(
        ConfirmDialog(msg.CMD_REBUILD_CONFIRM_TITLE, msg.EMBED_SWAP_REBUILD_MESSAGE),
        _answered,
    )


def _swap_after_yes(assignment: _Assignment) -> None:
    """Swap unless the role changed, or a newer pick loads, since the question opened."""
    if _has_turn(assignment, partial(_swap_after_yes, assignment)):
        _swap(assignment, asked=True)


def _open_catalog_for_key(host: MessagePump, key: str) -> None:
    """Push CatalogScreen focused on the task tab matching the role's key."""
    # circular: model_pick -> catalog (catalog imports settings_widgets which
    # imports model_picker, which transitively pulls in model_pick).
    from lilbee.cli.tui.screens.catalog import CatalogScreen
    from lilbee.cli.tui.screens.catalog_utils import TASK_TO_TAB_ID
    from lilbee.cli.tui.screens.settings_widgets import (
        model_field_to_picker_scope,
        picker_scope_to_task,
    )

    scope = model_field_to_picker_scope().get(key)
    if scope is None:
        log.debug("Cannot open catalog for unknown model key %r", key)
        return
    tab_id = TASK_TO_TAB_ID[picker_scope_to_task(scope)]
    host.app.push_screen(CatalogScreen(focus_task=tab_id))


def _swap(assignment: _Assignment, *, asked: bool) -> None:
    """Write the ref, reload its worker, restore the old ref on failure, then settle the rebuild.

    A refused write ends here. A worker reload is a multi-second fleet restart,
    so it runs in a thread worker behind an indicator toast, and the rest runs
    back on the main thread. The write's verdict decides the rebuild: Yes
    (*asked*) starts it, and a swap with no question offers it.
    """
    write = partial(_write_swap, assignment, asked)
    with_listed_ref(assignment.app, assignment.key, assignment.ref, write)


def _write_swap(assignment: _Assignment, asked: bool, ref: str) -> None:
    """The write of :func:`_swap` and what follows it; *ref* is checked."""
    app, key = assignment.app, assignment.key
    result = apply_active_model(app, key, ref)
    if result is None:
        return
    pick = assignment.pick

    def _settle() -> None:
        if pick is not None:
            app.model_picks.holds(pick)
        assignment.on_done()
        if not result.reindex_required:
            return
        if asked:
            app.start_rebuild()
        else:
            app.offer_rebuild(msg.SETTINGS_REINDEX_MESSAGE)

    role = MODEL_FIELD_TO_ROLE.get(key)
    if pick is None or role is None or not assignment.reload_worker:
        _settle()
        return

    target_role = role  # narrowed to non-None; bind for the worker closure
    app.model_picks.loads(pick, result.receipt)
    app.notify(msg.MODEL_SWAP_APPLYING)

    def _runner() -> None:
        try:
            # wait=True runs the reload in this worker thread (already off the event
            # loop) so a failure is caught here and the done toast fires only once
            # the fleet has actually restarted, not before.
            get_services().reload_role(target_role, wait=True)
        except Exception as exc:  # any reload failure becomes a toast, never a crash
            call_from_thread(app, _roll_back, app, key, pick, result.receipt, exc)
            return
        call_from_thread(app, _finish)

    def _finish() -> None:
        app.notify(msg.MODEL_SWAP_DONE.format(name=ref))
        _settle()

    app.run_worker(_runner, thread=True, exit_on_error=False, name=_PERSIST_WORKER_NAME)


def _roll_back(
    app: LilbeeApp,
    key: str,
    pick: Pick,
    receipt: UpdateReceipt | None,
    error: Exception,
) -> None:
    """Put the role back unless a later write changed it, then let a pick that waits have it."""
    undo = app.model_picks.fails(pick)
    for write in undo:
        try:
            restore_settings(write)
        except STORE_ERRORS:
            log.warning("Could not restore %s after a failed reload", key, exc_info=True)
    app.notify(_failure_text(key, undo, receipt, error), severity="error")
    app.publish_settings([key])
    app.model_picks.resume_ready(key)


def _failure_text(
    key: str, undo: list[UpdateReceipt], receipt: UpdateReceipt | None, error: Exception
) -> str:
    """What to say about the failed load of the write of *receipt*, after *undo* ran."""
    in_use = getattr(cfg, key)
    # With no receipt the write changed nothing, so the role holds what it held.
    if receipt is None or in_use == (undo or [receipt])[-1].before.values[key]:
        return msg.MODEL_SWAP_FAILED.format(error=error)
    if undo and in_use == receipt.applied.values[key]:
        return msg.MODEL_SWAP_STUCK.format(error=error, name=in_use)
    return msg.MODEL_SWAP_REPLACED.format(error=error, name=in_use)

"""LilbeeApp test host: skips the heavyweight on_mount setup."""

from __future__ import annotations

import asyncio
import functools
import weakref
from contextlib import asynccontextmanager, contextmanager
from unittest.mock import patch

from textual.worker import Worker, WorkerCancelled

from lilbee.app.settings import SettingsUpdateResult
from lilbee.cli.tui.app import LilbeeApp
from lilbee.cli.tui.screens.chat import ChatScreen
from tests._async_wait import wait_until


class LilbeeAppHost(LilbeeApp):
    """LilbeeApp subclass that skips the heavyweight on_mount work for tests."""

    _test_skip_auto_init = True


def patch_model_write():
    """Stand in for the model write of a picker pick: it succeeds and needs no rebuild.

    It writes nothing, and tells the app of the change as the real write does.
    """

    def written(host_app: LilbeeApp, key: str, _value: str) -> SettingsUpdateResult:
        host_app.publish_settings([key])
        return SettingsUpdateResult(updated=[], reindex_required=False)

    return patch("lilbee.cli.tui.widgets.model_pick.apply_active_model", side_effect=written)


# Chat screens whose show handler has returned. The handler moves focus to the chat
# input, so a caller that opens a widget and types before it ran loses focus to it.
_shown_chats: weakref.WeakSet[ChatScreen] = weakref.WeakSet()


def _record_show(on_show):
    @functools.wraps(on_show)
    def wrapper(self: ChatScreen) -> None:
        on_show(self)
        _shown_chats.add(self)

    return wrapper


ChatScreen.on_show = _record_show(ChatScreen.on_show)  # type: ignore[method-assign]

# Under pytest's 60 s per-test timeout. A macOS runner at a third of its usual
# speed (run 41360452220) took Textual's own 30 s pause limit to the edge.
_GATE_HANDOVER_TIMEOUT_S = 45.0
_GATE_POLL_S = 0.02
_PUMP_TIMEOUT_S = 5.0


async def settle_workers(pilot) -> None:
    """Wait until the app's workers end and every message they posted is handled.

    The first pause lets the pending edit reach its handler, which starts the
    worker. The wait then awaits the running workers themselves, however long a
    loaded host takes to run them. The last pause handles what they posted.
    When an exclusive worker replaces one during the wait, the wait goes on with
    the workers started since. Any other cancel raises ``WorkerCancelled``. The
    error of each awaited worker that failed is raised, several as a group.
    No wall-clock limit applies: pytest's per-test timeout bounds a hang.
    """
    manager = pilot.app.workers
    add_worker = manager.add_worker
    started: list[Worker] = []
    replaced: set[Worker] = set()

    def record(worker: Worker, start: bool = True, exclusive: bool = True) -> None:
        if exclusive and worker.group:
            replaced.update(
                old for old in manager if old.node == worker.node and old.group == worker.group
            )
        started.append(worker)
        add_worker(worker, start=start, exclusive=exclusive)

    with patch.object(manager, "add_worker", record):
        await pilot.pause()
        waiting = list(manager)
        while waiting:
            started.clear()
            if not await _await_round(waiting, replaced):
                break
            await pilot.pause()
            waiting = list(started)
    await pilot.pause()


async def _await_round(waiting: list[Worker], replaced: set[Worker]) -> bool:
    """Await the workers of one round; return whether one of them was replaced."""
    ends = await asyncio.gather(*(worker.wait() for worker in waiting), return_exceptions=True)
    failures = [
        end for end in ends if isinstance(end, Exception) and not isinstance(end, WorkerCancelled)
    ]
    if len(failures) > 1:
        raise ExceptionGroup("several workers failed", failures)
    if failures:
        raise failures[0]
    cancelled = [
        (worker, end)
        for worker, end in zip(waiting, ends, strict=True)
        if isinstance(end, WorkerCancelled)
    ]
    for worker, end in cancelled:
        if worker not in replaced:
            raise end
    return bool(cancelled)


async def pump_until(pilot, predicate, *, timeout_s: float = _PUMP_TIMEOUT_S) -> bool:
    """Pump Textual's message bus until *predicate* holds; return whether it did.

    One ``pilot.pause()`` flushes a single hop of the bus. An effect that spans
    two or more hops (focus change, the widget's blur handler, the message it
    posts, the screen's handler, the write) is not guaranteed to have landed
    after one pause, which is why a bare pause passes locally and fails on a
    loaded runner. Bounded by wall clock rather than a pump count so a slow
    runner gets more attempts rather than the same fixed few.

    Returns a bool instead of asserting so the caller keeps its own assertion,
    and with it the failure message that says what was actually expected.
    """
    import time

    deadline = time.monotonic() + timeout_s
    while True:
        await pilot.pause()
        if predicate():
            return True
        if time.monotonic() >= deadline:
            return False
        await asyncio.sleep(_GATE_POLL_S)


async def pump_until_settled(pilot, predicate) -> None:
    """Pump the bus until *predicate* holds, with no wall-clock bound.

    A predicate that only becomes true once a deferred screen transition has
    finished is gated on that transition, and a full parallel suite can starve
    its hops past any fixed number of seconds, so the bus itself is the
    completion signal: each pause flushes another hop and lets the app's own
    timers drive the transition. pytest's per-test timeout bounds a real hang,
    and an app that exits mid-wait fails at once instead of waiting it out.
    """
    app = pilot.app
    while not predicate():
        if app.return_code is not None:
            raise AssertionError("the app exited before the awaited state settled")
        await pilot.pause()


@asynccontextmanager
async def saved_setting(app: LilbeeApp, key: str):
    """Run the body's action, then wait until the app publishes a change of *key*.

    The wait has no deadline: pytest-timeout ends a save that never happens.
    """
    saved = asyncio.Event()

    def on_change(change: tuple[str, object]) -> None:
        if change[0] == key:
            saved.set()

    app.settings_changed_signal.subscribe(app, on_change, immediate=True)
    yield
    await saved.wait()


async def await_chat(app, pilot) -> object:
    """Wait for the startup gate to hand over a fully composed chat screen, and return it.

    Production pushes a blocking StartupGate before the chat screen exists, and its
    boot worker runs on a real thread, so a bare ``pilot.pause()`` no longer lands
    on chat. Waiting for the screen alone races its children: a caller that queries
    a widget the instant the screen appears can miss it on a slow runner. The screen's
    show handler moves focus to the chat input, so the wait also covers that handler
    having returned: a caller that opens a drawer and types would otherwise lose focus
    to it.

    An app that exits while the wait runs (a handler raised and Textual shut it down)
    fails the wait at once. The handler's own error is raised when ``run_test`` closes.
    """
    import time

    deadline = time.monotonic() + _GATE_HANDOVER_TIMEOUT_S
    while time.monotonic() < deadline:
        if app.return_code is not None:
            raise AssertionError("the app exited before it showed a composed chat screen")
        chat = next((s for s in app.screen_stack if isinstance(s, ChatScreen)), None)
        if (
            chat is not None
            and chat.is_mounted
            and chat.query("#chat-input")
            and chat in _shown_chats
        ):
            return chat
        await pilot.pause()
        await asyncio.sleep(_GATE_POLL_S)
    raise AssertionError("the startup gate never revealed a composed chat screen")


@contextmanager
def ready_services():
    """Bind a mock container whose chat role is ready, so the startup gate releases at once.

    Also pins ``chat_ready``/``embedding_ready`` True: the app's readiness worker runs on a real
    thread, so an unpinned False routes the test to the catalog on a slow
    runner's schedule.
    """
    from unittest.mock import MagicMock, create_autospec, patch

    from lilbee.app.services import set_services
    from lilbee.data.store import Store
    from lilbee.data.store.types import SourceSummary
    from lilbee.providers.base import ProviderError
    from lilbee.providers.roles import RoleState
    from tests.conftest import make_hf_client

    services = MagicMock()
    services.hf_client = make_hf_client()
    # An engine's binary is a path or an error; a bare mock is neither, and the device count
    # reads the file. No installed engine sizes the host as GPU-less, as on a bare machine.
    services.engines.for_role.return_value.adapter.binary.side_effect = ProviderError(
        "no engine installed"
    )
    services.provider.role_ready.return_value = True
    services.provider.role_state.return_value = RoleState.RUNNING
    services.provider.warm_progress.return_value = None
    services.provider.warm_pending.return_value = False
    services.provider.embed_train_window.return_value = None
    services.store = create_autospec(Store, instance=True)
    services.store.source_summary.return_value = SourceSummary(0, 0, {}, [])
    services.store.partly_read_sources.return_value = ({}, 0)
    services.store.get_sources.return_value = []
    services.store.count_sources.return_value = 0
    set_services(services)
    try:
        with (
            patch("lilbee.cli.tui.app.chat_ready", return_value=True),
            patch("lilbee.cli.tui.app.embedding_ready", return_value=True),
        ):
            yield services
    finally:
        set_services(None)


def send_key_burst(app, *keys: str) -> None:
    """Queue *keys* on the app in one go, the way a terminal delivers typing ahead.

    ``pilot.press`` waits for the app to go idle after every key, so a key can
    never arrive while an earlier key's focus change is still pending. A burst
    removes that wait. Single characters only, plus named keys such as enter.
    """
    from textual import events

    for key in keys:
        app.post_message(events.Key(key, key if len(key) == 1 else None))


async def app_reads_queue(app, pilot) -> bool:
    """Wait until *app* has read and finished every message posted to it before this call.

    A key that no widget takes goes back up to the app, so a test that ends with
    one still on its way closes the screens under it.
    """
    read: list[bool] = []
    app.call_later(read.append, True)
    order = app._key_order if isinstance(app, LilbeeApp) else None
    return await wait_until(
        pilot, lambda: bool(read) and (order is None or order.settled), timeout=10
    )


def shown_footer_keys(app) -> set[str]:
    """Keys the active screen's footer row is currently advertising.

    Read off ``active_bindings`` rather than the rendered widgets so a caller
    can assert what the row claims without waiting for a repaint. Filtered on
    ``binding.show`` because that is what the footer filters on; note Textual
    drops a binding whose ``check_action`` returned False and keeps a None one
    greyed, so "absent here" means False, not None.
    """
    return {binding.key for _, binding, _, _ in app.screen.active_bindings.values() if binding.show}

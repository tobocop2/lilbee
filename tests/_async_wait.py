"""Bounded waits for tests: a pilot.pause() loop for Textual state, a poll for thread state.

Several TUI tests assert on state that updates via Textual's message
cascade (``TabbedContent.active`` settling after assignment, worker
results landing via ``call_from_thread``, etc.). A single ``await
pilot.pause()`` is usually enough on the macOS / Linux runners but is
unreliably enough on the slower Windows runner -- the cascade may need
a handful of message-loop ticks to settle. The helper here pauses for
a budget of pauses and seconds, returning as soon as *predicate* is true.
The caller still runs its real assertion after; the helper only buys time.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import TYPE_CHECKING, TypeVar

from textual.widget import Widget
from textual.widgets import Input

if TYPE_CHECKING:
    from textual.app import App
    from textual.pilot import Pilot
    from textual.widget import Widget

WidgetT = TypeVar("WidgetT", bound=Widget)


async def wait_until(
    pilot: Pilot,
    predicate: Callable[[], bool],
    *,
    max_pauses: int = 50,
    timeout: float = 0.0,
) -> bool:
    """Pump the Textual message loop until *predicate* is true or the budget is spent.

    The budget is at least *max_pauses* pauses and at least *timeout* seconds.
    Returns the final predicate value so callers can choose to assert on
    it or fall through to their existing assertion. ``max_pauses=50``
    covers Windows-CI worker timing without sleeping forever on a hung
    test.
    """
    deadline = time.monotonic() + timeout
    pauses = 0
    while not predicate():
        if pauses >= max_pauses and time.monotonic() >= deadline:
            return False
        await pilot.pause()
        pauses += 1
    return True


# The wait for something that must not come. Each pause drains one message cascade of the
# screen, so the pauses are the floor: a slow host cannot end the wait after one cascade.
# The seconds are the second floor: a fast host does not end it before the delay of a timer.
ABSENCE_PAUSES = 5
ABSENCE_SECONDS = 1.0


async def comes(pilot: Pilot, predicate: Callable[[], bool]) -> bool:
    """Whether *predicate* turns true within the absence budget; use it as ``assert not``."""
    return await wait_until(pilot, predicate, max_pauses=ABSENCE_PAUSES, timeout=ABSENCE_SECONDS)


def subtree_mounted(root: Widget) -> bool:
    """Whether *root* and every widget below it has finished mounting.

    A widget's children join the tree before their own children compose, so a
    query that finds the children says nothing about the widgets inside them.
    """
    return all(widget.is_mounted for widget in root.walk_children(with_self=True))


async def wait_for_pull_check(app: App) -> None:
    """Wait until the catalog's pull checks have ended and posted their verdicts.

    The check posts its verdict with a blocking hop to the UI thread, so a
    finished worker has already run the enqueue or the notice. With no check
    alive it returns at once: Textual reads an empty list as every worker.
    """
    from lilbee.cli.tui.screens.catalog import _WORKER_CHECK_PULL

    checks = [worker for worker in app.workers if worker.name == _WORKER_CHECK_PULL]
    if checks:
        await app.workers.wait_for_complete(checks)


async def wait_for_group(app: App, group: str) -> None:
    """Wait until every worker of *group* has ended.

    A message that a thread worker posts before it ends is in its node's queue
    when this returns. No wall clock applies: a host that
    stalls longer than a fixed budget would end such a wait before the worker
    ends, and pytest's per-test timeout bounds a hang. With no worker of the
    group alive it returns at once: Textual reads an empty list as every worker.
    """
    workers = [worker for worker in app.workers if worker.group == group]
    if workers:
        await app.workers.wait_for_complete(workers)


async def wait_for_turn_end(pilot: Pilot, screen: Widget) -> None:
    """Wait until the chat turn's worker ended and *screen* handled the end it posted.

    The worker posts the end of the turn before it ends, so the end is queued
    once the worker group is done; the pauses after that let the screen handle it.
    """
    from lilbee.cli.tui.screens.chat import _TURN_WORKER_GROUP

    await wait_for_group(pilot.app, _TURN_WORKER_GROUP)
    assert await wait_until(pilot, lambda: not screen.streaming), "the turn never ended"


async def laid_out(pilot: Pilot, widget: WidgetT) -> WidgetT:
    """Return *widget* once it owns a hit area.

    A widget mounts before it lays out, and one pause can cover the mount but
    not the layout. Until a widget has a region, every point derived from it is
    the screen's origin, so a click aimed at it lands on whatever occupies the
    top-left corner instead.
    """
    await wait_until(pilot, lambda: bool(widget.region.size))
    assert widget.region.size, "the widget was never laid out, so it has no hit area"
    return widget


def poll_until(predicate: Callable[[], bool], timeout: float = 10.0) -> bool:
    """Poll *predicate* until it holds or *timeout* seconds pass; returns whether it held."""
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            return False
        time.sleep(0.02)
    return True


async def wait_for_widget(
    pilot: Pilot,
    app: App,
    selector: str,
    widget_type: type[WidgetT] = Widget,  # type: ignore[assignment]
    *,
    timeout: float = 5.0,
) -> WidgetT:
    """Wait until the current screen holds *selector*, then return that widget.

    Some screens mount sections after they become current, so a query made
    right after the screen switch can miss a widget that is still coming.
    """
    assert await wait_until(pilot, lambda: bool(app.screen.query(selector)), timeout=timeout), (
        f"{selector} never mounted"
    )
    return app.screen.query_one(selector, widget_type)


async def open_filter(pilot: Pilot) -> None:
    """Press ``/`` and wait until an input has focus.

    A key goes to the widget that has focus when the app dispatches it, and ``/``
    moves focus only when it has bubbled back to the app. ``pilot.press`` can
    return before that, so the next key would reach the widget that had focus.
    """
    assert not isinstance(pilot.app.focused, Input), (
        f"an input has focus before /; focus is on {pilot.app.focused}"
    )
    await pilot.press("slash")
    assert await wait_until(pilot, lambda: isinstance(pilot.app.focused, Input), timeout=10.0), (
        f"/ never focused the filter; focus is on {pilot.app.focused}"
    )


async def close_filter(pilot: Pilot) -> None:
    """Press ``escape`` and wait until no input has focus."""
    assert isinstance(pilot.app.focused, Input), (
        f"no input has focus before escape; focus is on {pilot.app.focused}"
    )
    await pilot.press("escape")
    assert await wait_until(
        pilot, lambda: not isinstance(pilot.app.focused, Input), timeout=10.0
    ), f"escape never left the filter; focus is on {pilot.app.focused}"


async def press_widget(
    pilot: Pilot,
    widget: Widget,
    key: str = "enter",
    *,
    max_pauses: int = 50,
) -> None:
    """Focus *widget* and press *key* on it.

    ``Widget.focus()`` only queues a ``call_later`` that sets focus on a
    later message-loop tick. ``Screen.set_focus()`` is the synchronous
    primitive it defers to, and calling it directly assigns focus with no
    such delay, but only once ``widget.focusable`` is true, which is not
    guaranteed on the first poll right after a dialog mounts (its layout
    may not have settled yet). The call is retried on every failed poll
    for that reason, not to survive something else repeatedly taking
    focus back.
    """

    def _focused() -> bool:
        if not widget.has_focus and widget.focusable:
            widget.screen.set_focus(widget)
        return widget.has_focus

    assert await wait_until(pilot, _focused, max_pauses=max_pauses), widget
    await pilot.press(key)

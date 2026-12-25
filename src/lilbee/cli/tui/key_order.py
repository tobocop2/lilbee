"""The order of the user's input: a key, paste or click takes effect before the next input."""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import Awaitable, Callable, Iterator, Sequence
from contextlib import suppress

from textual import events
from textual.app import App
from textual.errors import NoWidget
from textual.message_pump import MessagePump

# What a terminal sends when the user does something. The order holds across all of it.
USER_INPUT = (events.InputEvent, events.Paste, events.AppFocus, events.AppBlur)

# The input that changes what the next input acts on. The input after it waits.
_CHANGES = (events.Key, events.Paste, events.MouseDown, events.MouseUp)

# The keys that quit the app. They end the wait, so a slow screen never delays a quit.
_QUIT_KEYS = frozenset({"ctrl+c", "ctrl+q"})

# A key travels up to the app, the binding it runs posts messages that travel up again, and
# a dialog that those close hands its answer to the screen below.
_ROUNDS = 3

# The longest time one input can hold back the input after it. A handler that runs longer,
# or waits for a dialog, then no longer keeps the answer from the user. A busy
# host takes over a second to open a drawer, and the keys typed after it must wait for it.
KEY_LIMIT_S = 5.0


def _climb(route: Iterator[MessagePump], done: asyncio.Event) -> None:
    """Go through the queue of each pump of *route* in turn, then set *done*."""
    for pump in route:
        if pump.is_running and pump.call_later(_climb, route, done):
            return
    done.set()


async def caught_up(*route: MessagePump) -> None:
    """Return once each running pump of *route*, in turn, has handled what was queued for it."""
    done = asyncio.Event()
    _climb(iter(route), done)
    await done.wait()


class KeyOrder:
    """Holds the input that follows a key, paste or click until the app has finished it.

    The app's queue keeps running meanwhile. Only the app's own thread uses it, so it
    needs no lock.
    """

    def __init__(self, app: App[None], deliver: Callable[[events.Event], Awaitable[None]]) -> None:
        self._app = app
        self._deliver = deliver
        self._held: deque[events.Event] = deque()
        # Set from the delivery of one of _CHANGES until the input after it goes on.
        self._finishing: asyncio.Task[None] | None = None

    @property
    def settled(self) -> bool:
        """Whether every input read so far has taken effect."""
        return self._finishing is None

    async def take(self, event: events.Event) -> None:
        """Deliver *event*, or hold it while the input before it is unfinished."""
        if self._finishing is None:
            await self._run(event)
        else:
            self._held.append(event)
            if isinstance(event, events.Key) and event.key in _QUIT_KEYS:
                self._finishing.cancel()
                await self._deliver_all()

    async def _run(self, event: events.Event) -> None:
        clicked = self._under_mouse(event)
        await self._deliver(event)
        if isinstance(event, _CHANGES):
            self._finishing = asyncio.create_task(self._finish(clicked))

    def _under_mouse(self, event: events.Event) -> Sequence[MessagePump]:
        """The widget that a mouse button event goes to and its ancestors, else nothing."""
        if isinstance(event, (events.MouseDown, events.MouseUp)) and self._app.screen_stack:
            with suppress(NoWidget):
                return self._app.get_widget_at(event.x, event.y)[0].ancestors_with_self
        return ()

    async def _finish(self, clicked: Sequence[MessagePump]) -> None:
        """Wait for the last input, then let the app go on with the input held behind it."""
        deliver = self._deliver_next
        try:
            async with asyncio.timeout(KEY_LIMIT_S):
                await self._input_done(clicked)
        except TimeoutError:
            deliver = self._deliver_all
        self._app.call_later(self._go_on, deliver)

    async def _go_on(self, deliver: Callable[[], Awaitable[None]]) -> None:
        """Run *deliver*, unless a quit key ended that wait after this call was queued."""
        if self._finishing is not None and self._finishing.done():
            await deliver()

    async def _input_done(self, clicked: Sequence[MessagePump]) -> None:
        await caught_up(*clicked)
        for _ in range(_ROUNDS):
            if not self._app.screen_stack:
                return
            target = self._app.focused or self._app.screen
            await caught_up(*target.ancestors_with_self)

    async def _deliver_next(self) -> None:
        """Deliver the held input up to and including the next one of _CHANGES."""
        self._finishing = None
        while self._held and self._finishing is None:
            await self._run(self._held.popleft())

    async def _deliver_all(self) -> None:
        """Deliver all held input at once, with no wait between."""
        self._finishing = None
        while self._held:
            await self._deliver(self._held.popleft())

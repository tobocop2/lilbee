"""Skip a node's deferred work when its children do not exist.

Once the app is exiting, Textual mounts none of the children a compose
yields but still sends Mount. It also runs a ``call_after_refresh`` callback
after the screen of the node is closed. A handler that queries the children
then raises ``NoMatches``, and the app stops with a traceback.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import Any, TypeVar, cast

from textual import events
from textual.message_pump import MessagePump
from textual.widget import Widget
from textual.widgets import Select

_T = TypeVar("_T")


# The base is not a ``DOMNode``, because Textual inherits CSS from the first such base.
class CallWhileOpen(MessagePump):
    """Run a ``call_after_refresh`` callback only while the node's screen is open."""

    def call_after_refresh(self, callback: Callable[..., Any], *args: Any, **kwargs: Any) -> bool:
        return super().call_after_refresh(self._call_if_open, partial(callback, *args, **kwargs))

    def _call_if_open(self, call: Callable[[], object]) -> object:
        if not self.is_attached:
            return None
        # Every subclass is a widget.
        screen = cast(Widget, self).screen
        # A screen under a dialog stays on the stack. An installed screen can come back.
        if screen in self.app.screen_stack or self.app.is_screen_installed(screen):
            return call()
        return None


class MountWhenAttached(MessagePump):
    """Deliver Mount and ScreenResume only while the node is attached to a running app.

    ``is_attached`` is False once the app exits, so the mount and resume handlers
    of a subclass, and the work they schedule, run only when its children exist.
    """

    async def on_event(self, event: events.Event) -> None:
        # Both events arrive through the one message hook, so their types pick them out.
        if isinstance(event, (events.Mount, events.ScreenResume)) and not self.is_attached:
            return
        await super().on_event(event)


class GuardedSelect(MountWhenAttached, Select[_T]):
    """A Select that mounts only in a running app and reports no change for its first value."""

    async def on_event(self, event: events.Event) -> None:
        # Select posts Changed when its mount handler applies the first value: nobody chose it.
        if isinstance(event, events.Mount):
            with self.prevent(Select.Changed):
                await super().on_event(event)
            return
        await super().on_event(event)

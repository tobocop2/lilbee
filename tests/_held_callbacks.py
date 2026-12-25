"""Hold a screen's ``call_after_refresh`` callbacks, then run them in a chosen order."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import Any

import pytest
from textual.app import App
from textual.dom import DOMNode
from textual.message_pump import MessagePump
from textual.pilot import Pilot
from textual.screen import Screen

from tests._async_wait import wait_until


class HeldCallbacks:
    """The callbacks queued for nodes of *screen_type*, kept until :meth:`run` releases them."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, screen_type: type[Screen[Any]]) -> None:
        self.names: list[str] = []
        self._held: list[tuple[Callable[..., Any], MessagePump]] = []
        self._screen_type = screen_type
        self._holding = True
        self._queue = Screen._invoke_later

        def invoke_later(
            screen: Screen[Any], callback: Callable[..., Any], sender: MessagePump
        ) -> None:
            self._invoke_later(screen, callback, sender)

        monkeypatch.setattr(Screen, "_invoke_later", invoke_later)

    def _invoke_later(
        self, screen: Screen[Any], callback: Callable[..., Any], sender: MessagePump
    ) -> None:
        assert isinstance(callback, partial)
        owner = getattr(callback.func, "__self__", None)
        if not (
            self._holding
            and isinstance(owner, DOMNode)
            and owner.is_attached
            and isinstance(owner.screen, self._screen_type)
        ):
            self._queue(screen, callback, sender)
            return
        wrapped = callback.args[0] if callback.args else None
        target = wrapped.func if isinstance(wrapped, partial) else callback.func
        self.names.append(target.__name__)
        self._held.append((callback, sender))

    def call_now(self) -> None:
        """Call every held callback at once, with no turn of the event loop before it."""
        for callback, _ in self._held:
            callback()

    async def run(self, app: App[Any], pilot: Pilot[Any]) -> None:
        """Run every held callback on the screen that is current now, and wait for them."""
        self._holding = False
        held, self._held = self._held, []
        for callback, sender in held:
            self._queue(app.screen, callback, sender)
        done: list[bool] = []
        app.screen.call_after_refresh(done.append, True)
        assert await wait_until(pilot, lambda: bool(done)), "the held callbacks never ran"

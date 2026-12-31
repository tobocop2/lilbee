"""The model picks of the user that can still change a role, oldest first.

The role holds the newest pick whose load did not fail. A pick waits while its engine
installs or a question is open, then loads in the role. A pick that never comes back
from the wait, because the user declined it or the install failed, beats nothing.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum, auto

from lilbee.app.settings import UpdateReceipt


class Turn(Enum):
    """Whether a pick goes in its role."""

    NOW = auto()
    LATER = auto()  # A newer pick loads; the order resumes this one when that load ends.
    NEVER = auto()  # A newer model is in the role.


@dataclass(eq=False)
class Pick:
    """One pick of the user for the role *key*."""

    key: str
    loading: bool = False
    # What puts the role back if the load fails, newest write first.
    undo: list[UpdateReceipt] = field(default_factory=list)
    resume: Callable[[], object] | None = None


class PickOrder:
    """The live picks of each role.

    Only the UI thread reads and writes it, so it needs no lock.
    """

    def __init__(self) -> None:
        self._live: defaultdict[str, list[Pick]] = defaultdict(list)

    def add(self, key: str) -> Pick:
        """A new pick of the user for the role *key*."""
        pick = Pick(key)
        self._live[key].append(pick)
        return pick

    def turn(self, pick: Pick, resume: Callable[[], object]) -> Turn:
        """Whether *pick* goes in its role now; on LATER, *resume* runs when it is decided."""
        if pick not in self._live[pick.key]:
            return Turn.NEVER
        if self._newer_load(pick) is None:
            return Turn.NOW
        pick.resume = resume
        return Turn.LATER

    def loads(self, pick: Pick, receipt: UpdateReceipt | None) -> None:
        """The write of *receipt* put *pick* in its role and its load runs."""
        pick.loading = True
        pick.undo = [] if receipt is None else [receipt]

    def holds(self, pick: Pick) -> None:
        """*pick* is in its role for good, so every older pick ends."""
        live = self._live[pick.key]
        if pick in live:
            self._end(pick.key, live.index(pick) + 1)

    def fails(self, pick: Pick) -> list[UpdateReceipt]:
        """The load of *pick* failed; return the writes to undo now, newest first.

        While a newer pick loads, that pick takes them over. The caller undoes the
        writes, then calls ``resume_ready``.
        """
        live = self._live[pick.key]
        if pick not in live:
            return []
        newer = self._newer_load(pick)
        live.remove(pick)
        if newer is None:
            return pick.undo
        newer.undo += pick.undo
        return []

    def set_at_once(self, key: str) -> None:
        """The role *key* took a model with no load to wait for, so every pick ends."""
        self._end(key, len(self._live[key]))

    def picked_again(self, key: str) -> None:
        """The user picked the model that the role *key* holds; its load becomes the newest pick."""
        live = self._live[key]
        current = next((pick for pick in reversed(live) if pick.loading), None)
        if current is None:
            self.set_at_once(key)
            return
        live.remove(current)
        live.append(current)

    def resume_ready(self, key: str) -> None:
        """Let the picks that waited for a load ask for their turn again, newest first."""
        for pick in reversed(list(self._live[key])):
            _resume(pick)

    def _newer_load(self, pick: Pick) -> Pick | None:
        live = self._live[pick.key]
        return next((newer for newer in live[live.index(pick) + 1 :] if newer.loading), None)

    def _end(self, key: str, count: int) -> None:
        """Drop the oldest *count* picks; one that waited for its turn hears NEVER."""
        ended = self._live[key][:count]
        del self._live[key][:count]
        for pick in ended:
            _resume(pick)


def _resume(pick: Pick) -> None:
    resume, pick.resume = pick.resume, None
    if resume is not None:
        resume()

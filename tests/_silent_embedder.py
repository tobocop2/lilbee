"""An exit of the process beside a write whose embedder never answers."""

import contextlib
import threading
from collections.abc import Callable

from lilbee.runtime.lock import finish_writes_for_exit


class _Released(BaseException):
    """Ends the silent embedder once the test is over; no handler of a failed embed takes it."""


class SilentEmbedder:
    """An embedder that takes the request and never answers it."""

    def __init__(self) -> None:
        self.asked = threading.Event()
        self._over = threading.Event()

    def __call__(self, texts: list[str]) -> list[list[float]]:
        self.asked.set()
        self._over.wait(60)
        raise _Released

    def exit_ends_during(self, write: Callable[[], object]) -> bool:
        """Whether an exit that begins while *write* waits for this embedder comes to its end."""

        def run() -> None:
            with contextlib.suppress(_Released):
                write()

        writer = threading.Thread(target=run, daemon=True)
        leaver = threading.Thread(target=finish_writes_for_exit, daemon=True)
        writer.start()
        try:
            assert self.asked.wait(30)
            leaver.start()
            leaver.join(timeout=10)
            assert writer.is_alive()
            return not leaver.is_alive()
        finally:
            self._over.set()
            writer.join(timeout=30)

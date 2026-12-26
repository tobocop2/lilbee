"""Files that a forced exit deletes, because the exit skips the cleanup that would."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path


class ExitRemovals:
    """The temporary files of the writes in flight, removed when the process force-quits.

    ``os._exit`` skips ``finally`` blocks and atexit, so a write that is still running on
    another thread cannot remove its own temporary file. The exits of the app services (the
    Ctrl-C force quit, the straggler exit, the open-library exit and the exit limit) and the
    serve exit deadline call :meth:`remove_all` first. It takes no lock and starts no thread,
    so a signal handler may run it.
    """

    def __init__(self) -> None:
        self._paths: set[Path] = set()

    @contextmanager
    def hold(self, path: Path) -> Iterator[None]:
        """Register *path* for removal at a forced exit while the block runs."""
        self._paths.add(path)
        try:
            yield
        finally:
            self._paths.discard(path)

    def remove_all(self) -> None:
        """Delete every registered file; one that is gone or locked does not stop the rest."""
        for path in tuple(self._paths):
            with suppress(OSError):
                path.unlink(missing_ok=True)


exit_removals = ExitRemovals()

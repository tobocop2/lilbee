"""A stand-in for ``asyncio_loop.run`` that closes the coroutine it is handed."""

from __future__ import annotations

from collections.abc import Coroutine
from typing import Any
from unittest.mock import MagicMock


def closing_run(result: object = None, *, raises: BaseException | None = None) -> MagicMock:
    """Return a mock that closes the coroutine it is given, then returns ``result`` or raises."""

    def _run(coro: Coroutine[Any, Any, object]) -> object:
        coro.close()
        if raises is not None:
            raise raises
        return result

    return MagicMock(side_effect=_run)

"""Record the time limits that the code under test gives to its waits."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any


def recording_limits(wait: Callable[..., Any], limits: list[float]) -> Callable[..., Any]:
    """*wait* that appends to *limits* each time limit it gets."""

    def recorded(*args: Any, **kwargs: Any) -> Any:
        # A method recorded on its class also gets its object, which is no limit.
        given = (*args, *kwargs.values())
        limits.extend(limit for limit in given if isinstance(limit, (int, float)))
        return wait(*args, **kwargs)

    return recorded

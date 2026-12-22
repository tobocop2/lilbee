"""Finds patches left on the shared objects that lilbee modules hold."""

from __future__ import annotations

import inspect
import sys
from collections.abc import Iterator
from functools import cache
from types import FunctionType

_PACKAGE = "lilbee"


@cache
def _is_package_class(kind: type) -> bool:
    return kind.__module__.partition(".")[0] == _PACKAGE


@cache
def _is_method(kind: type, attribute: str) -> bool:
    found = inspect.getattr_static(kind, attribute, None)
    return isinstance(found, (FunctionType, staticmethod, classmethod))


def shared_objects() -> Iterator[tuple[str, object]]:
    """Each instance of a lilbee class that a loaded lilbee module holds, with its name."""
    seen: set[int] = set()
    for module_name, module in list(sys.modules.items()):
        if module_name.partition(".")[0] != _PACKAGE:
            continue
        for name, value in list(vars(module).items()):
            if not _is_package_class(type(value)) or isinstance(value, type):
                continue
            if id(value) not in seen:
                seen.add(id(value))
                yield f"{module_name}.{name}", value


def left_patches() -> list[tuple[str, object, str]]:
    """Each shared object attribute that hides a method of the object's class."""
    return [
        (name, shared, attribute)
        for name, shared in shared_objects()
        # An object with __slots__ has no __dict__ and cannot hold such an attribute.
        for attribute in list(getattr(shared, "__dict__", ()))
        if _is_method(type(shared), attribute)
    ]

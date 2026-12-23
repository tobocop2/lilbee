"""Finds the patches that a monkeypatch undo leaves on the shared objects lilbee holds."""

from __future__ import annotations

import gc
import inspect
import sys
from collections import deque
from collections.abc import Callable, Iterable, Iterator, Mapping
from functools import cache, lru_cache
from types import FunctionType, MappingProxyType, ModuleType

import pytest

_PACKAGE = "lilbee"
_CACHE_WRAPPER = type(lru_cache(len))
_COLLECTIONS = (list, tuple, set, frozenset, deque)


@cache
def _is_package_class(kind: type) -> bool:
    return kind.__module__.partition(".")[0] == _PACKAGE


@cache
def _is_method(kind: type, attribute: str) -> bool:
    # A dataclass field with a function as its default is instance data, not a method.
    if attribute in getattr(kind, "__dataclass_fields__", ()):
        return False
    found = inspect.getattr_static(kind, attribute, None)
    return isinstance(inspect.unwrap(found), FunctionType)


def _class_attributes(kind: type) -> Iterable[object]:
    if not _is_package_class(kind):
        return ()
    # Reserved names hold what Python and libraries generate, not shared objects.
    return [value for name, value in vars(kind).copy().items() if not name.startswith("__")]


def _instance_attributes(instance: object) -> Iterable[object]:
    return list(getattr(instance, "__dict__", {}).values())


def _keys_and_values(mapping: Mapping[object, object]) -> Iterable[object]:
    return [*mapping.keys(), *mapping.values()]


def _wrapped(method: staticmethod | classmethod) -> Iterable[object]:
    return (method.__func__,)


@cache
def _reader(kind: type) -> Callable[..., Iterable[object]] | None:
    """How to read what a value of this type holds, or None when there is nothing to search."""
    readers: list[tuple[bool, Callable[..., Iterable[object]]]] = [
        (issubclass(kind, type), _class_attributes),
        (_is_package_class(kind), _instance_attributes),
        (issubclass(kind, (dict, MappingProxyType)), _keys_and_values),
        (issubclass(kind, _COLLECTIONS), list),
        (issubclass(kind, (staticmethod, classmethod)), _wrapped),
        (kind is _CACHE_WRAPPER, gc.get_referents),
    ]
    return next((read for applies, read in readers if applies), None)


def shared_objects() -> Iterator[tuple[str, object]]:
    """Each lilbee instance that a lilbee module keeps, with the module name that leads to it.

    The search goes through containers, class attributes, function caches and instance
    attributes. It does not see an object that only a closure, a slot or a weak reference holds.
    """
    seen: set[int] = set()
    pending: deque[tuple[str, str, object]] = deque()

    def queue(module_name: str, name: str, value: object) -> None:
        if _reader(type(value)) is not None and id(value) not in seen:
            seen.add(id(value))
            pending.append((module_name, name, value))

    for module_name, module in list(sys.modules.items()):
        if module_name.partition(".")[0] == _PACKAGE:
            for name, value in vars(module).copy().items():
                if not name.startswith("__"):
                    queue(module_name, name, value)
    while pending:
        module_name, name, value = pending.popleft()
        if not isinstance(value, type) and _is_package_class(type(value)):
            yield f"{module_name}.{name}", value
        for held in _reader(type(value))(value):
            queue(module_name, name, held)


def _hides_method(target: object, attribute: str) -> bool:
    if isinstance(target, (type, ModuleType)):
        return False
    # An object with __slots__ has no __dict__ and cannot hold such an attribute.
    return attribute in getattr(target, "__dict__", ()) and _is_method(type(target), attribute)


class _UndoWatch:
    """Notes each method that a monkeypatch undo leaves on an object."""

    def __init__(self) -> None:
        self._left: list[tuple[object, str]] = []

    def watch(self, undo: Callable[[pytest.MonkeyPatch], None]) -> Callable[..., None]:
        def undo_and_note(patch: pytest.MonkeyPatch) -> None:
            # pytest has no public list of what a MonkeyPatch changed.
            patched = [(target, attribute) for target, attribute, _ in patch._setattr]
            undo(patch)
            self._left.extend(entry for entry in patched if _hides_method(*entry))

        return undo_and_note

    def take(self) -> list[tuple[object, str]]:
        left, self._left = self._left, []
        return [entry for entry in left if _hides_method(*entry)]


_undo_watch = _UndoWatch()
pytest.MonkeyPatch.undo = _undo_watch.watch(pytest.MonkeyPatch.undo)


def left_patches() -> list[tuple[str, object, str]]:
    """Each method left on a shared object by an undo since the last call."""
    left = {(id(target), attribute): target for target, attribute in _undo_watch.take()}
    if not left:
        return []
    holders = {id(shared): holder for holder, shared in shared_objects()}
    return [
        (holders[key], target, attribute)
        for (key, attribute), target in left.items()
        if key in holders
    ]

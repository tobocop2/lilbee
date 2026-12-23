"""A patch on a shared lilbee object fails the test that leaves it."""

from __future__ import annotations

import sys
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache, lru_cache
from types import MappingProxyType, ModuleType

import pytest

from lilbee.app import services
from lilbee.cli.app import console
from lilbee.cli.commands import serve_logging
from lilbee.data.extract.backends import tokenizer
from lilbee.providers.fleet import child_guard, engine_index, planning
from lilbee.runtime import exit_removals
from lilbee.server import auth
from tests._shared_patch_probe import left_patches, shared_objects

_SHARED = [
    pytest.param(services._lifecycle, id="engine-lifecycle"),
    pytest.param(planning._read_device_cache, id="device-cache"),
    pytest.param(planning._plan_probe_store, id="probe-store"),
    pytest.param(child_guard._spawner, id="lifetime-spawner"),
    pytest.param(auth.session_manager, id="session-manager"),
    pytest.param(engine_index.PUBLISHED, id="published-engine-index"),
    pytest.param(console, id="plain-console"),
    pytest.param(exit_removals.exit_removals, id="exit-removals"),
    pytest.param(serve_logging._fault_log, id="serve-fault-log"),
    pytest.param(tokenizer.provider_tokenizers, id="provider-tokenizers"),
]

_HOLDER_MODULE = "lilbee._probe_holders"


class _Held:
    def read(self) -> int:
        return 1

    @lru_cache  # noqa: B019  # the probe must see a patch on a cached method
    def cached_read(self) -> int:
        return 1


def _package_class(name: str, **namespace: object) -> type:
    return type(name, (), {"__module__": _HOLDER_MODULE, **namespace})


def _owner(held: object) -> object:
    owner = _package_class("Owner")()
    vars(owner)["held"] = held
    return owner


def _cached_factory(held: object) -> object:
    factory = cache(lambda: held)
    factory()
    return factory


def _bounded_factory(held: object) -> object:
    factory = lru_cache(maxsize=2)(lambda: held)
    factory()
    return factory


_HOLDERS: list[Callable[[object], object]] = [
    lambda held: held,
    lambda held: {"key": held},
    lambda held: {held: "value"},
    lambda held: MappingProxyType({"key": held}),
    lambda held: [held],
    lambda held: _package_class("ClassAttribute", held=held),
    lambda held: _package_class("Outer", inner=_package_class("Inner", held=held)),
    lambda held: _package_class("CachedStatic", make=staticmethod(_cached_factory(held))),
    _cached_factory,
    _bounded_factory,
    _owner,
]
_HOLDER_IDS = [
    "module-name",
    "dict-value",
    "dict-key",
    "read-only-mapping",
    "list",
    "class-attribute",
    "nested-class",
    "cached-static-method",
    "cache",
    "bounded-cache",
    "instance-attribute",
]

_INNER_CONFTEST = """
from tests.conftest import pytest_runtest_teardown  # noqa: F401
"""

_INNER_TEST = """
import pytest

from lilbee.server.auth import session_manager


def test_a_patch_on_the_object(monkeypatch):
    monkeypatch.setattr(session_manager, "validate", lambda *_: True)


def test_the_next_test_gets_the_object_without_it():
    assert "validate" not in vars(session_manager)


def test_a_patch_on_the_class(monkeypatch):
    monkeypatch.setattr(type(session_manager), "validate", lambda *_: True)


@pytest.fixture
def broken_teardown():
    yield
    raise RuntimeError("the fixture teardown failed")


def test_a_patch_with_a_failing_teardown(broken_teardown, monkeypatch):
    monkeypatch.setattr(session_manager, "validate", lambda *_: True)


def test_the_test_after_a_failing_teardown():
    assert "validate" not in vars(session_manager)
"""


@pytest.mark.parametrize("shared", _SHARED)
def test_the_probe_reads_the_shared_object(shared: object) -> None:
    assert any(found is shared for _, found in shared_objects())


def test_an_undone_object_patch_is_found_and_a_class_patch_is_not() -> None:
    manager = auth.session_manager
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(type(manager), "validate", lambda *_: True)
    assert left_patches() == []
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(manager, "validate", lambda *_: True)
    found = [(shared, attribute) for _, shared, attribute in left_patches()]
    vars(manager).pop("validate")
    assert found == [(manager, "validate")]


@pytest.mark.parametrize("method", ["read", "cached_read"])
@pytest.mark.parametrize("hold", _HOLDERS, ids=_HOLDER_IDS)
def test_a_patch_is_found_behind_each_holder(
    hold: Callable[[object], object], method: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    methods = {name: _Held.__dict__[name] for name in ("read", "cached_read")}
    held = _package_class("Held", **methods)()
    module = ModuleType(_HOLDER_MODULE)
    vars(module)["holder"] = hold(held)
    monkeypatch.setitem(sys.modules, _HOLDER_MODULE, module)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(held, method, lambda: 2)
    found = [(shared, attribute) for _, shared, attribute in left_patches()]
    vars(held).pop(method)
    assert found == [(held, method)]


def test_a_function_in_a_dataclass_field_is_not_a_patch(monkeypatch: pytest.MonkeyPatch) -> None:
    def positive(number: int) -> bool:
        return number > 0

    @dataclass
    class Check:
        accepts: Callable[[int], bool] = positive

    Check.__module__ = _HOLDER_MODULE
    module = ModuleType(_HOLDER_MODULE)
    check = Check()
    vars(module)["holder"] = check
    monkeypatch.setitem(sys.modules, _HOLDER_MODULE, module)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(check, "accepts", lambda _: True)
    assert left_patches() == []


def test_a_patch_on_an_object_that_lilbee_does_not_hold_is_not_reported() -> None:
    held = _package_class("Held", read=_Held.read)()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(held, "read", lambda: 2)
    assert "read" in vars(held)
    assert left_patches() == []


def test_the_suite_fails_the_test_that_leaves_a_patch(pytester: pytest.Pytester) -> None:
    pytester.makeconftest(_INNER_CONFTEST)
    pytester.makepyfile(_INNER_TEST)

    result = pytester.runpytest_inprocess("-p", "no:cacheprovider", "-p", "no:randomly")

    result.assert_outcomes(passed=5, errors=2)
    left = "*SessionManager.validate held by *session_manager. Patch its class instead.*"
    result.stdout.fnmatch_lines([left, "*the fixture teardown failed*", left])

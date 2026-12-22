"""A patch on a shared lilbee object fails the test that leaves it."""

from __future__ import annotations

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

_INNER_CONFTEST = """
from tests.conftest import pytest_runtest_teardown  # noqa: F401
"""

_INNER_TEST = """
from lilbee.server.auth import session_manager


def test_a_patch_on_the_object(monkeypatch):
    monkeypatch.setattr(session_manager, "validate", lambda *_: True)


def test_the_next_test_gets_the_object_without_it():
    assert "validate" not in vars(session_manager)


def test_a_patch_on_the_class(monkeypatch):
    monkeypatch.setattr(type(session_manager), "validate", lambda *_: True)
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


def test_the_suite_fails_the_test_that_leaves_a_patch(pytester: pytest.Pytester) -> None:
    pytester.makeconftest(_INNER_CONFTEST)
    pytester.makepyfile(_INNER_TEST)

    result = pytester.runpytest_inprocess("-p", "no:cacheprovider", "-p", "no:randomly")

    result.assert_outcomes(passed=3, errors=1)
    result.stdout.fnmatch_lines(["*session_manager.validate. Patch its class instead.*"])

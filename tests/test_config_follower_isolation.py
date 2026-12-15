"""A config.toml follower built outside a test never reaches the tests that run after it."""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from lilbee.app import services as svc_mod
from lilbee.app.config_follow import ConfigFileFollower
from lilbee.core.config.keys import PROVIDER_SWITCHING_KEYS


@pytest.fixture(scope="module")
def module_follower() -> Iterator[ConfigFileFollower]:
    """A long-running follower built by a module-scoped fixture, as a server app builds one."""
    follower = svc_mod.follow_config_long_running(PROVIDER_SWITCHING_KEYS, keeper="the server")
    yield follower
    svc_mod._state.follower = None


def test_a_follower_a_module_fixture_built_is_gone_when_the_test_starts(
    module_follower: ConfigFileFollower,
) -> None:
    assert module_follower.long_running
    assert module_follower.hold == PROVIDER_SWITCHING_KEYS
    assert svc_mod._state.follower is None


def test_a_one_off_follower_replaces_none_after_a_module_fixture_built_a_long_running_one(
    module_follower: ConfigFileFollower,
) -> None:
    svc_mod.follow_config_one_off(frozenset({"num_ctx"}))
    follower = svc_mod._state.follower
    assert follower is not None
    assert follower is not module_follower
    assert not follower.long_running


def test_a_follower_a_test_builds_is_gone_when_the_next_test_starts() -> None:
    assert svc_mod._state.follower is None
    svc_mod.follow_config_long_running(frozenset(), keeper="the TUI")
    assert svc_mod._state.follower is not None


def test_the_test_after_a_follower_builder_starts_with_none() -> None:
    assert svc_mod._state.follower is None

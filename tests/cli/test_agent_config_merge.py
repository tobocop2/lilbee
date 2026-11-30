"""Tests for writing a lilbee config fragment into a user's agent config."""

from __future__ import annotations

from lilbee.app.agent_configs.merge import prune_lilbee, replace_lilbee_keys


def test_prune_removes_only_lilbee_entry():
    base = {"mcp": {"lilbee": {"url": "x"}, "other": {"url": "y"}}}
    prune_lilbee(base, "mcp")
    assert base["mcp"] == {"other": {"url": "y"}}


def test_prune_noop_when_absent():
    base = {"mcp": {"other": {"url": "y"}}}
    prune_lilbee(base, "mcp")
    assert base["mcp"] == {"other": {"url": "y"}}
    prune_lilbee({}, "mcp")  # missing container is a no-op


def test_replace_swaps_owned_entry_whole_and_keeps_siblings():
    base = {
        "providers": {"lilbee": {"api": "old", "base_url": "old"}, "other": {"api": "x"}},
        "model": {"base_url": "old", "default": "a"},
        "theme": "dark",
    }
    fragment = {"providers": {"lilbee": {"api": "new"}}, "model": {"default": "b"}}
    replace_lilbee_keys(base, fragment, shared=("providers",))
    assert base["providers"] == {"lilbee": {"api": "new"}, "other": {"api": "x"}}
    assert base["model"] == {"default": "b"}
    assert base["theme"] == "dark"


def test_replace_creates_missing_shared_container():
    base: dict = {}
    replace_lilbee_keys(base, {"providers": {"lilbee": {"api": "n"}}}, shared=("providers",))
    assert base == {"providers": {"lilbee": {"api": "n"}}}


def test_replace_overwrites_non_dict_shared_container():
    base = {"providers": "junk"}
    replace_lilbee_keys(base, {"providers": {"lilbee": {"api": "n"}}}, shared=("providers",))
    assert base == {"providers": {"lilbee": {"api": "n"}}}


def test_replace_is_idempotent():
    fragment = {"providers": {"lilbee": {"api": "n"}}, "model": "lilbee/x"}
    shared = ("providers",)
    once = replace_lilbee_keys({}, fragment, shared=shared)
    twice = replace_lilbee_keys(once, fragment, shared=shared)
    assert twice == {"providers": {"lilbee": {"api": "n"}}, "model": "lilbee/x"}

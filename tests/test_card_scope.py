"""The cards a launch allocates on, read from its device env."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from lilbee.providers.fleet import card_scope as card_scope_mod
from lilbee.providers.fleet.card_scope import (
    VISIBLE_DEVICE_ENV_VARS,
    CardKey,
    CardScope,
    card_scope,
    pinned_cards,
)

_CUDA = "CUDA_VISIBLE_DEVICES"


def _on(monkeypatch: pytest.MonkeyPatch, platform: str) -> None:
    monkeypatch.setattr(card_scope_mod, "sys", SimpleNamespace(platform=platform))


class TestCardKey:
    def test_the_token_names_the_backend_and_the_device(self) -> None:
        assert CardKey(_CUDA, "1").token == "CUDA_VISIBLE_DEVICES=1"

    def test_the_lock_name_holds_no_character_a_file_system_refuses(self) -> None:
        key = CardKey("ONEAPI_DEVICE_SELECTOR", "level_zero:0")
        assert key.lock_name == "card-ONEAPI_DEVICE_SELECTOR-level_zero_0.lock"

    def test_two_cards_never_share_a_lock_file(self) -> None:
        names = {
            CardKey(var, device).lock_name for var in VISIBLE_DEVICE_ENV_VARS for device in "01"
        }
        assert len(names) == len(VISIBLE_DEVICE_ENV_VARS) * 2


class TestPinnedCards:
    def test_one_key_per_listed_device(self) -> None:
        assert pinned_cards({_CUDA: "0, 1"}) == {CardKey(_CUDA, "0"), CardKey(_CUDA, "1")}

    def test_every_backend_variable_is_read(self) -> None:
        assert VISIBLE_DEVICE_ENV_VARS
        for var in VISIBLE_DEVICE_ENV_VARS:
            assert pinned_cards({var: "3"}) == {CardKey(var, "3")}

    def test_an_empty_value_and_an_absent_variable_pin_nothing(self) -> None:
        assert pinned_cards({_CUDA: ""}) == frozenset()
        assert pinned_cards({"PATH": "/bin"}) == frozenset()


class TestCardScope:
    def test_a_pinned_launch_allocates_on_its_cards(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _on(monkeypatch, "linux")
        assert card_scope({_CUDA: "0"}) == CardScope(cards=frozenset({CardKey(_CUDA, "0")}))

    def test_a_launch_pinned_to_no_card_allocates_on_none(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _on(monkeypatch, "linux")
        assert card_scope({_CUDA: ""}).is_empty

    def test_an_unpinned_launch_sees_every_card(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _on(monkeypatch, "linux")
        assert card_scope({}) == CardScope(every_card=True)

    def test_an_unpinned_launch_on_macos_shares_the_one_memory_pool(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _on(monkeypatch, "darwin")
        assert card_scope({}).is_empty

    def test_a_pinned_launch_on_macos_still_names_its_cards(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _on(monkeypatch, "darwin")
        assert card_scope({_CUDA: "0"}).cards == {CardKey(_CUDA, "0")}


class TestOverlap:
    zero = CardScope(cards=frozenset({CardKey(_CUDA, "0")}))
    one = CardScope(cards=frozenset({CardKey(_CUDA, "1")}))
    both = CardScope(cards=frozenset({CardKey(_CUDA, "0"), CardKey(_CUDA, "1")}))
    every = CardScope(every_card=True)
    none = CardScope()

    @pytest.mark.parametrize(
        ("left", "right", "expected"),
        [
            ("zero", "zero", True),
            ("zero", "both", True),
            ("zero", "one", False),
            ("zero", "every", True),
            ("every", "zero", True),
            ("every", "every", True),
            ("none", "every", False),
            ("every", "none", False),
            ("none", "zero", False),
            ("none", "none", False),
        ],
    )
    def test_two_launches_share_a_card_when_a_pin_or_an_open_view_meets(
        self, left: str, right: str, expected: bool
    ) -> None:
        assert getattr(self, left).overlaps(getattr(self, right)) is expected

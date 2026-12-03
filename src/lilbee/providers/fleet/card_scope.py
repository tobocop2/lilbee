"""The cards one engine launch can allocate on, read from the device env the launch pins."""

from __future__ import annotations

import re
import sys
from collections.abc import Mapping
from dataclasses import dataclass

from lilbee.providers.fleet.gpu_env import (
    CUDA_VISIBLE_VAR,
    HIP_VISIBLE_VAR,
    ONEAPI_SELECTOR_VAR,
    ROCR_VISIBLE_VAR,
    VK_VISIBLE_VAR,
)

# Env vars a launch pins its devices with, one per backend (Metal has none).
VISIBLE_DEVICE_ENV_VARS = (
    CUDA_VISIBLE_VAR,
    ROCR_VISIBLE_VAR,
    HIP_VISIBLE_VAR,
    VK_VISIBLE_VAR,
    ONEAPI_SELECTOR_VAR,
)
# Every launch takes this host-wide lock while it takes its card locks; a launch that cannot
# read the card list holds it until its engine answers.
HOST_LOCK_NAME = "card-any.lock"
CARD_LOCK_GLOB = "card-*.lock"
_UNSAFE_NAME_CHARS = re.compile(r"[^A-Za-z0-9._-]")


@dataclass(frozen=True, order=True)
class CardKey:
    """One card as a backend's device variable names it."""

    var: str
    device: str

    @property
    def token(self) -> str:
        """The backend-qualified name of the card, ``VAR=device``."""
        return f"{self.var}={self.device}"

    @property
    def lock_name(self) -> str:
        """The file name of this card's launch lock; safe on every file system."""
        return _UNSAFE_NAME_CHARS.sub("_", f"card-{self.var}-{self.device}.lock")


@dataclass(frozen=True)
class CardScope:
    """The cards a launch allocates on: the cards it pins, or every card when it pins none."""

    cards: frozenset[CardKey] = frozenset()
    every_card: bool = False

    @property
    def is_empty(self) -> bool:
        """Whether the launch allocates on no card, so it needs no launch lock."""
        return not self.every_card and not self.cards

    def overlaps(self, other: CardScope) -> bool:
        """Whether a launch of this scope and one of *other* can allocate on the same card."""
        if self.is_empty or other.is_empty:
            return False
        if self.every_card or other.every_card:
            return True
        return not self.cards.isdisjoint(other.cards)


def pinned_cards(env: Mapping[str, str]) -> frozenset[CardKey]:
    """The cards *env* pins, one per device a visibility variable lists."""
    return frozenset(
        CardKey(var, part.strip())
        for var in VISIBLE_DEVICE_ENV_VARS
        if (value := env.get(var))
        for part in value.split(",")
    )


def card_scope(env: Mapping[str, str]) -> CardScope:
    """The scope of a launch that runs with *env* added to the environment.

    A variable set to an empty value pins the launch to no card (a CPU launch). A launch
    that pins nothing on macOS runs on Metal, which shares one memory pool with the host
    and needs no per-card lock.
    """
    cards = pinned_cards(env)
    if cards:
        return CardScope(cards=cards)
    if any(var in env for var in VISIBLE_DEVICE_ENV_VARS) or sys.platform == "darwin":
        return CardScope()
    return CardScope(every_card=True)

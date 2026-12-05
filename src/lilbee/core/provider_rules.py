"""The provider-layer rules that the config validators call, supplied by the package root."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ProviderRules:
    """What the config validators need from the layers above core.

    ``lilbee/__init__.py`` installs the rules before any config module loads, so
    core never imports the layer that owns them.
    """

    canonical_model_ref: Callable[[str], str]
    model_field_refusal: Callable[[str, str], str | None]
    normalize_placement: Callable[[Any], str | None]
    local_server_example_url: Callable[[str], str]


class _Installed:
    """The one set of rules in force."""

    rules: ProviderRules | None = None


def install(rules: ProviderRules) -> None:
    """Make *rules* the set that the config validators call."""
    _Installed.rules = rules


def installed() -> ProviderRules:
    """The rules in force; raises when the package root has installed none."""
    rules = _Installed.rules
    if rules is None:
        raise RuntimeError("No provider rules are installed; import lilbee before its config.")
    return rules

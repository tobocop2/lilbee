"""Installs the provider rules into core, which sits below the providers.

The package root runs this before any config module loads. Each rule loads its
provider module on first call, so importing lilbee loads no provider code.
"""

from __future__ import annotations

from typing import Any

from lilbee.core.provider_rules import ProviderRules, install


def _canonical_model_ref(ref: str) -> str:
    from lilbee.providers.model_ref import canonical_model_ref

    return canonical_model_ref(ref)


def _model_field_refusal(field: str, ref: str) -> str | None:
    from lilbee.providers.config_rules import model_field_refusal

    return model_field_refusal(field, ref)


def _normalize_placement(value: Any) -> str | None:
    from lilbee.providers.fleet.placement_spec import normalize_placement

    return normalize_placement(value)


def _local_server_example_url(field: str) -> str:
    from lilbee.providers.config_rules import local_server_example_url

    return local_server_example_url(field)


install(
    ProviderRules(
        canonical_model_ref=_canonical_model_ref,
        model_field_refusal=_model_field_refusal,
        normalize_placement=_normalize_placement,
        local_server_example_url=_local_server_example_url,
    )
)

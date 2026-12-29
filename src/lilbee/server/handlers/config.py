"""Config read/update handlers for the HTTP server."""

from __future__ import annotations

import asyncio
import copy
import functools
from typing import Any

from pydantic_core import PydanticUndefined

from lilbee.app.settings import (
    SettingInfo,
    apply_settings_update,
    list_settings,
    profile_defaults,
    provider_reset_refused_message,
    requires_services_reset,
    reset_settings,
    setting_sources,
)
from lilbee.config_meta import (
    MODEL_ROLE_FIELDS as _MODEL_ROLE_FIELDS,
)
from lilbee.config_meta import (
    PUBLIC_CONFIG_FIELDS as _PUBLIC_CONFIG_FIELDS,
)
from lilbee.config_meta import (
    SETTABLE_FROM,
    WRITABLE_CONFIG_FIELDS,
)
from lilbee.core.client_text import for_client
from lilbee.core.config import Config, cfg
from lilbee.core.config.enums import SettingCaller
from lilbee.server.models import (
    ConfigFieldSchema,
    ConfigResponse,
    ConfigSchemaResponse,
    ConfigSourcesResponse,
    ConfigUpdateResponse,
)


async def update_config(updates: dict[str, Any]) -> ConfigUpdateResponse:
    """Partial update of writable config fields.

    Delegates validation, snapshot/rollback, persistence, and cache
    invalidation to ``app.settings.apply_settings_update`` so HTTP, MCP,
    CLI, and the TUI share one write boundary. Model role writes are
    refused at this surface because PUT /api/models/<role> already
    handles them with an install-availability check.

    A provider switch rebuilds the shared Services singleton, unsafe while other
    clients have in-flight requests, so it is refused on the always-concurrent
    HTTP server; do it from the CLI instead.
    """
    if requires_services_reset(updates):
        raise for_client(ValueError(provider_reset_refused_message("Switching")))
    result = await asyncio.to_thread(
        apply_settings_update,
        updates,
        allow_model_roles=False,
        caller=SettingCaller.CLIENT,
    )
    return ConfigUpdateResponse.from_result(result)


async def reset_config(keys: list[str]) -> ConfigUpdateResponse:
    """Remove each key from config.toml so its value falls back to the next source.

    Refuses the same keys PATCH /api/config refuses: a provider switch, the
    model role slots and the settings that only a person at the computer changes.
    """
    if requires_services_reset(dict.fromkeys(keys)):
        raise for_client(ValueError(provider_reset_refused_message("Resetting")))
    result = await asyncio.to_thread(
        reset_settings, keys, allow_model_roles=False, caller=SettingCaller.CLIENT
    )
    return ConfigUpdateResponse.from_result(result)


async def get_config() -> ConfigResponse:
    """Return all user-facing configuration values."""
    dumped = cfg.model_dump()
    result = {k: v for k, v in dumped.items() if k in _PUBLIC_CONFIG_FIELDS}
    return ConfigResponse(**result)


async def get_config_sources() -> ConfigSourcesResponse:
    """Return the source of every value GET /api/config answers."""
    sources = await asyncio.to_thread(setting_sources)
    return ConfigSourcesResponse(
        sources={k: v for k, v in sources.items() if k in _PUBLIC_CONFIG_FIELDS}
    )


@functools.cache
def _compute_config_defaults() -> dict[str, Any]:
    """Materialize Config defaults once per process."""
    defaults: dict[str, Any] = {}
    for name, info in Config.model_fields.items():
        # The writable conjunct is redundant today (every public field is
        # writable or a model role) but keeps a future public-but-not-writable
        # field out of this payload.
        is_writable_public = name in WRITABLE_CONFIG_FIELDS and name in _PUBLIC_CONFIG_FIELDS
        if not is_writable_public and name not in _MODEL_ROLE_FIELDS:
            continue
        value = info.get_default(call_default_factory=True)
        if value is PydanticUndefined:  # pragma: no cover
            continue
        defaults[name] = value
    return defaults


async def get_config_defaults() -> ConfigResponse:
    """Return the default of every public config field.

    Covers writable fields (resettable via PATCH /api/config) and the
    model-role fields (resettable via PUT /api/models/<role>). A value the
    active profile sets replaces the built-in, as in ``lilbee settings list``,
    because a reset falls back to it.

    Deepcopies the cached dict so callers that mutate the response
    (list-valued fields like ``crawl_exclude_patterns``) cannot poison
    subsequent calls.
    """
    defaults = copy.deepcopy(_compute_config_defaults())
    profile = await asyncio.to_thread(profile_defaults)
    defaults.update({key: value for key, value in profile.items() if key in defaults})
    return ConfigResponse(**defaults)


def _field_schema(info: SettingInfo) -> ConfigFieldSchema:
    """Render one setting's metadata for the wire.

    ``writable`` is the PATCH /api/config contract, so it is false for the
    model role slots, which PUT /api/models/<role> owns, and for a setting that
    only a person at the computer changes.
    """
    return ConfigFieldSchema(
        key=info.key,
        type=info.type,
        nullable=info.nullable,
        writable=(
            info.key in WRITABLE_CONFIG_FIELDS and SETTABLE_FROM[info.key] <= SettingCaller.CLIENT
        ),
        reindex_required=info.reindex_required,
        group=info.group,
        help=info.help_text,
        choices=list(info.choices) if info.choices else None,
        advanced=info.advanced,
    )


async def get_config_schema() -> ConfigSchemaResponse:
    """Return per-field metadata for every public configuration field.

    The field list comes from the same settings boundary that MCP
    ``settings_list`` reads, so a new setting appears here with no route
    change and no restated value set.
    """
    infos = await asyncio.to_thread(list_settings)
    return ConfigSchemaResponse(fields=[_field_schema(info) for info in infos])

"""Field-set metadata derived from :class:`lilbee.config.Config`."""

from __future__ import annotations

import types
from typing import Union, get_args, get_origin

from pydantic.fields import FieldInfo

from lilbee.core.config import Config
from lilbee.core.config.enums import SettingCaller
from lilbee.core.config.model import SERVICE_ONLY_FIELDS as SERVICE_ONLY_FIELDS
from lilbee.providers.roles import MODEL_ROLE_FIELDS


def _get_extra(info: FieldInfo, key: str, default: bool = False) -> bool:
    """Read a boolean flag from a field's ``json_schema_extra``."""
    extra = info.json_schema_extra
    if isinstance(extra, dict):
        return bool(extra.get(key, default))
    return default


def _is_nullable(info: FieldInfo) -> bool:
    """Return True if ``None`` is part of the field's type union."""
    origin = get_origin(info.annotation)
    if origin is Union or origin is types.UnionType:
        return type(None) in get_args(info.annotation)
    return False


def _least_trusted_caller(info: FieldInfo) -> SettingCaller:
    """The mark that ``ConfigField(settable_from=...)`` left on a field."""
    extra = info.json_schema_extra
    # pydantic types json_schema_extra as a dict or a callable; ConfigField always sets a dict
    name = extra.get("settable_from") if isinstance(extra, dict) else None
    return SettingCaller.AGENT if name is None else SettingCaller[str(name)]


def _derive_field_sets() -> tuple[
    types.MappingProxyType[str, bool], frozenset[str], frozenset[str]
]:
    """Derive writable, reindex, and public field sets from Config metadata."""
    writable: dict[str, bool] = {}
    reindex: set[str] = set()
    public: set[str] = set()
    for name, info in Config.model_fields.items():
        if _get_extra(info, "writable"):
            writable[name] = _is_nullable(info)
            if not _get_extra(info, "write_only") and _get_extra(info, "public", default=True):
                public.add(name)
            if _get_extra(info, "reindex"):
                reindex.add(name)
        elif name in MODEL_ROLE_FIELDS:
            public.add(name)
    return types.MappingProxyType(writable), frozenset(reindex), frozenset(public)


WRITABLE_CONFIG_FIELDS, REINDEX_FIELDS, PUBLIC_CONFIG_FIELDS = _derive_field_sets()

# Settings of a type no environment string parses into, so no variable sets them.
ENV_UNSETTABLE_FIELDS = frozenset(
    name
    for name, info in Config.model_fields.items()
    if not _get_extra(info, "from_env", default=True)
)

# The least trusted caller that can change each setting.
SETTABLE_FROM = types.MappingProxyType(
    {name: _least_trusted_caller(info) for name, info in Config.model_fields.items()}
)

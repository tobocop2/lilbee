"""Pydantic ``Field`` wrapper with lilbee-specific schema metadata."""

from typing import Any

from pydantic import Field

from .enums import ProfileScope, SettingCaller


def ConfigField(  # noqa: N802  pydantic Field wrapper; matches Field's PascalCase
    *args: Any,
    writable: bool = False,
    reindex: bool = False,
    write_only: bool = False,
    header_value: bool = False,
    public: bool = True,
    derived: bool = False,
    profile: ProfileScope | None = None,
    from_env: bool = True,
    settable_from: SettingCaller = SettingCaller.AGENT,
    **kwargs: Any,
) -> Any:
    """Wrap pydantic ``Field`` and attach metadata via ``json_schema_extra``.

    ``header_value`` marks a secret that travels in an HTTP header; the settings write refuses
    a value that a header cannot carry.
    ``derived`` marks a field whose default means lilbee computes the value at runtime.
    ``profile`` marks a field a profile may hold, and the part of lilbee it tunes.
    ``settable_from`` is the least trusted caller that can change the field. A field that
    names a path, a program or an address, or that is a system prompt, takes
    ``CLIENT`` or ``HOST``.
    """
    extra: dict[str, bool | str] = {"settable_from": settable_from.name}
    if writable:
        extra["writable"] = True
    if derived:
        extra["derived"] = True
    if reindex:
        extra["reindex"] = True
    if write_only:
        extra["write_only"] = True
    if header_value:
        extra["header_value"] = True
    if not public:
        extra["public"] = False
    if profile is not None:
        extra["profile"] = profile.value
    if not from_env:
        extra["from_env"] = False
    # Merge rather than assign: a caller passing its own json_schema_extra
    # had it silently dropped, with lilbee's flags winning.
    supplied = kwargs.get("json_schema_extra")
    kwargs["json_schema_extra"] = {**supplied, **extra} if isinstance(supplied, dict) else extra
    return Field(*args, **kwargs)

"""Provider-layer checks that the config validators and the write paths share."""

from __future__ import annotations

from lilbee.catalog.refs import model_format
from lilbee.catalog.types import ModelFormat
from lilbee.providers.local_servers import LOCAL_SERVERS
from lilbee.providers.roles import MODEL_FIELD_TO_ROLE


def model_field_refusal(field: str, ref: str) -> str | None:
    """Why the mlx engine cannot serve *ref* for the role that *field* sets, or None.

    A blank ref names no format, so it returns before the mlx engine loads.
    """
    if not ref or model_format(ref) is not ModelFormat.MLX:
        return None
    from lilbee.providers.fleet.engines import mlx

    role = MODEL_FIELD_TO_ROLE.get(field)
    return None if role is None else mlx.role_refusal(role, ref)


def local_server_example_url(field: str) -> str:
    """The default address of the local server that the "<server key>_base_url" *field* sets."""
    return next(s for s in LOCAL_SERVERS if f"{s.key}_base_url" == field).default_base_url

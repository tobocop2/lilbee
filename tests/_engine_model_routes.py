"""Shared calls for the tests of the engine routes that read and write the choice per model."""

from __future__ import annotations

from typing import Any

from lilbee.core import settings
from lilbee.core.config import cfg
from lilbee.server.routes import engines as routes
from lilbee.server.routes.general import config_route
from tests._litestar_test_client import create_test_client

OTHER_REF = "org/other/other-Q4_0.gguf"
ROUTES = [
    routes.engine_options_route,
    routes.engine_use_model_route,
    routes.engine_choices_route,
    routes.engine_rows_route,
    config_route,
]


def rest(
    method: str,
    path: str,
    body: dict[str, Any] | None = None,
    params: dict[str, str] | None = None,
) -> tuple[int, Any]:
    with create_test_client(ROUTES, debug=False) as client:
        res = client.request(method, path, json=body, params=params)
        return res.status_code, res.json()


def stored(key: str) -> object:
    return settings.load(cfg.data_root).get(key)

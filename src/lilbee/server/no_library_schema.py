"""Publish in the OpenAPI schema which routes answer without an open library."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from litestar.openapi.spec import Operation
from litestar.plugins import InitPlugin

from lilbee.server.auth import iter_http_handlers
from lilbee.server.routes.engines import NO_LIBRARY_KEY

if TYPE_CHECKING:
    from litestar.config.app import AppConfig

NO_LIBRARY_EXTENSION = "x-lilbee-no-library"


@dataclass
class NoLibraryOperation(Operation):
    """An operation that carries the no-library extension."""

    def to_schema(self) -> dict[str, Any]:
        """Return the operation schema with the extension set."""
        return {**super().to_schema(), NO_LIBRARY_EXTENSION: True}


class NoLibrarySchemaPlugin(InitPlugin):
    """Publish the no-library extension on every route that declares the opt key."""

    def on_app_init(self, app_config: AppConfig) -> AppConfig:
        for handler in iter_http_handlers(app_config.route_handlers):
            if handler.opt.get(NO_LIBRARY_KEY):
                handler.operation_class = NoLibraryOperation
        return app_config

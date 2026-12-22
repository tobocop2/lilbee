"""Verify ``create_app`` serves the engine routes for the model choice and the install stream."""

from __future__ import annotations

from lilbee.server.app import create_app

EXPECTED = {
    ("GET", "/api/engines/options"),
    ("PUT", "/api/engines/models"),
    ("GET", "/api/engines/choices"),
    ("GET", "/api/engines/rows"),
    ("POST", "/api/engines/install/stream"),
    ("POST", "/api/engines/install/cancel"),
    ("POST", "/api/engines/update/stream"),
    ("POST", "/api/engines/update/cancel"),
}


def test_the_app_serves_the_engine_model_and_stream_routes() -> None:
    served = {
        (method, route.path)
        for route in create_app().routes
        for method in getattr(route, "methods", ())
    }
    assert served >= EXPECTED

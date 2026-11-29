"""Verify ``create_app`` serves the four engine routes that read and write the choice per model."""

from __future__ import annotations

from lilbee.server.app import create_app

EXPECTED = {
    ("GET", "/api/engines/options"),
    ("PUT", "/api/engines/models"),
    ("GET", "/api/engines/choices"),
    ("GET", "/api/engines/rows"),
}


def test_the_app_serves_the_four_engine_model_routes() -> None:
    served = {
        (method, route.path)
        for route in create_app().routes
        for method in getattr(route, "methods", ())
    }
    assert served >= EXPECTED

"""The engine reads answer while the library is still opening: they never read the library."""

from __future__ import annotations

from unittest import mock

import pytest
from litestar.testing import AsyncTestClient

from lilbee.server.app import create_app
from lilbee.server.auth import session_manager
from tests.test_engine_surfaces import _isolated  # noqa: F401

PATHS = [
    "/api/engines/options?model=org/repo/file.gguf",
    "/api/engines/choices",
    "/api/engines/rows",
]


@pytest.mark.parametrize("path", PATHS)
async def test_an_engine_read_answers_200_while_the_library_is_not_open(path: str) -> None:
    store = mock.MagicMock(is_open=False)
    store.wait_for_open.return_value = False
    store.upgrade_progress.return_value = None
    with mock.patch("lilbee.server.app.peek_services", return_value=mock.MagicMock(store=store)):
        async with AsyncTestClient(create_app()) as client:
            headers = {"Authorization": f"Bearer {session_manager.token}"}
            res = await client.get(path, headers=headers)
    assert res.status_code == 200
    store.wait_for_open.assert_not_called()


async def test_a_route_without_the_marker_waits_and_answers_503() -> None:
    """The control: the same closed library stops a route that reads it."""
    store = mock.MagicMock(is_open=False)
    store.wait_for_open.return_value = False
    store.upgrade_progress.return_value = None
    with mock.patch("lilbee.server.app.peek_services", return_value=mock.MagicMock(store=store)):
        async with AsyncTestClient(create_app()) as client:
            headers = {"Authorization": f"Bearer {session_manager.token}"}
            res = await client.get("/api/documents", headers=headers)
    assert res.status_code == 503
    store.wait_for_open.assert_called_once()

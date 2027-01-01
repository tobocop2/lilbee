"""Every row of the shipped pack table points at an asset that a public download can fetch."""

from __future__ import annotations

from typing import Any

import httpx
import pytest

from lilbee.providers.fleet.engine_manifest import MANIFESTS

_TIMEOUT_S = 60
# The transport asks again only when no connection was made, never after an answer.
_CONNECT_RETRIES = 3
_ROWS = [
    pytest.param(engine, version, key, row, id=f"{engine}-{version}-{key}")
    for engine, versions in MANIFESTS.items()
    for version, cells in versions.items()
    for key, row in cells.items()
]


def test_the_shipped_table_lists_rows() -> None:
    assert _ROWS


@pytest.mark.parametrize(("engine", "version", "key", "row"), _ROWS)
def test_the_download_url_of_each_row_answers_200(
    engine: str, version: str, key: str, row: dict[str, Any]
) -> None:
    transport = httpx.HTTPTransport(retries=_CONNECT_RETRIES)
    with (
        httpx.Client(transport=transport, timeout=_TIMEOUT_S, follow_redirects=True) as client,
        client.stream("GET", row["url"], headers={"Range": "bytes=0-0"}) as response,
    ):
        assert response.status_code in (200, 206)
        total = response.headers["Content-Range"].rpartition("/")[2]
    assert int(total) == row["size"]

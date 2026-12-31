"""A client reads why a pull of a repository with drafters alone was refused."""

from __future__ import annotations

from unittest import mock

import pytest

from lilbee.catalog import download
from lilbee.catalog.header_probe import GgufHeader
from lilbee.catalog.query import build_adhoc_entry
from lilbee.mcp_server import model_pull
from lilbee.providers.fleet.engines import LLAMA
from lilbee.server import handlers

_REPO = "a/model-GGUF"


async def test_a_client_reads_that_a_repository_holds_only_a_drafter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(download, "_repo_sibling_files", lambda *_a, **_k: ["head-Q8_0.gguf"])
    monkeypatch.setattr(download, "file_header", lambda *_args: GgufHeader(architecture="dflash"))
    manager = mock.MagicMock()
    manager.is_installed.return_value = False
    manager.pull.side_effect = lambda *_args, **_kwargs: download.resolve_filename(
        build_adhoc_entry(_REPO), LLAMA
    )
    services = mock.MagicMock(model_manager=manager)

    with (
        mock.patch("lilbee.server.handlers.models.get_services", return_value=services),
        mock.patch("lilbee.app.models.get_services", return_value=services),
    ):
        over_http = "".join([event async for event in handlers.models_pull(_REPO)])
        over_mcp = await model_pull(_REPO)

    assert f"{_REPO} holds only a drafter" in over_http
    assert f"{_REPO} holds only a drafter" in over_mcp["error"]

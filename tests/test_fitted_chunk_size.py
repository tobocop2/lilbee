"""Each surface and message that names or applies a chunk size names the size in force."""

from __future__ import annotations

import json
from collections.abc import Iterator
from unittest.mock import patch

import pytest

from lilbee.app.services import set_services
from lilbee.core.config import cfg
from lilbee.providers.base import WarmTimeoutError
from tests.conftest import make_mock_services

_NOMIC_REF = "nomic-ai/nomic-embed-text-v1.5-GGUF/nomic-embed-text-v1.5.Q4_K_M.gguf"


@pytest.fixture
def small_embedder(monkeypatch, tmp_path) -> Iterator[object]:
    """An unset chunk_size over an embedding model that reads 512 tokens per input."""
    monkeypatch.setattr(cfg, "data_root", tmp_path)
    monkeypatch.setattr(cfg, "chunk_size", 512)
    services = make_mock_services()
    services.provider.embed_train_window.return_value = 512
    services.provider.embed_token_cap.return_value = 504
    set_services(services)
    try:
        yield services
    finally:
        set_services(None)


def test_the_status_report_carries_the_fitted_size(small_embedder) -> None:
    from lilbee.app.status import gather_status

    assert gather_status().config.chunk_size == 384


async def test_the_http_status_route_carries_the_fitted_size(small_embedder) -> None:
    from lilbee.server import handlers

    response = await handlers.status()
    assert response.config.chunk_size == 384


def test_the_status_command_prints_the_size() -> None:
    from lilbee.app.status import StatusConfig, StatusResult
    from lilbee.cli.helpers import render_status_result

    config = StatusConfig(
        documents_dir="docs", data_dir="data", chat_model="", embedding_model="", chunk_size=384
    )
    status = StatusResult(document_count=0, config=config, sources=[], total_chunks=0)
    lines = [str(line) for line in render_status_result(status)]
    assert any("Chunk size" in line and "384 tokens" in line for line in lines)


def test_the_status_screen_shows_the_fitted_size(small_embedder) -> None:
    from lilbee.cli.tui.screens import status as screen

    with (
        patch.object(screen, "provider_chat_context", return_value=None),
        patch.object(screen, "serving_roles", return_value=[]),
    ):
        plain = screen._build_config_content().plain
    assert "384 tokens" in plain


def test_the_chunk_head_has_room_beside_a_fitted_chunk(small_embedder, monkeypatch) -> None:
    from lilbee.data.extract.document import _head_budget

    monkeypatch.setattr(cfg, "embedding_model", _NOMIC_REF)
    small_embedder.provider.count_tokens.side_effect = len
    assert _head_budget().room > 0


def test_the_retry_of_held_out_files_follows_the_fitted_size(small_embedder) -> None:
    from lilbee.data.ingest.pipeline import _overflow_inputs

    assert "chunk_size=384;" in _overflow_inputs()


def test_a_slow_engine_refusal_names_the_fitted_size(small_embedder) -> None:
    from lilbee.data.extract.chunk import EmbedWarmError
    from lilbee.data.ingest.pipeline import _require_embedding_model

    small_embedder.provider.count_tokens.side_effect = WarmTimeoutError("not ready", wait_s=120.0)
    with pytest.raises(EmbedWarmError, match="chunks of 384 tokens"):
        _require_embedding_model()


def test_the_window_warning_names_the_size_it_is_given() -> None:
    from lilbee.providers.engine_params import embed_window_warning

    warning = embed_window_warning(50, 64)
    assert warning is not None
    assert "chunk_size 64 does not fit" in warning.message


def test_a_tei_model_folder_names_its_window(tmp_path) -> None:
    from lilbee.providers.fleet.engines.tei import TeiAdapter

    (tmp_path / "config.json").write_text(
        json.dumps({"max_position_embeddings": 512}), encoding="utf-8"
    )
    assert TeiAdapter().model_meta(tmp_path) == {"context_length": "512"}

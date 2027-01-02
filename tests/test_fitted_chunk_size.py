"""Each surface and message that names or applies a chunk size names the size in force."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from lilbee.app.services import set_services
from lilbee.core.config import cfg
from lilbee.core.config.model import forget_set_fields
from lilbee.core.tokens import PROSE_CHARS_PER_TOKEN
from lilbee.providers import engine_params
from lilbee.providers.base import WarmTimeoutError
from lilbee.providers.fleet import planning
from lilbee.providers.fleet.engines import LLAMA
from lilbee.providers.fleet.provider import FleetProvider
from tests._fleet_engines import engines_for_all_roles, stub_engine_book
from tests.conftest import make_mock_services

_NOMIC_REF = "nomic-ai/nomic-embed-text-v1.5-GGUF/nomic-embed-text-v1.5.Q4_K_M.gguf"


@pytest.fixture
def small_embedder(monkeypatch, tmp_path) -> Iterator[object]:
    """An unset chunk_size over an embedding model that reads 512 tokens per input."""
    monkeypatch.setattr(cfg, "data_root", tmp_path)
    monkeypatch.setattr(cfg, "chunk_size", 512)
    forget_set_fields({"chunk_size"})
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

    with patch.object(screen, "serving_roles", return_value=[]):
        runtime = screen._read_runtime()
    assert "384 tokens" in screen._build_config_content(runtime).plain


def test_the_status_screen_paints_without_asking_for_the_window(small_embedder) -> None:
    from lilbee.cli.tui.screens import status as screen

    with patch.object(screen, "chunk_tokens", side_effect=AssertionError("asked")):
        plain = screen._build_config_content(screen._Runtime()).plain
    assert "Chunk size" not in plain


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


def test_the_code_chunker_cuts_at_the_fitted_size(small_embedder, tmp_path) -> None:
    from lilbee.data.extract import code_chunker

    source = tmp_path / "beds.py"
    source.write_text("def water(bed):\n    return bed\n", encoding="utf-8")
    with (
        patch.object(code_chunker, "ProcessConfig") as config,
        patch.object(code_chunker, "process", side_effect=RuntimeError("no parser")),
        patch.object(code_chunker, "_fallback_chunks", return_value=[]),
    ):
        code_chunker.chunk_code(source)
    assert config.call_args.kwargs["chunk_max_size"] == 384 * PROSE_CHARS_PER_TOKEN


@pytest.fixture
def gguf_embedder(monkeypatch, tmp_path) -> Path:
    """A local llama.cpp embedding model whose header names a window of 512 tokens."""
    monkeypatch.setattr(cfg, "data_root", tmp_path)
    monkeypatch.setattr(cfg, "embedding_model", "org/repo/e.gguf")
    model = tmp_path / "e.gguf"
    monkeypatch.setattr(engine_params, "resolve_model_path", lambda *_a, **_k: model)
    monkeypatch.setattr(type(LLAMA), "model_meta", lambda _self, _path: {"context_length": "512"})
    stub_engine_book(monkeypatch, engines_for_all_roles(LLAMA))
    return model


def test_the_local_engine_reads_the_window_of_the_embedder(gguf_embedder) -> None:
    assert FleetProvider().embed_train_window() == 512


def test_health_is_clean_for_a_fitted_size_on_a_small_local_embedder(
    gguf_embedder, monkeypatch
) -> None:
    monkeypatch.setattr(planning, "planned_embed_token_cap", lambda _r, *, engine: 504)
    assert FleetProvider().health_warnings() == []


def test_the_log_at_engine_adoption_names_the_fitted_size(gguf_embedder, caplog) -> None:
    launch = MagicMock(token_cap=300, model="org/repo/e.gguf")
    planning.warn_when_embed_window_below_chunk(launch, engine=LLAMA)
    assert "chunk_size 384 does not fit" in caplog.text


def test_the_chunk_settings_of_a_file_read_the_window_once(small_embedder) -> None:
    from lilbee.data.extract.document import ExtractMode, extraction_config

    small_embedder.provider.count_tokens.side_effect = len
    config = extraction_config(ExtractMode.MARKDOWN)
    assert config.chunking.max_characters == 384
    assert small_embedder.provider.embed_train_window.call_count == 1


def test_the_chunks_of_a_markdown_file_read_the_window_once(small_embedder) -> None:
    from lilbee.data.extract.chunk import chunk_text

    small_embedder.provider.count_tokens.side_effect = len
    text = "# Tides\n\nHigh water follows the moon.\n\n## Ports\n\nEach port has its own table.\n"
    chunks = chunk_text(text, mime_type="text/markdown", heading_context=True)
    assert "Each port has its own table." in "\n".join(chunks)
    assert small_embedder.provider.embed_train_window.call_count == 1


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

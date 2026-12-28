"""Tests for lilbee's per-provider xberg embedding backend (semantic chunk boundaries)."""

from __future__ import annotations

import asyncio
import gc
import subprocess
import sys
import threading
import zlib
from unittest.mock import MagicMock

import numpy as np
import pytest

import lilbee.app.services as svc_mod
from lilbee.core.config import cfg, config_scope
from lilbee.data.extract.backends import release_instance_backends
from lilbee.data.extract.backends.embedding import provider_embedders
from tests.conftest import make_mock_services

_DIM = 8
_TOPICS = [
    "Solar panels convert sunlight into electricity via photovoltaic cells.",
    "The FDA approved a new clinical trial for a diabetes treatment.",
    "Quantum computers use qubits and entanglement for parallel computation.",
    "Ancient Roman aqueducts used gravity to transport water across cities.",
]
_TEXT = "\n\n".join(_TOPICS[i % len(_TOPICS)] + f" Variant {i}." for i in range(60))


def _vector(text: str) -> np.ndarray:
    rng = np.random.default_rng(zlib.crc32(text.encode()))
    return rng.random(_DIM).astype(np.float32)


def _provider() -> MagicMock:
    """A provider whose embedder answers every text with a vector derived from the text."""
    provider = make_mock_services().provider
    provider.embed.side_effect = lambda texts: [_vector(t) for t in texts]
    return provider


@pytest.fixture(autouse=True)
def semantic_chunking(monkeypatch):
    monkeypatch.setattr(cfg, "semantic_chunking", True)
    monkeypatch.setattr(cfg, "embedding_dim", _DIM)
    yield
    svc_mod.set_services(None)


def _chunk_as(provider: MagicMock) -> list[str]:
    """Chunk the sample text semantically while *provider* is the current provider."""
    from lilbee.data.extract.chunk import chunk_text

    svc_mod.set_services(make_mock_services(provider=provider))
    return chunk_text(_TEXT)


class TestEachProviderEmbedsItsOwnBoundaries:
    def test_two_providers_bound_in_turn_each_chunk_with_their_own_embedder(self):
        from lilbee.data.extract.backends import sync_xberg_backends

        first, second = _provider(), _provider()
        sync_xberg_backends(first)
        sync_xberg_backends(second)

        for provider, other in ((first, second), (second, first), (first, second)):
            before = provider.embed.call_count
            other_before = other.embed.call_count
            assert _chunk_as(provider)
            assert provider.embed.call_count > before
            assert other.embed.call_count == other_before

    def test_a_services_build_registers_no_embedding_backend(self, monkeypatch):
        import xberg

        from lilbee.data.extract.backends import sync_xberg_backends

        register = MagicMock()
        monkeypatch.setattr(xberg, "register_embedding_backend", register)
        sync_xberg_backends(_provider())
        register.assert_not_called()


class TestARegisteringProviderLeavesNoWindow:
    def test_chunking_during_another_providers_registration_returns_its_chunks(self, monkeypatch):
        import xberg

        from lilbee.data.extract.backends import sync_xberg_backends
        from lilbee.data.extract.chunk import chunk_text

        first, second = _provider(), _provider()
        sync_xberg_backends(first)
        reference = _chunk_as(first)
        assert reference

        entered, release = threading.Event(), threading.Event()
        binder: list[threading.Thread] = []
        real_register = xberg.register_embedding_backend

        def held_register(backend):
            if threading.current_thread() in binder:
                entered.set()
                assert release.wait(60)
            real_register(backend)

        monkeypatch.setattr(xberg, "register_embedding_backend", held_register)

        def bind_second() -> None:
            sync_xberg_backends(second)
            chunk_text(_TEXT)

        svc_mod.set_services(make_mock_services(provider=second))
        thread = threading.Thread(target=bind_second)
        binder.append(thread)
        thread.start()
        try:
            assert entered.wait(60)
            during = _chunk_as(first)
        finally:
            release.set()
            thread.join(60)
        assert during == reference
        assert not thread.is_alive()


class TestProviderEmbedders:
    def test_a_provider_registers_one_backend_however_often_it_is_named(self, monkeypatch):
        import xberg

        from lilbee.data.extract.backends.embedding import _ProviderEmbedders

        register = MagicMock()
        monkeypatch.setattr(xberg, "register_embedding_backend", register)
        embedders = _ProviderEmbedders()
        provider = MagicMock()
        names = {embedders.name_for(provider) for _ in range(5)}
        assert len(names) == 1
        register.assert_called_once()
        assert register.call_args.args[0].name() == names.pop()

    def test_two_providers_get_two_names_and_two_backends(self, monkeypatch):
        import xberg

        from lilbee.data.extract.backends.embedding import _ProviderEmbedders

        register = MagicMock()
        monkeypatch.setattr(xberg, "register_embedding_backend", register)
        embedders = _ProviderEmbedders()
        first, second = MagicMock(), MagicMock()
        assert embedders.name_for(first) != embedders.name_for(second)
        assert register.call_count == 2
        assert embedders.name_for(first) == register.call_args_list[0].args[0].name()

    def test_two_tables_never_hand_out_the_same_name(self, monkeypatch):
        import xberg

        from lilbee.data.extract.backends.embedding import _ProviderEmbedders

        monkeypatch.setattr(xberg, "register_embedding_backend", MagicMock())
        first, second = MagicMock(), MagicMock()
        assert _ProviderEmbedders().name_for(first) != _ProviderEmbedders().name_for(second)

    def test_two_first_uses_at_once_agree_on_the_name_stored_first(self, monkeypatch):
        import xberg

        from lilbee.data.extract.backends.embedding import _ProviderEmbedders

        entered, release = threading.Event(), threading.Event()
        registered: list[str] = []

        def held_register(backend):
            registered.append(backend.name())
            if len(registered) == 1:
                entered.set()
                assert release.wait(60)

        monkeypatch.setattr(xberg, "register_embedding_backend", held_register)
        embedders = _ProviderEmbedders()
        provider = MagicMock()
        names: list[str] = []
        first = threading.Thread(target=lambda: names.append(embedders.name_for(provider)))
        first.start()
        try:
            assert entered.wait(60)
            names.append(embedders.name_for(provider))
        finally:
            release.set()
            first.join(60)
        assert len(registered) == 2
        assert len(set(names)) == 1
        assert names[0] == registered[1]

        unregister = MagicMock()
        monkeypatch.setattr(xberg, "unregister_embedding_backend", unregister)
        embedders.name_for(provider)
        unregister.assert_called_once_with(registered[0])

    def test_the_backend_routes_to_its_providers_embed_and_reports_the_dimension(self, monkeypatch):
        import xberg

        from lilbee.data.extract.backends.embedding import _ProviderEmbedders

        register = MagicMock()
        monkeypatch.setattr(xberg, "register_embedding_backend", register)
        monkeypatch.setattr(cfg, "embedding_dim", 7)
        provider = MagicMock()
        vectors = [np.zeros(7, dtype=np.float32)]
        provider.embed.return_value = vectors
        _ProviderEmbedders().name_for(provider)
        backend = register.call_args.args[0]
        assert backend.dimensions() == 7
        assert backend.embed(["hello"]) is vectors
        provider.embed.assert_called_once_with(["hello"])
        assert backend.initialize() is None
        assert backend.shutdown() is None

    def test_a_backend_does_not_keep_its_provider_alive_and_fails_once_it_is_gone(
        self, monkeypatch
    ):
        import xberg

        from lilbee.data.extract.backends.embedding import _ProviderEmbedders

        register = MagicMock()
        monkeypatch.setattr(xberg, "register_embedding_backend", register)
        embedders = _ProviderEmbedders()
        provider = _PlainProvider()
        embedders.name_for(provider)
        backend = register.call_args.args[0]
        del provider
        with pytest.raises(ReferenceError, match="no longer exists"):
            backend.embed(["hello"])

    def test_a_failed_embed_keeps_the_words_of_the_provider(self, monkeypatch):
        import xberg

        from lilbee.data.extract.backends.embedding import _ProviderEmbedders
        from lilbee.providers.base import ProviderError

        register = MagicMock()
        monkeypatch.setattr(xberg, "register_embedding_backend", register)
        provider = MagicMock()
        provider.embed.side_effect = ProviderError("Model org/gone is not installed.")
        embedders = _ProviderEmbedders()
        embedders.name_for(provider)
        backend = register.call_args.args[0]

        with embedders.failures() as failed, pytest.raises(ProviderError):
            backend.embed(["hello  there"])

        assert failed.words_about("Well, hello there.") == "Model org/gone is not installed."
        assert failed.words_about("Another file.") is None
        assert embedders._watching == {}

    def test_two_answers_about_one_text_give_no_words(self):
        from lilbee.data.extract.backends.embedding import EmbedFailure, FailedEmbeds

        failures = [EmbedFailure("One.", ("text",)), EmbedFailure("Two.", ("text",))]

        assert FailedEmbeds(failures).words_about("text") is None


class TestABackendLeavesWithItsProvider:
    def test_collecting_built_providers_returns_the_registry_to_its_start(self):
        import xberg

        from lilbee.data.extract.backends.embedding import provider_embedders

        keeper = _PlainProvider()
        start = _settled_names(keeper)
        providers = [_PlainProvider() for _ in range(5)]
        for provider in providers:
            provider_embedders.name_for(provider)
        assert len(set(xberg.list_embedding_backends()) - start) == 5
        del provider, providers
        assert _settled_names(keeper) == start

    def test_a_live_providers_backend_stays_registered(self):
        from lilbee.data.extract.backends.embedding import provider_embedders

        keeper, provider = _PlainProvider(), _PlainProvider()
        name = provider_embedders.name_for(provider)
        assert name in _settled_names(keeper)
        del provider
        assert name not in _settled_names(keeper)

    def test_unregistering_a_backend_that_is_gone_is_a_no_op(self):
        from lilbee.data.extract.backends.embedding import _unregister, provider_embedders

        keeper, provider = _PlainProvider(), _PlainProvider()
        start = _settled_names(keeper)
        name = provider_embedders.name_for(provider)
        del provider
        assert _settled_names(keeper) == start
        _unregister(name)
        _unregister(name)
        assert _settled_names(keeper) == start

    def test_a_collection_while_xberg_registers_does_not_hang(self):
        result = subprocess.run(
            [sys.executable, "-c", _COLLECT_DURING_REGISTER],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=120,
        )
        assert result.returncode == 0, result.stderr[-2000:]
        assert result.stdout.strip() == "gone"


class _PlainProvider:
    """A provider that holds no reference cycle, so reference counting frees it at `del`."""


def _settled_names(keeper: _PlainProvider) -> set[str]:
    """xberg's embedding names once released providers are gone and a lookup has run."""
    import xberg

    from lilbee.data.extract.backends.embedding import provider_embedders

    provider_embedders.name_for(keeper)
    return set(xberg.list_embedding_backends())


# A provider that only the cyclic collector frees, collected while xberg holds its
# registry lock and calls the new backend's initialize.
_COLLECT_DURING_REGISTER = """
import gc
from unittest.mock import MagicMock
import xberg
from lilbee.data.extract.backends.embedding import LilbeeEmbeddingBackend, provider_embedders
gc.disable()
old = MagicMock()
old.me = old
old_name = provider_embedders.name_for(old)
del old
LilbeeEmbeddingBackend.initialize = lambda self: gc.collect()
live = MagicMock()
provider_embedders.name_for(live)
provider_embedders.name_for(live)
print("gone" if old_name not in xberg.list_embedding_backends() else "left")
"""


class TestEachLibraryInstanceEmbedsItsOwnBoundaries:
    def test_boundary_embeds_read_the_instance_config(self, monkeypatch):
        from lilbee.core.config import active_config, config_scope
        from lilbee.data.extract.chunk import chunk_text

        monkeypatch.setattr(cfg, "embedding_model", "org/process-GGUF/process.gguf")
        own = cfg.model_copy(update={"embedding_model": "org/own-GGUF/own.gguf"})
        seen: list[str] = []

        def embed(texts: list[str]) -> list[np.ndarray]:
            seen.append(active_config().embedding_model)
            return [_vector(t) for t in texts]

        provider = _provider()
        provider.embed.side_effect = embed
        services = make_mock_services(provider=provider)
        with config_scope(own), svc_mod.services_scope(services):
            assert chunk_text(_TEXT)

        assert set(seen) == {"org/own-GGUF/own.gguf"}

    def test_each_instance_registers_its_own_width_on_a_shared_provider(self, monkeypatch):
        import xberg

        from lilbee.core.config import config_scope
        from lilbee.data.extract.backends.embedding import _ProviderEmbedders

        register = MagicMock()
        monkeypatch.setattr(xberg, "register_embedding_backend", register)
        embedders, provider = _ProviderEmbedders(), _provider()
        configs = [cfg.model_copy(update={"embedding_dim": width}) for width in (5, 9)]
        names = []
        for config in configs:
            with config_scope(config):
                names.append(embedders.name_for(provider))

        assert len(set(names)) == 2
        assert [c.args[0].dimensions() for c in register.call_args_list] == [5, 9]


class TestALibraryInstanceLeavesWithItsBackends:
    def _instance(self, services, config, provider) -> str:
        with config_scope(config), svc_mod.services_scope(services):
            return provider_embedders.name_for(provider)

    def _registered(self) -> set[str]:
        import xberg

        return set(xberg.list_embedding_backends())

    def test_two_instances_that_share_a_config_get_two_backends(self):
        provider, config = _PlainProvider(), cfg.model_copy()
        one, other = make_mock_services(), make_mock_services()

        assert self._instance(one, config, provider) != self._instance(other, config, provider)

    def test_an_instance_keeps_one_backend_however_often_it_is_named(self):
        provider, config, services = _PlainProvider(), cfg.model_copy(), make_mock_services()
        before = self._registered()

        first = self._instance(services, config, provider)

        assert self._instance(services, config, provider) == first
        assert self._registered() - before == {first}

    def test_releasing_an_instance_unregisters_its_backend_alone(self):
        provider, config = _PlainProvider(), cfg.model_copy()
        gone, kept = make_mock_services(), make_mock_services()
        gone_name = self._instance(gone, config, provider)
        kept_name = self._instance(kept, config, provider)

        release_instance_backends(gone.serial)

        assert gone_name not in self._registered()
        assert kept_name in self._registered()
        assert self._instance(gone, config, provider) != gone_name
        release_instance_backends(gone.serial)
        release_instance_backends(kept.serial)

    def test_a_collected_instance_leaves_at_the_next_lookup(self):
        provider, config, services = _PlainProvider(), cfg.model_copy(), make_mock_services()
        name = self._instance(services, config, provider)
        del services
        gc.collect()

        kept = make_mock_services()
        self._instance(kept, config, provider)

        assert name not in self._registered()
        assert name not in provider_embedders._names[provider].values()
        release_instance_backends(kept.serial)


class TestAChunkingThatFailsIsNotAnEmptyText:
    def test_the_semantic_chunker_sets_no_time_limit_on_its_embeds(self):
        from lilbee.data.extract.chunk import build_chunking_config

        svc_mod.set_services(make_mock_services(provider=_provider()))
        assert build_chunking_config().embedding.max_embed_duration_secs is None

    def test_a_failed_boundary_embed_raises_an_error_that_a_later_sync_retries(self):
        from lilbee.data.extract.xberg import ChunkEmbeddingError

        provider = _provider()
        provider.embed.side_effect = RuntimeError("the engine is gone")
        with pytest.raises(ChunkEmbeddingError, match="could not be split") as raised:
            _chunk_as(provider)
        assert not raised.value.repeats_on_retry

    def test_the_error_of_the_provider_is_the_advice_of_the_file_error(self):
        from lilbee.data.extract.xberg import ChunkEmbeddingError
        from lilbee.providers.base import ProviderError, ProviderErrorKind

        provider = _provider()
        provider.embed.side_effect = ProviderError(
            "Model org/gone is not installed. Pull it first.", kind=ProviderErrorKind.NOT_FOUND
        )
        with pytest.raises(ChunkEmbeddingError, match="Model org/gone is not installed") as raised:
            _chunk_as(provider)
        assert "running" not in str(raised.value)
        assert not raised.value.repeats_on_retry

        # A later failure with no words of its own does not repeat the old ones.
        provider.embed.side_effect = RuntimeError("the engine is gone")
        with pytest.raises(ChunkEmbeddingError, match="installed and running") as again:
            _chunk_as(provider)
        assert "org/gone" not in str(again.value)

    def test_a_batch_marks_the_file_whose_boundary_embed_failed(self):
        from xberg import ExtractionConfig

        from lilbee.data.extract.chunk import build_chunking_config
        from lilbee.data.extract.xberg import BatchItem, ChunkEmbeddingError, aextract_batch

        provider = _provider()
        provider.embed.side_effect = RuntimeError("the engine is gone")
        svc_mod.set_services(make_mock_services(provider=provider))
        config = ExtractionConfig(chunking=build_chunking_config())
        items = [BatchItem(_TEXT.encode(), "text/plain", "notes.txt", None)]

        [outcome] = asyncio.run(aextract_batch(items, config))

        assert isinstance(outcome, ChunkEmbeddingError)

    @pytest.mark.parametrize("failing", [0, 1])
    def test_a_batch_fails_only_the_file_whose_boundary_embed_failed(self, failing):
        from xberg import ExtractionConfig

        from lilbee.data.extract.chunk import build_chunking_config
        from lilbee.data.extract.xberg import BatchItem, ChunkEmbeddingError, aextract_batch

        def embed(texts):
            if any("Quartz" in text for text in texts):
                raise RuntimeError("the engine is gone")
            return [_vector(t) for t in texts]

        provider = _provider()
        provider.embed.side_effect = embed
        svc_mod.set_services(make_mock_services(provider=provider))
        config = ExtractionConfig(chunking=build_chunking_config())
        texts = [_TEXT, _TEXT]
        texts[failing] = "Quartz is a mineral. " + _TEXT
        items = [BatchItem(t.encode(), "text/plain", "notes.txt", None) for t in texts]

        outcomes = asyncio.run(aextract_batch(items, config))

        assert isinstance(outcomes[failing], ChunkEmbeddingError)
        assert outcomes[1 - failing].chunks

    def test_a_batch_file_carries_only_the_words_about_its_own_text(self):
        from xberg import ExtractionConfig

        from lilbee.data.extract.chunk import build_chunking_config
        from lilbee.data.extract.xberg import BatchItem, aextract_batch
        from lilbee.providers.base import ProviderError

        def embed(texts):
            if any("Quartz" in text for text in texts):
                raise ProviderError("Words about the mineral file.")
            raise RuntimeError("the engine is gone")

        provider = _provider()
        provider.embed.side_effect = embed
        svc_mod.set_services(make_mock_services(provider=provider))
        config = ExtractionConfig(chunking=build_chunking_config())
        texts = ["Quartz is a mineral. " + _TEXT, _TEXT]
        items = [BatchItem(t.encode(), "text/plain", "notes.txt", None) for t in texts]

        mineral, plain = asyncio.run(aextract_batch(items, config))

        assert "Words about the mineral file." in str(mineral)
        assert "installed and running" in str(plain)

    def test_a_failed_count_names_a_batch_file_before_its_failed_chunking(self, monkeypatch):
        from xberg import ExtractionConfig

        from lilbee.data.extract import xberg as adapter
        from lilbee.data.extract.backends.tokenizer import TokenCountError
        from lilbee.data.extract.chunk import build_chunking_config

        provider = _provider()
        provider.embed.side_effect = RuntimeError("the engine is gone")
        svc_mod.set_services(make_mock_services(provider=provider))
        monkeypatch.setattr(adapter, "_count_failed_since", lambda _config: lambda: True)
        config = ExtractionConfig(chunking=build_chunking_config())
        items = [adapter.BatchItem(_TEXT.encode(), "text/plain", "notes.txt", None)]

        [outcome] = asyncio.run(adapter.aextract_batch(items, config))

        assert isinstance(outcome, TokenCountError)

    def test_a_failure_of_the_character_chunker_is_a_file_error(self):
        from xberg import ChunkingConfig, ExtractionConfig

        from lilbee.data.extract import xberg as adapter

        doc = MagicMock(chunks=None)
        doc.processing_warnings = [MagicMock(source="chunking", message="bad page boundaries")]
        config = ExtractionConfig(chunking=ChunkingConfig())

        failure = adapter._chunking_failure(doc, config)

        assert isinstance(failure, adapter.ChunkingError)
        assert str(failure) == (
            "The text could not be split into chunks, so the file was not indexed."
        )

    def test_a_chunking_by_meaning_error_names_the_fix_and_reads_as_a_lost_engine(self):
        from lilbee.data.extract.xberg import ChunkEmbeddingError
        from lilbee.providers.base import ProviderErrorKind

        unexplained, explained = ChunkEmbeddingError(), ChunkEmbeddingError("The server is gone.")

        words = "The text could not be split into chunks by meaning, so the file was not indexed. "
        assert str(unexplained) == (
            words + "Check that the embedding model is installed and running, then sync again."
        )
        assert str(explained) == words + "The server is gone."
        assert unexplained.kind is explained.kind is ProviderErrorKind.CONNECTION

    def test_a_warning_beside_chunks_is_no_failure(self):
        from xberg import ChunkingConfig, ExtractionConfig

        from lilbee.data.extract import xberg as adapter

        doc = MagicMock(chunks=[MagicMock()])
        doc.processing_warnings = [MagicMock(source="chunking", message="a setting was ignored")]

        assert adapter._chunking_failure(doc, ExtractionConfig(chunking=ChunkingConfig())) is None

    def test_a_document_with_no_chunks_and_another_warning_is_no_failure(self):
        from xberg import ChunkingConfig, ExtractionConfig

        from lilbee.data.extract import xberg as adapter

        doc = MagicMock(chunks=[])
        doc.processing_warnings = [MagicMock(source="ocr", message="a page was blank")]

        assert adapter._chunking_failure(doc, ExtractionConfig(chunking=ChunkingConfig())) is None

    def test_an_extraction_without_chunking_has_no_chunking_failure(self):
        from xberg import ExtractionConfig

        from lilbee.data.extract import xberg as adapter

        assert adapter._chunking_failure(MagicMock(chunks=None), ExtractionConfig()) is None

    def test_a_blank_text_makes_no_chunks_and_no_error(self):
        from lilbee.data.extract.chunk import chunk_text

        svc_mod.set_services(make_mock_services(provider=_provider()))
        assert chunk_text("   \n\n  ") == []

"""Tests for lilbee's xberg tokenizer backend (token-budgeted chunk sizing)."""

from __future__ import annotations

import gc
import threading
import tracemalloc
from unittest.mock import MagicMock

import pytest
import xberg
from xberg import ChunkingConfig, ChunkSizing, ExtractedDocument, ExtractionConfig

import lilbee.app.services as svc_mod
from lilbee.core.config import cfg, config_scope
from lilbee.core.tokens import sizing_tokens
from lilbee.data.extract.backends import tokenizer as tokenizer_module
from lilbee.data.extract.backends.tokenizer import (
    _XBERG_PROBE_TEXT,
    LilbeeTokenizerBackend,
    TokenCountError,
    _ProviderTokenizers,
    provider_tokenizers,
)
from lilbee.data.extract.chunk import build_chunking_config, chunk_text
from lilbee.data.extract.xberg import BatchItem, aextract_batch, extract_document
from lilbee.data.types import TokenizerBackendName
from lilbee.providers.base import ProviderError, ProviderErrorKind
from tests.conftest import make_mock_services

_NOTE = b"A note about turbines and pumps. " * 20
_HOLD_S = 5.0
_JAPANESE = "東京の人口"


def test_name_is_lilbee():
    backend = LilbeeTokenizerBackend(count_fn=lambda _t: 1)
    assert backend.name() == TokenizerBackendName.LILBEE


def test_initialize_and_shutdown_are_noops():
    backend = LilbeeTokenizerBackend(count_fn=lambda _t: 1)
    assert backend.initialize() is None
    assert backend.shutdown() is None


def test_a_probe_answer_taken_by_another_thread_still_returns_a_count():
    """The answer goes to one reader; a reader that finds it gone counts, and never gets None."""

    class _TakenAfterFirstRead(LilbeeTokenizerBackend):
        reads = 0

        @property
        def _probe_count(self) -> int | None:
            self.reads += 1
            return 5 if self.reads == 1 else None

        @_probe_count.setter
        def _probe_count(self, value: int | None) -> None: ...

    backend = _TakenAfterFirstRead(count_fn=lambda _t: 9)
    assert backend.count_tokens(_XBERG_PROBE_TEXT) == 5
    assert backend.count_tokens(_XBERG_PROBE_TEXT) == 9


def test_exact_count_is_returned():
    backend = LilbeeTokenizerBackend(count_fn=lambda _t: 7)
    assert backend.count_tokens("hello world") == 7


def test_probe_raises_a_count_failure():
    def count_fn(_text: str) -> int:
        raise RuntimeError("engine stopped")

    backend = LilbeeTokenizerBackend(count_fn=count_fn)
    with pytest.raises(RuntimeError, match="engine stopped"):
        backend.probe()


def test_probe_answers_only_the_probe_text_without_the_provider():
    counts = iter([3, 9])
    calls: list[str] = []

    def count_fn(text: str) -> int:
        calls.append(text)
        return next(counts)

    backend = LilbeeTokenizerBackend(count_fn=count_fn)
    backend.probe()
    assert backend.count_tokens(_XBERG_PROBE_TEXT) == 3
    assert backend.count_tokens("hello world") == 9
    assert calls == [_XBERG_PROBE_TEXT, "hello world"]


def test_probe_answer_is_used_once_then_the_provider_counts_again():
    counts = iter([3, 7])
    backend = LilbeeTokenizerBackend(count_fn=lambda _t: next(counts))
    backend.probe()
    assert backend.count_tokens(_XBERG_PROBE_TEXT) == 3
    assert backend.count_tokens(_XBERG_PROBE_TEXT) == 7


def test_probe_text_routes_to_the_provider_before_a_probe():
    backend = LilbeeTokenizerBackend(count_fn=lambda _t: 4)
    assert backend.count_tokens(_XBERG_PROBE_TEXT) == 4


def test_empty_text_is_zero_without_calling_count_fn():
    calls: list[str] = []

    def count_fn(text: str) -> int:
        calls.append(text)
        return 5

    backend = LilbeeTokenizerBackend(count_fn=count_fn)
    assert backend.count_tokens("") == 0
    assert calls == []


def test_not_implemented_falls_back_to_the_sizing_estimate():
    """SDK embedders expose no local tokenizer, so the count degrades to a typical count."""

    def boom(_text: str) -> int:
        raise NotImplementedError("SDK backends have no local tokenizer")

    backend = LilbeeTokenizerBackend(count_fn=boom)
    assert backend.count_tokens("x" * 9) == 3
    assert backend.count_tokens(_JAPANESE) == sizing_tokens(_JAPANESE) == 5


def test_unexpected_error_raises_instead_of_estimating():
    """A count that fails after the embed-grade wait raises to the caller."""

    def boom(_text: str) -> int:
        raise RuntimeError("embedder unreachable")

    backend = LilbeeTokenizerBackend(count_fn=boom)
    with pytest.raises(RuntimeError, match="embedder unreachable"):
        backend.count_tokens("x" * 9)


def test_zero_count_for_non_empty_text_falls_back_to_estimate():
    """xberg rejects a zero count for non-empty text; degrade to the estimate."""
    backend = LilbeeTokenizerBackend(count_fn=lambda _t: 0)
    assert backend.count_tokens(_JAPANESE) == sizing_tokens(_JAPANESE) == 5


class _Provider:
    """A provider with no embed cap that counts one token per word."""

    def __init__(self) -> None:
        self.calls = 0

    def embed_token_cap(self, *, known_only: bool = False) -> int | None:
        return None

    def embed_train_window(self) -> int | None:
        return None

    def embed_count_key(self) -> str | None:
        return None

    def count_tokens(self, text: str) -> int:
        self.calls += 1
        return max(1, len(text.split()))


class _WordCounter(_Provider):
    """A provider whose counts all succeed."""


class _StopsAfterTheProbe(_Provider):
    """A provider whose count route fails after its first count."""

    def count_tokens(self, text: str) -> int:
        self.calls += 1
        if self.calls > 1:
            raise ProviderError("The embedding server stopped")
        return 1


@pytest.fixture
def services_with():
    """Set services around one provider for a test, and clear them after."""
    from lilbee.app.services import set_services

    def _set(provider: object) -> None:
        set_services(make_mock_services(provider=provider))

    yield _set
    set_services(None)


class TestProviderTokenizers:
    def test_a_new_registry_numbers_its_names_and_counts_failures_from_zero(self, monkeypatch):
        registered: list[LilbeeTokenizerBackend] = []
        monkeypatch.setattr(tokenizer_module, "_register", registered.append)
        tokenizers = _ProviderTokenizers()
        first, second = _StopsAfterTheProbe(), _WordCounter()
        first_name = tokenizers.name_for(first)
        second_name = tokenizers.name_for(second)
        assert first_name != second_name
        assert first_name.startswith(f"{TokenizerBackendName.LILBEE}-")
        assert tokenizers.failures("never-registered") is None
        assert [b.name() for b in registered] == [first_name, second_name]
        other_name = _ProviderTokenizers().name_for(_WordCounter())
        assert tokenizers.failures(other_name) is None
        assert tokenizers.failures(first_name) == 0
        with pytest.raises(ProviderError, match="The embedding server stopped"):
            registered[0].count_tokens("two words")
        assert tokenizers.failures(first_name) == 1
        assert tokenizers.failures(second_name) == 0

    def test_two_tables_never_hand_out_the_same_name(self, monkeypatch):
        registered: list[LilbeeTokenizerBackend] = []
        monkeypatch.setattr(tokenizer_module, "_register", registered.append)
        first = _ProviderTokenizers().name_for(_WordCounter())
        second = _ProviderTokenizers().name_for(_WordCounter())
        assert first != second
        assert len({b.name() for b in registered}) == 2

    def test_closing_one_table_leaves_the_backend_of_the_other_registered(self, monkeypatch):
        unregistered: list[str] = []
        monkeypatch.setattr(tokenizer_module, "_register", lambda backend: None)
        monkeypatch.setattr(tokenizer_module, "_unregister", unregistered.append)
        first_table, second_table = _ProviderTokenizers(), _ProviderTokenizers()
        gone = _WordCounter()
        gone_name = first_table.name_for(gone)
        kept = _WordCounter()
        kept_name = second_table.name_for(kept)
        del gone
        gc.collect()
        first_table.name_for(_WordCounter())
        assert gone_name in unregistered
        assert kept_name not in unregistered

    def test_every_failed_count_adds_to_the_failures_of_its_name(self, monkeypatch):
        registered: list[LilbeeTokenizerBackend] = []
        monkeypatch.setattr(tokenizer_module, "_register", registered.append)
        tokenizers = _ProviderTokenizers()
        provider = _StopsAfterTheProbe()
        name = tokenizers.name_for(provider)
        for expected in (1, 2, 3):
            with pytest.raises(ProviderError, match="The embedding server stopped"):
                registered[0].count_tokens("two words")
            assert tokenizers.failures(name) == expected

    def test_each_provider_registers_one_name_of_its_own(self):
        import xberg

        first, second = _WordCounter(), _WordCounter()
        name = provider_tokenizers.name_for(first)
        assert provider_tokenizers.name_for(first) == name
        other = provider_tokenizers.name_for(second)
        assert other != name
        assert {name, other} <= set(xberg.list_tokenizer_backends())
        assert first.calls == 1  # the probe, once

    def test_a_registered_backend_counts_through_its_provider(self):
        import xberg

        provider = _WordCounter()
        name = provider_tokenizers.name_for(provider)
        chunking = ChunkingConfig(
            max_characters=4, overlap=0, sizing=ChunkSizing(type="tokenizer", model=name)
        )
        words = [f"word{i}" for i in range(40)]
        doc = extract_document(
            " ".join(words).encode(), "text/plain", config=ExtractionConfig(chunking=chunking)
        )
        pieces = [c.content.split() for c in doc.chunks]
        assert len(pieces) > 1
        assert max(len(p) for p in pieces) <= 4
        assert [w for p in pieces for w in p] == words
        assert provider.calls > 1
        assert name in xberg.list_tokenizer_backends()

    def test_a_probe_failure_raises_the_real_count_error(self):
        class _NoModel(_Provider):
            def count_tokens(self, text: str) -> int:
                raise ProviderError("No embedding model is configured")

        with pytest.raises(ProviderError, match="No embedding model is configured"):
            provider_tokenizers.name_for(_NoModel())

    def test_a_provider_that_stops_after_the_probe_still_registers(self):
        """xberg's own probe is answered from the first count, not from the stopped route."""
        import xberg

        provider = _StopsAfterTheProbe()
        name = provider_tokenizers.name_for(provider)
        assert name in xberg.list_tokenizer_backends()
        assert provider.calls == 1

    def test_an_sdk_provider_registers_on_its_estimate_without_a_failure(self):
        class _Sdk(_Provider):
            def count_tokens(self, text: str) -> int:
                raise NotImplementedError("no local tokenizer")

        provider = _Sdk()
        assert provider_tokenizers.failures(provider_tokenizers.name_for(provider)) == 0

    def test_a_registered_backend_does_not_keep_its_provider_alive(self):
        import weakref

        provider = _WordCounter()
        provider_tokenizers.name_for(provider)
        ref = weakref.ref(provider)
        del provider
        assert ref() is None

    def test_a_count_after_the_provider_is_gone_fails_and_is_recorded(self):
        keeper, provider = _WordCounter(), _WordCounter()
        name = provider_tokenizers.name_for(keeper)
        counter = provider_tokenizers._counter(provider, name)
        del provider
        with pytest.raises(ReferenceError, match="no longer exists"):
            counter("text")
        assert provider_tokenizers.failures(name) == 1

    def test_a_new_registration_never_unregisters_an_older_name(self, services_with):
        import xberg

        older = _WordCounter()
        services_with(older)
        config = ExtractionConfig(chunking=build_chunking_config())
        name = provider_tokenizers.name_for(older)
        services_with(_WordCounter())
        build_chunking_config()
        assert name in xberg.list_tokenizer_backends()
        calls = older.calls
        doc = extract_document(_NOTE, "text/plain", config=config)
        assert len(doc.chunks or []) > 0
        assert older.calls > calls

    def test_a_gone_provider_name_is_unregistered_by_the_next_registration(self, services_with):
        import xberg

        provider = _WordCounter()
        services_with(provider)
        config = ExtractionConfig(chunking=build_chunking_config())
        name = provider_tokenizers.name_for(provider)
        del provider
        services_with(_WordCounter())
        assert name in xberg.list_tokenizer_backends()
        build_chunking_config()
        assert name not in xberg.list_tokenizer_backends()
        assert provider_tokenizers.failures(name) is None
        with pytest.raises(TokenCountError, match="failed to count tokens"):
            extract_document(_NOTE, "text/plain", config=config)

    def test_the_losing_name_of_a_first_use_race_is_unregistered(self, monkeypatch):
        import xberg

        provider = _WordCounter()
        register = tokenizer_module._register
        names: list[str] = []

        def _register_while_another_registers(backend: LilbeeTokenizerBackend) -> None:
            register(backend)
            if not names:
                names.append(backend.name())
                names.append(provider_tokenizers.name_for(provider))

        monkeypatch.setattr(tokenizer_module, "_register", _register_while_another_registers)
        assert provider_tokenizers.name_for(provider) == names[1]
        assert names[0] != names[1]
        provider_tokenizers.name_for(_WordCounter())
        assert names[0] not in xberg.list_tokenizer_backends()
        assert names[1] in xberg.list_tokenizer_backends()
        assert provider_tokenizers.failures(names[0]) is None


def test_a_second_provider_registering_its_tokenizer_leaves_a_built_config_its_chunks(
    services_with,
):
    """A config built for one provider keeps its tokenizer while another provider's first
    count is held open, as a fan-out worker with its own provider does under load."""
    first = _WordCounter()
    services_with(first)
    config = ExtractionConfig(chunking=build_chunking_config())

    probing, release = threading.Event(), threading.Event()

    class _HeldProbe(_Provider):
        def count_tokens(self, text: str) -> int:
            probing.set()
            release.wait(_HOLD_S)
            return max(1, len(text) // 4)

    def _register_another() -> None:
        services_with(_HeldProbe())
        build_chunking_config()

    other = threading.Thread(target=_register_another)
    other.start()
    try:
        assert probing.wait(_HOLD_S)
        doc = extract_document(_NOTE, "text/plain", config=config)
    finally:
        release.set()
        other.join()
    assert len(doc.chunks or []) > 0
    assert first.calls > 1


class _HeldCounter(_Provider):
    """A word counter whose first count after the probe waits until it is released."""

    def __init__(self) -> None:
        super().__init__()
        self.counting, self.release = threading.Event(), threading.Event()

    def count_tokens(self, text: str) -> int:
        if self.calls == 1:
            self.counting.set()
            self.release.wait(_HOLD_S)
        return super().count_tokens(text)


def _extract_while(services_with, during) -> ExtractedDocument | TokenCountError:
    """Extract a note with a held provider's tokenizer while *during* runs; return the result."""
    held = _HeldCounter()
    services_with(held)
    config = ExtractionConfig(chunking=build_chunking_config())
    results: list[ExtractedDocument | TokenCountError] = []

    def _extract() -> None:
        try:
            results.append(extract_document(_NOTE, "text/plain", config=config))
        except TokenCountError as error:
            results.append(error)

    worker = threading.Thread(target=_extract)
    worker.start()
    try:
        assert held.counting.wait(_HOLD_S)
        during()
    finally:
        held.release.set()
        worker.join()
    return results[0]


def test_a_failed_count_of_another_tokenizer_leaves_a_running_extraction_its_chunks(
    services_with,
):
    def _fail_another_extraction() -> None:
        services_with(_StopsAfterTheProbe())
        config = ExtractionConfig(chunking=build_chunking_config())
        with pytest.raises(TokenCountError, match="failed to count tokens"):
            extract_document(_NOTE, "text/plain", config=config)

    doc = _extract_while(services_with, _fail_another_extraction)
    assert not isinstance(doc, Exception)
    assert doc.chunks


def test_a_failed_registration_probe_leaves_a_running_extraction_its_chunks(services_with):
    class _NoModel(_Provider):
        def count_tokens(self, text: str) -> int:
            raise ProviderError("No embedding model is configured")

    def _fail_a_registration() -> None:
        with pytest.raises(ProviderError, match="No embedding model is configured"):
            provider_tokenizers.name_for(_NoModel())

    doc = _extract_while(services_with, _fail_a_registration)
    assert not isinstance(doc, Exception)
    assert doc.chunks


def test_a_config_whose_provider_is_gone_fails_the_extraction(services_with):
    services_with(_WordCounter())
    config = ExtractionConfig(chunking=build_chunking_config())
    services_with(_WordCounter())
    with pytest.raises(TokenCountError, match="failed to count tokens"):
        extract_document(_NOTE, "text/plain", config=config)


def test_a_count_that_fails_while_chunking_raises_instead_of_cutting_small_chunks(
    services_with,
):
    services_with(_StopsAfterTheProbe())
    with pytest.raises(TokenCountError, match="failed to count tokens"):
        chunk_text(_NOTE.decode(), use_semantic=False)


def test_a_count_that_fails_in_a_batch_fails_every_extracted_input(services_with):
    import asyncio

    services_with(_StopsAfterTheProbe())
    config = ExtractionConfig(chunking=build_chunking_config())
    items = [BatchItem(data=_NOTE, mime="text/plain", filename=None, ocr=None)] * 2
    results = asyncio.run(aextract_batch(items, config))
    assert [type(r) for r in results] == [TokenCountError, TokenCountError]
    assert results[0] is not results[1]
    assert [r.kind for r in results] == [ProviderErrorKind.CONNECTION] * 2


@pytest.mark.parametrize(
    "chunking",
    [
        pytest.param(None, id="no-chunking"),
        pytest.param(ChunkingConfig(max_characters=64, overlap=0), id="default-sizing"),
        pytest.param(
            ChunkingConfig(max_characters=64, overlap=0, sizing=ChunkSizing(type="characters")),
            id="character-sizing",
        ),
    ],
)
def test_a_count_failure_elsewhere_leaves_an_extraction_not_sized_by_tokens(monkeypatch, chunking):
    """Another file's count failure during this extraction does not fail it."""
    import asyncio
    import itertools

    counts = itertools.count()
    monkeypatch.setattr(
        type(provider_tokenizers), "failures", staticmethod(lambda _name: next(counts))
    )
    config = ExtractionConfig(chunking=chunking)
    items = [BatchItem(data=_NOTE, mime="text/plain", filename=None, ocr=None)]
    (doc,) = asyncio.run(aextract_batch(items, config))
    assert not isinstance(doc, Exception)
    assert extract_document(_NOTE, "text/plain", config=config).content


def test_a_batch_whose_counts_succeed_returns_its_documents(services_with):
    import asyncio

    services_with(_WordCounter())
    config = ExtractionConfig(chunking=build_chunking_config())
    items = [BatchItem(data=_NOTE, mime="text/plain", filename=None, ocr=None)]
    (doc,) = asyncio.run(aextract_batch(items, config))
    assert not isinstance(doc, Exception)
    assert doc.chunks


def test_the_token_count_error_tells_the_user_what_failed_and_what_to_do():
    error = TokenCountError()

    assert str(error) == (
        "The embedding model failed to count tokens while sizing chunks, so the text "
        "was not indexed. Check that the embedding model is running, then try again."
    )
    assert error.kind == ProviderErrorKind.CONNECTION


class _Keyed(_Provider):
    """A provider whose counting server is named by ``key``; each count is recorded."""

    def __init__(self, key: str | None = "server-a", width: int = 1) -> None:
        super().__init__()
        self.key = key
        self.width = width
        self.sent: list[str] = []
        self.failures = 0

    def embed_count_key(self) -> str | None:
        return self.key

    def count_tokens(self, text: str) -> int:
        self.sent.append(text)
        if self.failures:
            self.failures -= 1
            raise ProviderError("The embedding server stopped")
        return self.width * len(text.split())


class TestCountCache:
    @pytest.fixture
    def registered(self, monkeypatch) -> list[LilbeeTokenizerBackend]:
        backends: list[LilbeeTokenizerBackend] = []
        monkeypatch.setattr(tokenizer_module, "_register", backends.append)
        return backends

    def _backend(self, registered, provider: _Keyed) -> LilbeeTokenizerBackend:
        _ProviderTokenizers().name_for(provider)
        provider.sent.clear()
        return registered[-1]

    def test_the_same_text_is_counted_once(self, registered):
        provider = _Keyed()
        backend = self._backend(registered, provider)
        assert [backend.count_tokens("two words") for _ in range(3)] == [2, 2, 2]
        assert backend.count_tokens("three more words") == 3
        assert provider.sent == ["two words", "three more words"]

    def test_another_server_counts_the_text_again(self, registered):
        provider = _Keyed()
        backend = self._backend(registered, provider)
        assert backend.count_tokens("two words") == 2
        provider.key, provider.width = "server-b", 5
        assert backend.count_tokens("two words") == 10
        assert backend.count_tokens("two words") == 10
        assert provider.sent == ["two words", "two words"]

    def test_counts_that_must_not_be_reused_are_asked_each_time(self, registered):
        provider = _Keyed(key=None)
        backend = self._backend(registered, provider)
        assert backend.count_tokens("two words") == 2
        provider.width = 4
        assert backend.count_tokens("two words") == 8
        assert provider.sent == ["two words", "two words"]

    def test_a_failed_count_is_asked_again(self, registered):
        provider = _Keyed()
        backend = self._backend(registered, provider)
        provider.failures = 1
        with pytest.raises(ProviderError, match="The embedding server stopped"):
            backend.count_tokens("two words")
        assert backend.count_tokens("two words") == 2
        assert provider.sent == ["two words", "two words"]

    def test_the_estimate_of_a_missing_tokenizer_is_not_kept(self, registered):
        class _NoTokenizer(_Keyed):
            def count_tokens(self, text: str) -> int:
                self.sent.append(text)
                raise NotImplementedError("no local tokenizer")

        provider = _NoTokenizer()
        backend = self._backend(registered, provider)
        assert backend.count_tokens("x" * 9) == backend.count_tokens("x" * 9) == 3
        assert len(provider.sent) == 2

    def test_each_provider_keeps_its_own_counts(self, registered):
        first, second = _Keyed(width=1), _Keyed(width=7)
        first_backend = self._backend(registered, first)
        second_backend = self._backend(registered, second)
        assert first_backend.count_tokens("two words") == 2
        assert second_backend.count_tokens("two words") == 14

    def test_the_oldest_count_leaves_a_full_cache(self, registered, monkeypatch):
        monkeypatch.setattr(tokenizer_module, "_CACHED_COUNTS", 2)
        provider = _Keyed()
        backend = self._backend(registered, provider)
        for text in ("b", "c", "d"):
            backend.count_tokens(text)
        provider.sent.clear()
        for text in ("d", "c", "b"):
            backend.count_tokens(text)
        assert provider.sent == ["b"]

    def test_the_cache_keeps_no_text(self, registered):
        class _Sizes(_Keyed):
            def count_tokens(self, text: str) -> int:
                return len(text)

        provider = _Sizes()
        backend = self._backend(registered, provider)
        tracemalloc.start()
        try:
            before = tracemalloc.get_traced_memory()[0]
            for index in range(20):
                backend.count_tokens(f"{index}" + "x" * 1_000_000)
            gc.collect()
            retained = tracemalloc.get_traced_memory()[0] - before
        finally:
            tracemalloc.stop()
        assert retained < 1_000_000


def test_a_shared_provider_counts_for_each_library_instance_with_its_config(monkeypatch):
    from lilbee.core.config import active_config, cfg, config_scope

    backends: list[LilbeeTokenizerBackend] = []
    monkeypatch.setattr(tokenizer_module, "_register", backends.append)
    monkeypatch.setattr(cfg, "embedding_model", "org/process")

    class _ByModel(_Provider):
        def count_tokens(self, text: str) -> int:
            return len(active_config().embedding_model)

    provider, tokenizers = _ByModel(), _ProviderTokenizers()
    own = [cfg.model_copy(update={"embedding_model": ref}) for ref in ("org/a", "org/abc")]
    names = []
    for config in own:
        with config_scope(config):
            names.append(tokenizers.name_for(provider))
            assert tokenizers.name_for(provider) == names[-1]
    names.append(tokenizers.name_for(provider))

    assert len(set(names)) == 3
    assert [backend.count_tokens("text") for backend in backends] == [5, 7, 11]


class TestALibraryInstanceLeavesWithItsTokenizer:
    def _instance(self, table, services, config, provider) -> str:
        with config_scope(config), svc_mod.services_scope(services):
            return table.name_for(provider)

    def _provider(self) -> MagicMock:
        provider = MagicMock()
        provider.count_tokens.return_value = 1
        provider.embed_count_key.return_value = None
        return provider

    def test_releasing_an_instance_unregisters_its_tokenizer_alone(self):
        table, provider, config = _ProviderTokenizers(), self._provider(), cfg.model_copy()
        gone, kept = make_mock_services(), make_mock_services()
        gone_name = self._instance(table, gone, config, provider)
        kept_name = self._instance(table, kept, config, provider)

        table.release_instance(gone.serial)

        registered = set(xberg.list_tokenizer_backends())
        assert gone_name != kept_name
        assert gone_name not in registered
        assert kept_name in registered
        assert table.failures(gone_name) is None
        assert self._instance(table, kept, config, provider) == kept_name
        table.release_instance(kept.serial)

    def test_a_collected_instance_leaves_at_the_next_registration(self):
        table, provider, config = _ProviderTokenizers(), self._provider(), cfg.model_copy()
        services = make_mock_services()
        name = self._instance(table, services, config, provider)
        del services
        gc.collect()

        kept = make_mock_services()
        self._instance(table, kept, config, provider)

        assert name not in set(xberg.list_tokenizer_backends())
        assert name not in table._names[provider].values()
        table.release_instance(kept.serial)

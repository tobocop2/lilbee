"""Tests for model_manager.py: model lifecycle management across sources."""

import json
import logging
import re
import sys
import threading
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from unittest import mock

import httpx
import pytest
from cachetools import TTLCache

from conftest import make_hf_client
from lilbee.catalog.models import CatalogModel
from lilbee.catalog.refs import REPO_ID_HINT
from lilbee.catalog.types import ModelFormat, ModelSource, ModelTask
from lilbee.core.config import cfg
from lilbee.modelhub.model_manager import (
    ModelManager,
    ReadOnlySourceError,
    RemoteModel,
    discover_api_models,
)
from lilbee.providers.factory import sdk_library
from lilbee.providers.routing_provider import RoutingProvider
from tests import _fake_sdk
from tests._quiet_http_server import QuietHTTPServer
from tests._sys_modules import inject_modules
from tests._unreadable import POSIX_DENIES_READS, unreadable

SDK_MODULE = sdk_library().module
_NATIVE_REF = "Qwen/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q4_K_M.gguf"


def _register_native(models_dir: Path, ref: str = _NATIVE_REF) -> None:
    """Install *ref* into the manifest registry, the way a real pull does."""
    from lilbee.modelhub.registry import ModelManifest, ModelRegistry

    hf_repo, filename = ref.rsplit("/", 1)
    source = models_dir / "source.gguf"
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_bytes(b"GGUF-bytes")
    ModelRegistry(models_dir).install(
        hf_repo,
        filename,
        source,
        ModelManifest(
            hf_repo=hf_repo,
            gguf_filename=filename,
            size_bytes=source.stat().st_size,
            task=ModelTask.CHAT,
            downloaded_at="2026-04-25T00:00:00+00:00",
        ),
    )
    source.unlink()


class TestNativeIdentitiesCache:
    """``list_native_identities`` memoizes within the TTL window."""

    def test_returns_cached_within_ttl(self) -> None:
        from lilbee.modelhub.model_manager.core import ModelManager as MM

        mgr = MM(Path("/nonexistent"), cfg, hf_client=make_hf_client(cfg))
        fake_registry = mock.MagicMock()
        m = mock.MagicMock()
        m.ref = "test/m"
        m.hf_repo = "test/m"
        fake_registry.list_installed.return_value = [m]
        mgr._registry = fake_registry  # type: ignore[assignment]
        first = mgr.list_native_identities()
        # Second call within TTL must hit the cache, not call list_installed again.
        second = mgr.list_native_identities()
        assert first is second
        assert fake_registry.list_installed.call_count == 1

    @POSIX_DENIES_READS
    def test_surfaces_an_unreadable_registry(self, tmp_path: Path) -> None:
        """A tree that cannot be read must not be cached as nothing installed."""
        from lilbee.modelhub.model_manager.core import ModelManager as MM
        from lilbee.modelhub.registry import repo_to_dir

        models_dir = tmp_path / "models"
        _register_native(models_dir)
        repo_dir = models_dir / "manifests" / repo_to_dir(_NATIVE_REF.rsplit("/", 1)[0])
        mgr = MM(models_dir, cfg, hf_client=make_hf_client(cfg))

        with unreadable(repo_dir), pytest.raises(OSError):
            mgr.list_native_identities()

    def test_refetches_past_ttl(self) -> None:
        from lilbee.modelhub.model_manager import core as mm_core
        from lilbee.modelhub.model_manager.core import ModelManager as MM

        mgr = MM(Path("/nonexistent"), cfg, hf_client=make_hf_client(cfg))
        fake_registry = mock.MagicMock()
        m = mock.MagicMock()
        m.ref = "test/m"
        m.hf_repo = "test/m"
        fake_registry.list_installed.return_value = [m]
        mgr._registry = fake_registry  # type: ignore[assignment]
        # cachetools binds its timer at construction, so drive the cache clock.
        clock = {"t": 0.0}
        mgr._native_identities_cache = TTLCache(
            maxsize=1, ttl=mm_core._INSTALLED_CACHE_TTL_SECONDS, timer=lambda: clock["t"]
        )
        first = mgr.list_native_identities()
        clock["t"] = 100.0
        second = mgr.list_native_identities()
        assert fake_registry.list_installed.call_count == 2
        assert first == second
        assert first is not second


class TestModelSource:
    def test_native_value(self) -> None:
        assert ModelSource.NATIVE.value == "native"

    def test_backend_value(self) -> None:
        assert ModelSource.REMOTE.value == "remote"

    def test_members(self) -> None:
        assert set(ModelSource) == {
            ModelSource.NATIVE,
            ModelSource.REMOTE,
            ModelSource.FRONTIER,
            ModelSource.OLLAMA,
            ModelSource.LM_STUDIO,
        }

    def test_parse_none_and_empty_return_none(self) -> None:
        assert ModelSource.parse(None) is None
        assert ModelSource.parse("") is None

    def test_parse_valid_values(self) -> None:
        assert ModelSource.parse("native") is ModelSource.NATIVE
        assert ModelSource.parse("remote") is ModelSource.REMOTE

    def test_parse_invalid_raises_value_error(self) -> None:
        import pytest

        with pytest.raises(ValueError, match="invalid source 'bogus'"):
            ModelSource.parse("bogus")

    def test_has_frontier_and_ollama(self) -> None:
        assert ModelSource.FRONTIER == "frontier"
        assert ModelSource.OLLAMA == "ollama"
        assert ModelSource.parse("frontier") is ModelSource.FRONTIER
        assert ModelSource.parse("ollama") is ModelSource.OLLAMA

    def test_local_server_keys_map_to_sources(self) -> None:
        """Each local server's routing key is a valid ModelSource value.

        ``get_source`` and the catalog derive a model's source via
        ``ModelSource(spec.key)``; this contract keeps that mapping total.
        """
        from lilbee.providers.local_servers import LOCAL_SERVERS

        for spec in LOCAL_SERVERS:
            assert isinstance(ModelSource(spec.key), ModelSource)
        assert ModelSource("lm_studio") is ModelSource.LM_STUDIO


def _install_registry_model(
    models_dir: Path,
    tmp_path: Path,
    filename: str,
    data: bytes,
    repo: str = "org/repo-GGUF",
) -> str:
    """Install a model into the registry; return the canonical ref string."""
    from lilbee.modelhub.registry import ModelManifest, ModelRegistry

    source = tmp_path / filename
    source.write_bytes(data)

    registry = ModelRegistry(models_dir)
    manifest = ModelManifest(
        hf_repo=repo,
        gguf_filename=filename,
        size_bytes=len(data),
        task="chat",
        downloaded_at="2026-01-01T00:00:00+00:00",
    )
    registry.install(repo, filename, source, manifest)
    return f"{repo}/{filename}"


def _read_installed_loop(
    mgr: ModelManager, keys: list[ModelSource | None], errors: list[BaseException]
) -> None:
    """Read every installed-cache key in a loop, collecting races."""
    try:
        for i in range(500):
            mgr.list_installed(keys[i % len(keys)])
    except Exception as exc:
        errors.append(exc)


def _read_identities_loop(mgr: ModelManager, errors: list[BaseException]) -> None:
    """Read the identities cache in a loop, collecting races."""
    try:
        for _ in range(500):
            mgr.list_native_identities()
    except Exception as exc:
        errors.append(exc)


def _invalidate_loop(mgr: ModelManager, done: threading.Event, errors: list[BaseException]) -> None:
    """Clear both caches until the readers finish, collecting races."""
    try:
        while not done.is_set():
            mgr._invalidate_installed_cache()
    except Exception as exc:
        errors.append(exc)


def _hammer_caches(mgr: ModelManager, keys: list[ModelSource | None]) -> list[BaseException]:
    """Hammer both caches from readers plus invalidation; return collected races."""
    errors: list[BaseException] = []
    done = threading.Event()
    readers = [
        threading.Thread(target=_read_installed_loop, args=(mgr, keys, errors)) for _ in range(4)
    ]
    readers += [
        threading.Thread(target=_read_identities_loop, args=(mgr, errors)) for _ in range(2)
    ]
    invalidators = [
        threading.Thread(target=_invalidate_loop, args=(mgr, done, errors)) for _ in range(2)
    ]
    old_interval = sys.getswitchinterval()
    sys.setswitchinterval(0.000001)
    try:
        for thread in readers + invalidators:
            thread.start()
        for thread in readers:
            thread.join()
        done.set()
        for thread in invalidators:
            thread.join()
    finally:
        sys.setswitchinterval(old_interval)
    return errors


class TestModelManagerListInstalled:
    def test_native_lists_registered_models(self, tmp_path: Path) -> None:
        models_dir = tmp_path / "models"
        models_dir.mkdir()
        ref_a = _install_registry_model(
            models_dir, tmp_path, "llama3-8b.gguf", b"llama3-data", repo="org/llama3-8b-GGUF"
        )
        ref_b = _install_registry_model(
            models_dir, tmp_path, "mistral-7b.gguf", b"mistral-data", repo="org/mistral-7b-GGUF"
        )

        mgr = ModelManager(models_dir, cfg, hf_client=make_hf_client(cfg))
        result = mgr.list_installed(ModelSource.NATIVE)

        assert set(result) == {ref_a, ref_b}

    def test_native_empty_dir(self, tmp_path: Path) -> None:
        models_dir = tmp_path / "models"
        models_dir.mkdir()

        mgr = ModelManager(models_dir, cfg, hf_client=make_hf_client(cfg))
        assert mgr.list_installed(ModelSource.NATIVE) == []

    def test_native_missing_dir(self, tmp_path: Path) -> None:
        models_dir = tmp_path / "nonexistent"

        mgr = ModelManager(models_dir, cfg, hf_client=make_hf_client(cfg))
        assert mgr.list_installed(ModelSource.NATIVE) == []

    def test_remote_lists_models(self) -> None:
        mock_response = mock.Mock()
        mock_response.json.return_value = {
            "models": [
                {"name": "llama3:latest", "size": 4661211808},
                {"name": "nomic-embed-text:latest", "size": 274302448},
            ]
        }
        mock_response.raise_for_status = mock.Mock()

        with mock.patch(
            "lilbee.modelhub.model_manager.discovery._http_get", return_value=mock_response
        ) as mock_get:
            mgr = ModelManager(Path("/tmp"), cfg, hf_client=make_hf_client(cfg))
            result = mgr.list_installed(ModelSource.REMOTE)

        # REMOTE now spans every configured server; Ollama is probed via /api/tags.
        called_urls = [call.args[0] for call in mock_get.call_args_list]
        assert "http://localhost:11434/api/tags" in called_urls
        assert set(result) == {"llama3:latest", "nomic-embed-text:latest"}

    def test_remote_connection_error(self) -> None:
        with mock.patch(
            "lilbee.modelhub.model_manager.discovery._http_get",
            side_effect=httpx.ConnectError("Connection refused"),
        ):
            mgr = ModelManager(Path("/tmp"), cfg, hf_client=make_hf_client(cfg))
            result = mgr.list_installed(ModelSource.REMOTE)

        assert result == []

    def test_remote_empty_response(self) -> None:
        mock_response = mock.Mock()
        mock_response.json.return_value = {"models": []}
        mock_response.raise_for_status = mock.Mock()

        with mock.patch(
            "lilbee.modelhub.model_manager.discovery._http_get", return_value=mock_response
        ):
            mgr = ModelManager(Path("/tmp"), cfg, hf_client=make_hf_client(cfg))
            result = mgr.list_installed(ModelSource.REMOTE)

        assert result == []

    def test_none_source_lists_both(self, tmp_path: Path) -> None:
        models_dir = tmp_path / "models"
        models_dir.mkdir()
        native_ref = _install_registry_model(
            models_dir, tmp_path, "native.gguf", b"native-data", repo="org/native-GGUF"
        )

        mock_response = mock.Mock()
        mock_response.json.return_value = {"models": [{"name": "remote-model:latest"}]}
        mock_response.raise_for_status = mock.Mock()

        with mock.patch(
            "lilbee.modelhub.model_manager.discovery._http_get", return_value=mock_response
        ):
            mgr = ModelManager(models_dir, cfg, hf_client=make_hf_client(cfg))
            result = mgr.list_installed(None)

        assert set(result) == {native_ref, "remote-model:latest"}

    def test_none_source_deduplicates(self, tmp_path: Path) -> None:
        """If the same ref appears in both sources, it should appear once."""
        models_dir = tmp_path / "models"
        models_dir.mkdir()
        native_ref = _install_registry_model(
            models_dir, tmp_path, "shared.gguf", b"shared-data", repo="org/shared-GGUF"
        )

        # The remote backend reports the same ref string verbatim.
        mock_response = mock.Mock()
        mock_response.json.return_value = {"models": [{"name": native_ref}]}
        mock_response.raise_for_status = mock.Mock()

        with mock.patch(
            "lilbee.modelhub.model_manager.discovery._http_get", return_value=mock_response
        ):
            mgr = ModelManager(models_dir, cfg, hf_client=make_hf_client(cfg))
            result = mgr.list_installed(None)

        assert result.count(native_ref) == 1

    def test_second_call_within_ttl_uses_cache(self) -> None:
        """Two back-to-back calls should hit the HTTP endpoint only once."""
        mock_response = mock.Mock()
        mock_response.json.return_value = {"models": [{"name": "llama3:latest"}]}
        mock_response.raise_for_status = mock.Mock()

        with mock.patch(
            "lilbee.modelhub.model_manager.discovery._http_get", return_value=mock_response
        ) as mock_get:
            mgr = ModelManager(Path("/tmp"), cfg, hf_client=make_hf_client(cfg))
            mgr.list_installed(ModelSource.REMOTE)
            after_first = mock_get.call_count
            mgr.list_installed(ModelSource.REMOTE)

        # The second call is served from cache: no additional network calls,
        # regardless of how many servers the first fetch probed.
        assert mock_get.call_count == after_first

    def test_cache_expires_after_ttl(self) -> None:
        """After the TTL window elapses, list_installed refetches."""
        mock_response = mock.Mock()
        mock_response.json.return_value = {"models": [{"name": "llama3:latest"}]}
        mock_response.raise_for_status = mock.Mock()

        from lilbee.modelhub.model_manager import core as mm_core

        with mock.patch(
            "lilbee.modelhub.model_manager.discovery._http_get", return_value=mock_response
        ) as mock_get:
            mgr = ModelManager(Path("/tmp"), cfg, hf_client=make_hf_client(cfg))
            # cachetools binds its timer at construction, so drive the cache clock.
            clock = {"t": 0.0}
            mgr._installed_cache = TTLCache(
                maxsize=8, ttl=mm_core._INSTALLED_CACHE_TTL_SECONDS, timer=lambda: clock["t"]
            )
            mgr.list_installed(ModelSource.REMOTE)
            after_first = mock_get.call_count
            clock["t"] = 100.0
            mgr.list_installed(ModelSource.REMOTE)

        # Past the TTL the second call refetches, doubling the per-fetch calls.
        assert mock_get.call_count == 2 * after_first

    def test_poll_within_ttl_hits_cache(self) -> None:
        """A 30s poll inside the TTL window shares the first fetch."""
        mock_response = mock.Mock()
        mock_response.json.return_value = {"models": []}
        mock_response.raise_for_status = mock.Mock()

        from lilbee.modelhub.model_manager import core as mm_core

        with mock.patch(
            "lilbee.modelhub.model_manager.discovery._http_get", return_value=mock_response
        ) as mock_get:
            mgr = ModelManager(Path("/tmp"), cfg, hf_client=make_hf_client(cfg))
            # cachetools binds its timer at construction, so drive the cache clock.
            clock = {"t": 0.0}
            mgr._installed_cache = TTLCache(
                maxsize=8, ttl=mm_core._INSTALLED_CACHE_TTL_SECONDS, timer=lambda: clock["t"]
            )
            mgr.list_installed(ModelSource.REMOTE)
            after_first = mock_get.call_count
            # Real 30s polls land just past the mark; the TTL absorbs the drift.
            clock["t"] = 30.001
            assert mgr.list_installed(ModelSource.REMOTE) == []

        assert mock_get.call_count == after_first

    def test_staleness_bounded_by_ttl(self) -> None:
        """Steady 30s polling refetches each TTL window instead of holding stale data."""
        mock_response = mock.Mock()
        mock_response.json.return_value = {"models": []}
        mock_response.raise_for_status = mock.Mock()

        from lilbee.modelhub.model_manager import core as mm_core

        with mock.patch(
            "lilbee.modelhub.model_manager.discovery._http_get", return_value=mock_response
        ) as mock_get:
            mgr = ModelManager(Path("/tmp"), cfg, hf_client=make_hf_client(cfg))
            # cachetools binds its timer at construction, so drive the cache clock.
            clock = {"t": 0.0}
            mgr._installed_cache = TTLCache(
                maxsize=8, ttl=mm_core._INSTALLED_CACHE_TTL_SECONDS, timer=lambda: clock["t"]
            )
            mgr.list_installed(ModelSource.REMOTE)
            after_first = mock_get.call_count
            for tick in (30.001, 61.0, 91.0, 122.0):
                clock["t"] = tick
                assert mgr.list_installed(ModelSource.REMOTE) == []

        # Fetches at t=0, t=61, and t=122; the 30s polls in between hit.
        assert mock_get.call_count == 3 * after_first

    def test_concurrent_cache_access_never_raises(self) -> None:
        """Concurrent readers plus invalidation never raise.

        TTLCache splices its link list without a lock; the forced switch
        interval lands thread switches inside that window every run.
        """
        mock_response = mock.Mock()
        mock_response.json.return_value = {"models": []}
        mock_response.raise_for_status = mock.Mock()

        with mock.patch(
            "lilbee.modelhub.model_manager.discovery._http_get", return_value=mock_response
        ):
            mgr = ModelManager(Path("/tmp"), cfg, hf_client=make_hf_client(cfg))
            # A short TTL expires entries mid-hammer, the same
            # expire-during-write path production hits at TTL boundaries.
            mgr._installed_cache = TTLCache(maxsize=8, ttl=0.002)
            mgr._native_identities_cache = TTLCache(maxsize=1, ttl=0.002)
            errors = _hammer_caches(mgr, [None, *list(ModelSource)])

        if errors:
            raise errors[0]

    def test_production_caches_carry_the_configured_ttl(self) -> None:
        """Both production caches expire at the module TTL, not a literal."""
        from lilbee.modelhub.model_manager import core as mm_core

        mgr = ModelManager(Path("/tmp"), cfg, hf_client=make_hf_client(cfg))
        assert mgr._installed_cache.ttl == mm_core._INSTALLED_CACHE_TTL_SECONDS
        assert mgr._native_identities_cache.ttl == mm_core._INSTALLED_CACHE_TTL_SECONDS

    def test_pull_invalidates_cache(self, tmp_path: Path) -> None:
        """After pull(), the next list_installed must refetch."""
        models_dir = tmp_path / "models"
        models_dir.mkdir()
        _install_registry_model(
            models_dir, tmp_path, "before.gguf", b"before-data", repo="org/before-GGUF"
        )

        mock_response = mock.Mock()
        mock_response.json.return_value = {"models": []}
        mock_response.raise_for_status = mock.Mock()

        with mock.patch(
            "lilbee.modelhub.model_manager.discovery._http_get", return_value=mock_response
        ):
            mgr = ModelManager(models_dir, cfg, hf_client=make_hf_client(cfg))
            mgr.list_installed(ModelSource.NATIVE)  # populate cache
            assert mgr._installed_cache

            # Swap the pull implementation so we don't actually fetch.
            with mock.patch.object(mgr, "_pull_native", return_value=Path("/tmp/x")):
                mgr.pull("Qwen/Qwen3-0.6B-GGUF", ModelSource.NATIVE)

            assert mgr._installed_cache == {}

    def test_remove_invalidates_cache(self, tmp_path: Path) -> None:
        """After remove(), the next list_installed must refetch."""
        models_dir = tmp_path / "models"
        models_dir.mkdir()
        ref = _install_registry_model(
            models_dir, tmp_path, "doomed.gguf", b"doomed-data", repo="org/doomed-GGUF"
        )

        mock_response = mock.Mock()
        mock_response.json.return_value = {"models": []}
        mock_response.raise_for_status = mock.Mock()

        with mock.patch(
            "lilbee.modelhub.model_manager.discovery._http_get", return_value=mock_response
        ):
            mgr = ModelManager(models_dir, cfg, hf_client=make_hf_client(cfg))
            mgr.list_installed(None)  # populate cache
            assert mgr._installed_cache

            mgr.remove(ref, ModelSource.NATIVE)
            assert mgr._installed_cache == {}


class TestModelManagerIsInstalled:
    def test_native_installed(self, tmp_path: Path) -> None:
        models_dir = tmp_path / "models"
        models_dir.mkdir()
        _register_native(models_dir)

        mgr = ModelManager(models_dir, cfg, hf_client=make_hf_client(cfg))
        assert mgr.is_installed(_NATIVE_REF, ModelSource.NATIVE) is True

    def test_unregistered_gguf_under_models_dir_is_not_installed(self, tmp_path: Path) -> None:
        """A GGUF nothing registered is absent from every listing, so not installed."""
        models_dir = tmp_path / "models"
        models_dir.mkdir()
        (models_dir / "llama3-8b.gguf").touch()

        mgr = ModelManager(models_dir, cfg, hf_client=make_hf_client(cfg))
        assert mgr.is_installed("llama3-8b.gguf", ModelSource.NATIVE) is False

    def test_native_not_installed(self, tmp_path: Path) -> None:
        models_dir = tmp_path / "models"
        models_dir.mkdir()

        mgr = ModelManager(models_dir, cfg, hf_client=make_hf_client(cfg))
        assert mgr.is_installed("missing.gguf", ModelSource.NATIVE) is False

    def test_providers_installed(self) -> None:
        mock_response = mock.Mock()
        mock_response.json.return_value = {"models": [{"name": "llama3:latest"}]}
        mock_response.raise_for_status = mock.Mock()

        with mock.patch(
            "lilbee.modelhub.model_manager.discovery._http_get", return_value=mock_response
        ):
            mgr = ModelManager(Path("/tmp"), cfg, hf_client=make_hf_client(cfg))
            result = mgr.is_installed("llama3:latest", ModelSource.REMOTE)

        assert result is True

    def test_remote_not_installed(self) -> None:
        mock_response = mock.Mock()
        mock_response.json.return_value = {"models": []}
        mock_response.raise_for_status = mock.Mock()

        with mock.patch(
            "lilbee.modelhub.model_manager.discovery._http_get", return_value=mock_response
        ):
            mgr = ModelManager(Path("/tmp"), cfg, hf_client=make_hf_client(cfg))
            result = mgr.is_installed("missing:latest", ModelSource.REMOTE)

        assert result is False

    def test_none_source_checks_both(self, tmp_path: Path) -> None:
        models_dir = tmp_path / "models"
        models_dir.mkdir()
        _register_native(models_dir)

        mock_response = mock.Mock()
        mock_response.json.return_value = {"models": []}
        mock_response.raise_for_status = mock.Mock()

        with mock.patch(
            "lilbee.modelhub.model_manager.discovery._http_get", return_value=mock_response
        ):
            mgr = ModelManager(models_dir, cfg, hf_client=make_hf_client(cfg))
            assert mgr.is_installed(_NATIVE_REF, None) is True
            assert mgr.is_installed("remote-model:latest", None) is False


class TestModelManagerGetSource:
    def test_native_model(self, tmp_path: Path) -> None:
        models_dir = tmp_path / "models"
        models_dir.mkdir()
        _register_native(models_dir)

        mgr = ModelManager(models_dir, cfg, hf_client=make_hf_client(cfg))
        assert mgr.get_source(_NATIVE_REF) == ModelSource.NATIVE

    def test_bare_ollama_model_is_remote_source(self) -> None:
        """A bare name a backend reports installed is generic REMOTE.

        Granular source comes only from a provider prefix; a bare name names
        no specific server, so it stays REMOTE.
        """
        mock_response = mock.Mock()
        mock_response.json.return_value = {"models": [{"name": "llama3:latest"}]}
        mock_response.raise_for_status = mock.Mock()

        with mock.patch(
            "lilbee.modelhub.model_manager.discovery._http_get", return_value=mock_response
        ):
            mgr = ModelManager(Path("/tmp"), cfg, hf_client=make_hf_client(cfg))
            result = mgr.get_source("llama3:latest")

        assert result == ModelSource.REMOTE

    def test_ollama_prefixed_ref_is_ollama_source_without_network(self) -> None:
        """An ``ollama/`` ref classifies on the prefix, no /api/tags call."""
        mgr = ModelManager(Path("/tmp"), cfg, hf_client=make_hf_client(cfg))
        with mock.patch("lilbee.modelhub.model_manager.discovery._http_get") as mock_get:
            result = mgr.get_source("ollama/llama3:latest")
        assert result == ModelSource.OLLAMA
        mock_get.assert_not_called()

    def test_api_prefixed_ref_is_frontier_source(self) -> None:
        """A hosted API ref classifies as FRONTIER without a network call."""
        mgr = ModelManager(Path("/tmp"), cfg, hf_client=make_hf_client(cfg))
        with mock.patch("lilbee.modelhub.model_manager.discovery._http_get") as mock_get:
            result = mgr.get_source("gemini/gemini-2.5-pro")
        assert result == ModelSource.FRONTIER
        mock_get.assert_not_called()

    def test_lm_studio_prefixed_ref_is_lm_studio_source_without_network(self) -> None:
        """An ``lm_studio/`` ref classifies on the prefix, no network call."""
        mgr = ModelManager(Path("/tmp"), cfg, hf_client=make_hf_client(cfg))
        with mock.patch("lilbee.modelhub.model_manager.discovery._http_get") as mock_get:
            result = mgr.get_source("lm_studio/qwen2.5-coder")
        assert result == ModelSource.LM_STUDIO
        mock_get.assert_not_called()

    def test_bare_model_on_lm_studio_backend_is_remote_source(self) -> None:
        """A bare name an LM Studio backend reports installed stays generic REMOTE.

        Without a provider prefix the source is not specialized to a server.
        """
        mock_response = mock.Mock()
        mock_response.json.return_value = {"data": [{"id": "qwen2.5-coder"}]}
        mock_response.raise_for_status = mock.Mock()

        with mock.patch(
            "lilbee.modelhub.model_manager.discovery._http_get", return_value=mock_response
        ):
            mgr = ModelManager(Path("/tmp"), cfg, hf_client=make_hf_client(cfg))
            result = mgr.get_source("qwen2.5-coder")

        assert result == ModelSource.REMOTE

    def test_bare_model_on_unknown_backend_is_remote_source(self) -> None:
        """A bare name a non-Ollama/LM-Studio backend reports stays generic REMOTE."""
        mock_response = mock.Mock()
        mock_response.json.return_value = {"models": [{"name": "custom-model"}]}
        mock_response.raise_for_status = mock.Mock()

        with mock.patch(
            "lilbee.modelhub.model_manager.discovery._http_get", return_value=mock_response
        ):
            mgr = ModelManager(Path("/tmp"), cfg, hf_client=make_hf_client(cfg))
            result = mgr.get_source("custom-model")

        assert result == ModelSource.REMOTE

    def test_native_takes_precedence(self, tmp_path: Path) -> None:
        """When model exists in both sources, NATIVE takes precedence."""
        models_dir = tmp_path / "models"
        models_dir.mkdir()
        _register_native(models_dir)

        mock_response = mock.Mock()
        mock_response.json.return_value = {"models": [{"name": _NATIVE_REF}]}
        mock_response.raise_for_status = mock.Mock()

        with mock.patch(
            "lilbee.modelhub.model_manager.discovery._http_get", return_value=mock_response
        ):
            mgr = ModelManager(models_dir, cfg, hf_client=make_hf_client(cfg))
            result = mgr.get_source(_NATIVE_REF)

        assert result == ModelSource.NATIVE

    def test_not_found_returns_none(self, tmp_path: Path) -> None:
        models_dir = tmp_path / "models"
        models_dir.mkdir()

        mock_response = mock.Mock()
        mock_response.json.return_value = {"models": []}
        mock_response.raise_for_status = mock.Mock()

        with mock.patch(
            "lilbee.modelhub.model_manager.discovery._http_get", return_value=mock_response
        ):
            mgr = ModelManager(models_dir, cfg, hf_client=make_hf_client(cfg))
            result = mgr.get_source("nonexistent.gguf")

        assert result is None


class TestModelManagerPull:
    def test_native_delegates_to_catalog(self, tmp_path: Path) -> None:
        models_dir = tmp_path / "models"
        models_dir.mkdir()

        fake_entry = CatalogModel(
            hf_repo="acme/test-model-GGUF",
            gguf_filename="*.gguf",
            size_gb=0.0,
            min_ram_gb=0.0,
            description="",
            featured=False,
            downloads=0,
            task=ModelTask.CHAT,
        )

        def fake_download(
            entry: object,
            engine,
            *,
            on_progress: object = None,
            on_complete: object = None,
            on_retry: object = None,
            cancel: object = None,
        ) -> Path:
            path = models_dir / entry.gguf_filename
            path.write_text("fake model")
            return path

        mgr = ModelManager(models_dir, cfg, hf_client=make_hf_client(cfg))
        with (
            mock.patch(
                "lilbee.catalog.resolve_pull_target", return_value=fake_entry
            ) as mock_resolve,
            mock.patch("lilbee.catalog.download_model", side_effect=fake_download) as mock_dl,
            # The pull names the file before transferring so it can be checked
            # against the engine; without this the resolve reaches HuggingFace.
            mock.patch("lilbee.catalog.download.resolve_filename", return_value="test-model.gguf"),
        ):
            result = mgr.pull("test-model", ModelSource.NATIVE)

        # once for the arch guard, once for the download
        assert mock_resolve.call_count == 2
        mock_resolve.assert_called_with("test-model", hf_client=mgr._hf_client)
        mock_dl.assert_called_once()
        call = mock_dl.call_args
        # the pull resolves the file before handing the entry down
        assert call.args[0].hf_repo == fake_entry.hf_repo
        assert call.args[0].gguf_filename == "test-model.gguf"
        assert call.kwargs["on_progress"] is None
        assert callable(call.kwargs["on_complete"])
        assert result is not None
        assert result.name == "test-model.gguf"

    def test_native_pull_succeeds_for_arbitrary_hf_repo(self, tmp_path: Path) -> None:
        """Non-featured HF repos round-trip through an ad-hoc catalog entry."""
        models_dir = tmp_path / "models"
        models_dir.mkdir()

        captured: list[object] = []

        def fake_download(
            entry: object,
            engine,
            *,
            on_progress: object = None,
            on_complete: object = None,
            on_retry: object = None,
            cancel: object = None,
        ) -> Path:
            captured.append(entry)
            path = models_dir / "adhoc.gguf"
            path.write_text("fake model")
            return path

        mgr = ModelManager(models_dir, cfg, hf_client=make_hf_client(cfg))
        with (
            mock.patch("lilbee.catalog.download_model", side_effect=fake_download),
            mock.patch(
                "lilbee.catalog.download.resolve_filename",
                return_value="gemma-2-2b-it-Q4_K_M.gguf",
            ),
        ):
            mgr.pull("bartowski/gemma-2-2b-it-GGUF", ModelSource.NATIVE)

        assert len(captured) == 1
        entry = captured[0]
        assert entry.hf_repo == "bartowski/gemma-2-2b-it-GGUF"
        assert entry.gguf_filename == "gemma-2-2b-it-Q4_K_M.gguf"
        assert entry.featured is False

    @staticmethod
    def _pull_entry(
        tmp_path: Path,
        fmt: ModelFormat,
        task: ModelTask,
        *,
        size_known: bool = True,
        on_notice: Callable[[str], None] | None = None,
        steps: list[object] | None = None,
    ) -> list[object]:
        """Pull one entry through ``_pull_native``; return the fit and download steps in order."""
        from lilbee.catalog.pull_fit import PullFit

        models_dir = tmp_path / "models"
        models_dir.mkdir()
        entry = CatalogModel(
            hf_repo="acme/test-model",
            gguf_filename="model.safetensors",
            size_gb=0.0,
            min_ram_gb=0.0,
            description="",
            featured=False,
            downloads=0,
            task=task,
            format=fmt,
        )
        steps = [] if steps is None else steps

        engine = mock.Mock()

        def fit(repo: str, picked: object, *, token: object = None) -> PullFit:
            steps.append(("fit", repo, picked is engine))
            return PullFit(
                device_bytes=5 * 1024**3, ctx=8192, size_known=size_known, upper_bound=False
            )

        def download(*_args: object, **_kwargs: object) -> Path:
            steps.append("download")
            return models_dir / "model.safetensors"

        with (
            mock.patch("lilbee.catalog.resolve_pull_target", return_value=entry),
            mock.patch("lilbee.catalog.pull_fit.chat_pull_fit", side_effect=fit),
            mock.patch("lilbee.catalog.download_model", side_effect=download),
        ):
            ModelManager(models_dir, cfg, hf_client=make_hf_client(cfg))._pull_native(
                "acme/test-model", engine, on_notice=on_notice
            )
        return steps

    @pytest.mark.parametrize("fmt", [ModelFormat.SAFETENSORS, ModelFormat.MLX])
    def test_a_safetensors_chat_pull_works_out_the_memory_need_before_the_download(
        self, fmt: ModelFormat, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.INFO, logger="lilbee.modelhub.model_manager.core"):
            steps = self._pull_entry(tmp_path, fmt, ModelTask.CHAT)
        assert steps == [("fit", "acme/test-model", True), "download"]
        assert "acme/test-model: This model needs 5.0 GiB at a context of" in caplog.text
        assert [r.levelno for r in caplog.records if "needs 5.0 GiB" in r.message] == [logging.INFO]

    def test_a_model_the_engine_refuses_is_judged_before_the_download(self, tmp_path: Path) -> None:
        steps: list[object] = []

        def refuse(
            entry: CatalogModel, _judge: object, _on_notice: object, *, hf_client: object
        ) -> None:
            steps.append(("judged", entry.hf_repo))
            raise RuntimeError("the engine refuses it")

        with (
            mock.patch("lilbee.modelhub.pick_check.require_loadable", side_effect=refuse),
            pytest.raises(RuntimeError, match="the engine refuses it"),
        ):
            self._pull_entry(tmp_path, ModelFormat.GGUF, ModelTask.CHAT, steps=steps)

        assert steps == [("judged", "acme/test-model")]

    def test_an_unknown_size_goes_to_the_notice_callback(self, tmp_path: Path) -> None:
        notices: list[str] = []
        self._pull_entry(
            tmp_path,
            ModelFormat.SAFETENSORS,
            ModelTask.CHAT,
            size_known=False,
            on_notice=notices.append,
        )
        assert notices == ["The size of this model is unknown, so 5.0 GiB is reserved for it."]

    def test_a_pull_logs_an_unknown_size_once(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.DEBUG):
            self._pull_entry(tmp_path, ModelFormat.SAFETENSORS, ModelTask.CHAT, size_known=False)
        assert len([r for r in caplog.records if "is unknown" in r.getMessage()]) == 1

    def test_a_known_size_sends_no_notice(self, tmp_path: Path) -> None:
        notices: list[str] = []
        self._pull_entry(
            tmp_path, ModelFormat.SAFETENSORS, ModelTask.CHAT, on_notice=notices.append
        )
        assert notices == []

    def test_an_unknown_size_pull_without_a_callback_still_downloads(self, tmp_path: Path) -> None:
        steps = self._pull_entry(
            tmp_path, ModelFormat.SAFETENSORS, ModelTask.CHAT, size_known=False
        )
        assert steps[-1] == "download"

    def test_a_gguf_qualified_pull_downloads_what_the_bare_repo_downloads(
        self, tmp_path: Path
    ) -> None:
        downloaded: list[CatalogModel] = []

        def download(entry: CatalogModel, *_args: object, **_kwargs: object) -> Path:
            downloaded.append(entry)
            return tmp_path / "model.gguf"

        manager = ModelManager(tmp_path, cfg, hf_client=make_hf_client(cfg))
        with (
            mock.patch("lilbee.catalog.download_model", side_effect=download),
            mock.patch("lilbee.catalog.download.resolve_filename", return_value="m-Q4_K_M.gguf"),
        ):
            for ref in ("acme/Repo-GGUF", "acme/Repo-GGUF#gguf"):
                manager._pull_native(ref, mock.Mock())
        assert len(downloaded) == 2
        assert downloaded[0] == downloaded[1]
        assert (downloaded[1].hf_repo, downloaded[1].gguf_filename) == (
            "acme/Repo-GGUF",
            "m-Q4_K_M.gguf",
        )

    @pytest.mark.parametrize(
        ("fmt", "task"),
        [
            (ModelFormat.GGUF, ModelTask.CHAT),
            (ModelFormat.SAFETENSORS, ModelTask.EMBEDDING),
            (ModelFormat.SAFETENSORS, ModelTask.RERANK),
            (ModelFormat.OPENVINO, ModelTask.CHAT),
        ],
    )
    def test_a_pull_that_is_not_a_safetensors_chat_model_reads_no_memory_need(
        self, fmt: ModelFormat, task: ModelTask, tmp_path: Path
    ) -> None:
        with mock.patch("lilbee.catalog.download.resolve_filename", return_value="m.gguf"):
            steps = self._pull_entry(tmp_path, fmt, task)
        assert steps == ["download"]

    def test_native_pull_unknown_short_name_raises(self, tmp_path: Path) -> None:
        models_dir = tmp_path / "models"
        models_dir.mkdir()

        mgr = ModelManager(models_dir, cfg, hf_client=make_hf_client(cfg))
        with (
            mock.patch("lilbee.catalog.resolve_pull_target", return_value=None),
            pytest.raises(RuntimeError, match=re.escape(REPO_ID_HINT)),
        ):
            mgr.pull("nonexistent-model", ModelSource.NATIVE)

    def test_remote_pull_refused_naming_the_server(self, tmp_path: Path) -> None:
        """Local servers are read-only; a remote pull is refused without any HTTP call."""
        models_dir = tmp_path / "models"
        models_dir.mkdir()

        mgr = ModelManager(models_dir, cfg, hf_client=make_hf_client(cfg))
        with (
            mock.patch("httpx.Client") as mock_client,
            pytest.raises(ReadOnlySourceError, match="Ollama"),
        ):
            mgr.pull("llama3:latest", ModelSource.OLLAMA)
        mock_client.assert_not_called()

    def test_remote_pull_refused_for_lm_studio(self, tmp_path: Path) -> None:
        models_dir = tmp_path / "models"
        models_dir.mkdir()

        mgr = ModelManager(models_dir, cfg, hf_client=make_hf_client(cfg))
        with pytest.raises(ValueError, match="LM Studio"):
            mgr.pull("qwen2.5-7b-instruct", ModelSource.LM_STUDIO)


class TestModelManagerRemove:
    def test_native_leaves_a_file_without_a_record(self, tmp_path: Path) -> None:
        models_dir = tmp_path / "models"
        models_dir.mkdir()
        model_file = models_dir / "llama3-8b.gguf"
        model_file.write_text("fake model data")

        mgr = ModelManager(models_dir, cfg, hf_client=make_hf_client(cfg))

        assert mgr.remove("llama3-8b.gguf", ModelSource.NATIVE) is None
        assert model_file.exists()

    def test_native_remove_nonexistent(self, tmp_path: Path) -> None:
        models_dir = tmp_path / "models"
        models_dir.mkdir()

        mgr = ModelManager(models_dir, cfg, hf_client=make_hf_client(cfg))
        removed = mgr.remove("missing.gguf", ModelSource.NATIVE)
        assert removed is None

    def test_native_remove_path_traversal_blocked(self, tmp_path: Path) -> None:
        """The guard refuses the escape, so the file the ref points at survives."""
        models_dir = tmp_path / "nested" / "models"
        models_dir.mkdir(parents=True)
        victim = tmp_path / "victim.gguf"
        victim.write_bytes(b"GGUF-bytes")

        mgr = ModelManager(models_dir, cfg, hf_client=make_hf_client(cfg))
        removed = mgr.remove("../../victim.gguf", ModelSource.NATIVE)

        assert removed is None
        assert victim.exists()

    def test_remove_refuses_ollama_source(self) -> None:
        """Ollama is read-only: an explicit OLLAMA source is refused, never deleted."""
        with mock.patch("httpx.request") as mock_req:
            mgr = ModelManager(Path("/tmp"), cfg, hf_client=make_hf_client(cfg))
            with pytest.raises(ValueError, match="Ollama models but doesn't remove them"):
                mgr.remove("ollama/llama3:latest", ModelSource.OLLAMA)
        mock_req.assert_not_called()

    def test_remove_refuses_lm_studio_source(self) -> None:
        """LM Studio is read-only: an explicit LM_STUDIO source is refused."""
        with mock.patch("httpx.request") as mock_req:
            mgr = ModelManager(Path("/tmp"), cfg, hf_client=make_hf_client(cfg))
            with pytest.raises(ValueError, match="LM Studio models but doesn't remove them"):
                mgr.remove("lm_studio/qwen2.5-coder", ModelSource.LM_STUDIO)
        mock_req.assert_not_called()

    def test_remove_refuses_generic_remote_source(self) -> None:
        """A generic REMOTE source on an undetected backend is refused too."""
        mgr = ModelManager(Path("/tmp"), cfg, hf_client=make_hf_client(cfg))
        with pytest.raises(ValueError, match="doesn't remove them"):
            mgr.remove("custom-model", ModelSource.REMOTE)

    def test_remove_refuses_ollama_prefixed_ref_without_network(self) -> None:
        """An ``ollama/`` ref with source=None resolves on the prefix, no network call."""
        with (
            mock.patch("lilbee.modelhub.model_manager.discovery._http_get") as mock_get,
            mock.patch("httpx.request") as mock_req,
        ):
            mgr = ModelManager(Path("/tmp"), cfg, hf_client=make_hf_client(cfg))
            with pytest.raises(ValueError, match="doesn't remove them"):
                mgr.remove("ollama/llama3:latest")
        mock_get.assert_not_called()
        mock_req.assert_not_called()

    def test_remove_refuses_bare_backend_model_with_source_none(self) -> None:
        """A bare name the backend reports installed resolves to a read-only source."""
        mock_response = mock.Mock()
        mock_response.json.return_value = {"models": [{"name": "llama3:latest"}]}
        mock_response.raise_for_status = mock.Mock()

        with mock.patch(
            "lilbee.modelhub.model_manager.discovery._http_get", return_value=mock_response
        ):
            mgr = ModelManager(Path("/tmp"), cfg, hf_client=make_hf_client(cfg))
            with pytest.raises(ValueError, match="doesn't remove them"):
                mgr.remove("llama3:latest")

    def test_none_source_removes_nothing_from_a_backend(self, tmp_path: Path) -> None:
        """source=None on an unrecorded name never touches any backend."""
        with (
            mock.patch("lilbee.modelhub.model_manager.discovery._http_get") as mock_get,
            mock.patch("httpx.request") as mock_req,
        ):
            mock_get.return_value.json.return_value = {"models": []}
            mgr = ModelManager(tmp_path, cfg, hf_client=make_hf_client(cfg))

            assert mgr.remove("my-model.gguf", None) is None
        mock_req.assert_not_called()

    def test_remove_unknown_model_source_none_returns_none(self) -> None:
        """source=None on a model in no known source is a no-op, not a refusal."""
        mock_response = mock.Mock()
        mock_response.json.return_value = {"models": []}
        mock_response.raise_for_status = mock.Mock()

        with mock.patch(
            "lilbee.modelhub.model_manager.discovery._http_get", return_value=mock_response
        ):
            mgr = ModelManager(Path("/tmp"), cfg, hf_client=make_hf_client(cfg))
            result = mgr.remove("nonexistent.gguf")

        assert result is None


class TestServicesIntegration:
    """``ModelManager`` lifecycle inside the ``Services`` container."""

    def setup_method(self) -> None:
        from lilbee.app.services import reset_services

        reset_services()

    def teardown_method(self) -> None:
        from lilbee.app.services import reset_services

        reset_services()

    def test_services_holds_model_manager(self, tmp_path: Path) -> None:
        from lilbee.app.services import get_services
        from lilbee.core.config import cfg

        cfg.models_dir = tmp_path / "models"
        mgr = get_services().model_manager
        assert isinstance(mgr, ModelManager)
        assert mgr._models_dir == tmp_path / "models"

    def test_services_returns_same_model_manager(self, tmp_path: Path) -> None:
        from lilbee.app.services import get_services
        from lilbee.core.config import cfg

        cfg.models_dir = tmp_path / "models"
        mgr1 = get_services().model_manager
        mgr2 = get_services().model_manager
        assert mgr1 is mgr2

    def test_reset_services_creates_new_model_manager(self, tmp_path: Path) -> None:
        from lilbee.app.services import get_services, reset_services
        from lilbee.core.config import cfg

        cfg.models_dir = tmp_path / "models"
        mgr1 = get_services().model_manager
        reset_services()
        mgr2 = get_services().model_manager
        assert mgr1 is not mgr2


class TestRemoteEdgeCases:
    def test_remote_http_error(self, tmp_path: Path) -> None:
        mock_response = mock.Mock()
        mock_response.status_code = 500
        mock_response.text = "Internal Server Error"
        mock_response.raise_for_status.side_effect = httpx.HTTPStatusError(
            "Server Error", request=mock.Mock(), response=mock_response
        )

        with mock.patch(
            "lilbee.modelhub.model_manager.discovery._http_get", return_value=mock_response
        ):
            mgr = ModelManager(models_dir=tmp_path, config=cfg, hf_client=make_hf_client(cfg))
            result = mgr.list_installed(ModelSource.REMOTE)

        assert result == []

    def test_remote_timeout(self, tmp_path: Path) -> None:
        with mock.patch(
            "lilbee.modelhub.model_manager.discovery._http_get",
            side_effect=httpx.TimeoutException("timeout"),
        ):
            mgr = ModelManager(models_dir=tmp_path, config=cfg, hf_client=make_hf_client(cfg))
            result = mgr.list_installed(ModelSource.REMOTE)

        assert result == []


class TestIsNativeRegistry:
    def test_is_native_true_when_in_registry(self, tmp_path: Path) -> None:
        """_is_native returns True when the ref points at an installed manifest."""
        models_dir = tmp_path / "models"
        models_dir.mkdir()
        ref = _install_registry_model(
            models_dir, tmp_path, "my-reg.gguf", b"data", repo="org/my-reg-GGUF"
        )

        mgr = ModelManager(models_dir, cfg, hf_client=make_hf_client(cfg))
        assert mgr._is_native(ref) is True


class TestRemoveNativeRegistry:
    @pytest.mark.parametrize("source", [ModelSource.NATIVE, None])
    def test_remove_native_from_registry(self, tmp_path: Path, source: ModelSource | None) -> None:
        """remove drops the manifest from the registry."""
        from lilbee.modelhub.registry import ModelRegistry

        models_dir = tmp_path / "models"
        models_dir.mkdir()
        ref = _install_registry_model(
            models_dir, tmp_path, "removable.gguf", b"data", repo="org/removable-GGUF"
        )

        registry = ModelRegistry(models_dir)
        mgr = ModelManager(models_dir, cfg, hf_client=make_hf_client(cfg))
        assert mgr.remove(ref, source)
        assert not registry.is_installed(ref)


class TestClassifyRemoteTask:
    def test_bge_reranker_classified_as_rerank(self) -> None:
        """bge-reranker-* classifies as rerank despite bge being in _EMBEDDING_FAMILIES."""
        from lilbee.catalog.types import ModelTask
        from lilbee.modelhub.model_manager.discovery import _classify_remote_task

        assert _classify_remote_task("bge-reranker-base", "bge") == ModelTask.RERANK
        assert _classify_remote_task("bge-reranker-large:latest", "bge") == ModelTask.RERANK

    def test_bge_m3_classified_as_embedding(self) -> None:
        """Regular bge embedding models still classify as EMBEDDING."""
        from lilbee.catalog.types import ModelTask
        from lilbee.modelhub.model_manager.discovery import _classify_remote_task

        assert _classify_remote_task("bge-m3:latest", "bge") == ModelTask.EMBEDDING

    def test_cross_encoder_classified_as_rerank(self) -> None:
        """cross-encoder/* sentence-transformers rerankers hit the reranker path."""
        from lilbee.catalog.types import ModelTask
        from lilbee.modelhub.model_manager.discovery import _classify_remote_task

        assert _classify_remote_task("cross-encoder/ms-marco-MiniLM-L-6-v2", "") == ModelTask.RERANK

    def test_chat_model_classified_as_chat(self) -> None:
        from lilbee.catalog.types import ModelTask
        from lilbee.modelhub.model_manager.discovery import _classify_remote_task

        assert _classify_remote_task("qwen3:8b", "qwen") == ModelTask.CHAT

    def test_vision_model_classified_as_vision(self) -> None:
        from lilbee.catalog.types import ModelTask
        from lilbee.modelhub.model_manager.discovery import _classify_remote_task

        assert _classify_remote_task("llava:13b", "llama") == ModelTask.VISION

    def test_embedding_wins_over_vision_for_image_embedder(self) -> None:
        """An image embedder matches both 'embed' and 'vision'; embedding wins.

        Mirrors catalog.query.reclassify_by_name so the remote and manifest
        classification paths never disagree.
        """
        from lilbee.catalog.types import ModelTask
        from lilbee.modelhub.model_manager.discovery import _classify_remote_task

        assert _classify_remote_task("nomic-embed-vision-v1.5", "") == ModelTask.EMBEDDING


class TestRemoteModelProvider:
    def test_classify_remote_models_sets_provider(self) -> None:
        from lilbee.modelhub.model_manager import classify_remote_models
        from lilbee.providers.local_servers import OLLAMA

        mock_response = mock.Mock()
        mock_response.json.return_value = {
            "models": [
                {"name": "llama3:latest", "details": {"family": "llama", "parameter_size": "8B"}}
            ]
        }
        mock_response.raise_for_status = mock.Mock()

        with mock.patch(
            "lilbee.modelhub.model_manager.discovery._http_get", return_value=mock_response
        ):
            result = classify_remote_models("http://localhost:11434", OLLAMA)

        assert len(result) == 1
        assert result[0].provider == "Ollama"

    def test_ollama_listing_skips_an_entry_that_is_not_an_object(self) -> None:
        from lilbee.modelhub.model_manager import classify_remote_models
        from lilbee.providers.local_servers import OLLAMA

        mock_response = mock.Mock()
        mock_response.json.return_value = {
            "models": [None, "tag", {"name": "llama3:latest", "details": {"family": "llama"}}]
        }
        with mock.patch(
            "lilbee.modelhub.model_manager.discovery._http_get", return_value=mock_response
        ):
            result = classify_remote_models("http://localhost:11434", OLLAMA)

        assert [m.name for m in result] == ["llama3:latest"]

    def test_openai_listing_skips_an_entry_that_is_not_an_object(self) -> None:
        from lilbee.modelhub.model_manager import classify_remote_models
        from lilbee.providers.local_servers import LM_STUDIO

        mock_response = mock.Mock()
        mock_response.json.return_value = {"data": [3, None, {"id": "qwen2.5-7b-instruct"}]}
        with mock.patch(
            "lilbee.modelhub.model_manager.discovery._http_get", return_value=mock_response
        ):
            result = classify_remote_models("http://localhost:1234/v1", LM_STUDIO)

        assert [m.name for m in result] == ["qwen2.5-7b-instruct"]

    @pytest.mark.parametrize("body", [None, [], {"models": 5, "data": 5}])
    @pytest.mark.parametrize("server_index", [0, 1])
    def test_a_reply_of_the_wrong_shape_lists_nothing(
        self, server_index: int, body: object
    ) -> None:
        from lilbee.modelhub.model_manager import classify_remote_models
        from lilbee.providers.local_servers import LM_STUDIO, OLLAMA

        mock_response = mock.Mock()
        mock_response.json.return_value = body
        spec = (OLLAMA, LM_STUDIO)[server_index]
        with mock.patch(
            "lilbee.modelhub.model_manager.discovery._http_get", return_value=mock_response
        ):
            result = classify_remote_models("http://localhost:1", spec)

        assert result == []

    @pytest.mark.parametrize(
        "bad",
        [
            {"name": None},
            {"name": 7},
            {"name": "bad", "details": None},
            {"name": "bad", "details": "text"},
            {"name": "bad", "details": {"family": None}},
            {"name": "bad", "details": {"family": 3}},
            {"name": "bad", "details": {"parameter_size": None}},
        ],
    )
    def test_ollama_listing_skips_an_entry_with_a_field_of_the_wrong_type(
        self, bad: dict[str, object]
    ) -> None:
        from lilbee.modelhub.model_manager import classify_remote_models
        from lilbee.providers.local_servers import OLLAMA

        mock_response = mock.Mock()
        mock_response.json.return_value = {"models": [bad, {"name": "ok:latest"}]}
        with mock.patch(
            "lilbee.modelhub.model_manager.discovery._http_get", return_value=mock_response
        ):
            result = classify_remote_models("http://localhost:11434", OLLAMA)

        assert [m.name for m in result] == ["ok:latest"]

    def test_ollama_listing_gives_a_model_without_details_the_defaults(self) -> None:
        from lilbee.modelhub.model_manager import classify_remote_models
        from lilbee.providers.local_servers import OLLAMA

        mock_response = mock.Mock()
        mock_response.json.return_value = {"models": [{"name": "plain:latest", "details": {}}]}
        with mock.patch(
            "lilbee.modelhub.model_manager.discovery._http_get", return_value=mock_response
        ):
            result = classify_remote_models("http://localhost:11434", OLLAMA)

        assert [(m.name, m.family, m.parameter_size) for m in result] == [("plain:latest", "", "")]

    @pytest.mark.parametrize("bad", [{"id": None}, {"id": 7}, {"name": "no-id"}])
    def test_openai_listing_skips_an_entry_without_a_string_id(
        self, bad: dict[str, object]
    ) -> None:
        from lilbee.modelhub.model_manager import classify_remote_models
        from lilbee.providers.local_servers import LM_STUDIO

        mock_response = mock.Mock()
        mock_response.json.return_value = {"data": [bad, {"id": "qwen2.5-7b-instruct"}]}
        with mock.patch(
            "lilbee.modelhub.model_manager.discovery._http_get", return_value=mock_response
        ):
            result = classify_remote_models("http://localhost:1234/v1", LM_STUDIO)

        assert [m.name for m in result] == ["qwen2.5-7b-instruct"]

    def test_classify_remote_models_openai_compatible_endpoint(self) -> None:
        """An OpenAI-compatible ``/v1/models`` endpoint is parsed via the LM Studio spec."""
        from lilbee.modelhub.model_manager import classify_remote_models
        from lilbee.providers.local_servers import LM_STUDIO

        mock_response = mock.Mock()
        mock_response.json.return_value = {"data": [{"id": "gpt-4"}]}
        mock_response.raise_for_status = mock.Mock()

        with mock.patch(
            "lilbee.modelhub.model_manager.discovery._http_get", return_value=mock_response
        ):
            result = classify_remote_models("https://api.openai.com/v1", LM_STUDIO)

        assert len(result) == 1
        assert result[0].name == "gpt-4"
        assert result[0].provider == "LM Studio"

    def test_classify_lm_studio_models_via_openai_endpoint(self) -> None:
        """LM Studio is listed via ``/v1/models`` and labeled ``LM Studio``."""
        from lilbee.catalog.types import ModelTask
        from lilbee.modelhub.model_manager import classify_remote_models
        from lilbee.providers.local_servers import LM_STUDIO

        mock_response = mock.Mock()
        mock_response.json.return_value = {
            "data": [
                {"id": "qwen2.5-7b-instruct"},
                {"id": "nomic-embed-text-v1.5"},
                {"id": "bge-reranker-v2-m3"},
            ]
        }
        mock_response.raise_for_status = mock.Mock()

        with mock.patch(
            "lilbee.modelhub.model_manager.discovery._http_get", return_value=mock_response
        ) as mock_get:
            result = classify_remote_models("http://localhost:1234/v1", LM_STUDIO)

        # Hit the OpenAI-compatible endpoint (no doubled /v1), not Ollama's /api/tags.
        assert mock_get.call_args.args[0] == "http://localhost:1234/v1/models"
        assert [m.name for m in result] == [
            "qwen2.5-7b-instruct",
            "nomic-embed-text-v1.5",
            "bge-reranker-v2-m3",
        ]
        assert all(m.provider == "LM Studio" for m in result)
        # Name-pattern classification still works without family metadata.
        by_name = {m.name: m.task for m in result}
        assert by_name["qwen2.5-7b-instruct"] == ModelTask.CHAT
        assert by_name["nomic-embed-text-v1.5"] == ModelTask.EMBEDDING
        assert by_name["bge-reranker-v2-m3"] == ModelTask.RERANK

    def test_classify_lm_studio_surfaces_remote_lm_link_models(self) -> None:
        """LM Link remote/cloud models appear in /v1/models and are not filtered out."""
        from lilbee.modelhub.model_manager import classify_remote_models
        from lilbee.providers.local_servers import LM_STUDIO

        mock_response = mock.Mock()
        # A cloud/remote id LM Studio exposes via LM Link, alongside a local one.
        mock_response.json.return_value = {
            "data": [{"id": "local-qwen2.5-7b"}, {"id": "openai/gpt-oss-120b"}]
        }
        mock_response.raise_for_status = mock.Mock()

        with mock.patch(
            "lilbee.modelhub.model_manager.discovery._http_get", return_value=mock_response
        ):
            result = classify_remote_models("http://localhost:1234/v1", LM_STUDIO)

        assert {m.name for m in result} == {"local-qwen2.5-7b", "openai/gpt-oss-120b"}

    def test_classify_lm_studio_skips_entries_without_id(self) -> None:
        """``/v1/models`` rows lacking an ``id`` are skipped, not crashed on."""
        from lilbee.modelhub.model_manager import classify_remote_models
        from lilbee.providers.local_servers import LM_STUDIO

        mock_response = mock.Mock()
        mock_response.json.return_value = {"data": [{"id": ""}, {}, {"id": "qwen2.5-7b-instruct"}]}
        mock_response.raise_for_status = mock.Mock()

        with mock.patch(
            "lilbee.modelhub.model_manager.discovery._http_get", return_value=mock_response
        ):
            result = classify_remote_models("http://localhost:1234/v1", LM_STUDIO)

        assert [m.name for m in result] == ["qwen2.5-7b-instruct"]

    def test_classify_lm_studio_returns_empty_on_http_error(self) -> None:
        """A down LM Studio server yields [] so read-only callers stay responsive."""
        import httpx

        from lilbee.modelhub.model_manager import classify_remote_models
        from lilbee.providers.local_servers import LM_STUDIO

        with mock.patch(
            "lilbee.modelhub.model_manager.discovery._http_get",
            side_effect=httpx.ConnectError("refused"),
        ):
            result = classify_remote_models("http://localhost:1234/v1", LM_STUDIO)

        assert result == []

    def test_remote_model_default_provider(self) -> None:
        model = RemoteModel(name="test", task="chat", family="llama", parameter_size="8B")
        assert model.provider == "Remote"

    def test_classify_all_merges_configured_servers(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Both servers are probed and results are merged, source-labeled per server."""
        from lilbee.core.config import cfg
        from lilbee.modelhub.model_manager import classify_all_remote_models

        monkeypatch.setattr(cfg, "ollama_base_url", "")
        monkeypatch.setattr(cfg, "lm_studio_base_url", "")

        def fake_get(url: str, timeout: float, headers: dict[str, str] | None = None) -> mock.Mock:
            resp = mock.Mock()
            resp.raise_for_status = mock.Mock()
            if "/api/tags" in url:
                resp.json.return_value = {
                    "models": [
                        {"name": "llama3:latest", "details": {"family": "llama"}},
                    ]
                }
            else:
                resp.json.return_value = {"data": [{"id": "qwen2.5-7b"}]}
            return resp

        with mock.patch("lilbee.modelhub.model_manager.discovery._http_get", side_effect=fake_get):
            result = classify_all_remote_models()

        assert {m.name: m.provider for m in result} == {
            "llama3:latest": "Ollama",
            "qwen2.5-7b": "LM Studio",
        }


def _picker_catalog() -> list:
    """Catalog entries for a keyed provider, an unkeyed one, and non-chat modes."""
    return [
        _fake_sdk.catalog_model("openai", "gpt-4o"),
        _fake_sdk.catalog_model("openai", "gpt-4o-mini"),
        _fake_sdk.catalog_model("openai", "text-embedding-3-small", "embedding"),
        _fake_sdk.catalog_model("anthropic", "claude-haiku"),
        _fake_sdk.catalog_model("google", "gemini-2.5-pro"),
    ]


class TestDiscoverApiModels:
    @pytest.fixture(autouse=True)
    def _force_auto_provider(self) -> Iterator[None]:
        # discover_api_models() calls get_services().provider.list_chat_models.
        # FleetProvider.list_chat_models hard-codes []; only RoutingProvider
        # (cfg.llm_provider == "auto") delegates to the SDK backend where the
        # patch of list_chat_models these tests rely on can take effect.
        # Developers whose config.toml pins llm_provider="remote" would
        # otherwise see these tests fail locally while passing in CI.
        from lilbee.app.services import reset_services
        from lilbee.core.config import cfg

        cfg.llm_provider = "auto"
        reset_services()
        yield
        reset_services()

    def test_returns_empty_when_providers_not_installed(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        monkeypatch.setattr("lilbee.providers.availability.provider_sdk_available", lambda: False)
        assert discover_api_models() == {}

    def test_keyed_provider_lists_chat_models_from_the_sdk_catalog(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        sdk = _fake_sdk.FakeSdk(catalog=_picker_catalog())
        with inject_modules({SDK_MODULE: sdk.module()}):
            result = discover_api_models()
        assert [m.name for m in result["OpenAI"]] == ["gpt-4o", "gpt-4o-mini"]
        assert all(m.task == ModelTask.CHAT for m in result["OpenAI"])

    def test_catalog_providers_without_a_key_stay_out_of_the_picker(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from lilbee.core.config import cfg

        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        cfg.anthropic_api_key = ""
        cfg.gemini_api_key = ""
        sdk = _fake_sdk.FakeSdk(catalog=_picker_catalog())
        with inject_modules({SDK_MODULE: sdk.module()}):
            assert set(discover_api_models()) == {"OpenAI"}

    def test_gemini_key_lists_the_catalog_entries_of_google(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from lilbee.core.config import cfg

        monkeypatch.setenv("GEMINI_API_KEY", "g-test")
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        cfg.openai_api_key = ""
        cfg.anthropic_api_key = ""
        sdk = _fake_sdk.FakeSdk(catalog=_picker_catalog())
        with inject_modules({SDK_MODULE: sdk.module()}):
            result = discover_api_models()
        assert [m.name for m in result["Gemini"]] == ["gemini-2.5-pro"]

    def test_returns_models_for_configured_provider(self, monkeypatch: pytest.MonkeyPatch) -> None:
        catalog = {"openai": ["gpt-4o", "gpt-4o-mini"]}
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        from lilbee.core.config import cfg

        cfg.anthropic_api_key = ""
        cfg.gemini_api_key = ""

        with mock.patch.object(
            RoutingProvider, "list_chat_models", side_effect=lambda prov: catalog.get(prov, [])
        ):
            result = discover_api_models()

        assert "OpenAI" in result
        names = [m.name for m in result["OpenAI"]]
        assert "gpt-4o" in names
        assert "gpt-4o-mini" in names

    def test_skips_providers_without_keys(self, monkeypatch: pytest.MonkeyPatch) -> None:
        catalog = {"openai": ["gpt-4o"], "anthropic": ["claude-sonnet-4-6"]}
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        from lilbee.core.config import cfg

        cfg.openai_api_key = ""
        cfg.anthropic_api_key = ""
        cfg.gemini_api_key = ""

        with mock.patch.object(
            RoutingProvider, "list_chat_models", side_effect=lambda prov: catalog.get(prov, [])
        ):
            result = discover_api_models()

        assert result == {}

    def test_multiple_providers(self, monkeypatch: pytest.MonkeyPatch) -> None:
        catalog = {"openai": ["gpt-4o"], "anthropic": ["claude-sonnet-4-6"]}
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        from lilbee.core.config import cfg

        cfg.gemini_api_key = ""

        with mock.patch.object(
            RoutingProvider, "list_chat_models", side_effect=lambda prov: catalog.get(prov, [])
        ):
            # Test arbitrary upstream ids; pin  so curation
            # doesn't filter them.
            result = discover_api_models()

        assert "OpenAI" in result
        assert "Anthropic" in result
        assert all(m.task == ModelTask.CHAT for models in result.values() for m in models)

    def test_remote_model_has_correct_provider_label(self, monkeypatch: pytest.MonkeyPatch) -> None:
        catalog = {"anthropic": ["claude-sonnet-4-6"]}
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        from lilbee.core.config import cfg

        cfg.openai_api_key = ""
        cfg.gemini_api_key = ""

        with mock.patch.object(
            RoutingProvider, "list_chat_models", side_effect=lambda prov: catalog.get(prov, [])
        ):
            result = discover_api_models()

        model = result["Anthropic"][0]
        assert model.provider == "Anthropic"
        assert model.name == "claude-sonnet-4-6"


class TestKnownModelCache:
    """TTL-cached union of native + remote + API refs.

    The cache is the source of truth for the chat completions route's
    "is this model known" check (bb-zsnf). Each test patches the
    underlying primitives so the cache returns a known shape without
    real HTTP traffic.
    """

    @staticmethod
    def _stub_compose(monkeypatch, *, native=None, remote=None, api=None) -> None:
        """Patch the three discovery primitives the cache composes."""
        from lilbee.app.services import set_services
        from lilbee.modelhub.model_manager import discovery
        from lilbee.modelhub.model_manager.types import RemoteModel

        registry = mock.MagicMock()
        registry.list_installed.return_value = [mock.MagicMock(ref=r) for r in (native or [])]
        services_stub = mock.MagicMock()
        services_stub.registry = registry
        set_services(services_stub)

        remote_models = [
            RemoteModel(name=name, task="chat", family="", parameter_size="", provider=prov)
            for name, prov in (remote or [])
        ]
        monkeypatch.setattr(discovery, "classify_all_remote_models", lambda **_kw: remote_models)
        monkeypatch.setattr(discovery, "discover_api_models", lambda: api or {})

    def test_refs_unions_all_three_sources(self, monkeypatch) -> None:
        from lilbee.modelhub.model_manager.discovery import KnownModelCache
        from lilbee.modelhub.model_manager.types import RemoteModel

        self._stub_compose(
            monkeypatch,
            native=["Qwen/Qwen3-8B-GGUF/q.gguf"],
            remote=[("gemma4:26b", "Ollama")],
            api={
                "OpenAI": [
                    RemoteModel(
                        name="gpt-4o", task="chat", family="", parameter_size="", provider="OpenAI"
                    )
                ]
            },
        )
        cache = KnownModelCache(ttl_s=60.0)
        refs = cache.refs()
        assert "Qwen/Qwen3-8B-GGUF/q.gguf" in refs
        assert "ollama/gemma4:26b" in refs
        assert "openai/gpt-4o" in refs

    def test_resolve_accepts_an_absolute_path_to_a_gguf_file(
        self, monkeypatch, tmp_path: Path
    ) -> None:
        """A model named by the path of a file on disk resolves as the fleet loads it."""
        from lilbee.modelhub.model_manager import discovery
        from lilbee.modelhub.model_manager.discovery import KnownModelCache
        from lilbee.modelhub.registry import ModelRegistry

        self._stub_compose(monkeypatch, remote=[("a:1", "Ollama")])
        discovery.get_services().registry = ModelRegistry(tmp_path / "models")
        gguf = tmp_path / "loose" / "model-Q4.gguf"
        gguf.parent.mkdir()
        gguf.write_bytes(b"GGUF")
        cache = KnownModelCache(ttl_s=60.0)

        assert cache.resolve(str(gguf)) == str(gguf)
        assert cache.resolve(str(tmp_path / "loose" / "absent.gguf")) is None
        assert cache.resolve(str(gguf.parent)) is None
        assert cache.resolve("loose/model-Q4.gguf") is None

    @POSIX_DENIES_READS
    def test_gather_surfaces_an_unreadable_registry(self, monkeypatch, tmp_path: Path) -> None:
        """An unreadable native registry raises rather than resolving remote-only.

        Answering from the remote and API sources alone would route a request
        for an installed local model to whatever hosted provider is configured.
        """
        from lilbee.modelhub.model_manager import discovery
        from lilbee.modelhub.registry import ModelRegistry, repo_to_dir

        models_dir = tmp_path / "models"
        _register_native(models_dir)
        self._stub_compose(monkeypatch, remote=[("a:1", "Ollama")])
        discovery.get_services().registry = ModelRegistry(models_dir)
        repo_dir = models_dir / "manifests" / repo_to_dir(_NATIVE_REF.rsplit("/", 1)[0])

        with unreadable(repo_dir), pytest.raises(OSError):
            discovery.gather_known_model_refs()

    def test_refs_caches_until_ttl_expiry(self, monkeypatch) -> None:
        """Repeated reads inside the TTL window do not re-run discovery."""
        from lilbee.modelhub.model_manager.discovery import KnownModelCache

        call_count = {"native": 0, "remote": 0}
        self._stub_compose(monkeypatch, native=[], remote=[("a:1", "Ollama")])

        from lilbee.modelhub.model_manager import discovery

        real_classify = discovery.classify_all_remote_models

        def counting_classify(**_kw):
            call_count["remote"] += 1
            return real_classify(**_kw)

        monkeypatch.setattr(discovery, "classify_all_remote_models", counting_classify)

        cache = KnownModelCache(ttl_s=60.0)
        cache.refs()
        cache.refs()
        cache.refs()
        assert call_count["remote"] == 1

    def test_refs_refreshes_after_ttl_window(self, monkeypatch) -> None:
        """Once the TTL elapses the cache calls discovery again."""
        from lilbee.modelhub.model_manager import discovery
        from lilbee.modelhub.model_manager.discovery import KnownModelCache

        self._stub_compose(monkeypatch, remote=[("a:1", "Ollama")])
        clock = {"t": 1000.0}
        monkeypatch.setattr(discovery.time, "monotonic", lambda: clock["t"])

        call_count = {"remote": 0}
        real_classify = discovery.classify_all_remote_models

        def counting_classify(**_kw):
            call_count["remote"] += 1
            return real_classify(**_kw)

        monkeypatch.setattr(discovery, "classify_all_remote_models", counting_classify)

        cache = KnownModelCache(ttl_s=30.0)
        cache.refs()
        clock["t"] += 31.0  # past TTL
        cache.refs()
        assert call_count["remote"] == 2

    def test_invalidate_forces_next_call_to_refresh(self, monkeypatch) -> None:
        from lilbee.modelhub.model_manager import discovery
        from lilbee.modelhub.model_manager.discovery import KnownModelCache

        self._stub_compose(monkeypatch, remote=[("a:1", "Ollama")])
        call_count = {"remote": 0}
        real_classify = discovery.classify_all_remote_models

        def counting_classify(**_kw):
            call_count["remote"] += 1
            return real_classify(**_kw)

        monkeypatch.setattr(discovery, "classify_all_remote_models", counting_classify)

        cache = KnownModelCache(ttl_s=600.0)
        cache.refs()
        cache.invalidate()
        cache.refs()
        assert call_count["remote"] == 2

    def test_resolve_exact_match_wins(self, monkeypatch) -> None:
        from lilbee.modelhub.model_manager.discovery import KnownModelCache

        self._stub_compose(monkeypatch, remote=[("gemma4:26b", "Ollama")])
        cache = KnownModelCache()
        assert cache.resolve("ollama/gemma4:26b") == "ollama/gemma4:26b"

    def test_resolve_canonicalizes_bare_ollama_name_tag(self, monkeypatch) -> None:
        """A bare ``name:tag`` returns the discovered ``ollama/<name:tag>``."""
        from lilbee.modelhub.model_manager.discovery import KnownModelCache

        self._stub_compose(monkeypatch, remote=[("gemma4:26b", "Ollama")])
        cache = KnownModelCache()
        assert cache.resolve("gemma4:26b") == "ollama/gemma4:26b"

    @pytest.mark.parametrize("typed", ["ollama/Gemma4:26B", "Gemma4:26B"])
    def test_resolve_takes_an_ollama_name_in_any_letter_case(self, monkeypatch, typed) -> None:
        from lilbee.modelhub.model_manager.discovery import KnownModelCache

        self._stub_compose(monkeypatch, remote=[("gemma4:26b", "Ollama")])
        assert KnownModelCache().resolve(typed) == "ollama/gemma4:26b"

    def test_resolve_takes_an_lm_studio_name_only_as_listed(self, monkeypatch) -> None:
        from lilbee.modelhub.model_manager.discovery import KnownModelCache

        self._stub_compose(monkeypatch, remote=[("gemma4", "LM Studio")])
        assert KnownModelCache().resolve("lm_studio/Gemma4") is None

    def test_resolve_returns_none_when_unknown(self, monkeypatch) -> None:
        """A bare name with no matching cached entry surfaces as None."""
        from lilbee.modelhub.model_manager.discovery import KnownModelCache

        self._stub_compose(monkeypatch, remote=[("only:thing", "Ollama")])
        cache = KnownModelCache()
        assert cache.resolve("nonexistent:99b") is None

    def test_resolve_skips_ollama_probe_for_unambiguous_shapes(self, monkeypatch) -> None:
        """A ref already containing ``/`` is looked up verbatim, never auto-prefixed."""
        from lilbee.modelhub.model_manager.discovery import KnownModelCache

        self._stub_compose(monkeypatch, native=["foo/bar"])
        cache = KnownModelCache()
        assert cache.resolve("foo/bar") == "foo/bar"
        # No colon, so the bare-name auto-prefix path doesn't engage either.
        assert cache.resolve("foo") is None

    def test_resolve_accepts_clean_agent_id(self, monkeypatch) -> None:
        """The clean agent-facing id resolves back to its full GGUF ref."""
        from lilbee.modelhub.model_manager.discovery import KnownModelCache

        ref = "Qwen/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q4_K_M.gguf"
        self._stub_compose(monkeypatch, native=[ref])
        cache = KnownModelCache()
        assert cache.resolve("Qwen3-0.6B") == ref

    def test_resolve_clean_agent_id_ambiguous_is_none(self, monkeypatch) -> None:
        """A clean id shared by two installed quants stays unresolved, never guessing."""
        from lilbee.modelhub.model_manager.discovery import KnownModelCache

        self._stub_compose(
            monkeypatch,
            native=[
                "Qwen/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q4_K_M.gguf",
                "Qwen/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q8_0.gguf",
            ],
        )
        cache = KnownModelCache()
        assert cache.resolve("Qwen3-0.6B") is None

    def test_invalidate_during_refresh_does_not_extend_expiry(self, monkeypatch) -> None:
        """If ``invalidate()`` lands while a refresh is mid-flight (between the
        I/O and the lock-reacquire), the stored set updates but the expiry
        stays at zero so the next caller re-probes. Otherwise a model pull
        finishing during the refresh would stay invisible for a full TTL.
        """
        from lilbee.modelhub.model_manager import discovery
        from lilbee.modelhub.model_manager.discovery import KnownModelCache

        self._stub_compose(monkeypatch, remote=[("a:1", "Ollama")])
        cache = KnownModelCache(ttl_s=600.0)

        # Simulate invalidate() landing during gather by patching the gather
        # function to invalidate before returning.
        original_gather = discovery.gather_known_model_refs

        def _gather_then_invalidate():
            result = original_gather()
            cache.invalidate()
            return result

        monkeypatch.setattr(discovery, "gather_known_model_refs", _gather_then_invalidate)
        cache.refs()
        # The expiry was left at zero because invalidate ran during refresh.
        assert cache._expires_at == 0.0


@pytest.mark.real_discovery_http
class TestDiscoveryHttpSeam:
    """The probes go through one shared client, not per-call httpx.get."""

    def test_http_get_delegates_to_the_shared_client(self) -> None:
        from lilbee.modelhub.model_manager import discovery

        client = mock.Mock()
        with mock.patch.object(discovery, "_discovery_client", return_value=client):
            discovery._http_get("http://x/api/tags", timeout=1.5)
        client.get.assert_called_once_with("http://x/api/tags", timeout=1.5, headers=None)

    def test_http_get_passes_headers_to_the_shared_client(self) -> None:
        from lilbee.modelhub.model_manager import discovery

        client = mock.Mock()
        with mock.patch.object(discovery, "_discovery_client", return_value=client):
            discovery._http_get("http://x/v1/models", timeout=1.5, headers={"A": "b"})
        client.get.assert_called_once_with("http://x/v1/models", timeout=1.5, headers={"A": "b"})

    def test_discovery_client_is_shared(self) -> None:
        from lilbee.modelhub.model_manager.discovery import _discovery_client

        assert _discovery_client(False) is _discovery_client(False)
        assert _discovery_client(True) is not _discovery_client(False)


_KEYED_MODELS = {"data": [{"id": "qwen3-8b"}, {"id": "nomic-embed-text-v1.5"}]}


@pytest.fixture
def keyed_lm_studio() -> Iterator[tuple[str, list[str | None]]]:
    """A fake LM Studio that answers 401 unless the request carries ``Bearer sk-lms``.

    Yields its ``/v1`` base URL and the list of Authorization headers it saw.
    """
    seen: list[str | None] = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            auth = self.headers.get("Authorization")
            seen.append(auth)
            if self.path != "/v1/models" or auth != "Bearer sk-lms":
                self.send_response(401)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            body = json.dumps(_KEYED_MODELS).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            return

    server = QuietHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}/v1", seen
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


@pytest.mark.real_discovery_http
class TestKeyedLmStudioDiscovery:
    """Discovery sends the key the chat request sends, so a keyed LM Studio lists its models."""

    def test_classify_sends_the_configured_key(
        self, keyed_lm_studio: tuple[str, list[str | None]]
    ) -> None:
        from lilbee.modelhub.model_manager import classify_remote_models
        from lilbee.providers.local_servers import LM_STUDIO

        base_url, seen = keyed_lm_studio
        cfg.llm_api_key = "sk-lms"
        models = classify_remote_models(base_url, LM_STUDIO)
        assert {m.name: m.task for m in models} == {
            "qwen3-8b": ModelTask.CHAT,
            "nomic-embed-text-v1.5": ModelTask.EMBEDDING,
        }
        assert seen == ["Bearer sk-lms"]

    def test_classify_all_sends_the_configured_key(
        self, keyed_lm_studio: tuple[str, list[str | None]]
    ) -> None:
        from lilbee.modelhub.model_manager import classify_all_remote_models

        base_url, _seen = keyed_lm_studio
        cfg.llm_api_key = "sk-lms"
        cfg.lm_studio_base_url = base_url
        cfg.ollama_base_url = "http://127.0.0.1:9"
        assert {m.name for m in classify_all_remote_models()} == {
            "qwen3-8b",
            "nomic-embed-text-v1.5",
        }

    def test_without_a_key_the_server_refuses_and_nothing_is_listed(
        self, keyed_lm_studio: tuple[str, list[str | None]]
    ) -> None:
        from lilbee.modelhub.model_manager import classify_remote_models
        from lilbee.providers.local_servers import LM_STUDIO

        base_url, seen = keyed_lm_studio
        cfg.llm_api_key = ""
        assert classify_remote_models(base_url, LM_STUDIO) == []
        assert seen == [None]

    def test_ollama_discovery_never_sends_the_key(
        self, keyed_lm_studio: tuple[str, list[str | None]]
    ) -> None:
        from lilbee.modelhub.model_manager import classify_remote_models
        from lilbee.providers.local_servers import OLLAMA

        base_url, seen = keyed_lm_studio
        cfg.llm_api_key = "sk-lms"
        classify_remote_models(base_url.removesuffix("/v1"), OLLAMA)
        assert seen == [None]

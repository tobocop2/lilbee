"""Tests for the Lilbee programmatic API."""

import contextlib
from pathlib import Path
from typing import Any, ClassVar
from unittest import mock

import numpy as np
import pytest

from lilbee.app.status import STATUS_RECENT_LIMIT
from lilbee.core.config import Config, active_config, cfg
from lilbee.core.health_warnings import HealthWarning, WarningCode
from lilbee.data.store import DOCUMENTS_PAGE_DEFAULT, DOCUMENTS_PAGE_MAX, ChunkType, SearchScope
from lilbee.providers.base import ChatResult, FinishReason
from lilbee.retrieval.query.searcher import SearchReport
from tests._held import held_kinds, hold_failed

_RERANK_WARNING = HealthWarning(
    code=WarningCode.RERANK_FAILED, message="Reranking failed: results are in retrieval order."
)


def _fake_embed(text):
    return np.full(768, 0.1, dtype=np.float32)


def _fake_embed_batch(texts, **kwargs):
    return [np.full(768, 0.1, dtype=np.float32) for _ in texts]


@pytest.fixture(autouse=True)
def _mock_embedder():
    """Mock embedding calls so tests run without a live model."""
    with mock.patch(
        "lilbee.providers.factory.create_provider",
        return_value=mock.MagicMock(
            embed=mock.MagicMock(side_effect=lambda texts: [_fake_embed(t) for t in texts]),
            # A provider that can embed lists the model, so the ingest
            # availability gate sees it. Without this the gate reports the model
            # missing while embed works, which is not a state a real provider
            # reaches.
            list_models=mock.MagicMock(return_value=[cfg.embedding_model]),
            pull_model=mock.MagicMock(),
            shutdown=mock.MagicMock(),
            # No managed embedder window: the chunker keeps the configured budget.
            embed_token_cap=mock.MagicMock(return_value=None),
            embed_train_window=mock.MagicMock(return_value=None),
            # The intent call before a search reads a topical question.
            chat=mock.MagicMock(
                return_value=ChatResult(
                    text='{"kind": "topical"}', tool_calls=(), finish_reason=FinishReason.STOP
                )
            ),
            # The chunker counts tokens through the provider, four characters to a token.
            count_tokens=mock.MagicMock(side_effect=lambda text: max(1, len(text) // 4)),
            # No count is reused, so no thread hashes a mock as part of a cache key.
            embed_count_key=mock.MagicMock(return_value=None),
        ),
    ) as create_provider:
        # A MagicMock builds __hash__ on first use, and two threads must not do that at once.
        hash(create_provider.return_value)
        yield


@pytest.fixture(autouse=True)
def _isolate_cfg():
    """Pin a sample embedding ref (defaults are unconfigured) and restore cfg after."""
    snapshot = cfg.model_copy()
    cfg.concept_graph = False
    cfg.query_expansion_count = 0
    cfg.hyde = False
    cfg.embedding_model = "nomic-ai/nomic-embed-text-v1.5-GGUF/nomic-embed-text-v1.5.Q4_K_M.gguf"
    yield
    for name in type(cfg).model_fields:
        setattr(cfg, name, getattr(snapshot, name))


def _write_doc(docs_dir: Path, name: str, content: str) -> Path:
    """Write a markdown file into a documents directory."""
    path = docs_dir / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


class TestCreate:
    def test_create_with_documents_dir(self, tmp_path):
        from lilbee import Lilbee

        bee = Lilbee(tmp_path / "myproject")
        assert bee.config.documents_dir.exists()
        assert bee.config.data_dir.exists()
        assert "myproject" in str(bee.config.data_root)

    def test_documents_dir_tilde_expands_instead_of_literal_dir(self, tmp_path, monkeypatch):
        """A "~/vault" root must reach the home directory, not a literal ./~ tree."""
        from lilbee import Lilbee

        # POSIX expanduser reads HOME; the Windows one reads USERPROFILE.
        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.setenv("USERPROFILE", str(tmp_path))
        bee = Lilbee("~/tilde_vault")
        assert bee.config.data_root == (tmp_path / "tilde_vault").resolve()

    def test_create_with_config(self, tmp_path):
        from lilbee import Lilbee

        custom = cfg.model_copy(
            update={
                "data_root": tmp_path,
                "documents_dir": tmp_path / "docs",
                "data_dir": tmp_path / "data",
                "lancedb_dir": tmp_path / "data" / "lancedb",
            },
        )
        bee = Lilbee(config=custom)
        assert bee.config.documents_dir == tmp_path / "docs"

    def test_create_with_both_raises(self, tmp_path):
        from lilbee import Lilbee

        custom = cfg.model_copy(
            update={
                "data_root": tmp_path,
                "documents_dir": tmp_path / "docs",
                "data_dir": tmp_path / "data",
                "lancedb_dir": tmp_path / "data" / "lancedb",
            },
        )
        with pytest.raises(ValueError, match="not both"):
            Lilbee(tmp_path / "dir", config=custom)

    def test_create_with_neither_uses_env(self, tmp_path, monkeypatch):
        from lilbee import Lilbee

        monkeypatch.setenv("LILBEE_DATA", str(tmp_path / "envroot"))
        bee = Lilbee()
        assert "envroot" in str(bee.config.data_root)

    def test_user_supplied_provider_is_wired_through(self, tmp_path):
        """An explicit ``provider=`` argument replaces the auto-created provider.

        Constructing the embedder with the supplied mock and triggering an
        embed-bearing path (``search`` → ``Searcher`` → ``Embedder``) must call
        the mock's ``embed``, not the factory-built provider's.
        """
        from lilbee import Lilbee

        custom_provider = mock.MagicMock(
            embed=mock.MagicMock(
                side_effect=lambda texts: [np.full(768, 0.5, dtype=np.float32) for _ in texts]
            ),
            pull_model=mock.MagicMock(),
            shutdown=mock.MagicMock(),
            embed_token_cap=mock.MagicMock(return_value=None),
            chat=mock.MagicMock(
                return_value=ChatResult(
                    text='{"kind": "topical"}', tool_calls=(), finish_reason=FinishReason.STOP
                )
            ),
        )
        with mock.patch("lilbee.providers.factory.create_provider") as factory:
            bee = Lilbee(tmp_path / "userprov", provider=custom_provider)
            # The factory must NOT have been called: the user's provider wins.
            factory.assert_not_called()

        # The composed Embedder must hold the user's provider.
        assert bee.embedder._provider is custom_provider

        # Triggering a search (empty index is fine) must route the embed call
        # through the user's provider, not via the factory-built one.
        bee.search("anything")
        assert custom_provider.embed.called


def _library_config(root: Path, **update: object) -> Config:
    """A library instance Config rooted at *root*, with its own data folders."""
    return cfg.model_copy(
        update={
            "data_root": root,
            "documents_dir": root / "documents",
            "data_dir": root / "data",
            "lancedb_dir": root / "data" / "lancedb",
            **update,
        }
    )


class TestFleetFollowsTheInstanceConfig:
    def test_close_withdraws_the_keep_warm_mark_of_the_instance_root(self, tmp_path, monkeypatch):
        from lilbee import Lilbee
        from lilbee.providers.fleet import provider as fleet_provider
        from lilbee.providers.fleet.provider import FleetProvider
        from lilbee.runtime.engine_lock import _keep_warm_path, request_keep_warm

        process_root = tmp_path / "process"
        instance_root = tmp_path / "instance"
        engine_dir = tmp_path / "engine"
        monkeypatch.setattr(cfg, "data_root", process_root)
        monkeypatch.setattr(fleet_provider, "stop_engine", lambda _dir: None)
        monkeypatch.setattr(fleet_provider, "_watch_bound_engine", lambda _dir: None)
        request_keep_warm(engine_dir, process_root, 5)
        request_keep_warm(engine_dir, instance_root, 5)
        hold = mock.MagicMock()
        hold.release_and_check_last.return_value = False
        fleet = FleetProvider()
        fleet._engine_holds = {engine_dir: hold}
        bee = Lilbee(
            config=_library_config(instance_root, keep_engine_warm=False),
            provider=mock.MagicMock(shutdown=fleet.shutdown),
        )

        bee.close()

        assert not _keep_warm_path(engine_dir, instance_root).exists()
        assert _keep_warm_path(engine_dir, process_root).exists()

    def test_a_search_plans_the_fleet_for_the_models_of_the_instance(self, tmp_path, monkeypatch):
        from lilbee import Lilbee
        from lilbee.providers.base import ProviderError
        from lilbee.providers.fleet import planning
        from lilbee.providers.fleet.provider import FleetProvider
        from lilbee.providers.roles import WorkerRole

        process_chat = "org/process-chat/chat.gguf"
        instance_chat = "org/instance-chat/chat.gguf"
        instance_embed = "org/instance-embed/embed.gguf"
        monkeypatch.setattr(cfg, "chat_model", process_chat)
        planned: list[tuple[str | None, str | None]] = []

        def plan_all_launches(*, engines, roles=None, reading=None):
            planned.append(
                (
                    planning._local_model_ref(WorkerRole.CHAT),
                    planning._local_model_ref(WorkerRole.EMBED),
                )
            )
            return planning.FleetPlan(launches=())

        monkeypatch.setattr(planning, "plan_all_launches", plan_all_launches)
        monkeypatch.setattr(planning, "capture_plan_probe", lambda _engines: {})
        fleet = FleetProvider()
        bee = Lilbee(
            config=_library_config(
                tmp_path / "instance", chat_model=instance_chat, embedding_model=instance_embed
            ),
            provider=fleet,
        )

        with contextlib.suppress(ProviderError):
            bee.search("anything")

        assert planned
        assert set(planned) == {(instance_chat, instance_embed)}


class TestSync:
    def test_sync_indexes_documents(self, tmp_path):
        from lilbee import Lilbee

        bee = Lilbee(tmp_path / "proj")
        _write_doc(bee.config.documents_dir, "notes.md", "# Notes\nThe answer is 42.")
        result = bee.sync()
        assert "notes.md" in result.added

    def test_sync_returns_result(self, tmp_path):
        from lilbee import Lilbee

        bee = Lilbee(tmp_path / "proj")
        _write_doc(bee.config.documents_dir, "a.md", "Hello world content here.")
        result = bee.sync()
        assert isinstance(result.added, list)
        assert isinstance(result.unchanged, int)


class TestSearch:
    def test_search_returns_results(self, tmp_path):
        from lilbee import Lilbee

        bee = Lilbee(tmp_path / "proj")
        _write_doc(bee.config.documents_dir, "info.md", "# Auth\nAuthentication uses OAuth2.")
        bee.sync()
        results = bee.search("authentication")
        assert len(results) > 0
        assert any("OAuth2" in r.chunk for r in results)

    def test_search_empty_index(self, tmp_path):
        from lilbee import Lilbee

        bee = Lilbee(tmp_path / "proj")
        results = bee.search("anything")
        assert results == []

    @pytest.mark.parametrize(
        ("scope", "expected"),
        [
            (SearchScope.BOTH, None),
            (SearchScope.RAW, ChunkType.RAW),
            (SearchScope.WIKI, ChunkType.WIKI),
        ],
    )
    def test_search_scope_selects_the_chunk_type(self, tmp_path, scope, expected):
        """Without a scope the library was the one surface that could not keep
        generated wiki chunks out of (or restrict results to) its results."""
        from lilbee import Lilbee

        bee = Lilbee(tmp_path / "proj")
        with mock.patch.object(bee.searcher, "search_report", return_value=SearchReport([])) as run:
            bee.search("authentication", scope=scope)
        assert run.call_args.kwargs["chunk_type"] == expected

    def test_search_defaults_to_both_scopes(self, tmp_path):
        from lilbee import Lilbee

        bee = Lilbee(tmp_path / "proj")
        with mock.patch.object(bee.searcher, "search_report", return_value=SearchReport([])) as run:
            bee.search("authentication")
        assert run.call_args.kwargs["chunk_type"] is None

    def test_search_without_top_k_asks_the_searcher_for_the_configured_default(self, tmp_path):
        from lilbee import Lilbee

        bee = Lilbee(tmp_path / "proj")
        with mock.patch.object(bee.searcher, "search_report", return_value=SearchReport([])) as run:
            bee.search("authentication")
        assert run.call_args.kwargs["top_k"] == 0

    def test_search_report_without_top_k_asks_the_searcher_for_the_configured_default(
        self, tmp_path
    ):
        from lilbee import Lilbee

        bee = Lilbee(tmp_path / "proj")
        with mock.patch.object(bee.searcher, "search_report", return_value=SearchReport([])) as run:
            bee.search_report("authentication")
        assert run.call_args.kwargs["top_k"] == 0

    def test_search_report_runs_the_searcher_in_the_config_and_services_of_the_instance(
        self, tmp_path
    ):
        from lilbee import Lilbee
        from lilbee.app.services import get_services
        from lilbee.core.config import active_config

        bee = Lilbee(tmp_path / "proj")
        seen: dict[str, object] = {}

        def watch(*args: object, **kwargs: object) -> SearchReport:
            seen["config"] = active_config()
            seen["searcher"] = get_services().searcher
            return SearchReport([])

        with mock.patch.object(bee.searcher, "search_report", side_effect=watch):
            bee.search_report("authentication")
        assert seen["config"] is bee.config
        assert seen["config"] is not cfg
        assert seen["searcher"] is bee.searcher

    def test_search_report_carries_the_failed_steps_to_the_caller(self, tmp_path):
        """A library caller learns that the rerank failed, as REST, MCP and the CLI do."""
        from lilbee import Lilbee

        bee = Lilbee(tmp_path / "proj")
        report = SearchReport([], (_RERANK_WARNING,))
        with mock.patch.object(bee.searcher, "search_report", return_value=report):
            got = bee.search_report("authentication")
        assert [w.code for w in got.degraded] == [WarningCode.RERANK_FAILED]
        assert "retrieval order" in got.degraded[0].message

    def test_search_returns_the_rows_of_the_report(self, tmp_path):
        from lilbee import Lilbee

        bee = Lilbee(tmp_path / "proj")
        rows = [mock.MagicMock()]
        report = SearchReport(rows, (_RERANK_WARNING,))
        with mock.patch.object(bee.searcher, "search_report", return_value=report):
            assert bee.search("authentication") is rows

    def test_search_report_of_a_healthy_empty_index_has_no_warning(self, tmp_path):
        from lilbee import Lilbee

        bee = Lilbee(tmp_path / "proj")
        got = bee.search_report("anything")
        assert got.rows == []
        assert got.degraded == ()

    def test_search_respects_top_k(self, tmp_path):
        from lilbee import Lilbee

        bee = Lilbee(tmp_path / "proj")
        for i in range(5):
            _write_doc(
                bee.config.documents_dir,
                f"doc{i}.md",
                f"# Doc {i}\nContent about topic number {i} with enough words to chunk.",
            )
        bee.sync()
        results = bee.search("topic", top_k=2)
        assert len(results) <= 2


class TestAdd:
    def test_add_registers_and_syncs(self, tmp_path):
        from lilbee import Lilbee

        bee = Lilbee(tmp_path / "proj")
        external = tmp_path / "external.md"
        external.write_text("# External\nThis file lives outside the project.")
        result = bee.add([external])
        assert "external.md" in result.added
        # Registered in place, never copied into the project's documents dir.
        assert not (bee.config.documents_dir / "external.md").exists()
        found = bee.search("external")
        assert len(found) > 0

    def test_a_parent_folder_takes_in_the_source_below_it(self, tmp_path):
        from lilbee import Lilbee

        notes = tmp_path / "src" / "notes"
        _write_doc(notes, "loose.md", "# Loose\n\nA loose page about the harbour schedule.")
        _write_doc(notes / "work", "plan.md", "# Plan\n\nThe plan for the spring release.")
        bee = Lilbee(tmp_path / "proj")
        assert bee.add([notes / "work"]).added == ["work/plan.md"]

        result = bee.add([notes])

        assert result.added == ["notes/loose.md"]
        assert result.unchanged == 1
        # The library returns the sync's result, which names no registered or absorbed source.
        assert "added" in result.model_dump() and "absorbed" not in result.model_dump()
        assert bee.config.linked_roots == {"notes": str(notes.resolve())}
        assert sorted(bee.status()["sources"]) == ["notes/loose.md", "notes/work/plan.md"]


class TestRemove:
    def test_remove_holds_a_failed_file_out_as_a_removal(self, tmp_path):
        from lilbee import Lilbee
        from lilbee.data.store import HeldOut

        bee = Lilbee(tmp_path / "proj")
        _write_doc(bee.config.documents_dir, "scan.md", "# Scan\nHeld out by a failure.")
        hold_failed({"scan.md": "h1"}, store=bee.store)

        bee.remove("scan.md")

        assert held_kinds(bee.store) == {"scan.md": HeldOut.REMOVED}

    def test_remove_deletes_from_index(self, tmp_path):
        from lilbee import Lilbee

        bee = Lilbee(tmp_path / "proj")
        _write_doc(bee.config.documents_dir, "gone.md", "# Gone\nThis will be removed shortly.")
        bee.sync()
        bee.remove("gone.md")
        status = bee.status()
        assert "gone.md" not in status["sources"]


class TestStatus:
    def test_status_returns_info(self, tmp_path):
        from lilbee import Lilbee

        bee = Lilbee(tmp_path / "proj")
        _write_doc(bee.config.documents_dir, "s.md", "# Status\nSome content for status check.")
        bee.sync()
        info = bee.status()
        assert info["document_count"] == 1
        assert "s.md" in info["sources"]
        assert "documents_dir" in info


def _synced_library(tmp_path, count):
    from lilbee import Lilbee

    bee = Lilbee(tmp_path / "proj")
    for i in range(count):
        _write_doc(
            bee.config.documents_dir,
            f"doc-{i:02d}.md",
            f"# Doc {i}\nPage number {i} about subject {i}.",
        )
    bee.sync()
    return bee


class TestStatusIsBounded:
    def test_status_counts_every_document_and_names_only_the_newest(self, tmp_path):
        bee = _synced_library(tmp_path, 12)

        info = bee.status()

        assert info["document_count"] == 12
        assert len(info["sources"]) == STATUS_RECENT_LIMIT

    def test_status_never_loads_the_full_listing(self, tmp_path):
        from lilbee.data.store import Store

        bee = _synced_library(tmp_path, 3)
        with mock.patch.object(Store, "get_sources", side_effect=AssertionError("full listing")):
            info = bee.status()

        assert info["document_count"] == 3


class TestDocuments:
    def test_pages_cover_every_document_once(self, tmp_path):
        bee = _synced_library(tmp_path, 7)

        pages = [bee.documents(limit=3, offset=offset) for offset in (0, 3, 6)]

        assert [len(page) for page in pages] == [3, 3, 1]
        names = [row["filename"] for page in pages for row in page]
        assert sorted(names) == [f"doc-{i:02d}.md" for i in range(7)]

    def test_default_page_is_the_http_default(self, tmp_path):
        bee = _synced_library(tmp_path, 2)
        with mock.patch.object(bee.store, "get_sources", return_value=[]) as listing:
            bee.documents()

        listing.assert_called_once_with(search=None, limit=DOCUMENTS_PAGE_DEFAULT, offset=0)

    def test_search_filters_by_filename(self, tmp_path):
        bee = _synced_library(tmp_path, 4)

        assert [row["filename"] for row in bee.documents(search="doc-02")] == ["doc-02.md"]

    @pytest.mark.parametrize("limit", [0, -1, DOCUMENTS_PAGE_MAX + 1])
    def test_a_limit_outside_the_http_bounds_is_refused(self, tmp_path, limit):
        from lilbee import Lilbee

        with pytest.raises(ValueError, match="limit must be from 1 to 1000"):
            Lilbee(tmp_path / "proj").documents(limit=limit)

    def test_a_negative_offset_is_refused(self, tmp_path):
        from lilbee import Lilbee

        with pytest.raises(ValueError, match="offset must be 0 or more, got -1"):
            Lilbee(tmp_path / "proj").documents(offset=-1)


class TestRebuild:
    def test_rebuild_recreates_index(self, tmp_path):
        from lilbee import Lilbee

        bee = Lilbee(tmp_path / "proj")
        _write_doc(bee.config.documents_dir, "rb.md", "# Rebuild\nRebuild test document.")
        bee.sync()
        result = bee.rebuild()
        assert "rb.md" in result.added


class TestPropertyAccessors:
    def test_store_property(self, tmp_path):
        from lilbee import Lilbee

        bee = Lilbee(tmp_path / "proj")
        assert bee.store is not None

    def test_embedder_property(self, tmp_path):
        from lilbee import Lilbee

        bee = Lilbee(tmp_path / "proj")
        assert bee.embedder is not None

    def test_searcher_property(self, tmp_path):
        from lilbee import Lilbee

        bee = Lilbee(tmp_path / "proj")
        assert bee.searcher is not None


class TestRemovePathTraversal:
    def test_remove_path_traversal_skips(self, tmp_path):
        """remove() with an unknown/traversal name is a no-op and deletes nothing."""
        from lilbee import Lilbee

        bee = Lilbee(tmp_path / "proj")
        _write_doc(bee.config.documents_dir, "legit.md", "# Legit\nSome content here.")
        bee.sync()
        bee.remove("../../etc/passwd")
        status = bee.status()
        assert "legit.md" in status["sources"]


class TestIsolation:
    def test_config_isolation(self, tmp_path):
        """Lilbee instance doesn't leak config to global cfg after method call."""
        from lilbee import Lilbee

        original_docs = cfg.documents_dir
        bee = Lilbee(tmp_path / "isolated")
        _write_doc(bee.config.documents_dir, "iso.md", "# Isolation test content here.")
        bee.sync()
        assert cfg.documents_dir == original_docs

    def test_services_stable_and_global_singleton_untouched(self, tmp_path):
        """Every call runs against the instance's own Services (no per-call rebuild),
        and the process-global services singleton is never created or swapped."""
        from lilbee import Lilbee
        from lilbee.app.services import peek_services

        before = peek_services()
        bee = Lilbee(tmp_path / "stable")
        _write_doc(bee.config.documents_dir, "s.md", "# Stable\nContent for a stability check.")
        services = bee._services
        bee.sync()
        # A second search does not tear down and rebuild the fleet/services: the
        # same container (and its store) backs sync, search, and status.
        bee.search("stability")
        bee.status()
        assert bee._services is services
        assert bee.store is services.store
        assert peek_services() is before

    def test_multiple_instances_sequential(self, tmp_path):
        """Two Lilbee instances with different dirs work sequentially."""
        from lilbee import Lilbee

        bee_a = Lilbee(tmp_path / "a")
        bee_b = Lilbee(tmp_path / "b")

        _write_doc(bee_a.config.documents_dir, "a.md", "# Alpha\nContent for project A.")
        _write_doc(bee_b.config.documents_dir, "b.md", "# Beta\nContent for project B.")

        bee_a.sync()
        bee_b.sync()

        status_a = bee_a.status()
        status_b = bee_b.status()
        assert "a.md" in status_a["sources"]
        assert "b.md" in status_b["sources"]
        assert "b.md" not in status_a["sources"]
        assert "a.md" not in status_b["sources"]


class TestClose:
    def test_close_shuts_down_and_is_idempotent(self, tmp_path):
        """close() shuts the provider and store down once; a second call is a no-op."""
        from lilbee import Lilbee

        bee = Lilbee(tmp_path / "closeme")
        provider = bee._services.provider
        with mock.patch.object(bee._services.store, "close") as store_close:
            bee.close()
            bee.close()
        provider.shutdown.assert_called_once()
        store_close.assert_called_once()


class TestPackageGetattr:
    def test_unknown_attribute_raises(self):
        """Package-level ``__getattr__`` raises AttributeError for unknown names."""
        import lilbee

        with pytest.raises(AttributeError, match="has no attribute 'definitely_not_a_thing'"):
            getattr(lilbee, "definitely_not_a_thing")  # noqa: B009

    def test_dunder_probe_skips_the_import_fallback(self, monkeypatch):
        """Introspection dunders raise immediately without attempting an import."""
        import importlib

        import lilbee

        def _boom(name, package=None):
            raise AssertionError("dunder probe must not import")

        monkeypatch.setattr(importlib, "import_module", _boom)
        with pytest.raises(AttributeError, match="__wrapped__"):
            getattr(lilbee, "__wrapped__")  # noqa: B009

    def test_submodule_attribute_self_heals(self, monkeypatch):
        """``lilbee.<submodule>`` re-imports when the package binding is missing.

        Dotted-path resolvers (monkeypatch.setattr, mock.patch) getattr their
        way down from the package; a missing binding must re-import, not raise.
        """
        import lilbee

        monkeypatch.delattr(lilbee, "providers")
        assert getattr(lilbee, "providers").__name__ == "lilbee.providers"  # noqa: B009

    def test_submodule_dependency_error_propagates(self, monkeypatch):
        """A submodule whose own dependency is missing surfaces that ImportError.

        Only a genuinely missing ``lilbee.<name>`` converts to AttributeError; a
        ModuleNotFoundError raised from inside an existing submodule must not be
        masked as a missing attribute.
        """
        import importlib

        import lilbee

        def _boom(name, package=None):
            raise ModuleNotFoundError("No module named 'notinstalled'", name="notinstalled")

        monkeypatch.setattr(importlib, "import_module", _boom)
        with pytest.raises(ModuleNotFoundError, match="notinstalled"):
            getattr(lilbee, "definitely_not_bound")  # noqa: B009


class TestMemory:
    """Real round-trip tests against the ``_memories`` LanceDB table."""

    def test_remember_and_list(self, tmp_path):
        from lilbee import Lilbee
        from lilbee.data.store import MemoryKind

        bee = Lilbee(tmp_path / "mem")
        fact_id = bee.remember("the project uses rust")
        pref_id = bee.remember("answer tersely", kind=MemoryKind.PREFERENCE, shared=True)
        assert fact_id != pref_id

        stored = {m.text: m for m in bee.memories()}
        assert set(stored) == {"the project uses rust", "answer tersely"}
        assert stored["answer tersely"].kind is MemoryKind.PREFERENCE
        assert stored["answer tersely"].shared is True

    def test_recall_returns_facts(self, tmp_path):
        from lilbee import Lilbee

        bee = Lilbee(tmp_path / "mem")
        bee.remember("the Crown Vic brake bleed order is RR, LR, RF, LF")
        results = bee.recall("how do I bleed the brakes", top_k=5)
        assert any("brake bleed" in m.text for m in results)

    def test_recall_names_a_switched_embedder_before_it_embeds(self, tmp_path):
        from lilbee import Lilbee
        from lilbee.data.store import EmbeddingModelMismatchError

        bee = Lilbee(tmp_path / "mem")
        mismatch = EmbeddingModelMismatchError(
            persisted_model="orgA/repoA/built.gguf",
            persisted_dim=768,
            current_model="orgB/repoB/configured.gguf",
            current_dim=1024,
        )
        with (
            mock.patch.object(bee._services.store, "ensure_servable", side_effect=mismatch),
            mock.patch.object(bee._services.embedder, "embed_query") as embed_query,
            pytest.raises(EmbeddingModelMismatchError, match="rebuild the index"),
        ):
            bee.recall("how do I bleed the brakes")

        embed_query.assert_not_called()

    def test_forget_removes_memory(self, tmp_path):
        from lilbee import Lilbee

        bee = Lilbee(tmp_path / "mem")
        memory_id = bee.remember("disposable note")
        assert bee.forget(memory_id) is True
        assert bee.memories() == []

    def test_forget_unknown_id_returns_false(self, tmp_path):
        from lilbee import Lilbee

        bee = Lilbee(tmp_path / "mem")
        assert bee.forget("does-not-exist") is False


class TestInstanceChunkSizing:
    """An instance splits with the token counts of its own embedding model."""

    NARROW = "org/narrow-GGUF/narrow.gguf"
    WIDE = "org/wide-GGUF/wide.gguf"
    TOKENS_PER_WORD: ClassVar[dict[str, int]] = {NARROW: 1, WIDE: 4}

    @pytest.fixture(autouse=True)
    def _count_by_model(self):
        """Each model counts its own number of tokens for one word."""
        from lilbee.providers.factory import create_provider

        def count(text: str) -> int:
            return self.TOKENS_PER_WORD[active_config().embedding_model] * len(text.split())

        provider = create_provider(cfg)
        provider.count_tokens.side_effect = count
        provider.list_models.return_value = [self.NARROW, self.WIDE]

    def _chunks(self, root: Path, model: str, process_model: str) -> list[str]:
        from lilbee import Lilbee
        from lilbee.data.store import SourceType

        cfg.embedding_model = process_model
        bee = Lilbee(config=_library_config(root, embedding_model=model, chunk_size=64))
        words = " ".join(f"word{i}" for i in range(400))
        _write_doc(bee.config.documents_dir, "notes.txt", words)
        assert bee.sync().added == ["notes.txt"]
        rows = bee.store.get_chunks_by_source("notes.txt", SourceType.DOCUMENT)
        return [row.chunk for row in sorted(rows, key=lambda row: row.chunk_index)]

    @pytest.mark.parametrize("process_model", [NARROW, WIDE])
    def test_two_instances_make_the_chunks_each_one_makes_alone(self, tmp_path, process_model):
        narrow = self._chunks(tmp_path / "narrow", self.NARROW, process_model)
        wide = self._chunks(tmp_path / "wide", self.WIDE, process_model)

        assert narrow == self._chunks(tmp_path / "narrow-alone", self.NARROW, self.NARROW)
        assert wide == self._chunks(tmp_path / "wide-alone", self.WIDE, self.WIDE)
        assert len(wide) > 2 * len(narrow)

    def _synced_on(self, root: Path, provider) -> tuple[Any, set[str]]:
        """A synced instance on *provider*, with the tokenizer names its sync added."""
        import xberg

        from lilbee import Lilbee

        before = set(xberg.list_tokenizer_backends())
        cfg.embedding_model = self.NARROW
        bee = Lilbee(config=_library_config(root, embedding_model=self.NARROW), provider=provider)
        _write_doc(bee.config.documents_dir, "notes.txt", "word " * 100)
        assert bee.sync().added == ["notes.txt"]
        added = set(xberg.list_tokenizer_backends()) - before
        assert added
        return bee, added

    def test_close_unregisters_the_instance_backends_on_a_shared_provider(self, tmp_path):
        import xberg

        from lilbee.providers.factory import create_provider

        provider = create_provider(cfg)
        first, first_names = self._synced_on(tmp_path / "first", provider)
        second, second_names = self._synced_on(tmp_path / "second", provider)

        first.close()

        registered = set(xberg.list_tokenizer_backends())
        assert not first_names & registered
        assert second_names <= registered
        second.close()
        assert not second_names & set(xberg.list_tokenizer_backends())

    def test_a_close_whose_shutdown_raises_unregisters_the_backends(self, tmp_path):
        import xberg

        from lilbee.providers.factory import create_provider

        provider = create_provider(cfg)
        bee, names = self._synced_on(tmp_path / "bee", provider)
        provider.shutdown.side_effect = RuntimeError("the engine did not stop")

        with pytest.raises(RuntimeError, match="did not stop"):
            bee.close()

        assert not names & set(xberg.list_tokenizer_backends())

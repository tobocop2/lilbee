"""Where the per-GPU fan-out meets discovery, the GPU masks, and sync itself."""

from __future__ import annotations

import asyncio
import os
import re
import threading

import pytest

from lilbee.core.config import cfg
from lilbee.core.config.enums import SettingCaller
from lilbee.data.ingest import fanout
from lilbee.data.ingest import pipeline as pipeline_mod
from lilbee.data.ingest.discovery import corpus_has_at_least, discover_files
from lilbee.data.store import SourceType
from lilbee.data.store.types import RemoveResult
from lilbee.data.types import ShardId, SyncResult
from lilbee.providers.fleet.gpu_env import shard_visible_devices
from lilbee.runtime.progress import EventType
from tests.test_ingest_fanout import _CANCEL_BOUND_S, FakeContext


@pytest.fixture(autouse=True)
def restored_environ():
    """The fan-out gate sets the GPU env; siblings do not inherit it."""
    snapshot = dict(os.environ)
    yield
    os.environ.clear()
    os.environ.update(snapshot)


@pytest.fixture()
def services(monkeypatch):
    """A Services container whose store is a mock, so sync writes nowhere real."""
    from unittest.mock import MagicMock

    from lilbee.app.services import set_services
    from tests.conftest import make_mock_services

    store = MagicMock()
    store.get_sources.return_value = []
    store.iter_source_records.side_effect = lambda: iter([])
    store.has_chunks.return_value = False
    store.index_mismatch.return_value = None
    store.embedding_mismatch.return_value = None
    store.canary_mismatch.return_value = None
    set_services(make_mock_services(store=store))
    return store


@pytest.fixture()
def corpus(tmp_path):
    """A documents dir holding twelve supported files."""
    documents = tmp_path / "documents"
    documents.mkdir()
    for index in range(12):
        (documents / f"f{index}.txt").write_text(f"body {index}")
    cfg.documents_dir = documents
    return documents


class _EmptyStore:
    """A store holding nothing, for the fan-out paths that only read sources."""

    def get_sources(self):
        return []

    def finish_removals(self):
        return None


class _SourcesStore:
    """A store over a fixed set of document sources, with a working remove."""

    def __init__(self, filenames):
        self._sources = {
            name: {
                "filename": name,
                "file_hash": "",
                "ingested_at": "",
                "chunk_count": 1,
                "source_type": SourceType.DOCUMENT,
            }
            for name in filenames
        }

    def get_sources(self):
        return list(self._sources.values())

    def finish_removals(self):
        return None

    def remove_documents(self, names, **_kw):
        removed = [name for name in names if self._sources.pop(name, None) is not None]
        return RemoveResult(removed=removed, not_found=[n for n in names if n not in removed])


class TestDiscoveryShardFilter:
    def test_a_worker_sees_only_its_own_slice(self, corpus):
        whole = set(discover_files())
        slices = [
            set(discover_files(ShardId(index=index, count=3, corpus_root=cfg.data_root)))
            for index in range(3)
        ]
        assert set().union(*slices) == whole
        assert sum(len(part) for part in slices) == len(whole)

    def test_no_shard_means_the_whole_corpus(self, corpus):
        assert len(discover_files()) == 12


class TestCorpusSize:
    def test_it_stops_as_soon_as_the_threshold_is_reached(self, corpus, monkeypatch):
        """The gate must not walk a million-file tree to answer 'more than a few thousand'."""
        visited = []
        from lilbee.data.ingest import discovery

        original = discovery.classify_file
        monkeypatch.setattr(
            discovery,
            "classify_file",
            lambda path: visited.append(path) or original(path),
        )
        assert corpus_has_at_least(3)
        assert len(visited) < 12

    def test_a_corpus_under_the_threshold_answers_no(self, corpus):
        assert not corpus_has_at_least(13)


class TestVisibleDevices:
    def test_an_unmasked_process_pins_the_card_by_index(self, monkeypatch):
        for name in ("CUDA_VISIBLE_DEVICES", "GGML_VK_VISIBLE_DEVICES"):
            monkeypatch.delenv(name, raising=False)
        assert shard_visible_devices(2)["CUDA_VISIBLE_DEVICES"] == "2"

    def test_a_masked_process_pins_the_card_at_that_position_in_its_own_mask(self, monkeypatch):
        """Device 1 of a container given cards 4 and 5 is card 5, not card 1."""
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,5")
        assert shard_visible_devices(1)["CUDA_VISIBLE_DEVICES"] == "5"

    def test_more_workers_than_cards_wrap_around_the_mask(self, monkeypatch):
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,5")
        assert shard_visible_devices(2)["CUDA_VISIBLE_DEVICES"] == "4"

    def test_every_backend_is_masked(self, monkeypatch):
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
        pinned = shard_visible_devices(0)
        assert "GGML_VK_VISIBLE_DEVICES" in pinned
        assert any("HIP" in name or "ROCR" in name for name in pinned)


class TestSyncDispatch:
    async def test_a_qualifying_sync_runs_on_the_workers(self, corpus, monkeypatch, services):
        taken = {}

        async def fake_fanout(specs, store, *, options, quiet, on_progress, cancel, **_kw):
            taken["specs"] = specs
            return SyncResult(added=["a.txt"])

        monkeypatch.setattr(pipeline_mod, "plan_fanout", lambda: ["spec"])
        monkeypatch.setattr(pipeline_mod, "_sync_across_workers", fake_fanout)
        result = await pipeline_mod.sync(quiet=True)
        assert result.added == ["a.txt"]
        assert taken["specs"] == ["spec"]

    @staticmethod
    def _index_all(services, corpus, *, leaving_out=()):
        """Make the mock index hold every corpus file at its current hash."""
        from lilbee.data.ingest import file_hash

        records = [
            {
                "filename": path.name,
                "file_hash": file_hash(path),
                "ingested_at": "",
                "chunk_count": 1,
                "source_type": SourceType.DOCUMENT,
            }
            for path in sorted(corpus.iterdir())
            if path.name not in leaving_out
        ]
        services.get_sources.return_value = records
        services.iter_source_records.side_effect = lambda: iter([records])

    async def test_a_sync_with_nothing_to_ingest_starts_no_workers(
        self, corpus, monkeypatch, services, caplog
    ):
        """A corpus past the fan-out size with no change stays in this process, silently."""
        context = FakeContext()
        monkeypatch.setattr(fanout.multiprocessing, "get_context", lambda _kind: context)
        monkeypatch.setattr(pipeline_mod, "plan_fanout", lambda: fanout.shard_specs(cfg, 2, 1))
        self._index_all(services, corpus)
        with caplog.at_level("WARNING", logger=fanout.log.name):
            result = await pipeline_mod.sync(quiet=True)
        assert context.processes == []
        assert not [r for r in caplog.records if "worker processes" in r.getMessage()]
        assert result.added == []
        assert result.updated == []

    async def test_a_sync_with_a_change_still_starts_the_workers(
        self, corpus, monkeypatch, services, caplog
    ):
        context = FakeContext()
        monkeypatch.setattr(fanout.multiprocessing, "get_context", lambda _kind: context)
        monkeypatch.setattr(fanout, "_FINAL_DRAIN_S", 0.0)
        monkeypatch.setattr(pipeline_mod, "plan_fanout", lambda: fanout.shard_specs(cfg, 2, 1))
        monkeypatch.setattr(
            pipeline_mod, "_run_post_ingest_passes", lambda *a, **k: asyncio.sleep(0)
        )
        self._index_all(services, corpus, leaving_out={"f0.txt"})

        def finishing_shard(spec, options, messages, stop):
            messages.put(
                fanout.ShardDone(
                    kind="done", index=spec.shard.index, result=SyncResult(), error=None
                )
            )

        monkeypatch.setattr(fanout, "run_shard", finishing_shard)
        with caplog.at_level("WARNING", logger=fanout.log.name):
            await pipeline_mod.sync(quiet=True)
        assert len(context.processes) == 2
        assert [r for r in caplog.records if "2 worker processes" in r.getMessage()]

    async def test_the_cancel_of_a_sync_reaches_the_check_for_changes(
        self, corpus, monkeypatch, services
    ):
        asked = []
        monkeypatch.setattr(pipeline_mod, "plan_fanout", lambda: ["spec"])
        monkeypatch.setattr(
            pipeline_mod, "_corpus_has_changes", lambda cancel: asked.append(cancel) or False
        )
        cancel = threading.Event()
        await pipeline_mod.sync(quiet=True, cancel=cancel)
        assert asked == [cancel]

    @pytest.mark.parametrize("option", ["force_rebuild", "retry_skipped"])
    async def test_a_rebuild_or_a_retry_starts_the_workers_whatever_the_index_holds(
        self, corpus, monkeypatch, services, option
    ):
        taken = []

        async def fake_fanout(specs, store, **_kw):
            taken.append(specs)
            return SyncResult()

        monkeypatch.setattr(pipeline_mod, "plan_fanout", lambda: ["spec"])
        monkeypatch.setattr(pipeline_mod, "_sync_across_workers", fake_fanout)
        monkeypatch.setattr(
            pipeline_mod, "_corpus_has_changes", lambda _cancel: pytest.fail("probed")
        )
        self._index_all(services, corpus)
        if option == "force_rebuild":
            monkeypatch.setattr(pipeline_mod, "_prepare_forced_rebuild", lambda _store: True)
            await pipeline_mod.sync(force_rebuild=True, quiet=True)
        else:
            await pipeline_mod.sync(retry_skipped=True, quiet=True)
        assert taken == [["spec"]]

    async def test_a_worker_never_fans_out_again(self, corpus, monkeypatch, services):
        """The gate is skipped inside a shard, so a worker cannot spawn its own workers."""
        monkeypatch.setattr(
            pipeline_mod, "plan_fanout", lambda: pytest.fail("a worker planned a fan-out")
        )
        await pipeline_mod.sync(
            quiet=True, shard=ShardId(index=0, count=2, corpus_root=cfg.data_root)
        )

    async def test_a_worker_leaves_the_corpus_wide_passes_to_the_parent(
        self, corpus, monkeypatch, services
    ):
        """The passes are corpus-wide, so one run in the parent covers every worker."""
        ran = []
        monkeypatch.setattr(
            pipeline_mod,
            "_run_post_ingest_passes",
            lambda *args, **kwargs: ran.append(True) or asyncio.sleep(0),
        )
        await pipeline_mod.sync(
            quiet=True, shard=ShardId(index=0, count=2, corpus_root=cfg.data_root)
        )
        assert ran == []
        await pipeline_mod.sync(quiet=True)
        assert ran == [True]

    async def test_a_cancel_given_to_sync_ends_workers_that_are_silent(
        self, corpus, monkeypatch, services
    ):
        """The cancel a caller hands to sync reaches the workers' supervisor."""
        context = FakeContext()
        monkeypatch.setattr(fanout.multiprocessing, "get_context", lambda _kind: context)
        monkeypatch.setattr(pipeline_mod, "plan_fanout", lambda: fanout.shard_specs(cfg, 2, 1))
        cancel = threading.Event()

        def silent_shard(spec, options, messages, stop):
            cancel.set()
            context.processes[spec.shard.index].wait_terminated()

        monkeypatch.setattr(fanout, "run_shard", silent_shard)
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(
                pipeline_mod.sync(quiet=True, cancel=cancel), timeout=_CANCEL_BOUND_S
            )
        assert [worker.terminated for worker in context.processes] == [True, True]

    async def test_a_worker_s_refusal_is_the_sync_s_own_error_with_no_wrapper(
        self, corpus, monkeypatch, services
    ):
        """Every entry point catches the sync refusals, so a fan-out raises the same one."""
        from lilbee.data.extract.chunk import EmbedWarmError

        context = FakeContext()
        monkeypatch.setattr(fanout.multiprocessing, "get_context", lambda _kind: context)
        monkeypatch.setattr(pipeline_mod, "plan_fanout", lambda: fanout.shard_specs(cfg, 2, 1))
        refusal = EmbedWarmError("nomic-ai/nomic-embed-text-v1.5#safetensors", 8064, 120.0)

        def refusing_shard(spec, options, messages, stop):
            if spec.shard.index == 0:
                verdict = fanout.ShardDone(
                    kind="done", index=0, result=None, error=str(refusal), refusal=refusal
                )
                messages.put(verdict)
            else:
                # A worker busy in its sync leaves on the TERM, not on the stop event.
                context.processes[spec.shard.index].wait_terminated()

        monkeypatch.setattr(fanout, "run_shard", refusing_shard)
        with pytest.raises(EmbedWarmError) as raised:
            await asyncio.wait_for(pipeline_mod.sync(quiet=True), timeout=_CANCEL_BOUND_S)
        assert str(raised.value) == str(refusal)
        assert "worker(s) failed" not in str(raised.value)
        assert context.processes[1].terminated


class TestSyncAcrossWorkers:
    @pytest.fixture()
    def specs(self):
        return [
            fanout.ShardSpec(
                shard=ShardId(index=index, count=2, corpus_root=cfg.data_root),
                device=index,
                config=cfg.model_copy(),
                engine_dir=cfg.data_root / f"e{index}",
                cpu_share=1,
                visible_devices={},
                caller=SettingCaller.HOST,
            )
            for index in range(2)
        ]

    def _verdicts(self, *errors):
        return [
            fanout.ShardDone(
                kind="done",
                index=index,
                result=None if error else SyncResult(added=[f"f{index}.txt"]),
                error=error,
            )
            for index, error in enumerate(errors)
        ]

    def _one_verdict(self, result):
        return [fanout.ShardDone(kind="done", index=0, result=result, error=None)]

    async def _run(
        self,
        specs,
        monkeypatch,
        verdicts,
        *,
        cancel=None,
        passes=None,
        store=None,
        prune_ignored=False,
    ):
        async def fake_run_workers(*args, **kwargs):
            return verdicts

        async def fake_passes(store, **kwargs):
            if passes is not None:
                passes.append(kwargs)

        monkeypatch.setattr(pipeline_mod, "run_workers", fake_run_workers)
        monkeypatch.setattr(pipeline_mod, "_run_post_ingest_passes", fake_passes)
        events = []
        result = await pipeline_mod._sync_across_workers(
            specs,
            store=store if store is not None else _EmptyStore(),
            prune_ignored=prune_ignored,
            options=fanout.ShardOptions(parent_pid=1),
            quiet=True,
            on_progress=lambda kind, data: events.append(kind),
            cancel=cancel,
        )
        return result, events

    async def test_a_clean_run_runs_the_passes_over_what_the_workers_touched(
        self, specs, monkeypatch
    ):
        passes = []
        result, events = await self._run(
            specs, monkeypatch, self._verdicts(None, None), passes=passes
        )
        assert sorted(result.added) == ["f0.txt", "f1.txt"]
        [kwargs] = passes
        assert kwargs["touched"] == {"f0.txt", "f1.txt"}
        assert kwargs["indexed_anything"] is True
        assert EventType.SYNC_DONE in events

    async def test_the_passes_of_a_fan_out_report_through_the_callback_of_the_sync(
        self, specs, monkeypatch
    ):
        """The passes run in the parent, so their progress must reach the sync's own callback."""
        from lilbee.runtime.progress import ConceptEvent

        async def fake_run_workers(*args, **kwargs):
            return self._verdicts(None, None)

        async def passes_that_report(store, **kwargs):
            kwargs["on_progress"](EventType.CONCEPT_PROGRESS, ConceptEvent(done=1, total=2))

        monkeypatch.setattr(pipeline_mod, "run_workers", fake_run_workers)
        monkeypatch.setattr(pipeline_mod, "_run_post_ingest_passes", passes_that_report)
        events = []

        await pipeline_mod._sync_across_workers(
            specs,
            store=_EmptyStore(),
            options=fanout.ShardOptions(parent_pid=1),
            quiet=True,
            on_progress=lambda kind, data: events.append((kind, data.model_dump())),
            cancel=None,
        )

        assert events[:1] == [(EventType.CONCEPT_PROGRESS, {"done": 1, "total": 2})]
        assert events[-1][0] is EventType.SYNC_DONE

    @pytest.mark.parametrize("ending", ["clean", "a_worker_failed", "cancelled", "run_raised"])
    async def test_the_parent_drops_from_the_wiki_index_what_its_workers_removed(
        self, specs, monkeypatch, ending
    ):
        """Workers that finish name what they removed; workers that stop report nothing."""
        reconciled, named = [], []
        monkeypatch.setattr(cfg, "wiki", True)
        monkeypatch.setattr(
            "lilbee.app.ingest.forget_missing_from_wiki_index",
            lambda store: reconciled.append(ending),
        )
        monkeypatch.setattr(
            "lilbee.app.ingest.forget_removed_from_wiki_index",
            lambda removed, store: named.append(removed),
        )
        if ending == "clean":
            result, _ = await self._run(
                specs, monkeypatch, self._one_verdict(SyncResult(removed=["old.gz"]))
            )
            assert result.removed == ["old.gz"]
        elif ending == "a_worker_failed":
            with pytest.raises(RuntimeError, match="1 ingest worker"):
                await self._run(specs, monkeypatch, self._verdicts(None, "OSError: disk"))
        elif ending == "cancelled":
            cancel = threading.Event()
            cancel.set()
            with pytest.raises(asyncio.CancelledError):
                await self._run(specs, monkeypatch, self._verdicts(None, None), cancel=cancel)
        else:

            async def _raises(*args, **kwargs):
                raise asyncio.CancelledError

            monkeypatch.setattr(pipeline_mod, "run_workers", _raises)
            with pytest.raises(asyncio.CancelledError):
                await pipeline_mod._sync_across_workers(
                    specs,
                    store=_EmptyStore(),
                    options=fanout.ShardOptions(parent_pid=1),
                    quiet=True,
                    on_progress=lambda kind, data: None,
                    cancel=None,
                )
        if ending == "clean":
            assert (reconciled, named) == ([], [["old.gz"]])
        else:
            assert (reconciled, named) == ([ending], [])

    async def test_a_removal_only_run_rebuilds_the_clusters(self, specs, monkeypatch):
        """A removed source leaves stale concept nodes behind unless Leiden runs again."""
        passes = []
        verdicts = self._one_verdict(SyncResult(removed=["gone.txt"]))
        await self._run(specs, monkeypatch, verdicts, passes=passes)
        [kwargs] = passes
        assert kwargs["cluster_removed"] == ["gone.txt"]
        assert kwargs["cluster_added"] == [] and kwargs["cluster_updated"] == []
        assert kwargs["indexed_anything"] is False

    async def test_a_relocation_only_run_leaves_the_clusters_alone(self, specs, monkeypatch):
        """A move changes no concept co-occurrence, so Leiden has nothing new to see."""
        passes = []
        verdicts = self._one_verdict(SyncResult(relocated=["moved.txt"]))
        await self._run(specs, monkeypatch, verdicts, passes=passes)
        [kwargs] = passes
        assert kwargs["cluster_added"] == []
        assert kwargs["cluster_updated"] == []
        assert kwargs["cluster_removed"] == []
        assert kwargs["indexed_anything"] is True
        assert kwargs["touched"] == {"moved.txt"}

    async def test_the_parent_drops_what_an_ignore_pattern_now_excludes(
        self, specs, monkeypatch, tmp_path
    ):
        """No worker sees the whole sources table, so only the parent runs this opt-in pass."""
        from lilbee.data.ingest.ignore import IGNORE_FILENAME

        cfg.data_root = tmp_path
        cfg.documents_dir = tmp_path / "documents"
        cfg.documents_dir.mkdir(exist_ok=True)
        (tmp_path / IGNORE_FILENAME).write_text("*.min.js\n", encoding="utf-8")

        store = _SourcesStore(["app.min.js", "keep.md"])
        monkeypatch.setattr(
            "lilbee.app.ingest.forget_removed_from_wiki_index", lambda removed, store: None
        )
        monkeypatch.setattr(pipeline_mod, "get_services", lambda: type("S", (), {"store": store})())

        verdicts = self._one_verdict(SyncResult(removed=["old.gz"]))
        result, _ = await self._run(specs, monkeypatch, verdicts, store=store, prune_ignored=True)
        # What a worker refused stays in the result beside what the patterns exclude.
        assert result.removed == ["app.min.js", "old.gz"]

    async def test_a_failed_worker_fails_the_sync_and_says_what_is_kept(self, specs, monkeypatch):
        """A sync that ended as a success would hide an index short of the failed slice."""
        passes = []
        with pytest.raises(RuntimeError) as raised:
            await self._run(
                specs,
                monkeypatch,
                self._verdicts(None, "RuntimeError: out of memory"),
                passes=passes,
            )
        message = str(raised.value)
        assert re.search(r"worker 1 .*sync\.log.*: RuntimeError: out of memory", message)
        assert message.startswith("1 ingest worker(s) failed: ")
        assert "The files the workers finished are in the index" in message
        assert "not updated" not in message
        assert passes == []

    async def test_a_cancelled_run_skips_the_passes(self, specs, monkeypatch):
        cancel = threading.Event()
        cancel.set()
        passes = []
        with pytest.raises(asyncio.CancelledError):
            await self._run(
                specs, monkeypatch, self._verdicts(None, None), cancel=cancel, passes=passes
            )
        assert passes == []

    async def test_a_cancel_ends_a_run_whose_workers_are_silent(self, specs, monkeypatch):
        """The sync hands its cancel to the fan-out, which ends with no worker message."""
        context = FakeContext()
        monkeypatch.setattr(fanout.multiprocessing, "get_context", lambda _kind: context)
        cancel = threading.Event()

        def silent_shard(spec, options, messages, stop):
            cancel.set()
            context.processes[spec.shard.index].wait_terminated()

        monkeypatch.setattr(fanout, "run_shard", silent_shard)
        run = pipeline_mod._sync_across_workers(
            specs,
            store=_EmptyStore(),
            options=fanout.ShardOptions(parent_pid=1),
            quiet=True,
            on_progress=lambda kind, data: None,
            cancel=cancel,
        )
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(run, timeout=_CANCEL_BOUND_S)
        assert [worker.terminated for worker in context.processes] == [True, True]


class TestFanOutPartlyRead:
    async def test_the_parent_tells_its_workers_to_retry(self, corpus, monkeypatch, services):
        taken = {}

        async def fake_fanout(specs, store, *, options, **_kw):
            taken["options"] = options
            return SyncResult()

        monkeypatch.setattr(pipeline_mod, "plan_fanout", lambda: ["spec"])
        monkeypatch.setattr(pipeline_mod, "_sync_across_workers", fake_fanout)

        await pipeline_mod.sync(quiet=True, retry_skipped=True)
        assert taken["options"].retry_skipped is True

        await pipeline_mod.sync(quiet=True)
        assert taken["options"].retry_skipped is False

    async def test_the_fan_out_sync_done_counts_partly_read_files(self, monkeypatch):
        from unittest.mock import MagicMock

        from lilbee.data.store import FailedPage
        from lilbee.data.types import PartialFile

        worker_result = SyncResult(
            added=["scan.pdf"],
            partial=[PartialFile("scan.pdf", [FailedPage.ocr(3, recovered=False)])],
        )
        verdicts = [fanout.ShardDone(kind="done", index=0, result=worker_result, error=None)]

        async def fake_run_workers(*args, **kwargs):
            return verdicts

        async def fake_passes(store, **kwargs):
            return None

        monkeypatch.setattr(pipeline_mod, "run_workers", fake_run_workers)
        monkeypatch.setattr(pipeline_mod, "_run_post_ingest_passes", fake_passes)
        events = {}

        result = await pipeline_mod._sync_across_workers(
            [],
            store=MagicMock(),
            options=fanout.ShardOptions(parent_pid=1),
            quiet=True,
            on_progress=events.__setitem__,
            cancel=None,
        )

        assert [partial.name for partial in result.partial] == ["scan.pdf"]
        assert events[EventType.SYNC_DONE].partial == 1

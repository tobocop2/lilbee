"""Per-GPU ingest fan-out: slices, worker specs, supervision, and the one result."""

from __future__ import annotations

import asyncio
import dataclasses
import os
import queue as queue_mod
import subprocess
import sys
import threading
import time
from multiprocessing.connection import Connection, Pipe
from types import SimpleNamespace

import pytest
import rich.progress

from lilbee.app.services import get_services
from lilbee.core import settings as persistent_settings
from lilbee.core.config import active_config, cfg
from lilbee.core.config.enums import SettingCaller
from lilbee.data.extract.chunk import EmbedWarmError, EmbedWindowError
from lilbee.data.ingest import fanout
from lilbee.data.types import OcrReport, ShardId, SkippedSource, SyncResult
from lilbee.providers.base import ProviderError, ProviderErrorKind
from lilbee.runtime.lock import LibraryUnlockableError
from lilbee.runtime.progress import (
    BatchProgressEvent,
    BatchStatus,
    EventType,
    FileDoneEvent,
    FileStartEvent,
    OcrBackendUsed,
    SyncDoneEvent,
)
from lilbee.runtime.shard_process import ShardProcessState

# Far above the drain interval: a run that waits for a worker message fails here, not hangs.
_CANCEL_BOUND_S = 5.0


async def _until(condition) -> None:
    """Yield to the loop until *condition* holds; fail instead of hanging."""
    deadline = time.monotonic() + _CANCEL_BOUND_S
    while not condition():
        assert time.monotonic() < deadline, "the condition never held"
        await asyncio.sleep(0.005)


class FakeProcess:
    """A worker that runs its target on a thread, so supervision is testable."""

    def __init__(self, target, args, name):
        self._target = target
        self._args = args
        self.name = name
        self.exitcode = None
        self._thread = threading.Thread(target=self._run, name=name)
        self.terminated = False
        self.killed = threading.Event()

    def _run(self):
        self._target(*self._args)
        self.exitcode = 0

    def start(self):
        self._thread.start()

    def is_alive(self):
        return self._thread.is_alive()

    def join(self, timeout=None):
        self._thread.join(timeout)

    def terminate(self):
        self.terminated = True

    def kill(self):
        self.killed.set()

    def wait_terminated(self, bound: float = _CANCEL_BOUND_S) -> bool:
        """Block until the product terminates this worker; False when *bound* passes first."""
        deadline = time.monotonic() + bound
        while not self.terminated and time.monotonic() < deadline:
            time.sleep(0.01)
        return self.terminated


class FakeContext:
    """A multiprocessing context whose workers are threads and whose queue is local."""

    def __init__(self):
        self.processes = []

    def Queue(self):
        return queue_mod.Queue()

    def Event(self):
        return threading.Event()

    def Process(self, target, args, name):
        worker = FakeProcess(target, args, name)
        self.processes.append(worker)
        return worker


@pytest.fixture(autouse=True)
def restored_environ():
    """These tests apply a worker's process environment; siblings must not inherit it."""
    snapshot = dict(os.environ)
    yield
    os.environ.clear()
    os.environ.update(snapshot)


@pytest.fixture()
def fake_context(monkeypatch):
    """Run fan-out workers as threads, and don't pay the dead-worker drain grace."""
    context = FakeContext()
    monkeypatch.setattr(fanout.multiprocessing, "get_context", lambda _kind: context)
    monkeypatch.setattr(fanout, "_FINAL_DRAIN_S", 0.0)
    return context


def _spec(index: int, count: int = 2, device: int = 0) -> fanout.ShardSpec:
    return fanout.ShardSpec(
        shard=ShardId(index=index, count=count, corpus_root=cfg.data_root),
        device=device,
        config=cfg.model_copy(),
        engine_dir=cfg.data_root / "engine",
        cpu_share=4,
        visible_devices={"CUDA_VISIBLE_DEVICES": str(device)},
        caller=SettingCaller.HOST,
    )


class TestFakeProcess:
    def test_a_worker_nobody_terminates_stops_waiting_at_the_bound(self):
        worker = FakeProcess(target=lambda: None, args=(), name="never-terminated")
        started = time.monotonic()
        assert worker.wait_terminated(bound=0.05) is False
        assert time.monotonic() - started < _CANCEL_BOUND_S

    def test_a_terminated_worker_stops_waiting_at_once(self):
        worker = FakeProcess(target=lambda: None, args=(), name="terminated")
        worker.terminate()
        assert worker.wait_terminated() is True


class TestShardId:
    def test_every_key_belongs_to_exactly_one_shard(self):
        """The slices partition the corpus: no key is dropped and none is duplicated."""
        keys = [f"bucket/{i:05d}.txt" for i in range(500)]
        shards = [ShardId(index=i, count=4, corpus_root=cfg.data_root) for i in range(4)]
        owners = [[shard for shard in shards if shard.owns(key)] for key in keys]
        assert all(len(owner) == 1 for owner in owners)

    def test_the_deal_is_roughly_even(self):
        """A hashed deal has to spread the corpus, or one card does all the work."""
        keys = [f"bucket/{i:05d}.txt" for i in range(4000)]
        shards = [ShardId(index=i, count=4, corpus_root=cfg.data_root) for i in range(4)]
        counts = [sum(1 for key in keys if shard.owns(key)) for shard in shards]
        assert all(800 < count < 1200 for count in counts)

    def test_the_deal_is_stable_across_processes(self):
        """A resume must re-deal identically, so the hash cannot be salted per process."""
        program = (
            "from pathlib import Path; from lilbee.data.types import ShardId;"
            "shard = ShardId(index=1, count=4, corpus_root=Path());"
            "print([i for i in range(50) if shard.owns(f'f{i}.txt')])"
        )
        runs = [
            subprocess.run(
                [sys.executable, "-c", program], capture_output=True, text=True, check=True
            ).stdout
            for _ in range(2)
        ]
        assert runs[0] == runs[1]
        assert runs[0].strip() != "[]"


class TestProcessCount:
    def test_auto_is_one_worker_per_card(self, monkeypatch):
        monkeypatch.setattr(cfg, "ingest_processes", 0)
        assert fanout.resolve_process_count(8) == 8

    def test_an_explicit_count_wins_over_the_card_count(self, monkeypatch):
        """Two workers on one card is a legitimate configuration, so N is not clamped."""
        monkeypatch.setattr(cfg, "ingest_processes", 16)
        assert fanout.resolve_process_count(8) == 16

    def test_one_keeps_ingest_in_this_process(self, monkeypatch):
        monkeypatch.setattr(cfg, "ingest_processes", 1)
        assert fanout.resolve_process_count(8) == 1


class TestPlanFanout:
    @pytest.fixture(autouse=True)
    def _auto_processes(self, monkeypatch):
        monkeypatch.setattr(cfg, "ingest_processes", 0)

    def test_a_single_card_stays_in_this_process(self, monkeypatch):
        monkeypatch.setattr(fanout, "resolve_process_count", lambda devices: 1)
        monkeypatch.setattr("lilbee.providers.fleet.replicas.gpu_device_count", lambda _engine: 1)
        assert fanout.plan_fanout() == []

    def test_a_small_corpus_stays_in_this_process(self, monkeypatch):
        """Workers cost an interpreter, an engine and a store each; a small sync pays more."""
        monkeypatch.setattr("lilbee.providers.fleet.replicas.gpu_device_count", lambda _engine: 4)
        monkeypatch.setattr("lilbee.data.ingest.discovery.corpus_has_at_least", lambda _n: False)
        assert fanout.plan_fanout() == []

    def test_a_gpu_devices_pin_is_the_space_the_workers_are_dealt_in(self, monkeypatch):
        """The card count runs under the pin, so workers are never dealt a card it excludes."""
        monkeypatch.setattr(cfg, "gpu_devices", "2,3")
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
        monkeypatch.setattr("lilbee.data.ingest.discovery.corpus_has_at_least", lambda _n: True)
        seen = {}

        def counted(_engine):
            import os

            from lilbee.providers.fleet.gpu_env import gpu_environ

            seen["mask"] = gpu_environ().get("CUDA_VISIBLE_DEVICES")
            seen["process"] = os.environ.get("CUDA_VISIBLE_DEVICES")
            return 2

        monkeypatch.setattr("lilbee.providers.fleet.replicas.gpu_device_count", counted)
        specs = fanout.plan_fanout()
        assert seen == {"mask": "2,3", "process": None}
        assert [spec.visible_devices["CUDA_VISIBLE_DEVICES"] for spec in specs] == ["2", "3"]

    @pytest.mark.parametrize("kind", list(ProviderErrorKind), ids=str)
    def test_plan_fanout_with_a_failed_probe_stays_in_process(self, monkeypatch, kind):
        def failing(_engine):
            raise ProviderError("probe failed", kind=kind)

        monkeypatch.setattr("lilbee.providers.fleet.replicas.gpu_device_count", failing)
        monkeypatch.setattr("lilbee.data.ingest.discovery.corpus_has_at_least", lambda _n: True)
        assert fanout.plan_fanout() == []

    def test_a_failed_probe_stays_in_process_whatever_ingest_processes_says(self, monkeypatch):
        def failing(_engine):
            raise ProviderError("probe failed")

        monkeypatch.setattr(cfg, "ingest_processes", 4)
        monkeypatch.setattr("lilbee.providers.fleet.replicas.gpu_device_count", failing)
        monkeypatch.setattr("lilbee.data.ingest.discovery.corpus_has_at_least", lambda _n: True)
        assert fanout.plan_fanout() == []

    def test_a_probe_that_fails_for_another_reason_stops_the_plan(self, monkeypatch):
        def failing(_engine):
            raise OSError("device gone")

        monkeypatch.setattr("lilbee.providers.fleet.replicas.gpu_device_count", failing)
        with pytest.raises(OSError, match="device gone"):
            fanout.plan_fanout()

    def test_a_big_corpus_on_several_cards_fans_out(self, monkeypatch):
        monkeypatch.setattr("lilbee.providers.fleet.replicas.gpu_device_count", lambda _engine: 4)
        monkeypatch.setattr("lilbee.data.ingest.discovery.corpus_has_at_least", lambda _n: True)
        specs = fanout.plan_fanout()
        assert [spec.device for spec in specs] == [0, 1, 2, 3]


class TestShardSpecs:
    def test_each_worker_gets_the_one_index_and_the_shared_corpus(self):
        specs = fanout.shard_specs(cfg, processes=2, devices=2)
        roots = [spec.config.data_root for spec in specs]
        assert roots == [cfg.data_root / "shards" / "w0", cfg.data_root / "shards" / "w1"]
        # Every worker writes the index itself: none has a store of its own.
        assert [spec.config.lancedb_dir for spec in specs] == [cfg.lancedb_dir, cfg.lancedb_dir]
        # The corpus is read in place: no worker gets its own copy of it.
        assert {spec.config.documents_dir for spec in specs} == {cfg.documents_dir}
        # So are its skip records.
        assert {spec.shard.corpus_root for spec in specs} == {cfg.data_root}

    def test_a_cpu_embed_role_gets_no_card_mask(self):
        """The workers embed on the CPU, so no card is dealt to them."""
        on_cpu = cfg.model_copy(update={"placement": '{"embed": {"target": "cpu"}}'})
        specs = fanout.shard_specs(on_cpu, processes=2, devices=2)
        assert [spec.visible_devices for spec in specs] == [{}, {}]

    def test_an_embed_role_on_a_card_keeps_its_mask(self):
        on_card = cfg.model_copy(update={"placement": '{"embed": {"devices": [0]}}'})
        specs = fanout.shard_specs(on_card, processes=2, devices=2)
        assert all(spec.visible_devices for spec in specs)

    def test_a_cpu_embed_beside_a_named_card_role_keeps_that_card_visible(self):
        """A one-card mask would hide the card vision names, so no mask is dealt."""
        spec = '{"embed": {"target": "cpu"}, "vision": {"devices": [1]}}'
        specs = fanout.shard_specs(cfg.model_copy(update={"placement": spec}), 2, devices=2)
        assert [s.visible_devices for s in specs] == [{}, {}]

    def test_a_cpu_embed_beside_an_auto_role_keeps_each_worker_on_one_card(self):
        spec = '{"embed": {"target": "cpu"}, "vision": {"target": "auto"}}'
        specs = fanout.shard_specs(cfg.model_copy(update={"placement": spec}), 2, devices=2)
        assert all(s.visible_devices for s in specs)

    def test_a_named_card_role_beside_an_auto_role_gets_no_mask(self):
        spec = (
            '{"embed": {"target": "cpu"}, "vision": {"devices": [1]}, "chat": {"target": "auto"}}'
        )
        specs = fanout.shard_specs(cfg.model_copy(update={"placement": spec}), 2, devices=2)
        assert [s.visible_devices for s in specs] == [{}, {}]

    @pytest.mark.parametrize("bad", ["{not json", '{"embed": {"target": "moon"}}'])
    def test_a_malformed_placement_is_refused_when_it_is_set(self, bad):
        """The config refuses it on assignment, so the fan-out planner never parses it."""
        from pydantic import ValidationError

        copy = cfg.model_copy()
        with pytest.raises(ValidationError, match="placement"):
            copy.placement = bad
        assert copy.placement == cfg.placement

    def test_the_engine_slot_is_keyed_by_card_not_by_worker(self):
        """Workers on one card share its fleet; a private slot each would double-book VRAM."""
        specs = fanout.shard_specs(cfg, processes=4, devices=2)
        assert [spec.device for spec in specs] == [0, 1, 0, 1]
        assert specs[0].engine_dir == specs[2].engine_dir
        assert specs[0].engine_dir != specs[1].engine_dir

    def test_the_cpu_pools_are_divided_by_the_worker_count(self, monkeypatch):
        """Each worker sizing its pools to the whole box is what put 4208 threads on it."""
        monkeypatch.setattr(fanout, "cpu_quota", lambda: 80)
        monkeypatch.setattr(fanout, "available_cpu_count", lambda: 160)
        specs = fanout.shard_specs(cfg, processes=8, devices=8)
        assert {spec.cpu_share for spec in specs} == {10}
        assert {spec.config.ingest_workers for spec in specs} == {20}

    def test_auto_extraction_threads_stay_auto_in_each_worker(self, monkeypatch):
        """A worker's auto resolves against its own LILBEE_CPU_QUOTA share."""
        monkeypatch.setattr(cfg, "extraction_threads", 0)
        specs = fanout.shard_specs(cfg, processes=8, devices=8)
        assert {spec.config.extraction_threads for spec in specs} == {0}

    def test_explicit_extraction_threads_are_divided(self, monkeypatch):
        monkeypatch.setattr(cfg, "extraction_threads", 40)
        specs = fanout.shard_specs(cfg, processes=8, devices=8)
        assert {spec.config.extraction_threads for spec in specs} == {5}

    def test_the_extraction_threads_share_never_falls_below_one(self, monkeypatch):
        monkeypatch.setattr(cfg, "extraction_threads", 2)
        specs = fanout.shard_specs(cfg, processes=8, devices=8)
        assert {spec.config.extraction_threads for spec in specs} == {1}

    def test_the_share_never_falls_below_one(self, monkeypatch):
        monkeypatch.setattr(fanout, "cpu_quota", lambda: 2)
        monkeypatch.setattr(fanout, "available_cpu_count", lambda: 4)
        specs = fanout.shard_specs(cfg, processes=8, devices=8)
        assert {spec.cpu_share for spec in specs} == {1}


class TestShardEnvironment:
    def test_a_worker_pins_its_card_engine_slot_and_cpu_share_without_the_environment(
        self, monkeypatch
    ):
        monkeypatch.setattr(fanout, "shard_process", ShardProcessState())
        redirected = []
        monkeypatch.setattr(fanout, "_redirect_output", redirected.append)
        before = dict(os.environ)
        spec = _spec(1, device=3)

        fanout._pin_shard(spec)

        assert fanout.shard_process.visible_devices["CUDA_VISIBLE_DEVICES"] == "3"
        assert fanout.shard_process.engine_dir == spec.engine_dir
        assert fanout.shard_process.cpu_quota == 4
        assert redirected == [spec.config.data_root / fanout.WORKER_LOG_NAME]
        assert dict(os.environ) == before

    def test_a_worker_logs_to_its_own_data_root(self, tmp_path):
        """N workers logging onto the parent's terminal is what the one bar replaces."""
        log = tmp_path / "shard" / fanout.WORKER_LOG_NAME
        saved = (os.dup(sys.stdout.fileno()), os.dup(sys.stderr.fileno()))
        try:
            fanout._redirect_output(log)
            os.write(sys.stdout.fileno(), b"from the worker\n")
        finally:
            os.dup2(saved[0], sys.stdout.fileno())
            os.dup2(saved[1], sys.stderr.fileno())
            os.close(saved[0])
            os.close(saved[1])
        assert "from the worker" in log.read_text()


def _progress(current, total, *, file="a", status=BatchStatus.INGESTED):
    return BatchProgressEvent(file=file, status=status, current=current, total=total)


class TestShardReporter:
    def test_counters_carry_the_shards_slice_and_its_running_count(self, monkeypatch):
        monkeypatch.setattr(fanout, "_REPORT_INTERVAL_S", 0.0)
        messages = queue_mod.Queue()
        reporter = fanout._ShardReporter(2, messages)
        reporter(EventType.BATCH_PROGRESS, _progress(1, 9))
        sent = messages.get_nowait()
        assert (sent.index, sent.done, sent.planned) == (2, 1, 9)
        assert sent.status is BatchStatus.INGESTED

    def test_a_failed_file_reports_as_failed(self, monkeypatch):
        monkeypatch.setattr(fanout, "_REPORT_INTERVAL_S", 0.0)
        messages = queue_mod.Queue()
        reporter = fanout._ShardReporter(0, messages)
        reporter(EventType.BATCH_PROGRESS, _progress(1, 9, status=BatchStatus.FAILED))
        assert messages.get_nowait().status is BatchStatus.FAILED

    def test_the_final_counters_are_sent_past_the_throttle(self):
        """Otherwise the one bar stops short of its total when the workers finish."""
        messages = queue_mod.Queue()
        reporter = fanout._ShardReporter(0, messages)
        for done in range(1, 6):
            reporter(EventType.BATCH_PROGRESS, _progress(done, 5))
        reporter.flush()
        last = [messages.get_nowait() for _ in range(messages.qsize())][-1]
        assert (last.done, last.planned) == (5, 5)

    def test_reports_are_throttled(self):
        """One message per file across a million-file shard would swamp the parent."""
        messages = queue_mod.Queue()
        reporter = fanout._ShardReporter(0, messages)
        for done in range(1, 51):
            reporter(EventType.BATCH_PROGRESS, _progress(done, 50))
        assert messages.qsize() == 1

    def test_per_file_events_do_not_set_the_total(self):
        """FILE_START carries the plan so far, which grows; the bar's total must not."""
        messages = queue_mod.Queue()
        reporter = fanout._ShardReporter(0, messages)
        reporter(EventType.FILE_START, FileStartEvent(file="a", total_files=3, current_file=1))
        reporter(EventType.FILE_DONE, FileDoneEvent(file="a", status="ok", chunks=1))
        reporter.flush()
        sent = messages.get_nowait()
        assert (sent.done, sent.planned) == (0, 0)

    def test_other_events_are_ignored(self):
        messages = queue_mod.Queue()
        reporter = fanout._ShardReporter(0, messages)
        reporter(
            EventType.SYNC_DONE, SyncDoneEvent(added=1, updated=0, removed=0, failed=0, skipped=0)
        )
        assert messages.empty()


class TestAggregate:
    def test_totals_sum_every_worker_and_reach_the_caller(self):
        events = []
        aggregate = fanout._Aggregate(lambda kind, data: events.append((kind, data)))
        first = aggregate.update(
            fanout.ShardProgress(
                kind="progress", index=0, done=3, planned=10, file="a", status=BatchStatus.INGESTED
            )
        )
        second = aggregate.update(
            fanout.ShardProgress(
                kind="progress", index=1, done=4, planned=12, file="b", status=BatchStatus.INGESTED
            )
        )
        assert (first, second) == ((3, 10), (7, 22))
        assert events[-1][0] is EventType.BATCH_PROGRESS
        assert (events[-1][1].current, events[-1][1].total) == (7, 22)

    def test_a_worker_s_later_report_replaces_its_earlier_one(self):
        aggregate = fanout._Aggregate(lambda kind, data: None)
        for done in (3, 8):
            total = aggregate.update(
                fanout.ShardProgress(
                    kind="progress",
                    index=0,
                    done=done,
                    planned=10,
                    file="a",
                    status=BatchStatus.INGESTED,
                )
            )
        assert total == (8, 10)


class _PipeMessages:
    """The put end of a process pipe, standing in for the shard queue."""

    def __init__(self, sender: Connection) -> None:
        self._sender = sender

    def put(self, message: object) -> None:
        self._sender.send(message)


class TestRunShard:
    def test_a_worker_syncs_its_own_slice_and_reports_the_result(self, monkeypatch):
        seen = {}

        async def fake_sync(**kwargs):
            seen.update(kwargs)
            return SyncResult(added=["a.txt"])

        monkeypatch.setattr("lilbee.data.ingest.pipeline.sync", fake_sync)
        monkeypatch.setattr(fanout, "_pin_shard", lambda spec: None)
        messages = queue_mod.Queue()
        spec = _spec(1)
        fanout.run_shard(
            spec,
            fanout.ShardOptions(parent_pid=os.getppid()),
            messages,
            threading.Event(),
        )
        verdict = [messages.get_nowait() for _ in range(messages.qsize())][-1]
        assert (verdict.index, verdict.error) == (1, None)
        assert verdict.result.added == ["a.txt"]
        assert seen["shard"] == spec.shard
        # The parent decides whether a rebuild drops the shared index; a worker never does.
        assert seen["force_rebuild"] is False
        assert seen["quiet"] is True

    @pytest.mark.parametrize("starts_on", ["elsewhere", "library", "own-folder"])
    @pytest.mark.parametrize("caller", [SettingCaller.AGENT, SettingCaller.HOST])
    def test_a_worker_has_the_rights_of_the_session(self, monkeypatch, tmp_path, caller, starts_on):
        """The folder of a worker is in the library, so its config.toml is the project's."""
        library = tmp_path / "project" / ".lilbee"
        session = cfg.model_copy(update={"data_root": library})
        persistent_settings.restrict_root(library, caller)
        specs = fanout.shard_specs(session, processes=2, devices=1)
        # The worker is a new process, so it starts without a record.
        monkeypatch.setattr(
            persistent_settings, "_root_callers", persistent_settings._RootCallers()
        )
        starts = {
            "elsewhere": tmp_path / "elsewhere",
            "library": library,
            "own-folder": specs[1].config.data_root,
        }
        monkeypatch.setattr(cfg, "data_root", starts[starts_on])
        seen = []

        async def fake_sync(**_kwargs):
            roots = (library, active_config().data_root)
            seen.extend(persistent_settings.root_caller(root) for root in roots)
            return SyncResult()

        monkeypatch.setattr("lilbee.data.ingest.pipeline.sync", fake_sync)
        monkeypatch.setattr(fanout, "_pin_shard", lambda spec: None)
        fanout.run_shard(
            specs[1],
            fanout.ShardOptions(parent_pid=os.getppid()),
            queue_mod.Queue(),
            threading.Event(),
        )
        assert seen == [caller, caller]

    @pytest.mark.parametrize("unknown", [0, 99])
    def test_a_worker_refuses_a_caller_that_it_does_not_know(self, monkeypatch, unknown):
        async def fake_sync(**_kwargs):
            return SyncResult()

        monkeypatch.setattr("lilbee.data.ingest.pipeline.sync", fake_sync)
        monkeypatch.setattr(fanout, "_pin_shard", lambda spec: None)
        with pytest.raises(ValueError, match="SettingCaller"):
            fanout.run_shard(
                dataclasses.replace(_spec(0), caller=unknown),
                fanout.ShardOptions(parent_pid=os.getppid()),
                queue_mod.Queue(),
                threading.Event(),
            )

    def test_a_worker_of_a_rebuild_syncs_its_slice_in_place(self, monkeypatch):
        seen = {}

        async def fake_sync(**kwargs):
            seen.update(kwargs)
            return SyncResult()

        monkeypatch.setattr("lilbee.data.ingest.pipeline.sync", fake_sync)
        monkeypatch.setattr(fanout, "_pin_shard", lambda spec: None)
        fanout.run_shard(
            _spec(0),
            fanout.ShardOptions(parent_pid=os.getppid(), rebuild=True),
            queue_mod.Queue(),
            threading.Event(),
        )
        assert seen["force_rebuild"] is True

    def test_a_worker_that_raises_reports_the_failure_instead_of_dying_silently(self, monkeypatch):
        async def fake_sync(**_kwargs):
            raise RuntimeError("no embedding model")

        monkeypatch.setattr("lilbee.data.ingest.pipeline.sync", fake_sync)
        monkeypatch.setattr(fanout, "_pin_shard", lambda spec: None)
        messages = queue_mod.Queue()
        fanout.run_shard(
            _spec(0), fanout.ShardOptions(parent_pid=os.getppid()), messages, threading.Event()
        )
        verdict = messages.get_nowait()
        assert verdict.result is None
        assert verdict.error == "RuntimeError: no embedding model"
        assert verdict.refusal is None

    @pytest.mark.parametrize(
        "refusal",
        [
            EmbedWarmError("nomic-ai/nomic-embed-text-v1.5#safetensors", 8064, 120.0),
            EmbedWindowError("m: The embedding model accepts 400 tokens per input."),
            LibraryUnlockableError("Cannot change the library: it is locked."),
        ],
        ids=["warm", "window", "library"],
    )
    def test_a_worker_that_refuses_reports_the_refusal_itself(self, monkeypatch, refusal):
        """The parent raises the same class, so the refusal must cross a worker's queue."""

        async def fake_sync(**_kwargs):
            raise refusal

        monkeypatch.setattr("lilbee.data.ingest.pipeline.sync", fake_sync)
        monkeypatch.setattr(fanout, "_pin_shard", lambda spec: None)
        # A process pipe pickles each message on send and unpickles it on recv, as the shard
        # queue does, and starts no resource tracker process.
        receiver, sender = Pipe(duplex=False)
        fanout.run_shard(
            _spec(0),
            fanout.ShardOptions(parent_pid=os.getppid()),
            _PipeMessages(sender),
            threading.Event(),
        )
        assert receiver.poll(_CANCEL_BOUND_S)
        verdict = receiver.recv()
        sender.close()
        receiver.close()
        assert verdict.result is None
        assert verdict.error == str(refusal)
        assert type(verdict.refusal) is type(refusal)
        assert str(verdict.refusal) == str(refusal)


_WARM_REFUSAL = EmbedWarmError("nomic-ai/nomic-embed-text-v1.5#safetensors", 8064, 120.0)


class TestRunWorkersRefusal:
    async def test_a_refusal_stops_the_other_workers_and_is_raised_once(
        self, fake_context, monkeypatch
    ):
        """The other workers would each refuse the same way; they are stopped instead."""

        def fake_shard(spec, options, messages, stop):
            if spec.shard.index == 0:
                messages.put(
                    fanout.ShardDone(
                        kind="done",
                        index=0,
                        result=None,
                        error=str(_WARM_REFUSAL),
                        refusal=_WARM_REFUSAL,
                    )
                )
            else:
                # A worker busy in its sync leaves on the TERM, not on the stop event.
                fake_context.processes[spec.shard.index].wait_terminated()

        monkeypatch.setattr(fanout, "run_shard", fake_shard)
        with pytest.raises(EmbedWarmError) as raised:
            await fanout.run_workers(
                [_spec(0), _spec(1)],
                options=fanout.ShardOptions(parent_pid=os.getpid()),
                quiet=True,
                on_progress=lambda kind, data: None,
                cancel=None,
            )
        assert raised.value is _WARM_REFUSAL
        assert fake_context.processes[1].terminated
        assert not any(worker.is_alive() for worker in fake_context.processes)

    def test_a_refusal_still_in_flight_after_every_worker_exited_is_raised(self, monkeypatch):
        monkeypatch.setattr(fanout, "_FINAL_DRAIN_S", 0.0)
        messages = queue_mod.Queue()
        messages.put(
            fanout.ShardDone(kind="done", index=0, result=None, error="x", refusal=_WARM_REFUSAL)
        )
        with pytest.raises(EmbedWarmError) as raised:
            fanout._final_verdicts([FakeProcess(lambda: None, (), "w0")], messages, {})
        assert raised.value is _WARM_REFUSAL

    def test_a_verdict_without_a_refusal_still_in_flight_is_returned(self, monkeypatch):
        monkeypatch.setattr(fanout, "_FINAL_DRAIN_S", 0.0)
        messages = queue_mod.Queue()
        verdict = fanout.ShardDone(kind="done", index=0, result=None, error=None, refusal=None)
        messages.put(verdict)
        late = fanout._final_verdicts([FakeProcess(lambda: None, (), "w0")], messages, {})
        assert late == {0: verdict}


class TestRunWorkers:
    async def test_every_worker_reports_and_progress_is_aggregated(self, fake_context, monkeypatch):
        def fake_shard(spec, options, messages, stop):
            index = spec.shard.index
            messages.put(
                fanout.ShardProgress(
                    kind="progress",
                    index=index,
                    done=2,
                    planned=5,
                    file=f"f{index}",
                    status=BatchStatus.INGESTED,
                )
            )
            messages.put(
                fanout.ShardDone(
                    kind="done",
                    index=index,
                    result=SyncResult(added=[f"f{index}.txt"]),
                    error=None,
                )
            )

        monkeypatch.setattr(fanout, "run_shard", fake_shard)
        events = []
        verdicts = await fanout.run_workers(
            [_spec(0), _spec(1)],
            options=fanout.ShardOptions(parent_pid=os.getpid()),
            quiet=True,
            on_progress=lambda kind, data: events.append((kind, data)),
            cancel=None,
        )
        assert [verdict.index for verdict in verdicts] == [0, 1]
        assert max(data.current for _, data in events) == 4

    @pytest.mark.parametrize("quiet", [True, False])
    async def test_the_bar_never_uses_rich_s_global_console(self, fake_context, monkeypatch, quiet):
        """Rich's global console fixes its terminal detection when first built; a bar skips it."""

        def _global_console():
            raise AssertionError("the fan-out bar asked for rich's global console")

        def fake_shard(spec, options, messages, stop):
            done = fanout.ShardDone(
                kind="done", index=spec.shard.index, result=SyncResult(), error=None
            )
            messages.put(done)

        monkeypatch.setattr(rich.progress, "get_console", _global_console)
        monkeypatch.setattr(fanout, "run_shard", fake_shard)
        verdicts = await fanout.run_workers(
            [_spec(0)],
            options=fanout.ShardOptions(parent_pid=os.getpid()),
            quiet=quiet,
            on_progress=lambda kind, data: None,
            cancel=None,
        )
        assert [verdict.error for verdict in verdicts] == [None]

    async def test_a_worker_that_dies_without_a_verdict_is_recorded_as_failed(
        self, fake_context, monkeypatch
    ):
        """A kernel-killed worker must not leave its slice silently absent from the merge."""

        def fake_shard(spec, options, messages, stop):
            if spec.shard.index == 0:
                messages.put(
                    fanout.ShardDone(kind="done", index=0, result=SyncResult(), error=None)
                )

        monkeypatch.setattr(fanout, "run_shard", fake_shard)
        verdicts = await fanout.run_workers(
            [_spec(0), _spec(1)],
            options=fanout.ShardOptions(parent_pid=os.getpid()),
            quiet=True,
            on_progress=lambda kind, data: None,
            cancel=None,
        )
        assert verdicts[0].error is None
        assert "before reporting" in verdicts[1].error

    @pytest.mark.parametrize("moment", ["before_the_start", "while_a_worker_is_silent"])
    async def test_a_cancel_ends_the_run_without_a_worker_message(
        self, fake_context, monkeypatch, moment
    ):
        """The parent reads the cancel on its own clock, so a silent worker does not hold it."""
        cancel = threading.Event()
        stops = []

        def silent_shard(spec, options, messages, stop):
            stops.append(stop)
            cancel.set()
            fake_context.processes[spec.shard.index].wait_terminated()

        monkeypatch.setattr(fanout, "run_shard", silent_shard)
        if moment == "before_the_start":
            cancel.set()
        run = fanout.run_workers(
            [_spec(0)],
            options=fanout.ShardOptions(parent_pid=os.getpid()),
            quiet=True,
            on_progress=lambda kind, data: None,
            cancel=cancel,
        )
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(run, timeout=_CANCEL_BOUND_S)
        (worker,) = fake_context.processes
        assert worker.terminated
        assert not worker.is_alive()
        assert [stop.is_set() for stop in stops] == [True]

    async def test_a_worker_still_running_after_its_verdict_is_stopped(
        self, fake_context, monkeypatch
    ):
        """A worker that reported and then hung must not outlive the sync that spawned it."""

        def fake_shard(spec, options, messages, stop):
            messages.put(
                fanout.ShardDone(kind="done", index=spec.shard.index, result=None, error="x")
            )
            # Hung after its verdict: it leaves on the TERM, not on the stop event.
            fake_context.processes[spec.shard.index].wait_terminated()

        monkeypatch.setattr(fanout, "run_shard", fake_shard)
        await fanout.run_workers(
            [_spec(0)],
            options=fanout.ShardOptions(parent_pid=os.getpid()),
            quiet=True,
            on_progress=lambda kind, data: None,
            cancel=None,
        )
        assert fake_context.processes[0].terminated

    async def test_a_worker_that_ignores_the_stop_is_killed(self, fake_context, monkeypatch):
        """A worker wedged in fleet teardown must not hold the sync open behind it."""
        monkeypatch.setattr(fanout, "_WORKER_EXIT_GRACE_S", 0.05)

        def fake_shard(spec, options, messages, stop):
            messages.put(
                fanout.ShardDone(kind="done", index=spec.shard.index, result=None, error="x")
            )
            fake_context.processes[0].killed.wait(5)

        monkeypatch.setattr(fanout, "run_shard", fake_shard)
        await fanout.run_workers(
            [_spec(0)],
            options=fanout.ShardOptions(parent_pid=os.getpid()),
            quiet=True,
            on_progress=lambda kind, data: None,
            cancel=None,
        )
        assert fake_context.processes[0].killed.is_set()

    def _deaf_workers(self, fake_context, monkeypatch):
        """Workers that report, then end only when they are killed."""

        def deaf_shard(spec, options, messages, stop):
            messages.put(
                fanout.ShardDone(kind="done", index=spec.shard.index, result=None, error="x")
            )
            fake_context.processes[spec.shard.index].killed.wait(_CANCEL_BOUND_S)

        monkeypatch.setattr(fanout, "run_shard", deaf_shard)
        return fanout.run_workers(
            [_spec(0), _spec(1)],
            options=fanout.ShardOptions(parent_pid=os.getpid()),
            quiet=True,
            on_progress=lambda kind, data: None,
            cancel=None,
        )

    async def test_workers_that_ignore_the_stop_share_one_grace(self, fake_context, monkeypatch):
        """Two workers that ignore the terminate are killed after one grace, not after two."""
        grace = 0.5
        monkeypatch.setattr(fanout, "_WORKER_EXIT_GRACE_S", grace)
        poll = grace / 50
        monkeypatch.setattr(fanout, "_EXIT_POLL_S", poll)
        clock = [0.0]  # only the sleeps of the fanout move it, so the load does not

        def sleep(seconds: float) -> None:
            clock[0] += seconds

        async def async_sleep(seconds: float) -> None:
            clock[0] += seconds
            await asyncio.sleep(0)

        stops = []
        real_stop = fanout._stop_workers

        async def timed_stop(workers, stop) -> None:
            start = clock[0]
            await real_stop(workers, stop)
            stops.append(clock[0] - start)

        monkeypatch.setattr(fanout, "_stop_workers", timed_stop)
        monkeypatch.setattr(
            fanout, "time", SimpleNamespace(monotonic=lambda: clock[0], sleep=sleep)
        )
        monkeypatch.setattr(
            fanout, "asyncio", SimpleNamespace(**{**vars(asyncio), "sleep": async_sleep})
        )
        run = self._deaf_workers(fake_context, monkeypatch)
        await asyncio.wait_for(run, timeout=_CANCEL_BOUND_S)
        assert [worker.killed.is_set() for worker in fake_context.processes] == [True, True]
        assert stops == [pytest.approx(grace, abs=2 * poll)]

    async def test_the_wait_for_the_workers_leaves_the_event_loop_free(
        self, fake_context, monkeypatch
    ):
        """Another coroutine runs between the terminate and the kill."""
        monkeypatch.setattr(fanout, "_WORKER_EXIT_GRACE_S", 0.5)
        run = asyncio.ensure_future(self._deaf_workers(fake_context, monkeypatch))
        await _until(lambda: len(fake_context.processes) == 2)
        await _until(lambda: all(worker.terminated for worker in fake_context.processes))
        seen_before_the_kill = [worker.killed.is_set() for worker in fake_context.processes]
        await asyncio.wait_for(run, timeout=_CANCEL_BOUND_S)
        assert seen_before_the_kill == [False, False]
        assert [worker.killed.is_set() for worker in fake_context.processes] == [True, True]

    async def test_a_worker_that_leaves_during_the_grace_is_not_killed(
        self, fake_context, monkeypatch, caplog
    ):
        """Only the worker that outlasts the grace is killed, and only it gets the warning."""
        monkeypatch.setattr(fanout, "_WORKER_EXIT_GRACE_S", 0.5)

        def shard(spec, options, messages, stop):
            messages.put(
                fanout.ShardDone(kind="done", index=spec.shard.index, result=None, error="x")
            )
            if spec.shard.index == 0:
                stop.wait(_CANCEL_BOUND_S)  # leaves on the stop, as a worker that obeys the TERM
            else:
                fake_context.processes[1].killed.wait(_CANCEL_BOUND_S)

        monkeypatch.setattr(fanout, "run_shard", shard)
        with caplog.at_level("WARNING", logger=fanout.log.name):
            await asyncio.wait_for(
                fanout.run_workers(
                    [_spec(0), _spec(1)],
                    options=fanout.ShardOptions(parent_pid=os.getpid()),
                    quiet=True,
                    on_progress=lambda kind, data: None,
                    cancel=None,
                ),
                timeout=_CANCEL_BOUND_S,
            )
        leaver, deaf = fake_context.processes
        assert (leaver.killed.is_set(), deaf.killed.is_set()) == (False, True)
        warned = [r.getMessage() for r in caplog.records if "did not exit" in r.getMessage()]
        assert warned == [f"Ingest worker {deaf.name} did not exit; killing it"]

    async def test_a_cancel_during_the_grace_kills_the_workers_at_once(
        self, fake_context, monkeypatch
    ):
        """The caller's cancel does not leave a worker behind, and does not wait out the grace."""
        monkeypatch.setattr(fanout, "_WORKER_EXIT_GRACE_S", 10 * _CANCEL_BOUND_S)
        run = asyncio.ensure_future(self._deaf_workers(fake_context, monkeypatch))
        await _until(lambda: len(fake_context.processes) == 2)
        await _until(lambda: all(worker.terminated for worker in fake_context.processes))
        run.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(run, timeout=_CANCEL_BOUND_S)
        assert [worker.killed.is_set() for worker in fake_context.processes] == [True, True]
        assert [worker.is_alive() for worker in fake_context.processes] == [False, False]

    async def test_a_live_worker_is_terminated_when_the_run_ends(self, fake_context, monkeypatch):
        def fake_shard(spec, options, messages, stop):
            messages.put(
                fanout.ShardDone(kind="done", index=spec.shard.index, result=None, error="boom")
            )

        monkeypatch.setattr(fanout, "run_shard", fake_shard)
        await fanout.run_workers(
            [_spec(0)],
            options=fanout.ShardOptions(parent_pid=os.getpid()),
            quiet=True,
            on_progress=lambda kind, data: None,
            cancel=None,
        )
        assert all(not worker.is_alive() for worker in fake_context.processes)


class TestAggregateResults:
    def test_the_one_result_unions_every_worker_s(self):
        verdicts = [
            fanout.ShardDone(
                kind="done",
                index=0,
                result=SyncResult(added=["a"], unchanged=2, truncated=1),
                error=None,
            ),
            fanout.ShardDone(
                kind="done",
                index=1,
                result=SyncResult(
                    updated=["b"],
                    failed=["c"],
                    removed=["d.gz"],
                    unchanged=3,
                    held_out=[SkippedSource(filename="d.pdf", reason="no text extracted")],
                ),
                error=None,
            ),
            fanout.ShardDone(kind="done", index=2, result=None, error="died"),
        ]
        result = fanout.aggregate_results(verdicts)
        assert (result.added, result.updated, result.failed) == (["a"], ["b"], ["c"])
        assert result.removed == ["d.gz"]
        assert (result.unchanged, result.truncated) == (5, 1)
        # Each worker owns one slice, so the held-out files of every slice have to
        # reach the one result or a shard's markers go unreported.
        assert [held.filename for held in result.held_out] == ["d.pdf"]

    def test_skipped_ocr_reports_from_every_worker_reach_the_one_result(self):
        off = OcrReport(backend=OcrBackendUsed.NONE)
        vision = OcrReport(backend=OcrBackendUsed.VISION, pages=2)
        verdicts = [
            fanout.ShardDone(
                kind="done",
                index=index,
                result=SyncResult(skipped=[name], skipped_ocr={name: report}),
                error=None,
            )
            for index, (name, report) in enumerate([("a.pdf", off), ("b.pdf", vision)])
        ]
        result = fanout.aggregate_results(verdicts)
        assert result.skipped == ["a.pdf", "b.pdf"]
        assert result.skipped_ocr == {"a.pdf": off, "b.pdf": vision}


class TestDrain:
    def test_draining_takes_everything_queued_and_stops(self):
        messages = queue_mod.Queue()
        for index in range(3):
            messages.put(fanout.ShardDone(kind="done", index=index, result=None, error="x"))
        assert len(fanout._drain(messages)) == 3
        assert fanout._drain(messages) == []


class _RecordingBar:
    """Stands in for the one bar of a fan-out and records how the supervisor drives it."""

    def __init__(self, **kwargs) -> None:
        self.bar_kwargs = kwargs
        self.tasks: list[tuple[tuple, dict]] = []
        self.updates: list[tuple[tuple, dict]] = []

    def __enter__(self) -> _RecordingBar:
        return self

    def __exit__(self, *_exc) -> None:
        return None

    def add_task(self, *args, **kwargs) -> int:
        self.tasks.append((args, kwargs))
        return 7

    def update(self, *args, **kwargs) -> None:
        self.updates.append((args, kwargs))


class _EndedWorker:
    """A worker that has already exited."""

    exitcode = 0

    def is_alive(self) -> bool:
        return False


def _report(index: int, done: int, planned: int) -> fanout.ShardProgress:
    return fanout.ShardProgress(
        kind="progress",
        index=index,
        done=done,
        planned=planned,
        file="a",
        status=BatchStatus.INGESTED,
    )


def _verdict(index: int) -> fanout.ShardDone:
    return fanout.ShardDone(kind="done", index=index, result=SyncResult(), error=None)


class TestSuperviseBar:
    async def _supervise(self, monkeypatch, messages, *, quiet: bool) -> _RecordingBar:
        bars: list[_RecordingBar] = []

        def make_bar(*_columns, **kwargs) -> _RecordingBar:
            bars.append(_RecordingBar(**kwargs))
            return bars[-1]

        monkeypatch.setattr(fanout, "live_progress", make_bar)
        queued = queue_mod.Queue()
        for message in messages:
            queued.put(message)
        await fanout._supervise(
            [_EndedWorker(), _EndedWorker()],
            queued,
            quiet=quiet,
            on_progress=lambda kind, data: None,
            cancel=None,
        )
        (bar,) = bars
        return bar

    @pytest.mark.parametrize("quiet", [True, False])
    async def test_the_bar_is_disabled_exactly_when_the_caller_wants_no_output(
        self, monkeypatch, quiet
    ):
        bar = await self._supervise(monkeypatch, [_verdict(0), _verdict(1)], quiet=quiet)
        assert bar.bar_kwargs["disable"] is quiet

    async def test_the_bar_names_the_run_and_starts_without_a_total(self, monkeypatch):
        bar = await self._supervise(monkeypatch, [_verdict(0), _verdict(1)], quiet=True)
        assert bar.tasks == [(("Ingesting on 2 workers",), {"total": None})]

    async def test_every_report_sets_the_done_count_and_the_planned_total(self, monkeypatch):
        messages = [_report(0, 2, 5), _report(1, 1, 4), _verdict(0), _verdict(1)]
        bar = await self._supervise(monkeypatch, messages, quiet=True)
        assert bar.updates == [
            ((7,), {"completed": 2, "total": 5}),
            ((7,), {"completed": 3, "total": 9}),
        ]

    async def test_a_report_with_nothing_planned_leaves_the_total_open(self, monkeypatch):
        bar = await self._supervise(
            monkeypatch, [_report(0, 0, 0), _verdict(0), _verdict(1)], quiet=True
        )
        assert bar.updates == [((7,), {"completed": 0, "total": None})]


class TestSilentDeath:
    async def test_a_worker_that_dies_without_a_verdict_gets_a_done_verdict_of_its_own(
        self, fake_context, monkeypatch
    ):
        def fake_shard(spec, options, messages, stop):
            if spec.shard.index == 0:
                messages.put(_verdict(0))

        monkeypatch.setattr(fanout, "run_shard", fake_shard)
        verdicts = await fanout.run_workers(
            [_spec(0), _spec(1)],
            options=fanout.ShardOptions(parent_pid=os.getpid()),
            quiet=True,
            on_progress=lambda kind, data: None,
            cancel=None,
        )
        dead = verdicts[1]
        assert (dead.kind, dead.index, dead.result) == ("done", 1, None)
        assert dead.error == "worker exited with code 0 before reporting"


class TestRunShardPins:
    """What a worker hands to its pin, its services, its sync and its parent."""

    @staticmethod
    def _run(monkeypatch, fake_sync, *, stop=None, build=None, pins=None, retry_skipped=False):
        monkeypatch.setattr("lilbee.data.ingest.pipeline.sync", fake_sync)
        monkeypatch.setattr(fanout, "_pin_shard", (pins if pins is not None else []).append)
        if build is not None:
            monkeypatch.setattr("lilbee.app.services.build_services", build)
        messages = queue_mod.Queue()
        spec = _spec(1)
        fanout.run_shard(
            spec,
            fanout.ShardOptions(parent_pid=os.getppid(), retry_skipped=retry_skipped),
            messages,
            stop if stop is not None else threading.Event(),
        )
        return spec, [messages.get_nowait() for _ in range(messages.qsize())]

    def test_a_worker_pins_itself_to_its_own_spec(self, monkeypatch):
        async def fake_sync(**_kwargs):
            return SyncResult()

        pins: list[fanout.ShardSpec] = []
        spec, _ = self._run(monkeypatch, fake_sync, pins=pins)
        assert pins == [spec]

    def test_a_worker_runs_its_sync_on_services_built_from_its_own_config(self, monkeypatch):
        container = object()
        built = []
        seen = []

        def build(config):
            built.append(config)
            return container

        async def fake_sync(**_kwargs):
            seen.append(get_services())
            return SyncResult()

        spec, _ = self._run(monkeypatch, fake_sync, build=build)
        assert built == [spec.config]
        assert seen == [container]

    def test_a_worker_stops_its_sync_with_the_stop_event_of_the_parent(self, monkeypatch):
        seen = {}

        async def fake_sync(**kwargs):
            seen.update(kwargs)
            return SyncResult()

        stop = threading.Event()
        self._run(monkeypatch, fake_sync, stop=stop)
        assert seen["cancel"] is stop

    def test_a_worker_is_told_to_retry_when_the_run_retries_skipped(self, monkeypatch):
        seen = {}

        async def fake_sync(**kwargs):
            seen.update(kwargs)
            return SyncResult()

        self._run(monkeypatch, fake_sync, retry_skipped=True)
        assert seen["retry_skipped"] is True

    def test_a_worker_reports_its_counters_under_its_own_index(self, monkeypatch):
        monkeypatch.setattr(fanout, "_REPORT_INTERVAL_S", 0.0)

        async def fake_sync(**kwargs):
            kwargs["on_progress"](EventType.BATCH_PROGRESS, _progress(3, 8, file="doc.txt"))
            return SyncResult()

        _, sent = self._run(monkeypatch, fake_sync)
        progress = [m for m in sent if m.kind == "progress"]
        assert [(m.index, m.done, m.planned, m.file) for m in progress] == [
            (1, 3, 8, "doc.txt"),
            (1, 3, 8, ""),
        ]

    @pytest.mark.parametrize("outcome", ["finished", "refused", "failed"])
    def test_every_verdict_of_a_worker_is_a_done_message_under_its_own_index(
        self, monkeypatch, outcome
    ):
        async def fake_sync(**_kwargs):
            if outcome == "refused":
                raise LibraryUnlockableError("Cannot change the library: it is locked.")
            if outcome == "failed":
                raise RuntimeError("boom")
            return SyncResult()

        _, sent = self._run(monkeypatch, fake_sync)
        verdict = sent[-1]
        assert isinstance(verdict, fanout.ShardDone)
        assert (verdict.kind, verdict.index) == ("done", 1)


class TestPartlyReadFanOut:
    def test_partly_read_files_and_reasons_from_every_worker_reach_the_one_result(self):
        from lilbee.data.store import FailedPage
        from lilbee.data.types import PartialFile

        verdicts = [
            fanout.ShardDone(
                kind="done",
                index=0,
                result=SyncResult(
                    added=["a.pdf"],
                    partial=[PartialFile("a.pdf", [FailedPage.ocr(3, recovered=False)])],
                    failed=["x.pdf"],
                    reasons={"x.pdf": "the file is encrypted"},
                ),
                error=None,
            ),
            fanout.ShardDone(
                kind="done",
                index=1,
                result=SyncResult(
                    updated=["b.pdf"],
                    partial=[PartialFile("b.pdf", [FailedPage.ocr(1, recovered=False)])],
                    skipped=["y.pdf"],
                    reasons={"y.pdf": "no text extracted (0 chunks)"},
                ),
                error=None,
            ),
        ]

        result = fanout.aggregate_results(verdicts)

        assert [partial.name for partial in result.partial] == ["a.pdf", "b.pdf"]
        assert result.reasons == {
            "x.pdf": "the file is encrypted",
            "y.pdf": "no text extracted (0 chunks)",
        }

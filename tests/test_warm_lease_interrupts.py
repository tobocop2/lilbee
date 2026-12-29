"""An interrupt anywhere in a warm leaves no claim held and no report starting with no owner."""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable, Iterator
from types import SimpleNamespace

import pytest

from lilbee.core.client_text import full_text
from lilbee.core.config import cfg
from lilbee.providers.fleet import provider as provider_module
from lilbee.providers.fleet.groups import SwapGroup
from lilbee.providers.fleet.provider import FleetProvider
from lilbee.providers.roles import WorkerRole
from lilbee.providers.warm_progress import ACTIVE_WARM_PHASES, WarmPhase


class _Swap:
    """A swap whose chat role is cold until a test adds it to ``ready``."""

    def __init__(self) -> None:
        self.ready: set[WorkerRole] = set()

    def role_ready(self, role: WorkerRole) -> bool:
        return role in self.ready

    def record_ready(self) -> None:
        pass

    def claim_loaded(self, ids: list[str]) -> Callable[[], None]:
        return lambda: None


@pytest.fixture
def provider(monkeypatch: pytest.MonkeyPatch) -> Iterator[FleetProvider]:
    """A provider whose chat role is cold: one replica, a swap that reports nothing ready."""
    monkeypatch.setattr(cfg, "chat_model", "owner/chat-GGUF/chat.Q4_K_M.gguf")
    p = FleetProvider()
    p._role_group = {WorkerRole.CHAT: SwapGroup.CHAT}
    p._swaps = {SwapGroup.CHAT: _Swap()}  # type: ignore[dict-item]
    p._clients = {WorkerRole.CHAT: [SimpleNamespace(model_id="chat-0")]}  # type: ignore[list-item]
    monkeypatch.setattr(p, "_prewarm_chat_weights", lambda: None)
    monkeypatch.setattr(p, "_warm_role_clients", lambda role, clients: True)
    yield p


def _phase(p: FleetProvider) -> WarmPhase | None:
    snapshot = p.warm_progress()
    return None if snapshot is None else snapshot.phase


def _owns_a_fresh_warm(p: FleetProvider) -> bool:
    """True when a new request that finds the chat role cold owns the warm and ends it ready."""
    with p._lazy_warm_scope():
        assert _phase(p) is WarmPhase.STARTING
        p._load_answered(WorkerRole.CHAT, cfg.chat_model)  # as the real client reports it
    return _phase(p) is WarmPhase.READY


def _assert_no_warm_left(p: FleetProvider) -> None:
    assert _phase(p) not in ACTIVE_WARM_PHASES, "the report is active with no runner"
    assert not p.warm_pending(), "the warm-up thread is still counted"
    assert _owns_a_fresh_warm(p), "the next request skips its warm"


def _interrupt(*_args: object, **_kwargs: object) -> None:
    raise KeyboardInterrupt


# An interrupt in the settle step chains to the request's error, and that chain keeps the
# scope's frame alive until the garbage collector runs. The scope releases its lease in a
# `finally`, so the report must not depend on when the frame dies.
_CHAT_FAILS = "the chat failed"
_TRACKER_CALLS = {"claim", "ready", "fail"}
# Each call the lazy scope makes on its way out, as (call, the request's own failure, which
# call of that name is interrupted). The role check runs at the start and, on a failure, again
# at the end, so its second call is the one in the settle step.
_LAZY_POINTS = [
    ("claim", None, 1),
    ("ready", None, 1),
    ("_settle_lazy_warm", None, 1),
    ("_read_reports", None, 1),
    ("claim", _CHAT_FAILS, 1),
    ("role_ready", _CHAT_FAILS, 2),
    ("fail", _CHAT_FAILS, 1),
    ("_settle_lazy_warm", _CHAT_FAILS, 1),
]


class TestTheLazyScope:
    @pytest.mark.parametrize(("name", "failure", "nth"), _LAZY_POINTS)
    def test_an_interrupt_at_each_call_leaves_no_warm_held(
        self,
        provider: FleetProvider,
        monkeypatch: pytest.MonkeyPatch,
        name: str,
        failure: str | None,
        nth: int,
    ) -> None:
        target = provider._warm_tracker if name in _TRACKER_CALLS else provider
        real = getattr(target, name)
        calls: list[str] = []

        def _interrupt_the_nth_call(*args: object, **kwargs: object) -> object:
            calls.append(name)
            if len(calls) == nth:
                raise KeyboardInterrupt
            return real(*args, **kwargs)

        with monkeypatch.context() as patched, pytest.raises(KeyboardInterrupt):
            patched.setattr(target, name, _interrupt_the_nth_call)
            with provider._lazy_warm_scope():
                if failure is not None:
                    raise RuntimeError(failure)
        assert len(calls) >= nth, f"{name} ran {len(calls)} times, so no interrupt was injected"
        assert _phase(provider) not in ACTIVE_WARM_PHASES
        assert _owns_a_fresh_warm(provider)

    def test_an_interrupt_right_after_the_claim_with_the_error_kept_leaves_no_warm_held(
        self, provider: FleetProvider, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The error's traceback keeps the scope's frame, so only a release ends the warm."""

        class _InterruptedVar:
            def set(self, _value: object) -> None:
                raise KeyboardInterrupt

        with monkeypatch.context() as patched:
            patched.setattr(provider_module, "_answered_replicas", _InterruptedVar())
            with pytest.raises(KeyboardInterrupt) as kept, provider._lazy_warm_scope():
                pytest.fail("the scope ran its body after the interrupt")
        assert kept.value.__traceback__ is not None
        assert _phase(provider) not in ACTIVE_WARM_PHASES
        assert _owns_a_fresh_warm(provider)

    @pytest.mark.parametrize("ending", [KeyboardInterrupt, SystemExit, GeneratorExit])
    def test_an_interrupt_in_the_body_leaves_no_warm_held(
        self, provider: FleetProvider, ending: type[BaseException]
    ) -> None:
        with pytest.raises(ending), provider._lazy_warm_scope():
            raise ending()
        assert _phase(provider) is None
        _assert_no_warm_left(provider)

    def test_a_request_that_shares_a_running_warm_leaves_the_owner_alone(
        self, provider: FleetProvider
    ) -> None:
        with provider._lazy_warm_scope():
            with pytest.raises(KeyboardInterrupt), provider._lazy_warm_scope():
                raise KeyboardInterrupt
            assert _phase(provider) is WarmPhase.STARTING
            assert not _owns_a_fresh_warm(provider)
        assert _phase(provider) is WarmPhase.READY

    def test_the_report_is_active_while_the_owner_runs_and_gone_once_it_unwinds(
        self, provider: FleetProvider
    ) -> None:
        with pytest.raises(KeyboardInterrupt), provider._lazy_warm_scope():
            assert _phase(provider) is WarmPhase.STARTING
            raise KeyboardInterrupt
        assert _phase(provider) is None


class TestTheChatWarm:
    def test_the_report_is_active_while_the_chat_warm_runs(
        self, provider: FleetProvider, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        seen: list[WarmPhase | None] = []

        def _look(role: WorkerRole, clients: list[object]) -> bool:
            seen.append(_phase(provider))
            return True

        monkeypatch.setattr(provider, "_warm_role_clients", _look)
        assert provider._warm_chat_role([provider._clients[WorkerRole.CHAT][0]])  # type: ignore[list-item]
        assert seen == [WarmPhase.LOADING_ENGINE]
        assert _phase(provider) is WarmPhase.READY

    def test_an_interrupt_in_the_load_ends_the_report_in_error(
        self, provider: FleetProvider, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(provider, "_warm_role_clients", _interrupt)
        with pytest.raises(KeyboardInterrupt) as kept:
            provider._warm_chat_role([])
        assert kept.value.__traceback__ is not None  # the kept error holds the warm's frame
        assert _phase(provider) is WarmPhase.ERROR
        _assert_no_warm_left(provider)

    @pytest.mark.parametrize("name", ["loading_engine", "fail", "ready"])
    def test_an_interrupt_in_a_tracker_write_leaves_no_report_active(
        self, provider: FleetProvider, monkeypatch: pytest.MonkeyPatch, name: str
    ) -> None:
        with monkeypatch.context() as patched, pytest.raises(KeyboardInterrupt) as kept:
            patched.setattr(provider._warm_tracker, name, _interrupt)
            if name == "fail":
                patched.setattr(provider, "_warm_role_clients", lambda role, clients: False)
            provider._warm_chat_role([])
        assert kept.value.__traceback__ is not None  # the kept error holds the warm's frame
        _assert_no_warm_left(provider)


def _interrupt_after_the_stamp(provider: FleetProvider, monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the tracker's lock interrupt once, as it exits the critical section of a stamp.

    This is the point where the stamp is done, the lock is free and the call has not returned.
    """
    tracker = provider._warm_tracker
    real_lock = tracker._lock
    real_stamp = tracker._stamp
    stamps: list[bool] = []
    fired: list[bool] = []

    class _Lock:
        def __enter__(self) -> None:
            real_lock.acquire()

        def __exit__(self, *_exc: object) -> None:
            real_lock.release()
            if stamps and not fired:
                fired.append(True)
                raise KeyboardInterrupt

    def _stamp(*args: object) -> None:
        real_stamp(*args)  # type: ignore[arg-type]
        stamps.append(True)

    monkeypatch.setattr(tracker, "_lock", _Lock())
    monkeypatch.setattr(tracker, "_stamp", _stamp)


class TestAnInterruptAfterTheStamp:
    """The error is kept, so its traceback holds every frame that ran the stamp."""

    def test_the_chat_warm_leaves_no_report_active(
        self, provider: FleetProvider, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _interrupt_after_the_stamp(provider, monkeypatch)
        with pytest.raises(KeyboardInterrupt) as kept:
            provider._warm_chat_role([])
        assert kept.value.__traceback__ is not None
        _assert_no_warm_left(provider)

    def test_the_warm_up_thread_body_leaves_no_report_active(
        self, provider: FleetProvider, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _interrupt_after_the_stamp(provider, monkeypatch)
        with pytest.raises(KeyboardInterrupt) as kept:
            provider._warm_up_blocking()
        assert kept.value.__traceback__ is not None
        _assert_no_warm_left(provider)

    def test_the_lazy_scope_claim_leaves_the_next_request_the_warm(
        self, provider: FleetProvider, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _interrupt_after_the_stamp(provider, monkeypatch)
        with pytest.raises(KeyboardInterrupt) as kept, provider._lazy_warm_scope():
            pytest.fail("the scope ran its body after the interrupt")
        assert kept.value.__traceback__ is not None
        _assert_no_warm_left(provider)


def _run_the_warm_thread(
    provider: FleetProvider, monkeypatch: pytest.MonkeyPatch
) -> list[threading.ExceptHookArgs]:
    """Run the eager warm-up thread to its end; return what it died of, so the caller keeps it."""
    died: list[threading.ExceptHookArgs] = []
    monkeypatch.setattr(threading, "excepthook", died.append)
    provider.warm_up_pool()
    thread = provider._warm_thread
    assert thread is not None, "warm_up_pool started no thread"
    thread.join(10)
    assert not thread.is_alive()
    return died


@pytest.mark.fleet_warm_up
class TestTheWarmUpThread:
    def test_a_warm_that_runs_to_the_end_leaves_a_ready_report_and_no_claim(
        self, provider: FleetProvider, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(provider, "_ensure_fleet", lambda *a, **k: None)
        monkeypatch.setattr(
            provider,
            "_preload_roles",
            lambda *a, **k: provider._warm_chat_role([provider._clients[WorkerRole.CHAT][0]]),  # type: ignore[list-item]
        )
        _run_the_warm_thread(provider, monkeypatch)
        assert _phase(provider) is WarmPhase.READY
        assert not provider.warm_pending()

    def test_a_fleet_start_that_fails_leaves_an_error_report_and_no_claim(
        self,
        provider: FleetProvider,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        def _fails(*_args: object, **_kwargs: object) -> None:
            raise RuntimeError("no engine")

        caplog.set_level(logging.DEBUG)  # the log record keeps the failure's traceback
        monkeypatch.setattr(provider, "_ensure_fleet", _fails)
        _run_the_warm_thread(provider, monkeypatch)
        assert any(record.exc_info for record in caplog.records)
        snapshot = provider.warm_progress()
        assert snapshot is not None
        assert snapshot.phase is WarmPhase.ERROR
        assert full_text(snapshot.error) == "no engine"
        assert not provider.warm_pending()

    def test_an_interrupt_in_the_fleet_start_leaves_no_claim_and_no_active_report(
        self, provider: FleetProvider, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        with monkeypatch.context() as patched:
            patched.setattr(provider, "_ensure_fleet", _interrupt)
            died = _run_the_warm_thread(provider, patched)
        assert len(died) == 1  # the interrupt's traceback holds the warm-up frame
        _assert_no_warm_left(provider)

    def test_an_interrupt_in_the_preload_leaves_no_claim_and_no_active_report(
        self, provider: FleetProvider, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        with monkeypatch.context() as patched:
            patched.setattr(provider, "_ensure_fleet", lambda *a, **k: None)
            patched.setattr(provider, "_preload_roles", _interrupt)
            died = _run_the_warm_thread(provider, patched)
        assert len(died) == 1  # the interrupt's traceback holds the warm-up frame
        _assert_no_warm_left(provider)

    def test_a_second_warm_up_call_while_the_thread_lives_starts_no_second_thread(
        self, provider: FleetProvider, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        release = threading.Event()
        monkeypatch.setattr(provider, "_ensure_fleet", lambda *a, **k: release.wait(10))
        monkeypatch.setattr(provider, "_preload_roles", lambda *a, **k: None)
        provider.warm_up_pool()
        first = provider._warm_thread
        assert provider.warm_pending()
        provider.warm_up_pool()
        assert provider._warm_thread is first
        release.set()
        assert first is not None
        first.join(10)
        assert not provider.warm_pending()

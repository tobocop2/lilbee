"""The process sleep hold: counting, the IOKit call shape and backend choice."""

from __future__ import annotations

import ctypes
import logging
import threading
from collections.abc import Callable
from typing import Any

import pytest

from lilbee.runtime import sleep_hold
from lilbee.runtime.sleep_hold import (
    AssertionKind,
    IokitBackend,
    NullBackend,
    SleepHold,
)


class FakePower:
    """Records every create and release; hands out ids 1, 2, 3 ..."""

    def __init__(self, refuse: set[AssertionKind] | None = None) -> None:
        self.calls: list[tuple[str, Any]] = []
        self.refuse = refuse or set()
        self._next = 1
        self._lock = threading.Lock()

    def create(self, kind: AssertionKind) -> int | None:
        with self._lock:
            self.calls.append(("create", kind))
            if kind in self.refuse:
                return None
            handle = self._next
            self._next += 1
            return handle

    def release(self, handle: int) -> None:
        with self._lock:
            self.calls.append(("release", handle))


def test_first_acquire_takes_both_assertions_and_later_ones_take_none() -> None:
    power = FakePower()
    hold = SleepHold(power)
    hold.acquire()
    hold.acquire()
    assert power.calls == [("create", AssertionKind.SYSTEM), ("create", AssertionKind.IDLE)]


def test_only_the_last_release_drops_the_assertions() -> None:
    power = FakePower()
    hold = SleepHold(power)
    hold.acquire()
    hold.acquire()
    hold.release()
    assert [call for call in power.calls if call[0] == "release"] == []
    hold.release()
    released = [call for call in power.calls if call[0] == "release"]
    assert released == [("release", 1), ("release", 2)]


def test_release_with_no_holder_names_the_problem() -> None:
    with pytest.raises(ValueError, match="no one holds"):
        SleepHold(FakePower()).release()


def test_held_releases_when_the_block_raises() -> None:
    power = FakePower()
    hold = SleepHold(power)
    with pytest.raises(RuntimeError, match="boom"), hold.held():
        raise RuntimeError("boom")
    assert [call[0] for call in power.calls] == ["create", "create", "release", "release"]


def test_a_refused_assertion_drops_the_one_taken_and_logs_once(
    caplog: pytest.LogCaptureFixture,
) -> None:
    power = FakePower(refuse={AssertionKind.IDLE})
    hold = SleepHold(power)
    with caplog.at_level(logging.WARNING, logger="lilbee.runtime.sleep_hold"):
        hold.acquire()
        hold.release()
        hold.acquire()
        hold.release()
    assert power.calls == [
        ("create", AssertionKind.SYSTEM),
        ("create", AssertionKind.IDLE),
        ("release", 1),
        ("create", AssertionKind.SYSTEM),
        ("create", AssertionKind.IDLE),
        ("release", 2),
    ]
    warnings = [r for r in caplog.records if "Cannot hold the Mac awake" in r.getMessage()]
    assert len(warnings) == 1
    assert "PreventUserIdleSystemSleep" in warnings[0].getMessage()


def test_threads_leave_the_count_at_zero_and_creates_match_releases() -> None:
    power = FakePower()
    hold = SleepHold(power)

    def work() -> None:
        for _ in range(200):
            hold.acquire()
            hold.release()

    threads = [threading.Thread(target=work) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    creates = sum(1 for call in power.calls if call[0] == "create")
    releases = sum(1 for call in power.calls if call[0] == "release")
    assert creates == releases > 0
    with pytest.raises(ValueError, match="no one holds"):
        hold.release()


class CFunc:
    """A callable that, like a ctypes function, accepts argtypes and restype."""

    def __init__(self, body: Callable[..., Any]) -> None:
        self.body = body
        self.argtypes: list[Any] | None = None
        self.restype: Any = None

    def __call__(self, *args: Any) -> Any:
        return self.body(*args)


class FakeCf:
    """Stand-in for CoreFoundation: records strings made and released."""

    def __init__(self) -> None:
        self.made: list[bytes] = []
        self.encodings: list[int] = []
        self.freed: list[int] = []
        self.CFStringCreateWithCString = CFunc(self._make)
        self.CFRelease = CFunc(self._free)

    def _make(self, alloc: object, text: bytes, encoding: int) -> int:
        self.made.append(text)
        self.encodings.append(encoding)
        return len(self.made)

    def _free(self, ref: int) -> None:
        self.freed.append(ref)


class FakeIokit:
    """Stand-in for IOKit: records the arguments and answers with a chosen return code."""

    def __init__(self, rc: int = 0) -> None:
        self.rc = rc
        self.created: list[tuple[int, int, int]] = []
        self.dropped: list[int] = []
        self.IOPMAssertionCreateWithName = CFunc(self._create)
        self.IOPMAssertionRelease = CFunc(self._drop)

    def _create(self, kind_ref: int, level: int, name_ref: int, out: Any) -> int:
        self.created.append((kind_ref, level, name_ref))
        out._obj.value = 41
        return self.rc

    def _drop(self, handle: int) -> int:
        self.dropped.append(handle)
        return 0


def test_iokit_backend_passes_the_kind_name_and_level_and_frees_its_strings() -> None:
    iokit, cf = FakeIokit(), FakeCf()
    backend = IokitBackend(iokit, cf)
    assert backend.create(AssertionKind.SYSTEM) == 41
    assert backend.create(AssertionKind.IDLE) == 41
    assert cf.made == [
        b"PreventSystemSleep",
        b"lilbee: model load or generation",
        b"PreventUserIdleSystemSleep",
        b"lilbee: model load or generation",
    ]
    assert [level for _kind, level, _name in iokit.created] == [255, 255]
    assert sorted(cf.freed) == [1, 2, 3, 4]


def test_iokit_backend_declares_the_c_signatures() -> None:
    iokit, cf = FakeIokit(), FakeCf()
    IokitBackend(iokit, cf)
    assert iokit.IOPMAssertionCreateWithName.argtypes == [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint32),
    ]
    assert iokit.IOPMAssertionCreateWithName.restype is ctypes.c_int32
    assert iokit.IOPMAssertionRelease.argtypes == [ctypes.c_uint32]
    assert cf.CFStringCreateWithCString.restype is ctypes.c_void_p
    assert cf.CFStringCreateWithCString.argtypes == [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_uint32,
    ]
    assert cf.CFRelease.argtypes == [ctypes.c_void_p]


def test_iokit_backend_maps_a_failure_code_to_none_and_still_frees_strings() -> None:
    iokit, cf = FakeIokit(rc=-536870212), FakeCf()
    assert IokitBackend(iokit, cf).create(AssertionKind.SYSTEM) is None
    assert len(cf.freed) == 2


def test_iokit_backend_releases_the_handle_it_was_given() -> None:
    iokit = FakeIokit()
    IokitBackend(iokit, FakeCf()).release(41)
    assert iokit.dropped == [41]


def test_null_backend_hands_out_a_handle_and_releases_quietly() -> None:
    backend = NullBackend()
    assert backend.create(AssertionKind.SYSTEM) == 0
    assert backend.release(0) is None


@pytest.mark.parametrize("platform", ["linux", "win32"])
def test_other_platforms_load_no_library(monkeypatch: pytest.MonkeyPatch, platform: str) -> None:
    monkeypatch.setattr(sleep_hold.sys, "platform", platform)

    def loader() -> tuple[Any, Any] | None:
        raise AssertionError("loaded a macOS library off macOS")

    assert isinstance(sleep_hold.default_backend(loader), NullBackend)


def test_macos_with_libraries_that_fail_to_load_logs_and_does_nothing(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(sleep_hold.sys, "platform", "darwin")
    with caplog.at_level(logging.WARNING, logger="lilbee.runtime.sleep_hold"):
        backend = sleep_hold.default_backend(lambda: None)
    assert isinstance(backend, NullBackend)
    assert "Cannot load the macOS power libraries" in caplog.text


def test_macos_with_libraries_gets_the_iokit_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sleep_hold.sys, "platform", "darwin")
    backend = sleep_hold.default_backend(lambda: (FakeIokit(), FakeCf()))
    assert isinstance(backend, IokitBackend)


def test_the_loader_reports_a_missing_library_as_none(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(path: str) -> Any:
        raise OSError(path)

    monkeypatch.setattr(sleep_hold.ctypes, "CDLL", refuse)
    assert sleep_hold._load_macos_libraries() is None


def test_the_loader_opens_the_two_system_frameworks_by_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    opened: list[str | None] = []

    def fake_cdll(path: str | None) -> str:
        opened.append(path)
        return f"lib:{path}"

    monkeypatch.setattr(sleep_hold.ctypes, "CDLL", fake_cdll)
    assert sleep_hold._load_macos_libraries() == (
        "lib:/System/Library/Frameworks/IOKit.framework/IOKit",
        "lib:/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation",
    )
    assert opened == [
        "/System/Library/Frameworks/IOKit.framework/IOKit",
        "/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation",
    ]


def test_iokit_backend_hands_the_kind_and_the_name_to_the_create_call_in_order() -> None:
    iokit, cf = FakeIokit(), FakeCf()
    IokitBackend(iokit, cf).create(AssertionKind.IDLE)
    ((kind_ref, _level, name_ref),) = iokit.created
    assert cf.made[kind_ref - 1] == b"PreventUserIdleSystemSleep"
    assert cf.made[name_ref - 1] == b"lilbee: model load or generation"


def test_iokit_backend_makes_its_strings_as_utf8() -> None:
    cf = FakeCf()
    IokitBackend(FakeIokit(), cf).create(AssertionKind.SYSTEM)
    assert cf.encodings == [0x08000100, 0x08000100]


def test_a_create_that_raises_is_a_refusal_and_the_hold_stays_balanced(
    caplog: pytest.LogCaptureFixture,
) -> None:
    class Raising(FakePower):
        def create(self, kind: AssertionKind) -> int | None:
            if kind is AssertionKind.IDLE:
                raise ctypes.ArgumentError("bad argument")
            return super().create(kind)

    power = Raising()
    hold = SleepHold(power)
    with caplog.at_level(logging.WARNING, logger="lilbee.runtime.sleep_hold"):
        hold.acquire()
    assert power.calls == [("create", AssertionKind.SYSTEM), ("release", 1)]
    assert "Cannot hold the Mac awake" in caplog.text
    hold.release()
    with pytest.raises(ValueError, match="no one holds"):
        hold.release()


def test_a_take_that_is_interrupted_leaves_the_count_where_it_was() -> None:
    class Interrupted(FakePower):
        def create(self, kind: AssertionKind) -> int | None:
            raise KeyboardInterrupt

    hold = SleepHold(Interrupted())
    with pytest.raises(KeyboardInterrupt):
        hold.acquire()
    with pytest.raises(ValueError, match="no one holds"):
        hold.release()

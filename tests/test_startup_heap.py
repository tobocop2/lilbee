"""Full collections wait while the app builds, and the normal setting returns after (#1790)."""

from __future__ import annotations

import gc
import threading
from unittest import mock

import pytest

from lilbee.cli.tui.screens import startup_gate
from lilbee.cli.tui.screens.startup_gate import StartupGate, startup_collector_leash
from tests.conftest import collector_restore_timers, end_collector_restore_timers


@pytest.fixture
def timers(monkeypatch: pytest.MonkeyPatch) -> list[threading.Timer]:
    """Run the restore at once and keep each timer so a test can wait for it."""
    made: list[threading.Timer] = []
    real_timer = threading.Timer

    def spy(interval: float, function, args) -> threading.Timer:
        timer = real_timer(0.0, function, args)
        made.append(timer)
        return timer

    monkeypatch.setattr(startup_gate.threading, "Timer", spy)
    return made


def test_full_collections_wait_inside_the_leash_and_return_after_it(
    timers: list[threading.Timer],
) -> None:
    gc.set_threshold(700, 10, 10)
    with startup_collector_leash():
        assert gc.get_threshold() == (700, 10, 1_000_000)
    timers[0].join()
    assert gc.get_threshold() == (700, 10, 10)


def test_the_restore_timer_waits_the_set_time_and_never_blocks_exit() -> None:
    gc.set_threshold(700, 10, 10)
    with (
        mock.patch.object(startup_gate.threading, "Timer") as timer_class,
        startup_collector_leash(),
    ):
        pass
    interval, function, args = timer_class.call_args.args
    assert interval == 2.5
    assert function is gc.set_threshold
    assert timer_class.return_value.daemon is True
    timer_class.return_value.start.assert_called_once_with()
    assert args == (700, 10, 10)


def test_the_clean_up_of_a_test_ends_a_restore_timer_that_still_waits() -> None:
    with startup_collector_leash():
        pass
    assert len(collector_restore_timers()) == 1
    end_collector_restore_timers()
    assert collector_restore_timers() == []


def test_the_clean_up_of_a_test_ends_a_restore_timer_that_is_just_starting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    timer = threading.Timer(0.0, gc.set_threshold, (1, 1, 1))
    timer.daemon = True
    thresholds = gc.get_threshold()
    with monkeypatch.context() as patched:
        patched.setattr(threading, "enumerate", lambda: [timer])
        end_collector_restore_timers()
    timer.start()
    timer.join()
    assert gc.get_threshold() == thresholds


class TestTheFixtureOfEachTest:
    @pytest.fixture(scope="class", autouse=True)
    def no_timer_is_left(self):
        """Look for restore timers once the fixtures of the test have ended."""
        yield
        assert collector_restore_timers() == []

    def test_a_restore_timer_that_still_waits_ends_with_its_test(self) -> None:
        with startup_collector_leash():
            pass
        assert len(collector_restore_timers()) == 1


def test_a_boot_inside_the_restore_window_keeps_the_real_setting() -> None:
    gc.set_threshold(700, 10, 10)
    with mock.patch.object(startup_gate.threading, "Timer") as timer_class:
        with startup_collector_leash():
            pass
        with startup_collector_leash():
            assert gc.get_threshold() == (700, 10, 1_000_000)
    assert timer_class.call_count == 1
    assert timer_class.call_args.args[2] == (700, 10, 10)


def test_the_thresholds_come_back_when_the_build_raises(timers: list[threading.Timer]) -> None:
    gc.set_threshold(700, 10, 10)
    with pytest.raises(RuntimeError, match="build failed"), startup_collector_leash():
        raise RuntimeError("build failed")
    timers[0].join()
    assert gc.get_threshold() == (700, 10, 10)


def test_boot_worker_holds_off_full_collections_around_the_build_only(
    timers: list[threading.Timer],
) -> None:
    gc.set_threshold(700, 10, 10)
    held = 1_000_000
    seen: list[tuple[str, int]] = []
    gate = mock.MagicMock()
    gate._ui_app.settle_landing.side_effect = lambda: seen.append(("settle", gc.get_threshold()[2]))
    gate._marshal.side_effect = lambda fn, *args: seen.append(
        ("release" if fn is gate._release else "fail", 0)
    )
    services = mock.MagicMock()
    services.store.get_db.side_effect = lambda: seen.append(("open", gc.get_threshold()[2]))
    with (
        mock.patch("lilbee.cli.tui.screens.startup_gate.peek_services", return_value=object()),
        mock.patch("lilbee.cli.tui.screens.startup_gate.get_services", return_value=services),
    ):
        StartupGate._boot_worker.__wrapped__(gate)
    timers[0].join()
    assert seen == [("settle", held), ("open", held), ("release", 0)]
    assert gc.get_threshold()[2] == 10

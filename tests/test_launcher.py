"""Tests for the ``lilbee`` console-script entry point in ``runtime.launcher``."""

from __future__ import annotations

import io
import os
import sys
from unittest.mock import Mock

import pytest

import lilbee.runtime.launcher as launcher
from lilbee.runtime.cancellation import INTERRUPTED_EXIT_STATUS
from lilbee.runtime.launcher import _COMPLETION_ENV_SUFFIX


@pytest.fixture
def _no_completion_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Strip any ``_*_COMPLETE`` vars the surrounding shell may have set."""
    for key in list(os.environ):
        if key.startswith("_") and key.endswith(_COMPLETION_ENV_SUFFIX):
            monkeypatch.delenv(key, raising=False)


def _patch_app_and_splash(monkeypatch: pytest.MonkeyPatch) -> tuple[Mock, Mock, Mock]:
    fake_app = Mock(name="cli.app")
    start_spy = Mock(name="splash.start", return_value=None)
    stop_spy = Mock(name="splash.stop")
    monkeypatch.setattr("lilbee.cli.app", fake_app)
    monkeypatch.setattr("lilbee.runtime.splash.start", start_spy)
    monkeypatch.setattr("lilbee.runtime.splash.stop", stop_spy)
    # The real end exits past this process's own threads; the tests keep them.
    monkeypatch.setattr("lilbee.app.services.end_command", _reraise)
    return fake_app, start_spy, stop_spy


def _reraise(stop: SystemExit) -> None:
    raise stop


def test_a_command_exit_ends_through_the_bounded_end(
    monkeypatch: pytest.MonkeyPatch, _no_completion_env: None
) -> None:
    fake_app, _, _ = _patch_app_and_splash(monkeypatch)
    fake_app.side_effect = SystemExit(3)
    ended = Mock(side_effect=_reraise)
    monkeypatch.setattr("lilbee.app.services.end_command", ended)
    monkeypatch.setattr(sys, "argv", ["lilbee", "sync"])

    with pytest.raises(SystemExit) as exit_info:
        launcher.main()

    assert exit_info.value.code == 3
    ended.assert_called_once_with(fake_app.side_effect)


def test_bare_invocation_shows_splash(
    monkeypatch: pytest.MonkeyPatch, _no_completion_env: None
) -> None:
    fake_app, start_spy, _ = _patch_app_and_splash(monkeypatch)
    monkeypatch.setattr(sys, "argv", ["lilbee"])

    launcher.main()

    start_spy.assert_called_once()
    fake_app.assert_called_once()


def test_chat_subcommand_shows_splash(
    monkeypatch: pytest.MonkeyPatch, _no_completion_env: None
) -> None:
    _, start_spy, _ = _patch_app_and_splash(monkeypatch)
    monkeypatch.setattr(sys, "argv", ["lilbee", "chat"])

    launcher.main()

    start_spy.assert_called_once()


def test_non_interactive_subcommand_skips_splash(
    monkeypatch: pytest.MonkeyPatch, _no_completion_env: None
) -> None:
    fake_app, start_spy, _ = _patch_app_and_splash(monkeypatch)
    monkeypatch.setattr(sys, "argv", ["lilbee", "--version"])

    launcher.main()

    start_spy.assert_not_called()
    fake_app.assert_called_once()


def test_shell_completion_skips_splash(monkeypatch: pytest.MonkeyPatch) -> None:
    """A ``_LILBEE_COMPLETE`` invocation (zsh/bash tab completion) must not
    start the splash animation even though its argv is empty."""
    fake_app, start_spy, _ = _patch_app_and_splash(monkeypatch)
    monkeypatch.setattr(sys, "argv", ["lilbee"])
    monkeypatch.setenv("_LILBEE_COMPLETE", "zsh_complete")

    launcher.main()

    start_spy.assert_not_called()
    fake_app.assert_called_once()


def test_help_flag_skips_splash(monkeypatch: pytest.MonkeyPatch, _no_completion_env: None) -> None:
    """``lilbee chat --help`` prints and exits before the TUI, so animating
    through it would mangle the help text."""
    fake_app, start_spy, _ = _patch_app_and_splash(monkeypatch)
    monkeypatch.setattr(sys, "argv", ["lilbee", "chat", "--help"])

    launcher.main()

    start_spy.assert_not_called()
    fake_app.assert_called_once()


def test_successful_launch_leaves_the_splash_to_run_tui(
    monkeypatch: pytest.MonkeyPatch, _no_completion_env: None
) -> None:
    """The splash animates through the CLI dispatch and the TUI stack's own
    imports; stopping it at import time re-opens seconds of blank terminal on
    a cold disk. run_tui dismisses it right before Textual takes over."""
    fake_app, start_spy, stop_spy = _patch_app_and_splash(monkeypatch)
    monkeypatch.setattr(sys, "argv", ["lilbee"])

    launcher.main()

    start_spy.assert_called_once()
    fake_app.assert_called_once()
    stop_spy.assert_not_called()


def test_app_import_failure_stops_splash(
    monkeypatch: pytest.MonkeyPatch, _no_completion_env: None
) -> None:
    """If the heavy ``lilbee.cli`` import fails, the splash must be stopped
    before the exception propagates so the terminal isn't left mid-animation."""
    _, start_spy, stop_spy = _patch_app_and_splash(monkeypatch)
    monkeypatch.setattr(sys, "argv", ["lilbee"])

    class _Boom:
        def __getattr__(self, name: str) -> object:
            raise RuntimeError("heavy import failed")

    monkeypatch.setitem(sys.modules, "lilbee.cli", _Boom())

    with pytest.raises(RuntimeError, match="heavy import failed"):
        launcher.main()

    start_spy.assert_called_once()
    stop_spy.assert_called_once()


def test_keyboard_interrupt_restores_cursor_and_exits_130(
    monkeypatch: pytest.MonkeyPatch, _no_completion_env: None
) -> None:
    """Ctrl-C out of the TUI must re-show the cursor and exit with code 130."""
    fake_app, _, _ = _patch_app_and_splash(monkeypatch)
    fake_app.side_effect = KeyboardInterrupt
    monkeypatch.setattr(sys, "argv", ["lilbee"])

    with pytest.raises(SystemExit) as exc:
        launcher.main()

    assert exc.value.code == INTERRUPTED_EXIT_STATUS
    assert INTERRUPTED_EXIT_STATUS == 130


def _status_of_main() -> int | str | None:
    """Run the launcher and return its exit status; an interrupt that leaves it fails by name."""
    try:
        launcher.main()
    except KeyboardInterrupt:
        pytest.fail("the interrupt left the launcher")
    except SystemExit as ended:
        return ended.code
    pytest.fail("the launcher returned instead of ending the process")


def test_a_one_shot_command_ends_quietly_with_130_on_ctrl_c(
    monkeypatch: pytest.MonkeyPatch, _no_completion_env: None, capsys: pytest.CaptureFixture[str]
) -> None:
    """A one-shot command prints no traceback and no cursor escape; its status is Ctrl+C's."""
    fake_app, _, _ = _patch_app_and_splash(monkeypatch)
    fake_app.side_effect = KeyboardInterrupt
    monkeypatch.setattr(sys, "argv", ["lilbee", "status"])

    assert _status_of_main() == INTERRUPTED_EXIT_STATUS
    assert capsys.readouterr().err == ""


def test_a_one_shot_interrupt_ends_through_the_bounded_end(
    monkeypatch: pytest.MonkeyPatch, _no_completion_env: None
) -> None:
    fake_app, _, _ = _patch_app_and_splash(monkeypatch)
    fake_app.side_effect = KeyboardInterrupt
    ended = Mock(side_effect=_reraise)
    monkeypatch.setattr("lilbee.app.services.end_command", ended)
    monkeypatch.setattr(sys, "argv", ["lilbee", "sync"])

    assert _status_of_main() == INTERRUPTED_EXIT_STATUS
    ended.assert_called_once()
    assert ended.call_args.args[0].code == INTERRUPTED_EXIT_STATUS


class TestForceUtf8Stdio:
    """``_force_utf8_stdio`` makes stdio UTF-8 without crashing on odd streams."""

    def test_reconfigures_both_streams_to_utf8(self, monkeypatch: pytest.MonkeyPatch) -> None:
        out = Mock(spec=io.TextIOWrapper)
        err = Mock(spec=io.TextIOWrapper)
        monkeypatch.setattr(sys, "stdout", out)
        monkeypatch.setattr(sys, "stderr", err)
        launcher._force_utf8_stdio()
        for stream in (out, err):
            stream.reconfigure.assert_called_once_with(encoding="utf-8", errors="backslashreplace")

    def test_non_textiowrapper_stream_is_skipped(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # A StringIO redirect / capture shim isn't a TextIOWrapper; must be a no-op.
        monkeypatch.setattr(sys, "stdout", io.StringIO())
        monkeypatch.setattr(sys, "stderr", io.StringIO())
        launcher._force_utf8_stdio()

    def test_reconfigure_error_is_swallowed(self, monkeypatch: pytest.MonkeyPatch) -> None:
        bad = Mock(spec=io.TextIOWrapper)
        bad.reconfigure.side_effect = ValueError("stream detached")
        monkeypatch.setattr(sys, "stdout", bad)
        monkeypatch.setattr(sys, "stderr", Mock(spec=io.TextIOWrapper))
        launcher._force_utf8_stdio()


@pytest.mark.parametrize("argv", [["lilbee", "--version"], ["lilbee", "chat"]])
def test_a_config_write_without_its_lock_exits_one_with_a_plain_message(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    _no_completion_env: None,
    argv: list[str],
) -> None:
    from lilbee.core.security import FileLockUnavailableError

    fake_app, _, _ = _patch_app_and_splash(monkeypatch)
    fake_app.side_effect = FileLockUnavailableError("another lilbee process held the lock")
    monkeypatch.setattr(sys, "argv", argv)

    with pytest.raises(SystemExit) as exit_info:
        launcher.main()

    assert exit_info.value.code == 1
    err = capsys.readouterr().err
    assert err.startswith("Error: Could not write config.toml: another lilbee process")
    assert "Nothing was changed." in err
    assert "Traceback" not in err


def test_another_os_error_still_surfaces_from_the_launcher(
    monkeypatch: pytest.MonkeyPatch, _no_completion_env: None
) -> None:
    fake_app, _, _ = _patch_app_and_splash(monkeypatch)
    fake_app.side_effect = PermissionError("denied")
    monkeypatch.setattr(sys, "argv", ["lilbee", "--version"])

    with pytest.raises(PermissionError, match="denied"):
        launcher.main()


class TestMissingVcRuntimeWarning:
    """A pip install on Windows without msvcp140 fails later with 'DLL load failed'."""

    @staticmethod
    def _run(monkeypatch, capsys, *, platform: str, loads: bool, frozen: bool) -> str:
        import ctypes

        def win_dll(_name: str) -> None:
            if not loads:
                raise OSError("not found")

        monkeypatch.setattr(sys, "platform", platform)
        monkeypatch.setattr(ctypes, "WinDLL", win_dll, raising=False)
        if frozen:
            monkeypatch.setitem(launcher.__dict__, "__compiled__", object())
        launcher._warn_missing_vc_runtime()
        return capsys.readouterr().err

    def test_warns_when_windows_cannot_load_the_runtime(self, monkeypatch, capsys) -> None:
        err = self._run(monkeypatch, capsys, platform="win32", loads=False, frozen=False)
        assert "Visual C++ runtime" in err
        assert "learn.microsoft.com/cpp/windows/latest-supported-vc-redist" in err

    @pytest.mark.parametrize(
        ("platform", "loads", "frozen"),
        [
            ("win32", True, False),
            ("darwin", False, False),
            ("win32", False, True),
        ],
    )
    def test_silent_otherwise(self, monkeypatch, capsys, platform, loads, frozen) -> None:
        assert self._run(monkeypatch, capsys, platform=platform, loads=loads, frozen=frozen) == ""

    def test_no_path_variable_does_not_stop_the_start(self, monkeypatch, capsys) -> None:
        monkeypatch.delenv("PATH", raising=False)
        err = self._run(monkeypatch, capsys, platform="win32", loads=True, frozen=False)
        assert err == ""

    def test_no_stderr_does_not_stop_the_start(self, monkeypatch) -> None:
        import ctypes

        def fail(_name: str) -> None:
            raise AssertionError("the runtime must not be probed without a stream")

        monkeypatch.setattr(sys, "platform", "win32")
        monkeypatch.setattr(ctypes, "WinDLL", fail, raising=False)
        monkeypatch.setattr(sys, "stderr", None)
        launcher._warn_missing_vc_runtime()

    def test_main_runs_the_check(self, monkeypatch) -> None:
        calls = Mock()
        monkeypatch.setattr(launcher, "_warn_missing_vc_runtime", calls)
        monkeypatch.setattr(launcher, "_run_cli", Mock())
        monkeypatch.setattr(sys, "argv", ["lilbee", "status"])
        launcher.main()
        calls.assert_called_once_with()


class _InterruptOnImport:
    """A stand-in module whose first ``from ... import name`` is a Ctrl+C."""

    def __init__(self) -> None:
        self.interrupted = False

    def __getattr__(self, name: str) -> object:
        if name.startswith("__") or self.interrupted:
            raise AttributeError(name)
        self.interrupted = True
        raise KeyboardInterrupt


_CURSOR_SHOW = "\033[?25h"


def test_interrupt_before_the_splash_starts_ends_quietly_with_130(
    monkeypatch: pytest.MonkeyPatch, _no_completion_env: None, capsys: pytest.CaptureFixture[str]
) -> None:
    """Ctrl+C in the services step, before the splash starts, exits 130 with the cursor shown."""
    _, start_spy, _ = _patch_app_and_splash(monkeypatch)
    monkeypatch.setattr(
        "lilbee.app.services.mark_interactive_session", Mock(side_effect=KeyboardInterrupt)
    )
    monkeypatch.setattr(sys, "argv", ["lilbee"])

    assert _status_of_main() == INTERRUPTED_EXIT_STATUS
    assert capsys.readouterr().err == _CURSOR_SHOW
    start_spy.assert_not_called()


def test_interrupt_in_splash_start_ends_quietly_with_130(
    monkeypatch: pytest.MonkeyPatch, _no_completion_env: None, capsys: pytest.CaptureFixture[str]
) -> None:
    """Ctrl+C while the splash child starts exits 130 with the cursor shown."""
    fake_app, start_spy, _ = _patch_app_and_splash(monkeypatch)
    start_spy.side_effect = KeyboardInterrupt
    monkeypatch.setattr(sys, "argv", ["lilbee"])

    assert _status_of_main() == INTERRUPTED_EXIT_STATUS
    assert capsys.readouterr().err == _CURSOR_SHOW
    fake_app.assert_not_called()


def test_interrupt_in_cli_import_ends_quietly_with_130_and_shows_cursor(
    monkeypatch: pytest.MonkeyPatch, _no_completion_env: None, capsys: pytest.CaptureFixture[str]
) -> None:
    """Ctrl+C in the CLI import stops the splash it started, exits 130 and shows the cursor."""
    _, start_spy, stop_spy = _patch_app_and_splash(monkeypatch)
    handle = Mock(name="splash handle")
    start_spy.return_value = handle
    monkeypatch.setitem(sys.modules, "lilbee.cli", _InterruptOnImport())
    monkeypatch.setattr(sys, "argv", ["lilbee"])

    assert _status_of_main() == INTERRUPTED_EXIT_STATUS
    assert capsys.readouterr().err == _CURSOR_SHOW
    stop_spy.assert_called_once_with(handle)

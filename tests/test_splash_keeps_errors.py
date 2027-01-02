"""A start that fails while the splash runs leaves its error on the screen."""

from __future__ import annotations

import io
import os
import re
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from lilbee.runtime import splash
from tests._private_mode import posix_only

_ESCAPE = re.compile(r"\x1b\[([?0-9;]*)([A-Za-z])")
_RUN_LIMIT_S = 120
_MAIN = "from lilbee.runtime.launcher import main; main()"
# The app fails while it builds its first screen, which is before it ends the splash.
_CRASHING_MAIN = f"""
from lilbee.cli.tui.app import LilbeeApp
def compose(self):
    raise RuntimeError('the first screen failed')
LilbeeApp.compose = compose
{_MAIN}
"""


def _screen(raw: str) -> str:
    """The text a terminal keeps: cursor up and line clear applied, other escapes dropped."""
    # Text of the alternate screen is gone when the terminal leaves it.
    raw = re.sub(r"\x1b\[\?1049h.*?\x1b\[\?1049l", "", raw, flags=re.DOTALL)
    lines = [""]
    row = 0
    for token in re.split(r"(\x1b\[[?0-9;]*[A-Za-z]|\n)", raw):
        escape = _ESCAPE.fullmatch(token)
        if token == "\n":
            row += 1
            if row == len(lines):
                lines.append("")
        elif escape is None:
            lines[row] += token.replace("\r", "")
        elif escape.group(2) == "A":
            row = max(row - 1, 0)
        elif escape.group(2) == "K":
            lines[row] = ""
    return "\n".join(lines)


def _run_on_a_terminal(code: str, args: list[str], env: dict[str, str]) -> tuple[int, str]:
    """Run *code* on a pseudo terminal; return its status and all it wrote."""
    import pty

    main_fd, terminal_fd = pty.openpty()
    process = subprocess.Popen(
        [sys.executable, "-c", code, *args],
        stdin=terminal_fd,
        stdout=terminal_fd,
        stderr=terminal_fd,
        env=env,
    )
    os.close(terminal_fd)
    chunks: list[bytes] = []
    try:
        while True:
            try:
                chunk = os.read(main_fd, 65536)
            except OSError:  # Linux ends a closed terminal with EIO
                break
            if not chunk:
                break
            chunks.append(chunk)
        status = process.wait(timeout=_RUN_LIMIT_S)
    finally:
        process.kill()
        os.close(main_fd)
    return status, b"".join(chunks).decode("utf-8", "replace")


def _environment(home: Path, library: Path) -> dict[str, str]:
    env = {name: value for name, value in os.environ.items() if name != "LILBEE_NO_SPLASH"}
    return env | {"LILBEE_DATA": str(library), "HOME": str(home), "COLUMNS": "200"}


@posix_only
@pytest.mark.timeout(_RUN_LIMIT_S)
@pytest.mark.parametrize(
    ("args", "status", "sentence"),
    [
        ([], 1, "Cannot write to the library"),
        (["chat"], 1, "Cannot write to the library"),
        (["chat", "--no-such-option"], 2, "--no-such-option"),
    ],
    ids=["bare", "chat", "usage-error"],
)
def test_an_error_that_stops_a_start_stays_on_the_screen(
    tmp_path: Path, args: list[str], status: int, sentence: str
) -> None:
    library = tmp_path / "library"
    library.mkdir()
    env = _environment(tmp_path, library)
    library.chmod(0o500)
    try:
        ended, raw = _run_on_a_terminal(_MAIN, args, env)
    finally:
        library.chmod(0o700)

    assert "\x1b[?25l" in raw, "the splash did not draw, so this run proves nothing"
    assert ended == status, _screen(raw)
    assert sentence in " ".join(_screen(raw).split()), _screen(raw)


@posix_only
@pytest.mark.timeout(_RUN_LIMIT_S)
def test_a_crash_before_the_first_screen_stays_on_the_terminal(tmp_path: Path) -> None:
    env = _environment(tmp_path, tmp_path / "library")

    ended, raw = _run_on_a_terminal(_CRASHING_MAIN, [], env)

    assert "\x1b[?25l" in raw, "the splash did not draw, so this run proves nothing"
    assert ended == 1, _screen(raw)
    assert "the first screen failed" in _screen(raw), _screen(raw)


@pytest.fixture
def running(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """A splash that runs; the list records its stop."""
    events: list[str] = []
    monkeypatch.setattr(splash, "_active_handle", Mock())
    monkeypatch.setattr(splash, "stop", lambda handle: events.append("stopped"))
    return events


def test_the_first_text_stops_the_splash_before_it_is_written(running: list[str]) -> None:
    inner = Mock()
    inner.write.side_effect = lambda text: running.append(text)
    stream = splash.ends_on_write(inner)

    stream.write("")
    stream.writelines(["Error: no\n"])

    assert running == ["", "stopped", "Error: no\n"]


def test_text_written_while_the_splash_stops_does_not_stop_it_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    handle = splash.SplashHandle(process=Mock(), pipe=Mock())
    monkeypatch.setattr(splash, "_active_handle", handle)
    monkeypatch.setattr(sys, "stderr", io.StringIO())
    stream = splash.ends_on_write(io.StringIO())
    handle.process.wait.side_effect = lambda timeout: stream.write("reaping\n")

    stream.write("Error: no\n")

    assert handle.pipe.close.call_count == 1
    assert stream.getvalue() == "reaping\nError: no\n"


def test_the_wrapped_stream_keeps_the_attributes_of_the_terminal(running: list[str]) -> None:
    inner = io.StringIO()
    stream = splash.ends_on_write(inner)

    assert stream.getvalue == inner.getvalue
    assert stream.isatty() is False
    assert running == []


def test_a_stream_is_left_as_it_is_without_a_splash(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(splash, "_active_handle", None)
    inner = io.StringIO()

    assert splash.ends_on_write(inner) is inner

"""The splash startup hands the child the pipe's read end and keeps the write end in the handle."""

from __future__ import annotations

import os
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from lilbee.runtime import splash as splash_mod

_WINDOWS_HANDLE = 4242
_WINDOWS_NEW_PROCESS_GROUP = 0x200

posix_only = pytest.mark.skipif(sys.platform == "win32", reason="pass_fds is POSIX only")


@posix_only
def test_start_hands_back_the_child_and_the_write_end_and_closes_the_read_end(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(splash_mod, "_active_handle", None)
    real_pipe = os.pipe
    ends: list[int] = []

    def recording_pipe() -> tuple[int, int]:
        pair = real_pipe()
        ends.extend(pair)
        return pair

    with (
        patch.object(splash_mod, "_should_skip", return_value=False),
        patch.object(splash_mod.os, "pipe", side_effect=recording_pipe),
        patch.object(splash_mod.subprocess, "Popen") as popen,
        patch.object(splash_mod.atexit, "register") as register,
    ):
        handle = splash_mod.start()
    assert handle is not None
    read_fd, write_fd = ends
    try:
        assert handle.process is popen.return_value
        assert handle.pipe.fileno() == write_fd
        assert handle.pipe.writable()
        assert splash_mod._active_handle is handle
        register.assert_called_once_with(splash_mod._atexit_cleanup)
        with pytest.raises(OSError):
            os.fstat(read_fd)
        (argv,), kwargs = popen.call_args
        assert argv == [sys.executable, "-m", "lilbee.runtime._splash_runner", str(read_fd)]
        assert kwargs == {
            "stderr": None,
            "stdout": subprocess.DEVNULL,
            "stdin": subprocess.DEVNULL,
            "pass_fds": (read_fd,),
            "start_new_session": True,
        }
    finally:
        handle.pipe.close()


@posix_only
def test_the_posix_child_inherits_the_read_end_in_its_own_session() -> None:
    read_fd, write_fd = os.pipe()
    try:
        assert not os.get_inheritable(read_fd)
        pipe_ref, kwargs = splash_mod._spawn_args(read_fd)
        assert os.get_inheritable(read_fd)
        assert pipe_ref == str(read_fd)
        assert kwargs == {"pass_fds": (read_fd,), "start_new_session": True}
    finally:
        os.close(read_fd)
        os.close(write_fd)


def test_the_windows_child_inherits_exactly_the_pipe_handle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    msvcrt = MagicMock(name="msvcrt")
    msvcrt.get_osfhandle.return_value = _WINDOWS_HANDLE
    set_inheritable = MagicMock(name="set_handle_inheritable")
    monkeypatch.setitem(sys.modules, "msvcrt", msvcrt)
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(splash_mod.os, "set_handle_inheritable", set_inheritable, raising=False)
    monkeypatch.setattr(splash_mod.subprocess, "STARTUPINFO", SimpleNamespace, raising=False)
    monkeypatch.setattr(
        splash_mod.subprocess, "CREATE_NEW_PROCESS_GROUP", _WINDOWS_NEW_PROCESS_GROUP, raising=False
    )

    pipe_ref, kwargs = splash_mod._spawn_args(7)

    set_inheritable.assert_called_once_with(_WINDOWS_HANDLE, True)
    assert pipe_ref == str(_WINDOWS_HANDLE)
    assert set(kwargs) == {"startupinfo", "creationflags"}
    assert kwargs["creationflags"] == _WINDOWS_NEW_PROCESS_GROUP
    assert kwargs["startupinfo"].lpAttributeList == {"handle_list": [_WINDOWS_HANDLE]}

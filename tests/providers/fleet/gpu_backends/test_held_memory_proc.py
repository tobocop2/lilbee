"""held_memory takes the folder the per-process files are read from."""

from __future__ import annotations

import inspect
from pathlib import Path

from lilbee.providers.fleet.gpu_backends.process_memory import held_memory

_SMI = "1234, 00000000:03:00.0, 482\n"


def test_the_nvidia_reading_is_the_same_whatever_folder_is_named() -> None:
    reading = held_memory({1234}, _SMI)
    assert reading is not None
    assert held_memory({1234}, _SMI, proc=Path("/nonexistent")) == reading


def test_the_default_folder_is_proc() -> None:
    assert inspect.signature(held_memory).parameters["proc"].default == Path("/proc")

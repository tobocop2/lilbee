"""Ask the engine whether it loads a GGUF, without loading its weights.

llama-server first fits its parameters to memory with a load that gives out no weight
memory. That load checks every tensor, so its log line is the answer and the process
is ended there. A header at the true file size is enough.
"""

from __future__ import annotations

import logging
import subprocess
import threading
from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from lilbee.providers.fleet.binary import llama_server_runtime_env
from lilbee.providers.fleet.child_guard import release_death_pipe, spawn_bound_child
from lilbee.providers.fleet.gpu_env import engine_environ

log = logging.getLogger(__name__)

# A trace line in the engine, so the run asks for that level.
_LOG_VERBOSITY = "4"
_TIME_LIMIT_S = 60.0
# Both follow a completed load without memory; the second is a verdict on memory only.
_ACCEPTED_LINES = (
    "common_fit_params: successfully fit params",
    "common_fit_params: failed to fit params",
)
_REFUSED_LINE = "llama_model_load: error loading model: "
# A load that failed for want of memory says nothing about the file.
_MEMORY_WORDS = ("alloc", "memory")
# No graphics card: the check must not take memory from a model that is running.
_NO_CARD_ENV = {"CUDA_VISIBLE_DEVICES": "", "GGML_VK_VISIBLE_DEVICES": ""}
_ONE_AT_A_TIME = threading.Lock()


class LoadAnswer(StrEnum):
    """What the engine says about one file."""

    ACCEPTED = "accepted"
    REFUSED = "refused"
    NO_ANSWER = "no_answer"


@dataclass(frozen=True)
class LoadVerdict:
    """The engine's answer, with its own reason for a refusal."""

    answer: LoadAnswer
    reason: str = ""


_UNANSWERED = LoadVerdict(LoadAnswer.NO_ANSWER)


def check_load(model: Path, *, binary: Path, time_limit_s: float = _TIME_LIMIT_S) -> LoadVerdict:
    """Whether the llama-server at *binary* loads *model*.

    One check runs at a time. An engine that cannot start, ends, says something else or
    passes *time_limit_s* gives no answer. The process is ended in every case, and with
    lilbee when lilbee ends first.
    """
    argv = [str(binary), "-m", str(model), "--host", "127.0.0.1", "--port", "0"]
    argv += ["--device", "none", "-ngl", "0", "-c", "512", "-lv", _LOG_VERBOSITY]
    env = {**engine_environ(), **llama_server_runtime_env(binary), **_NO_CARD_ENV}
    with _ONE_AT_A_TIME:
        try:
            process = spawn_bound_child(
                argv,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                env=env,
                encoding="utf-8",
                errors="replace",
            )
        except OSError as exc:
            log.debug("The engine did not start for a load check: %s", exc)
            return _UNANSWERED
        alarm = threading.Timer(time_limit_s, process.kill)
        alarm.start()
        try:
            return _first_answer(process.stdout or ())
        finally:
            alarm.cancel()
            _end(process)


def _first_answer(lines: Iterable[str]) -> LoadVerdict:
    """The verdict of the first line in *lines* that states one."""
    for line in lines:
        if any(mark in line for mark in _ACCEPTED_LINES):
            return LoadVerdict(LoadAnswer.ACCEPTED)
        _, found, reason = line.partition(_REFUSED_LINE)
        if found:
            reason = reason.strip()
            if any(word in reason.lower() for word in _MEMORY_WORDS):
                return _UNANSWERED
            return LoadVerdict(LoadAnswer.REFUSED, reason)
    return _UNANSWERED


def _end(process: subprocess.Popen[str]) -> None:
    """End *process* and release what bound it to lilbee."""
    process.kill()
    process.wait()
    if process.stdout is not None:
        process.stdout.close()
    release_death_pipe(process.pid)

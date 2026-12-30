"""The load check reads the engine's answer and always ends the engine."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from lilbee.providers.fleet import load_check
from lilbee.providers.fleet.load_check import LoadAnswer, LoadVerdict, check_load

_LOADED = "0.00 I common_fit_params: successfully fit params to free device memory"
_NO_ROOM = "0.00 W common_fit_params: failed to fit params to free device memory: n_ctx"
_ERROR = "0.00 E llama_model_load: error loading model: "
_MISSING = "check_tensor_dims: tensor 'output.weight' not found"

# A stand-in engine: print each line, then stay up as a loading server does.
_STAYS = "import sys, time\nfor line in sys.argv[1:]: print(line, flush=True)\ntime.sleep(600)\n"
_ENDS = "import sys\nfor line in sys.argv[1:]: print(line, flush=True)\nsys.exit(1)\n"


@pytest.fixture
def engine(monkeypatch: pytest.MonkeyPatch):
    """Run a script in place of llama-server; return the processes it started."""
    started: list[subprocess.Popen] = []
    real = load_check.spawn_bound_child

    def use(script: str, *lines: str) -> list[subprocess.Popen]:
        def spawn(argv: list[str], **kwargs: object) -> subprocess.Popen:
            started.append(real([sys.executable, "-c", script, *lines], **kwargs))
            return started[-1]

        monkeypatch.setattr(load_check, "spawn_bound_child", spawn)
        return started

    return use


def _check(tmp_path: Path, time_limit_s: float = 30.0) -> LoadVerdict:
    return check_load(
        tmp_path / "model.gguf", binary=tmp_path / "llama-server", time_limit_s=time_limit_s
    )


@pytest.mark.parametrize(
    ("line", "verdict"),
    [
        (_LOADED, LoadVerdict(LoadAnswer.ACCEPTED)),
        (_NO_ROOM, LoadVerdict(LoadAnswer.ACCEPTED)),
        (_ERROR + _MISSING, LoadVerdict(LoadAnswer.REFUSED, _MISSING)),
        (_ERROR + "unable to allocate CPU buffer", LoadVerdict(LoadAnswer.NO_ANSWER)),
    ],
    ids=["loaded", "no room", "missing tensor", "allocation"],
)
def test_the_line_of_the_engine_is_the_answer_and_the_engine_is_ended(
    tmp_path: Path, engine, line: str, verdict: LoadVerdict
) -> None:
    started = engine(_STAYS, "srv load_model: loading model", line)

    assert _check(tmp_path) == verdict
    assert started[0].poll() is not None


@pytest.mark.parametrize(
    "lines", [(), ("error: unknown argument: --device",), ("I srv load_model: loading model",)]
)
def test_an_engine_that_ends_without_the_line_gives_no_answer(
    tmp_path: Path, engine, lines: tuple[str, ...]
) -> None:
    engine(_ENDS, *lines)

    assert _check(tmp_path) == LoadVerdict(LoadAnswer.NO_ANSWER)


def test_a_silent_engine_is_ended_at_the_time_limit(tmp_path: Path, engine) -> None:
    started = engine(_STAYS, "I srv load_model: loading model")

    assert _check(tmp_path, time_limit_s=1.0) == LoadVerdict(LoadAnswer.NO_ANSWER)
    assert started[0].poll() is not None


def test_one_check_runs_at_a_time_and_sees_no_graphics_card(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    alone: list[bool] = []
    cards: list[tuple[str, str]] = []

    def spawn(argv: list[str], *, env: dict[str, str], **_kwargs: object) -> subprocess.Popen:
        alone.append(load_check._ONE_AT_A_TIME.locked())
        cards.append((env["CUDA_VISIBLE_DEVICES"], env["GGML_VK_VISIBLE_DEVICES"]))
        raise OSError("not started")

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setattr(load_check, "spawn_bound_child", spawn)
    _check(tmp_path)

    assert (alone, cards) == ([True], [("", "")])


def test_the_engine_loads_the_file_on_the_processor_on_a_private_port(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    started: list[list[str]] = []

    def spawn(argv: list[str], **_kwargs: object) -> subprocess.Popen:
        started.append(argv)
        raise OSError("not started")

    monkeypatch.setattr(load_check, "spawn_bound_child", spawn)
    _check(tmp_path)

    binary, model = str(tmp_path / "llama-server"), str(tmp_path / "model.gguf")
    address = ["--host", "127.0.0.1", "--port", "0"]
    no_card = ["--device", "none", "-ngl", "0"]
    assert started == [[binary, "-m", model, *address, *no_card, "-c", "512", "-lv", "4"]]


def test_a_missing_engine_gives_no_answer(tmp_path: Path) -> None:
    assert _check(tmp_path) == LoadVerdict(LoadAnswer.NO_ANSWER)

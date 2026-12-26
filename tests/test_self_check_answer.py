"""The self-check passes on the known answer and on a usable vector, and on nothing else."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
import pytest
from typer.testing import CliRunner

from lilbee.cli.app import app
from lilbee.providers.fleet.device_use import DeviceReport
from lilbee.providers.fleet.engines.llama import LLAMA
from lilbee.providers.fleet.readback import DeviceEvidence, DeviceUse
from tests.test_self_check_thinking import _run_self_check

runner = CliRunner()

_GOOD_REPLIES = [
    "Paris",
    "Paris.",
    "The capital of France is Paris.",
    "THE CAPITAL IS PARIS!",
    "**Paris**",
]
_BAD_REPLIES = [
    "The capital of France is London.",
    "?" * 200,
    "4" * 64,
    "Parisss",
    "The capital of France is",
]


def _says(text: str) -> Any:
    return lambda _body: {"content": text}


@pytest.mark.parametrize("reply", _GOOD_REPLIES)
def test_a_reply_that_holds_the_answer_passes(tmp_path: Path, reply: str) -> None:
    code, output, _ = _run_self_check(tmp_path, LLAMA, _says(reply))

    assert code == 0, output
    assert "SELF-CHECK PASSED" in output


@pytest.mark.parametrize("reply", _BAD_REPLIES)
def test_a_reply_without_the_answer_fails_and_is_shown(tmp_path: Path, reply: str) -> None:
    code, output, _ = _run_self_check(tmp_path, LLAMA, _says(reply))

    shown = " ".join(output.split())
    assert code == 1, output
    assert "did not give the expected answer" in shown
    assert f"Reply: '{reply[:20]}" in shown
    assert "PASSED" not in output


def test_a_long_reply_is_cut_in_the_message(tmp_path: Path) -> None:
    code, output, _ = _run_self_check(tmp_path, LLAMA, _says("?" * 500))

    assert code == 1, output
    assert output.count("?") < 100


def test_the_check_asks_the_question_greedily(tmp_path: Path) -> None:
    _, _, requests = _run_self_check(tmp_path, LLAMA, _says("Paris"))

    assert requests[0]["temperature"] == 0.0
    assert "capital of France" in requests[0]["messages"][0]["content"]


def _run_embed(tmp_path: Path, vectors: list[Any], *flags: str) -> Any:
    """Run ``self-check`` with a good chat leg and an engine that embeds *vectors*."""
    model = tmp_path / "m.gguf"
    model.write_bytes(b"m")
    client = mock.MagicMock()
    client.embed.return_value = vectors
    swap = mock.MagicMock()
    swap.device_report.return_value = DeviceReport(DeviceEvidence(DeviceUse.UNKNOWN), None)
    with (
        mock.patch(
            "lilbee.cli.commands.setup._self_check_chat",
            return_value=("Paris", swap.device_report.return_value),
        ),
        mock.patch(
            "lilbee.cli.commands.setup._self_check_server",
            return_value=(swap, client, tmp_path / "work"),
        ),
    ):
        paths = ["--chat-model-path", str(model), "--embed-model-path", str(model)]
        return runner.invoke(app, [*flags, "self-check", *paths])


@pytest.mark.parametrize(
    "vector",
    [[0.0, 0.0, 0.0], [math.nan, 0.5], [0.5, math.inf]],
    ids=["zeros", "nan", "inf"],
)
def test_an_unusable_vector_fails(tmp_path: Path, vector: list[float]) -> None:
    result = _run_embed(tmp_path, [np.array(vector, dtype=np.float32)], "--json")

    payload = json.loads(result.stdout.strip().splitlines()[-1])
    assert result.exit_code == 1, result.output
    assert payload["ok"] is False
    assert payload["error"].startswith("The embedding model returned a vector")


def test_a_usable_vector_passes(tmp_path: Path) -> None:
    result = _run_embed(tmp_path, [np.array([0.0, -0.5], dtype=np.float32)])

    assert result.exit_code == 0, result.output
    assert "Embedding dims: 2" in result.output


def test_an_engine_with_no_vector_fails(tmp_path: Path) -> None:
    result = _run_embed(tmp_path, [])

    assert result.exit_code == 1, result.output
    assert "empty embedding vector" in result.output

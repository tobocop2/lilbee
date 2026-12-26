"""The default self-check on a model that thinks, through the real engine client."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest import mock

import httpx
import pytest
from typer.testing import CliRunner

from lilbee.cli.app import app
from lilbee.providers.fleet.client import LlamaServerClient
from lilbee.providers.fleet.device_use import DeviceReport
from lilbee.providers.fleet.engines.ik_llama import IK_LLAMA
from lilbee.providers.fleet.engines.llama import LLAMA
from lilbee.providers.fleet.readback import DeviceEvidence, DeviceUse
from lilbee.providers.roles import WorkerRole

_ANSWER = "Paris"
_THOUGHT = "Okay, the user asks for a sum"
# A thinking model spends this many tokens before its first answer token.
_THINKING_TOKENS = 200

runner = CliRunner()

Reply = Callable[[dict[str, Any]], dict[str, str]]


def _thinking_model(body: dict[str, Any]) -> dict[str, str]:
    """A model with a thinking switch: it thinks unless the request turns thinking off."""
    if body.get("chat_template_kwargs", {}).get("enable_thinking") is False:
        return {"content": _ANSWER}
    if body["max_tokens"] <= _THINKING_TOKENS:
        return {"reasoning_content": _THOUGHT, "content": ""}
    return {"reasoning_content": _THOUGHT, "content": _ANSWER}


def _plain_model(body: dict[str, Any]) -> dict[str, str]:
    """A model with no thinking switch: it answers, and needs some tokens to do it."""
    return {"content": _ANSWER if body["max_tokens"] >= 20 else ""}


def _silent_model(_body: dict[str, Any]) -> dict[str, str]:
    """An engine that returns no text at all."""
    return {"content": ""}


def _run_self_check(
    tmp_path: Path,
    engine: Any,
    reply: Reply,
    default_options: dict[str, Any] | None = None,
) -> tuple[int, str, list[dict]]:
    """Run ``self-check`` with the chat leg answered by *reply* for *engine*'s request profile."""
    requests: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        requests.append(body)
        choice = {"message": reply(body), "finish_reason": "stop"}
        return httpx.Response(200, json={"choices": [choice]})

    client = LlamaServerClient(
        "http://engine.invalid",
        "chat",
        http=httpx.Client(base_url="http://engine.invalid", transport=httpx.MockTransport(handler)),
        lift_reasoning=True,
        profile=engine.request_profile(WorkerRole.CHAT),
        default_options=lambda: default_options or {},
    )
    work = tmp_path / "work"
    work.mkdir()
    model = tmp_path / "chat.gguf"
    model.write_bytes(b"chat")
    swap = mock.MagicMock()
    swap.device_report.return_value = DeviceReport(DeviceEvidence(DeviceUse.UNKNOWN), None)
    with mock.patch(
        "lilbee.cli.commands.setup._self_check_server",
        return_value=(swap, client, work),
    ):
        result = runner.invoke(
            app, ["self-check", "--chat-model-path", str(model), "--skip-embedding"]
        )
    return result.exit_code, result.output, requests


@pytest.mark.parametrize("engine", [LLAMA, IK_LLAMA], ids=["budget", "no-budget"])
def test_the_default_check_passes_on_a_model_that_thinks(tmp_path: Path, engine: Any) -> None:
    code, output, _ = _run_self_check(tmp_path, engine, _thinking_model)

    assert code == 0, output
    assert "SELF-CHECK PASSED" in output


def test_the_default_check_passes_on_a_model_with_no_thinking_switch(tmp_path: Path) -> None:
    code, output, _ = _run_self_check(tmp_path, LLAMA, _plain_model)

    assert code == 0, output
    assert "SELF-CHECK PASSED" in output


def test_an_engine_that_returns_no_text_fails_the_check(tmp_path: Path) -> None:
    code, output, _ = _run_self_check(tmp_path, LLAMA, _silent_model)

    assert code == 1, output
    assert "empty inference response" in output


def test_the_check_sends_its_own_options_and_not_the_server_defaults(tmp_path: Path) -> None:
    code, output, requests = _run_self_check(
        tmp_path, LLAMA, _thinking_model, default_options={"temperature": 1.7, "top_p": 0.3}
    )

    assert code == 0, output
    assert requests
    assert all(body["temperature"] == 0.0 for body in requests)
    assert all("top_p" not in body for body in requests)


def test_an_engine_with_a_thinking_budget_gets_a_budget_of_zero(tmp_path: Path) -> None:
    _, _, requests = _run_self_check(tmp_path, LLAMA, _thinking_model)

    assert [body["thinking_budget_tokens"] for body in requests] == [0]


def test_an_engine_with_no_budget_is_asked_again_when_it_only_thought(tmp_path: Path) -> None:
    def thinks_once(body: dict[str, Any]) -> dict[str, str]:
        if len(body["messages"]) == 1:
            return {"reasoning_content": _THOUGHT, "content": ""}
        return {"content": _ANSWER}

    code, output, requests = _run_self_check(tmp_path, IK_LLAMA, thinks_once)

    assert code == 0, output
    # The resend also probes the chat template; only two requests carry the question.
    asked = [body for body in requests if "capital of France" in body["messages"][0]["content"]]
    assert [len(body["messages"]) for body in asked] == [1, 2]

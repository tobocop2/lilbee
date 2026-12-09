"""Matrix probe for a-rev-2162: every cell, JSON out. Runs under pytest in a tree copy."""

from __future__ import annotations

import json
import os
from typing import Any

import pytest
from litestar.testing import AsyncTestClient

import lilbee
from lilbee.providers.base import ChatResult, FinishReason
from tests.server.anthropic_api.test_routes import (  # noqa: F401
    FakeProviderStream,
    _auth_token,
    _body,
    _build_app,
    _clear_chat_lock,
    _h,
    services_with_chat_model,
)

IMG = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "aGVsbG8="}}
IMG2 = {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": "d29ybGQ="}}
URLIMG = {"type": "image", "source": {"type": "url", "url": "http://127.0.0.1:9/x.png"}}
TXT = {"type": "text", "text": "seen"}


def tu(*ids: str) -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": [{"type": "tool_use", "id": i, "name": "look", "input": {}} for i in ids],
    }


def tr(tid: str, content: Any, **extra: Any) -> dict[str, Any]:
    return {"type": "tool_result", "tool_use_id": tid, "content": content, **extra}


def user(*blocks: Any) -> dict[str, Any]:
    return {"role": "user", "content": list(blocks)}


Q = {"role": "user", "content": "q"}

SCEN: dict[str, dict[str, Any]] = {
    "user_img_only": {"messages": [user(IMG)]},
    "user_text_img": {"messages": [user(TXT, IMG)]},
    "tr_text_img": {"messages": [Q, tu("t1"), user(tr("t1", [TXT, IMG]))]},
    "tr_img_only": {"messages": [Q, tu("t1"), user(tr("t1", [IMG]))]},
    "tr_img_only_whole_req": {"messages": [user(tr("t1", [IMG]))]},
    "tr_two_results": {
        "messages": [Q, tu("t1", "t2"), user(tr("t1", [TXT, IMG]), tr("t2", [IMG, IMG2]))]
    },
    "tr_img_then_user_text_same_msg": {
        "messages": [Q, tu("t1"), user(tr("t1", [IMG]), {"type": "text", "text": "and?"})]
    },
    "tr_two_user_msgs_one_run": {
        "messages": [Q, tu("t1", "t2"), user(tr("t1", [IMG])), user(tr("t2", [IMG2]))]
    },
    "tr_two_runs": {
        "messages": [
            Q,
            tu("t1"),
            user(tr("t1", [IMG])),
            {"role": "assistant", "content": "ok"},
            user(tr("t2", [IMG2])),
        ]
    },
    "tr_run_broken_by_text_turn": {
        "messages": [
            Q,
            tu("t1", "t2"),
            user(tr("t1", [IMG])),
            {"role": "user", "content": "interrupt"},
            user(tr("t2", [IMG2])),
        ]
    },
    "tr_url_img": {"messages": [Q, tu("t1"), user(tr("t1", [TXT, URLIMG]))]},
    "tr_unknown_block": {
        "messages": [Q, tu("t1"), user(tr("t1", [{"type": "document", "source": {}}, TXT]))]
    },
    "tr_string": {"messages": [Q, tu("t1"), user(tr("t1", "plain"))]},
    "tr_none": {"messages": [Q, tu("t1"), user(tr("t1", None))]},
    "tr_is_error_img": {"messages": [Q, tu("t1"), user(tr("t1", [TXT, IMG], is_error=True))]},
    "tr_img_plus_user_img": {"messages": [Q, tu("t1"), user(tr("t1", [IMG]), IMG2)]},
    "assistant_img": {
        "messages": [Q, {"role": "assistant", "content": [{"type": "text", "text": "a"}, IMG]}]
    },
    "assistant_has_tool_result_img": {
        "messages": [Q, {"role": "assistant", "content": [TXT, tr("t1", [IMG])]}]
    },
    "system_msg_tool_result_img": {
        "messages": [Q, {"role": "system", "content": [TXT, tr("t1", [IMG])]}]
    },
    "tr_img_with_system": {
        "system": "be brief",
        "messages": [user(tr("t1", [IMG]))],
    },
    "tr_nested_in_tr_via_unknown": {
        "messages": [Q, tu("t1"), user(tr("t1", [{"type": "tool_result", "content": [IMG]}, TXT]))]
    },
}


def _roles_shape(msgs: list[dict[str, Any]]) -> Any:
    out = []
    for m in msgs:
        c = m.get("content")
        if isinstance(c, list):
            c = [
                p["text"] if p.get("type") == "text" else "<img:" + p["image_url"]["url"][:20] + ">"
                for p in c
            ]
        out.append([m["role"], c, m.get("tool_call_id")])
    return out


async def _cell(services: Any, name: str, vision: bool, mode: str) -> dict[str, Any]:
    provider = services.provider
    provider.get_capabilities.return_value = ["completion", "vision"] if vision else []
    provider.count_chat_prompt_tokens.reset_mock()
    provider.chat.reset_mock()
    provider.count_chat_prompt_tokens.return_value = 100
    scen = dict(SCEN[name])
    body = _body(**scen)
    if mode == "count":
        body.pop("max_tokens", None)
        path = "/v1/messages/count_tokens"
    else:
        path = "/v1/messages"
        body["stream"] = mode == "stream"
        provider.chat.return_value = (
            FakeProviderStream(["he", "llo"])
            if mode == "stream"
            else ChatResult(text="hello", tool_calls=(), finish_reason=FinishReason.STOP)
        )
    async with AsyncTestClient(_build_app()) as client:
        resp = await client.post(path, json=body, headers=_h())
    cell: dict[str, Any] = {"status": resp.status_code}
    hdr = {k: v for k, v in resp.headers.items() if k.lower().startswith("x-lilbee")}
    cell["headers"] = {k: v for k, v in hdr.items() if "reason" not in k.lower()}
    if resp.status_code >= 400:
        cell["error"] = resp.text[:160]
    if mode == "count":
        cell["input_tokens"] = resp.json().get("input_tokens") if resp.status_code == 200 else None
        call = provider.count_chat_prompt_tokens.call_args
        cell["wire"] = _roles_shape(call.kwargs["messages"]) if call else None
    else:
        call = provider.chat.call_args
        cell["wire"] = _roles_shape(call.kwargs["messages"]) if call else None
    return cell


@pytest.mark.asyncio
async def test_matrix(services_with_chat_model, _auth_token) -> None:  # noqa: F811
    out: dict[str, Any] = {"lilbee_file": lilbee.__file__}
    for name in SCEN:
        for vision in (True, False):
            for mode in ("json", "stream", "count"):
                key = f"{name}|{'vision' if vision else 'text'}|{mode}"
                out[key] = await _cell(services_with_chat_model, name, vision, mode)
    with open(os.environ["PROBE_OUT"], "w") as f:
        json.dump(out, f, indent=1, sort_keys=True)

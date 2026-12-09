"""Acceptance rows for #1734: images in tool results and non-user turns, and ingest.

Copied to tests/test_accept_1734.py of a clone at origin/main and run with
``pytest -s``. It sends requests through the real Litestar routes (the Anthropic
``/v1/messages`` and ``/v1/messages/count_tokens`` routes, and the OpenAI-compatible
``/v1/chat/completions`` route as a context that must not change) to a fake engine
that records the wire messages it receives. The engine is the provider seam, the last
lilbee-owned hop; a real llama-server is not started (owed on a vision host).

The oracle is the table in rulings/1734.md, written here as plain data: it never calls
the translator. Every row prints one ``ROW`` line. A FIX row is expected to be red at
the base. A HOLD row must be green at the base and at the head. An OPEN row is a cell
the issue leaves to the owner: it asserts the base value and is never counted red.
"""

from __future__ import annotations

import base64
import json
import os
from dataclasses import dataclass
from typing import Any
from unittest.mock import MagicMock

import pytest
from litestar import Litestar
from litestar.testing import AsyncTestClient

from lilbee.app.services import set_services
from lilbee.providers.base import IMAGE_TOKEN_ESTIMATE, ChatResult, FinishReason, byte_token_estimate
from lilbee.server import auth as _auth_mod
from lilbee.server.anthropic_api.routes import COUNT_ACCURACY_HEADER, anthropic_router
from lilbee.server.chat_completions_api.routes import completions_router
from lilbee.server.chat_dispatch.concurrency import chat_gate

REF = "vendor/Model-GGUF/model-Q4.gguf"
DROPPED = "x-lilbee-images-dropped"
MEDIA = ["image/png", "image/jpeg", "image/gif", "image/webp"]


# ---------------------------------------------------------------- inputs


class Images:
    """Hands out distinct base64 images, so an image on the wire names its input."""

    def __init__(self) -> None:
        self.n = 0

    def next(self) -> tuple[str, str]:
        self.n += 1
        media = MEDIA[self.n % len(MEDIA)]
        return media, base64.b64encode(f"image-{self.n}".encode()).decode()


def a_image(media: str, data: str) -> dict[str, Any]:
    return {"type": "image", "source": {"type": "base64", "media_type": media, "data": data}}


def w_image(media: str, data: str) -> dict[str, Any]:
    return {"type": "image_url", "image_url": {"url": f"data:{media};base64,{data}"}}


def text(s: str) -> dict[str, Any]:
    return {"type": "text", "text": s}


# One tool result: a kind name and the items of its content. "T" is text, "I" an image.
TOOL_KINDS: dict[str, list[str] | str | None] = {
    "str": "plain",
    "none": None,
    "T": ["T"],
    "TI": ["T", "I"],
    "I": ["I"],
    "II": ["I", "I"],
    "TIT": ["T", "I", "T"],
}
EXTRAS: dict[str, list[str]] = {"none": [], "T": ["T"], "I": ["I"], "IT": ["I", "T"]}


@dataclass
class Case:
    """One generated Anthropic conversation and what the oracle expects of it."""

    cid: str
    body: dict[str, Any]
    vision: bool
    stream: bool
    results: list[dict[str, Any]]  # per tool result: id, texts, images
    extras: list[tuple[str, Any]]  # ("T", text) or ("I", (media, data))

    @property
    def tool_images(self) -> int:
        return sum(len(r["images"]) for r in self.results)

    @property
    def extra_images(self) -> int:
        return sum(1 for k, _ in self.extras if k == "I")


def build_case(kinds: list[str], extras: str, vision: bool, stream: bool) -> Case:
    imgs = Images()
    results: list[dict[str, Any]] = []
    blocks: list[dict[str, Any]] = []
    for i, kind in enumerate(kinds):
        tid = f"toolu_{i + 1}"
        spec = TOOL_KINDS[kind]
        texts: list[str] = []
        images: list[tuple[str, str]] = []
        block: dict[str, Any] = {"type": "tool_result", "tool_use_id": tid}
        if isinstance(spec, str):
            texts.append(f"{tid}-out")
            block["content"] = texts[0]
        elif spec is not None:
            content: list[dict[str, Any]] = []
            for item in spec:
                if item == "T":
                    texts.append(f"{tid}-t{len(texts)}")
                    content.append(text(texts[-1]))
                else:
                    media, data = imgs.next()
                    images.append((media, data))
                    content.append(a_image(media, data))
            block["content"] = content
        results.append({"id": tid, "texts": texts, "images": images})
        blocks.append(block)
    extra_items: list[tuple[str, Any]] = []
    for item in EXTRAS[extras]:
        if item == "T":
            extra_items.append(("T", "extra-text"))
            blocks.append(text("extra-text"))
        else:
            media, data = imgs.next()
            extra_items.append(("I", (media, data)))
            blocks.append(a_image(media, data))
    calls = [
        {"type": "tool_use", "id": r["id"], "name": "look", "input": {"n": 1}} for r in results
    ]
    body = {
        "model": REF,
        "max_tokens": 64,
        "stream": stream,
        "messages": [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": [text("calling"), *calls]},
            {"role": "user", "content": blocks},
        ],
    }
    cid = f"{'+'.join(kinds)}/{extras}/{'vision' if vision else 'text'}/{'sse' if stream else 'json'}"
    return Case(cid, body, vision, stream, results, extra_items)


# ---------------------------------------------------------------- oracle


def label(tid: str) -> dict[str, Any]:
    return {"type": "label", "id": tid}


def expected_skeleton(case: Case) -> list[list[Any]]:
    """The wire the rule asks for, as role-level tuples (see rulings/1734.md, the rule)."""
    out: list[list[Any]] = [
        ["user", [text("q")]],
        ["assistant", "calling", [r["id"] for r in case.results]],
    ]
    for r in case.results:
        out.append(["tool", r["id"], "".join(r["texts"])])
    parts: list[dict[str, Any]] = []
    if case.vision:
        for r in case.results:
            if r["images"]:
                parts.append(label(r["id"]))
                parts.extend(w_image(m, d) for m, d in r["images"])
    for kind, value in case.extras:
        if kind == "T":
            parts.append(text(value))
        elif case.vision:
            parts.append(w_image(*value))
    if parts:
        out.append(["user", parts])
    return out


def expected_dropped(case: Case) -> int:
    return case.extra_images + case.tool_images if not case.vision else 0


def _parts(content: Any) -> list[dict[str, Any]]:
    if isinstance(content, str):
        return [text(content)] if content else []
    return [p for p in content or [] if not (p["type"] == "text" and not p["text"])]


def skeleton(wire: list[dict[str, Any]]) -> list[list[Any]]:
    """The wire messages as role-level tuples; adjacent user messages merge, empty ones go."""
    out: list[list[Any]] = []
    for msg in wire:
        role = msg["role"]
        if role == "tool":
            content = msg.get("content")
            flat = content if isinstance(content, str) else "".join(
                p["text"] for p in content or [] if p["type"] == "text"
            )
            out.append(["tool", msg["tool_call_id"], flat])
        elif role == "assistant":
            parts = _parts(msg.get("content"))
            calls = [c["id"] for c in msg.get("tool_calls") or []]
            out.append(["assistant", "".join(p["text"] for p in parts if p["type"] == "text"), calls])
        else:
            parts = _parts(msg.get("content"))
            if not parts:
                continue
            if out and out[-1][0] == "user":
                out[-1][1] = out[-1][1] + parts
            else:
                out.append(["user", list(parts)])
    return out


def same_parts(actual: list[dict[str, Any]], expected: list[dict[str, Any]]) -> bool:
    if len(actual) != len(expected):
        return False
    for got, want in zip(actual, expected, strict=True):
        if want["type"] == "label":
            if got["type"] != "text" or want["id"] not in got["text"]:
                return False
        elif got != want:
            return False
    return True


def same_skeleton(actual: list[list[Any]], expected: list[list[Any]]) -> bool:
    if len(actual) != len(expected):
        return False
    for got, want in zip(actual, expected, strict=True):
        if got[0] != want[0]:
            return False
        if got[0] == "user":
            if not same_parts(got[1], want[1]):
                return False
        elif got != want:
            return False
    return True


def image_parts_in(wire: list[dict[str, Any]]) -> int:
    return sum(
        1
        for m in wire
        if isinstance(m.get("content"), list)
        for p in m["content"]
        if p.get("type") == "image_url"
    )


# ---------------------------------------------------------------- fake engine


class Stream:
    def __init__(self, frames: list[str]) -> None:
        self._frames = list(frames)

    def __iter__(self) -> Stream:
        return self

    def __next__(self) -> str:
        if not self._frames:
            raise StopIteration
        return self._frames.pop(0)

    def close(self) -> None:
        pass


class FakeEngine:
    """A provider that records the wire messages of each chat call it receives."""

    def __init__(self, vision: bool, count_value: int | None = None) -> None:
        self.received: list[list[dict[str, Any]]] = []
        provider = MagicMock()
        provider.chat.side_effect = self._chat
        provider.supports_tools.return_value = False
        provider.max_concurrent_chats.return_value = 1
        provider.served_chat_ctx.return_value = None
        provider.estimate_chat_tokens.side_effect = lambda t, *, model=None: byte_token_estimate(t)
        provider.get_capabilities.return_value = ["completion", "vision"] if vision else ["completion"]
        if count_value is None:
            provider.count_chat_prompt_tokens.side_effect = NotImplementedError
        else:
            provider.count_chat_prompt_tokens.return_value = count_value
        self.provider = provider

    def _chat(self, **kwargs: Any) -> Any:
        self.received.append(json.loads(json.dumps(kwargs["messages"])))
        if kwargs.get("stream"):
            return Stream(["he", "llo"])
        return ChatResult(text="hello", tool_calls=(), finish_reason=FinishReason.STOP)


ALL_SERVICES: list[Any] = []


def install(engine: FakeEngine) -> Any:
    from tests.conftest import make_mock_services

    manifest = MagicMock()
    manifest.ref = REF
    manifest.task = "chat"
    manifest.downloaded_at = "2026-05-15T00:00:00+00:00"
    services = make_mock_services(provider=engine.provider)
    services.registry.list_installed = MagicMock(return_value=[manifest])
    services.known_models.refs = MagicMock(return_value={REF})
    services.known_models.resolve = MagicMock(side_effect=lambda m: m if m == REF else None)
    set_services(services)
    ALL_SERVICES.append(services)
    chat_gate.cache_clear()
    return services


# ---------------------------------------------------------------- rows


class Rows:
    def __init__(self) -> None:
        self.items: list[tuple[str, str, bool, str]] = []
        self.requests = 0

    def add(self, rid: str, kind: str, ok: bool, expected: str, actual: str) -> None:
        self.items.append((rid, kind, ok, f"expected={expected[:160]} actual={actual[:200]}"))

    def show(self) -> tuple[int, int]:
        red = 0
        for rid, kind, ok, detail in self.items:
            status = "OK" if ok else "RED"
            if kind == "OPEN":
                status = "OPEN-" + status
            elif not ok:
                red += 1
            print(f"ROW {kind} {status} {rid} {detail}")
        return red, len(self.items)


async def post(client: Any, path: str, body: dict[str, Any]) -> Any:
    chat_gate.cache_clear()
    headers = {"Authorization": f"Bearer {_auth_mod.session_manager.token}"}
    return await client.post(path, json=body, headers=headers)


def drop_count(resp: Any) -> int:
    return int(resp.headers.get(DROPPED, "0"))


def short(skel: list[list[Any]]) -> str:
    return json.dumps(
        [[m[0], [p["type"] for p in m[1]]] if m[0] == "user" else m[:2] for m in skel]
    )


async def anthropic_cases(client: Any, rows: Rows) -> None:
    kinds = list(TOOL_KINDS)
    singles = [[k] for k in kinds]
    pairs = [[a, b] for a in kinds for b in kinds]
    for vision in (True, False):
        for stream in (False, True):
            plans = [(ks, ex) for ks in singles for ex in EXTRAS] + [
                (ks, ex) for ks in pairs for ex in ("none", "T")
            ]
            for ks, ex in plans:
                case = build_case(ks, ex, vision, stream)
                engine = FakeEngine(vision)
                install(engine)
                resp = await post(client, "/v1/messages", case.body)
                rows.requests += 1
                changed = vision and case.tool_images > 0
                kind = "FIX" if changed else "HOLD"
                want_skel = expected_skeleton(case)
                got_skel = skeleton(engine.received[0]) if engine.received else []
                ok = (
                    resp.status_code == 200
                    and drop_count(resp) == expected_dropped(case)
                    and same_skeleton(got_skel, want_skel)
                )
                rows.add(
                    f"MSG {case.cid}",
                    kind,
                    ok,
                    f"200 dropped={expected_dropped(case)} {short(want_skel)}",
                    f"{resp.status_code} dropped={drop_count(resp)} {short(got_skel)}",
                )


def build_tool_image_body(kind: str, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    """One tool result holding a text and one image block, the image built by *kind*."""
    media, data = Images().next()
    image: dict[str, Any] = a_image(media, data)
    if kind == "url":
        image = {"type": "image", "source": {"type": "url", "url": "http://127.0.0.1:9/x.png"}}
    elif kind == "bad_media":
        image = a_image("text/plain", data)
    elif kind == "bad_b64":
        image = a_image(media, "%%not-base64%%")
    elif kind == "no_data":
        image = a_image(media, "")
    elif kind == "null_source":
        image = {"type": "image", "source": None}
    result = {
        "type": "tool_result",
        "tool_use_id": "toolu_1",
        "content": [text("seen"), image],
    }
    return {
        "model": REF,
        "max_tokens": 64,
        "messages": [
            {"role": "user", "content": "q"},
            {
                "role": "assistant",
                "content": [{"type": "tool_use", "id": "toolu_1", "name": "look", "input": {}}],
            },
            {"role": "user", "content": [result]},
        ],
    }


async def bad_source_cases(client: Any, rows: Rows) -> None:
    for kind in ("url", "bad_media", "bad_b64", "no_data", "null_source"):
        for vision in (True, False):
            for stream in (False, True):
                body = build_tool_image_body(kind)
                body["stream"] = stream
                engine = FakeEngine(vision)
                install(engine)
                resp = await post(client, "/v1/messages", body)
                rows.requests += 1
                err = resp.json().get("error", {}).get("type") if resp.status_code != 200 else None
                ok = resp.status_code == 400 and err == "invalid_request_error"
                rows.add(
                    f"BADSRC tool_result/{kind}/{'vision' if vision else 'text'}/{'sse' if stream else 'json'}",
                    "FIX",
                    ok and not engine.received,
                    "400 invalid_request_error, nothing sent to the engine",
                    f"{resp.status_code} {err} sent={len(engine.received)}",
                )
                # Control: the same image as a user-turn block is a 400 at the base (#1831).
                top = build_tool_image_body(kind)
                content = top["messages"][2]["content"][0]["content"][1]
                top["messages"][2]["content"] = [text("hi"), content]
                top["messages"] = [top["messages"][0], top["messages"][2]]
                top["stream"] = stream
                engine = FakeEngine(vision)
                install(engine)
                resp = await post(client, "/v1/messages", top)
                rows.requests += 1
                rows.add(
                    f"BADSRC user_turn/{kind}/{'vision' if vision else 'text'}/{'sse' if stream else 'json'}",
                    "HOLD",
                    resp.status_code == 400 and not engine.received,
                    "400, nothing sent to the engine",
                    f"{resp.status_code} sent={len(engine.received)}",
                )
    # A block type the server does not know is dropped and is not an image: unchanged.
    for vision in (True, False):
        body = build_tool_image_body("ok")
        body["messages"][2]["content"][0]["content"][1] = {"type": "document", "source": {}}
        engine = FakeEngine(vision)
        install(engine)
        resp = await post(client, "/v1/messages", body)
        rows.requests += 1
        sent = skeleton(engine.received[0]) if engine.received else []
        rows.add(
            f"UNKNOWN-BLOCK tool_result/{'vision' if vision else 'text'}",
            "HOLD",
            resp.status_code == 200 and drop_count(resp) == 0 and image_parts_in(engine.received[0]) == 0
            and ["tool", "toolu_1", "seen"] in sent,
            "200 dropped=0 tool text 'seen' no image",
            f"{resp.status_code} dropped={drop_count(resp)} {short(sent)}",
        )


async def edge_cases(client: Any, rows: Rows) -> None:
    media, data = Images().next()
    only = {
        "model": REF,
        "max_tokens": 64,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_1",
                        "content": [a_image(media, data)],
                    }
                ],
            }
        ],
    }
    for vision in (True, False):
        engine = FakeEngine(vision)
        install(engine)
        resp = await post(client, "/v1/messages", only)
        rows.requests += 1
        sent = skeleton(engine.received[0]) if engine.received else []
        if vision:
            want = [["tool", "toolu_1", ""], ["user", [label("toolu_1"), w_image(media, data)]]]
            ok = resp.status_code == 200 and same_skeleton(sent, want) and drop_count(resp) == 0
            exp = "200 dropped=0 tool '' then user[label,image]"
        else:
            ok = resp.status_code == 400 and not engine.received
            exp = "400 (the request holds only images), nothing sent"
        rows.add(
            f"ONLY-TOOL-IMAGE {'vision' if vision else 'text'}",
            "FIX" if vision else "HOLD",
            ok,
            exp,
            f"{resp.status_code} dropped={drop_count(resp)} {short(sent)}",
        )

    # Strict-alternation templates: the wire goes through the engine layer's own rewrite.
    from lilbee.providers.fleet.normalize import to_alternating

    case = build_case(["TI", "I"], "T", True, False)
    engine = FakeEngine(True)
    install(engine)
    await post(client, "/v1/messages", case.body)
    rows.requests += 1
    wire = engine.received[0] if engine.received else []
    rewritten = [dict(m) for m in to_alternating(wire)]
    roles = [m["role"] for m in rewritten]
    alternates = all(a != b for a, b in zip(roles, roles[1:], strict=False))
    rows.add(
        "STRICT-ALTERNATION TI+I/T vision",
        "FIX",
        image_parts_in(rewritten) == case.tool_images and alternates,
        f"{case.tool_images} image parts survive the rewrite, roles alternate",
        f"images={image_parts_in(rewritten)} roles={roles}",
    )

    # OPEN cells: a non-user role the issue names but the contract does not allow an image in.
    for role in ("assistant", "system"):
        media, data = Images().next()
        body = {
            "model": REF,
            "max_tokens": 64,
            "messages": [
                {"role": "user", "content": "q"},
                {"role": role, "content": [text(f"{role}-text"), a_image(media, data)]},
                {"role": "user", "content": "next"},
            ],
        }
        engine = FakeEngine(True)
        install(engine)
        resp = await post(client, "/v1/messages", body)
        rows.requests += 1
        rows.add(
            f"OPEN-ROLE {role}/vision",
            "OPEN",
            resp.status_code == 200
            and drop_count(resp) == 1
            and image_parts_in(engine.received[0]) == 0,
            "base value: 200 dropped=1 no image on the wire (owner question 2)",
            f"{resp.status_code} dropped={drop_count(resp)} images={image_parts_in(engine.received[0]) if engine.received else 'n/a'}",
        )


async def count_cases(client: Any, rows: Rows) -> None:
    for vision in (True, False):
        for value in (100, None):
            counts: dict[str, tuple[int, str]] = {}
            for label_name, n_images in (("noimage", 0), ("one", 1), ("two", 2)):
                content: list[dict[str, Any]] = [text("seen")]
                imgs = Images()
                for _ in range(n_images):
                    content.append(a_image(*imgs.next()))
                body = {
                    "model": REF,
                    "messages": [
                        {"role": "user", "content": "q"},
                        {
                            "role": "assistant",
                            "content": [
                                {"type": "tool_use", "id": "toolu_1", "name": "look", "input": {}}
                            ],
                        },
                        {
                            "role": "user",
                            "content": [
                                {"type": "tool_result", "tool_use_id": "toolu_1", "content": content}
                            ],
                        },
                    ],
                }
                install(FakeEngine(vision, count_value=value))
                resp = await post(client, "/v1/messages/count_tokens", body)
                rows.requests += 1
                if resp.status_code == 200:
                    counts[label_name] = (
                        resp.json()["input_tokens"],
                        resp.headers.get(COUNT_ACCURACY_HEADER, ""),
                    )
                else:
                    counts[label_name] = (-resp.status_code, "")
            base_n, base_acc = counts["noimage"]
            for name, n_images in (("one", 1), ("two", 2)):
                got, acc = counts[name]
                delta = got - base_n
                if vision:
                    ok = delta >= IMAGE_TOKEN_ESTIMATE * n_images and acc == "estimated"
                    exp = f"delta >= {IMAGE_TOKEN_ESTIMATE * n_images}, accuracy estimated"
                else:
                    ok = delta == 0 and acc == base_acc
                    exp = f"delta == 0, accuracy {base_acc}"
                rows.add(
                    f"COUNT tool_result/{name}/{'vision' if vision else 'text'}/{'exact-engine' if value else 'estimate-engine'}",
                    "FIX" if vision else "HOLD",
                    ok,
                    exp,
                    f"delta={delta} accuracy={acc}",
                )


async def completions_cases(client: Any, rows: Rows) -> None:
    """The OpenAI-compatible route is a context that must not change."""
    path = "/v1/chat/completions"
    call = {"id": "c1", "type": "function", "function": {"name": "look", "arguments": "{}"}}
    for vision in (True, False):
        v = "vision" if vision else "text"
        media, data = Images().next()
        part = w_image(media, data)
        tests: list[tuple[str, list[dict[str, Any]], int, int]] = [
            # id, messages, expected status, expected dropped
            ("user-image", [{"role": "user", "content": [text("q"), part]}], 200, 0 if vision else 1),
            (
                "tool-image",
                [
                    {"role": "user", "content": "q"},
                    {"role": "assistant", "content": None, "tool_calls": [call]},
                    {"role": "tool", "tool_call_id": "c1", "content": [text("seen"), part]},
                ],
                200,
                1,
            ),
            (
                "assistant-image",
                [
                    {"role": "user", "content": "q"},
                    {"role": "assistant", "content": [text("a"), part]},
                    {"role": "user", "content": "next"},
                ],
                200,
                1,
            ),
            (
                "user-url-image",
                [
                    {
                        "role": "user",
                        "content": [
                            text("q"),
                            {"type": "image_url", "image_url": {"url": "http://127.0.0.1:9/x.png"}},
                        ],
                    }
                ],
                400,
                0,
            ),
        ]
        for tid, messages, status, dropped in tests:
            for stream in (False, True):
                engine = FakeEngine(vision)
                install(engine)
                resp = await post(
                    client, path, {"model": REF, "messages": messages, "stream": stream}
                )
                rows.requests += 1
                sent = engine.received[0] if engine.received else []
                if status == 200:
                    images = image_parts_in(sent)
                    want_images = 1 if (tid == "user-image" and vision) else 0
                    ok = (
                        resp.status_code == 200
                        and drop_count(resp) == dropped
                        and images == want_images
                    )
                    actual = f"{resp.status_code} dropped={drop_count(resp)} images={images}"
                    exp = f"200 dropped={dropped} images={want_images}"
                else:
                    ok = resp.status_code == status and not engine.received
                    actual = f"{resp.status_code} sent={len(engine.received)}"
                    exp = f"{status}, nothing sent"
                rows.add(
                    f"OPENAI {tid}/{v}/{'sse' if stream else 'json'}", "HOLD", ok, exp, actual
                )


def library_rows(rows: Rows, documents: Any) -> None:
    """Default ingest: no request that carries images adds anything to the library."""
    assert ALL_SERVICES, "no request was made"
    print(f"INGEST-CHECK services={len(ALL_SERVICES)}")
    writes = [
        c[0]
        for services in ALL_SERVICES
        for c in services.store.mock_calls
        if any(w in c[0] for w in ("add", "insert", "upsert", "write", "delete"))
    ]
    held = sorted(p.name for p in documents.rglob("*") if p.is_file())
    rows.add(
        "INGEST-DEFAULT documents folder after every image request",
        "HOLD",
        not held,
        "no file in the documents folder",
        f"files={held[:5]}",
    )
    rows.add(
        "INGEST-DEFAULT store writes after every image request",
        "HOLD",
        not writes,
        "no store write",
        f"writes={writes[:5]}",
    )
    for cell in (
        "agent image, setting on, Anthropic user turn",
        "agent image, setting on, Anthropic tool result",
        "agent image, setting on, OpenAI-compatible route",
        "same image sent twice, setting on",
        "image to a model without vision, setting on",
    ):
        rows.add(
            f"INGEST-ON {cell}",
            "OPEN",
            True,
            "owner question 1: no setting exists; no cell is asserted",
            "not run",
        )


# ---------------------------------------------------------------- the test


@pytest.fixture
def _auth():
    previous = _auth_mod.session_manager.token
    previous_init = _auth_mod.session_manager._initialized
    _auth_mod.session_manager.token = "test-token-" + "x" * 40
    _auth_mod.session_manager._initialized = True
    yield
    _auth_mod.session_manager.token = previous
    _auth_mod.session_manager._initialized = previous_init
    set_services(None)


async def test_accept_1734(_auth, monkeypatch, tmp_path):
    from lilbee.core.config import cfg

    documents = tmp_path / "documents"
    documents.mkdir()
    monkeypatch.setattr(cfg, "chat_model", REF)
    monkeypatch.setattr(cfg, "documents_dir", documents)
    print("LILBEE_FILE", os.path.dirname(__import__("lilbee").__file__))
    rows = Rows()
    app = Litestar(route_handlers=[anthropic_router, completions_router], logging_config=None)
    async with AsyncTestClient(app) as client:
        await anthropic_cases(client, rows)
        await bad_source_cases(client, rows)
        await edge_cases(client, rows)
        await count_cases(client, rows)
        await completions_cases(client, rows)
        library_rows(rows, documents)
    red, total = rows.show()
    fix = [r for r in rows.items if r[1] == "FIX"]
    hold = [r for r in rows.items if r[1] == "HOLD"]
    opened = [r for r in rows.items if r[1] == "OPEN"]
    print(
        f"SUMMARY requests={rows.requests} rows={total} "
        f"fix_red={sum(1 for r in fix if not r[2])}/{len(fix)} "
        f"hold_red={sum(1 for r in hold if not r[2])}/{len(hold)} "
        f"open_red={sum(1 for r in opened if not r[2])}/{len(opened)}"
    )
    assert red == 0, f"{red} rows red"

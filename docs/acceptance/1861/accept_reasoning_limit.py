"""Acceptance rows for #1861: the reasoning limit in tokens, derived from room and time.

Run from the repository root with the project venv:

    PYTHONPATH=src:. python docs/acceptance/1861/accept_reasoning_limit.py

The oracle is ``expected_limit`` below and the engine contract of the pinned
llama.cpp: a chat body may carry ``thinking_budget_tokens`` and ``reasoning_control``,
and ``POST .../v1/chat/completions/control`` ends the thinking of a live completion.
A fake engine serves that contract over HTTP, so no model is needed. Each row is
printed as GREEN, RED or OPEN (the issue leaves the answer open, nothing is asserted).
"""

# The data directory must be set before lilbee is imported.
# The fake engine's numbers are the row inputs.
# ruff: noqa: E402, I001, PLR2004

from __future__ import annotations

import asyncio
import base64
import itertools
import json
import logging
import os
import re
import struct
import sys
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import tests._suite_data_root  # noqa: F401  # must run before lilbee loads

os.environ["LILBEE_NO_SPLASH"] = "1"
_DATA = os.environ["LILBEE_DATA"]

from litestar import Litestar
from litestar.testing import TestClient
from typer.testing import CliRunner

from lilbee.app.services import set_services
from lilbee.cli import app as cli_app
from lilbee.core.config import cfg
from lilbee.providers.base import NoAnswerError
from lilbee.providers.engine_params import chat_options_to_kwargs
from lilbee.providers.fleet.client import LlamaServerClient
from lilbee.providers.fleet.engines import llama, mlx
from lilbee.server import auth as auth_mod
from lilbee.server.anthropic_api.routes import anthropic_router
from lilbee.server.chat_completions_api.routes import completions_router
from lilbee.server.routes.search import (
    ask_route,
    ask_stream_route,
    chat_route,
    chat_stream_route,
)
from tests.server.chat_completions_api.test_routes import (
    INSTALLED_REF,
    _installed_chat_model,
    _services_with,
)

# The rule's constants. The reserve and the margin are the ones the context fit already uses.
ANSWER_RESERVE = 1024
MARGIN = 128
CEILING = 64_000
DEFAULT_SECONDS = 900

PROMPT_MARK = "<<rendered-prompt>>"
QUESTION = "how often is the filter changed?"
ANSWER = "every five thousand kilometres"
WORD = "abcd "
SERVED_MODEL = "accept-served-model"

RESULTS: list[tuple[str, str, str]] = []


def expected_limit(
    ctx: int, prompt: int, max_tokens: int | None, setting: int | None, request: int | None
) -> int:
    """The reasoning tokens lilbee must allow. *setting* None means unset and 0 means no limit."""
    free = ctx - prompt - MARGIN
    if max_tokens is not None:
        free = min(free, max_tokens)
    room = max(0, free - min(ANSWER_RESERVE, free // 4)) if free > 0 else 0
    values = [v for v in (setting, request) if v]
    if values:
        return min(room, *values)
    if setting == 0:
        return room
    return min(room, CEILING)


def row(name: str, check: Callable[[], str | None]) -> None:
    """Record one row; *check* returns None when green, else the reason."""
    try:
        reason = check()
    except Exception as exc:  # a missing setting or route is a red row, not a stopped run
        reason = f"{type(exc).__name__}: {exc}"
    state = "GREEN" if reason is None else "RED"
    RESULTS.append((state, name, "" if reason is None else " ".join(str(reason).split())[:160]))


def open_row(name: str, question: str) -> None:
    RESULTS.append(("OPEN", name, question))


@dataclass
class Scene:
    """What the fake engine does, and what it was asked."""

    prompt_tokens: int = 500
    think: int = 50
    delay: float = 0.0
    reasoning_field: str = "reasoning_content"
    chats: list[dict[str, Any]] = field(default_factory=list)
    controls: list[dict[str, Any]] = field(default_factory=list)
    stop: threading.Event = field(default_factory=threading.Event)


SCENE = Scene()


class Engine(BaseHTTPRequestHandler):
    """The routes of llama-server that lilbee's chat client calls."""

    def log_message(self, *args: Any) -> None:
        pass

    def _send(self, body: dict[str, Any]) -> None:
        data = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        self._send({"data": [], "default_generation_settings": {}})

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])) or b"{}")
        if self.path.endswith("/chat/completions/control"):
            SCENE.controls.append(body)
            SCENE.stop.set()
            self._send({"success": True})
        elif self.path.endswith("/apply-template"):
            self._send({"prompt": PROMPT_MARK})
        elif self.path.endswith("/tokenize"):
            text = str(body.get("content", ""))
            count = SCENE.prompt_tokens if text == PROMPT_MARK else max(1, len(text) // 4)
            self._send({"tokens": [0] * count})
        elif self.path.endswith("/embeddings"):
            SCENE.chats.append(body)
            vector = base64.b64encode(struct.pack("<2f", 0.1, 0.2)).decode()
            self._send({"data": [{"index": 0, "embedding": vector}]})
        elif body.get("max_tokens") == 1:
            self._send({"choices": [{"message": {"content": "a"}, "finish_reason": "stop"}]})
        else:
            SCENE.chats.append(body)
            self._chat(body)

    def _pieces(self, body: dict[str, Any]) -> Iterator[tuple[str, str]]:
        """(field, text) deltas, applying the engine's budget and control rules."""
        budget = body.get("thinking_budget_tokens", -1)
        forced = False
        for index in range(SCENE.think):
            if (budget >= 0 and index >= budget) or SCENE.stop.is_set():
                forced = True
                break
            if SCENE.delay:
                time.sleep(SCENE.delay)
            yield SCENE.reasoning_field, WORD
        if forced and body.get("reasoning_budget_message"):
            yield SCENE.reasoning_field, str(body["reasoning_budget_message"])
        yield "content", ANSWER

    def _chat(self, body: dict[str, Any]) -> None:
        usage = {"prompt_tokens": SCENE.prompt_tokens, "completion_tokens": SCENE.think}
        if not body.get("stream"):
            parts: dict[str, str] = {SCENE.reasoning_field: "", "content": ""}
            for key, text in self._pieces(body):
                parts[key] += text
            message = {"role": "assistant", **parts}
            self._send(
                {
                    "id": "cmpl-1",
                    "choices": [{"message": message, "finish_reason": "stop"}],
                    "usage": usage,
                }
            )
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()
        try:
            for key, text in self._pieces(body):
                chunk = {"id": "cmpl-1", "choices": [{"index": 0, "delta": {key: text}}]}
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                self.wfile.flush()
            done = {
                "id": "cmpl-1",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                "usage": usage,
            }
            self.wfile.write(f"data: {json.dumps(done)}\n\ndata: [DONE]\n\n".encode())
        except (BrokenPipeError, ConnectionResetError):
            pass


class Logs(logging.Handler):
    """The warnings lilbee writes during one scene."""

    def __init__(self) -> None:
        super().__init__(logging.WARNING)
        self.lines: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.lines.append(record.getMessage())


LOGS = Logs()


@contextmanager
def configured(**values: Any) -> Iterator[None]:
    """Set config fields for one row, then restore every field."""
    snapshot = cfg.model_copy()
    try:
        for name, value in values.items():
            setattr(cfg, name, value)
        yield
    finally:
        for name in type(cfg).model_fields:
            setattr(cfg, name, getattr(snapshot, name))


def warned(*words: str) -> list[str]:
    """Warnings that name the served model and hold every word of *words* whole."""
    return [
        line
        for line in LOGS.lines
        if (SERVED_MODEL in line or INSTALLED_REF in line)
        and all(re.search(rf"\b{re.escape(word)}\b", line.replace(",", "")) for word in words)
    ]


def wire(url: str, ctx: int, profile: Any = llama._PROFILE) -> MagicMock:
    """Services whose provider is the real engine client in front of the fake engine."""
    # A CLI row reloads the config, so every scene sets these again.
    cfg.chat_model = INSTALLED_REF
    cfg.chat_mode = "chat"
    cfg.show_reasoning = True
    SCENE.reasoning_field = profile.reasoning_field or "reasoning_content"
    client = LlamaServerClient(
        url, SERVED_MODEL, lift_reasoning=True, chat_ctx=ctx, profile=profile
    )

    def chat(
        messages: Any,
        *,
        stream: bool = False,
        options: dict[str, Any] | None = None,
        model: str | None = None,
        tools: Any = None,
        tool_choice: Any = None,
    ) -> Any:
        opts = chat_options_to_kwargs(options or {}) or None
        call = client.chat_stream_items if stream else client.chat_result
        return call(messages, tools=tools, tool_choice=tool_choice, options=opts)

    provider = MagicMock()
    provider.chat.side_effect = chat
    provider.count_chat_prompt_tokens.side_effect = lambda messages, **_: (
        client.count_chat_prompt_tokens(messages)
    )
    provider.count_chat_text_tokens.side_effect = lambda text: max(1, len(text) // 4)
    provider.estimate_chat_tokens.side_effect = lambda text, *, model=None: len(text) // 4
    services = _services_with(provider, [_installed_chat_model()])
    provider.served_chat_ctx.return_value = ctx
    set_services(services)
    return provider


def scene(**values: Any) -> None:
    global SCENE
    SCENE = Scene(**values)
    LOGS.lines.clear()


# ---- Surfaces: each returns (answer text, reasoning text) ----

MESSAGES = [{"role": "user", "content": QUESTION}]


def _h() -> dict[str, str]:
    return {"Authorization": f"Bearer {auth_mod.session_manager.token}"}


def _http() -> TestClient:
    routes = [
        completions_router,
        anthropic_router,
        ask_route,
        ask_stream_route,
        chat_route,
        chat_stream_route,
    ]
    return TestClient(Litestar(route_handlers=routes, logging_config=None))


def _post(path: str, body: dict[str, Any]) -> str:
    with _http() as http:
        response = http.post(path, json=body, headers=_h())
    if response.status_code != 200:
        raise AssertionError(f"HTTP {response.status_code}: {response.text[:120]}")
    return response.text


def searcher_stream() -> str:
    """The call of `lilbee ask`, `lilbee chat` and the TUI."""
    from lilbee.app.services import get_services

    out = []
    for token in get_services().searcher.ask_stream(QUESTION):
        out.append(getattr(token, "content", ""))  # style-check: allow-smell (token union)
    return "".join(out)


def searcher_raw() -> str:
    """The call of `lilbee --json ask`, `/api/ask` and the MCP ask tool."""
    from lilbee.app.services import get_services

    return get_services().searcher.ask_raw(QUESTION).answer


def cli_ask(*flags: str) -> str:
    result = CliRunner().invoke(cli_app, [*flags, "ask", QUESTION])
    if result.exit_code != 0:
        raise AssertionError(f"exit {result.exit_code}: {result.output[-120:]} {result.exception}")
    return result.output


def mcp_ask() -> str:
    from lilbee import mcp_server

    return json.dumps(asyncio.run(mcp_server.ask(question=QUESTION)))


def openai(stream: bool, **extra: Any) -> str:
    body = {"model": INSTALLED_REF, "messages": MESSAGES, "stream": stream, **extra}
    return _post("/v1/chat/completions", body)


def anthropic(stream: bool, budget: int | None = None) -> str:
    body: dict[str, Any] = {
        "model": INSTALLED_REF,
        "max_tokens": 100_000,
        "messages": MESSAGES,
        "stream": stream,
    }
    if budget is not None:
        body["thinking"] = {"type": "enabled", "budget_tokens": budget}
    return _post("/v1/messages", body)


def api(path: str) -> str:
    return _post(path, {"question": QUESTION, "history": []})


SURFACES: dict[str, Callable[[], str]] = {
    "cli-ask": cli_ask,
    "cli-ask-json": lambda: cli_ask("--json"),
    "tui-and-chat": searcher_stream,
    "searcher-raw": searcher_raw,
    "mcp-ask": mcp_ask,
    "openai": lambda: openai(False),
    "openai-stream": lambda: openai(True),
    "messages": lambda: anthropic(False),
    "messages-stream": lambda: anthropic(True),
    "api-ask": lambda: api("/api/ask"),
    "api-ask-stream": lambda: api("/api/ask/stream"),
    "api-chat": lambda: api("/api/chat"),
    "api-chat-stream": lambda: api("/api/chat/stream"),
}


# ---- Rows ----


def budget_grid(url: str) -> None:
    """Every mix of window, prompt, output cap, setting and request value, on the wire."""
    grid = itertools.product(
        (4096, 8192, 32768, 65536, 262144),
        (500, 2000, 8000, 30000),
        (None, 2000, 16384),
        (None, 0, 5000, 30000),
        (None, 5000, 80000),
    )
    for ctx, prompt, max_tokens, setting, request in grid:
        if prompt >= ctx - MARGIN:
            continue
        name = f"wire:ctx={ctx},prompt={prompt},max={max_tokens},set={setting},req={request}"
        want = expected_limit(ctx, prompt, max_tokens, setting, request)
        if request and request > CEILING and want > CEILING:
            open_row(name, "does the ceiling bound a value the user or request sets?")
            continue

        def check(
            ctx: int = ctx,
            prompt: int = prompt,
            max_tokens: int | None = max_tokens,
            setting: int | None = setting,
            request: int | None = request,
            want: int = want,
        ) -> str | None:
            scene(prompt_tokens=prompt, think=0)
            with configured():
                if setting is not None:
                    cfg.max_reasoning_tokens = setting
                options: dict[str, Any] = {}
                if max_tokens is not None:
                    options["num_predict"] = max_tokens
                if request is not None:
                    options["reasoning_budget_tokens"] = request
                provider = wire(url, ctx)
                list(provider.chat(MESSAGES, stream=True, options=options))
            got = SCENE.chats[-1].get("thinking_budget_tokens")
            return None if got == want else f"thinking_budget_tokens {got}, want {want}"

        row(name, check)


def _one_call() -> str | None:
    if len(SCENE.chats) != 1:
        return f"{len(SCENE.chats)} chat requests, want 1"
    if SCENE.controls:
        return "control posted"
    cut = [line for line in LOGS.lines if "reasoning" in line.lower()]
    return f"warning: {cut[0]}" if cut else None


def surface_rows(url: str) -> None:
    """A long turn and a short turn on every surface."""
    for name, call in SURFACES.items():

        def long_turn(call: Callable[[], str] = call) -> str | None:
            # Paced: deltas with no gap trip the SSE stall guard, which no engine does.
            scene(think=20_000, delay=0.0002)
            wire(url, 65536)
            out = call()
            if ANSWER not in out:
                seen = {k: out.count(f"event: {k}\n") for k in ("reasoning", "token", "error")}
                return f"no answer: {len(SCENE.chats)} chat requests, events {seen}"
            return _one_call()

        def wire_budget(call: Callable[[], str] = call) -> str | None:
            scene(think=10, prompt_tokens=8000)
            wire(url, 65536)
            call()
            body = SCENE.chats[-1]
            # An Anthropic request and the OpenAI default both leave max_tokens unbounded here.
            # A messages request with no thinking field turns thinking off: a budget of zero.
            off = name.startswith("messages")
            want = 0 if off else expected_limit(65536, 8000, body.get("max_tokens"), None, None)
            got = body.get("thinking_budget_tokens")
            return None if got == want else f"thinking_budget_tokens {got}, want {want}"

        def short_turn(call: Callable[[], str] = call) -> str | None:
            scene(think=50)
            wire(url, 65536)
            out = call()
            if ANSWER not in out:
                return f"no answer in {out[:80]!r}"
            return _one_call()

        row(f"long-20k-one-call:{name}", long_turn)
        row(f"wire-default:{name}", wire_budget)
        row(f"unchanged-short-turn:{name}", short_turn)


def request_value_rows(url: str) -> None:
    for stream in (False, True):

        def check(stream: bool = stream) -> str | None:
            scene(think=10)
            wire(url, 65536)
            anthropic(stream, budget=5000)
            got = SCENE.chats[-1].get("thinking_budget_tokens")
            return None if got == 5000 else f"thinking_budget_tokens {got}, want 5000"

        row(f"request-value:messages,stream={stream}", check)


def log_rows(url: str) -> None:
    """A turn the limit stops writes one warning with the model, the tokens and the part."""
    cases = (
        ("setting", 65536, 100, None, 100),
        ("request", 65536, None, 2000, 2000),
        ("room", 4096, None, None, expected_limit(4096, 500, None, None, None)),
        ("ceiling", 262144, None, None, CEILING),
    )
    for part, ctx, setting, request, tokens in cases:

        def check(
            part: str = part,
            ctx: int = ctx,
            setting: int | None = setting,
            request: int | None = request,
            tokens: int = tokens,
        ) -> str | None:
            scene(think=tokens + 500)
            with configured():
                if setting is not None:
                    cfg.max_reasoning_tokens = setting
                wire(url, ctx)
                if request is None:
                    searcher_stream()
                else:
                    anthropic(True, budget=request)
            hits = warned(str(tokens), part)
            if len(SCENE.chats) != 1:
                return f"{len(SCENE.chats)} chat requests, want 1"
            return None if len(hits) == 1 else f"warnings: {LOGS.lines[:2]}"

        row(f"log:{part}", check)


def time_rows(url: str) -> None:  # noqa: C901
    """The time part: a slow engine gets a control call; a set value removes it."""

    def slow(setting: int | None, request: int | None) -> None:
        scene(think=200, delay=0.02)
        with configured():
            cfg.max_reasoning_seconds = 1
            if setting is not None:
                cfg.max_reasoning_tokens = setting
            wire(url, 65536)
            if request is None:
                searcher_stream()
            else:
                anthropic(True, budget=request)

    def derived() -> str | None:
        slow(None, None)
        if len(SCENE.controls) != 1 or SCENE.controls[0].get("action") != "reasoning_end":
            return f"controls {SCENE.controls}"
        if SCENE.controls[0].get("id") != "cmpl-1":
            return f"control names {SCENE.controls[0].get('id')}"
        if not SCENE.chats[0].get("reasoning_control"):
            return "request does not arm reasoning_control"
        if len(SCENE.chats) != 1:
            return f"{len(SCENE.chats)} chat requests, want 1"
        return None if len(warned("time")) == 1 else f"warnings {LOGS.lines}"

    def with_value(setting: int | None, request: int | None) -> str | None:
        slow(setting, request)
        return None if not SCENE.controls else f"controls {SCENE.controls}"

    row("time:derived-limit-stops-a-slow-turn", derived)
    row("time:setting-wins", lambda: with_value(50_000, None))
    row("time:request-wins", lambda: with_value(None, 50_000))

    def defaults() -> str | None:
        got = (cfg.max_reasoning_tokens, cfg.max_reasoning_seconds)
        return None if got == (None, DEFAULT_SECONDS) else f"defaults {got}"

    row("config:defaults", defaults)

    def old_name_gone() -> str | None:
        return "max_reasoning_chars still exists" if "max_reasoning_chars" in repr(cfg) else None

    row("config:old-name-removed", old_name_gone)


def other_engine_rows(url: str) -> None:
    """An engine with no budget field: lilbee cuts, and the second call keeps the thinking."""

    def check() -> str | None:
        scene(think=20_000)
        wire(url, 8192, profile=mlx._PROFILE)
        try:
            searcher_stream()
        except NoAnswerError:  # the second request reasons past the limit too
            pass
        else:
            return "a second request that only reasoned ended without an error"
        if "thinking_budget_tokens" in SCENE.chats[0]:
            return "budget sent to an engine that does not read it"
        if len(SCENE.chats) != 2:
            return f"{len(SCENE.chats)} chat requests, want 2"
        sent = json.dumps(SCENE.chats[1]["messages"])
        kept = sent.count(WORD.strip())
        limit = expected_limit(8192, 500, None, None, None)
        return None if limit // 2 < kept <= limit else f"second call carries {kept} of {limit}"

    row("other-engine:cut-keeps-thinking", check)

    def unchanged() -> str | None:
        scene(think=50)
        wire(url, 8192, profile=mlx._PROFILE)
        searcher_stream()
        if "thinking_budget_tokens" in SCENE.chats[0]:
            return "budget sent to an engine that does not read it"
        return _one_call()

    row("unchanged:other-engine-short-turn", unchanged)


def context_rows(url: str) -> None:
    """Requests that are not a user chat turn keep the base body."""

    def embed() -> str | None:
        scene()
        LlamaServerClient(url, "m", profile=llama._PROFILE).embed(["a text"])
        extra = {"thinking_budget_tokens", "reasoning_control"} & set(SCENE.chats[-1])
        return f"embed body carries {extra}" if extra else None

    def plain(lift: bool, options: dict[str, Any]) -> str | None:
        scene(think=0)
        client = LlamaServerClient(url, "m", lift_reasoning=lift, profile=llama._PROFILE)
        client.chat_result(MESSAGES, options=options)
        extra = {"thinking_budget_tokens", "reasoning_control"} & set(SCENE.chats[-1])
        return f"body carries {extra}" if extra else None

    row("unchanged:embed", embed)
    row("unchanged:vision-role", lambda: plain(False, {}))

    def off() -> str | None:
        scene(think=0)
        client = LlamaServerClient(url, "m", lift_reasoning=True, profile=llama._PROFILE)
        client.chat_result(MESSAGES, options={"chat_template_kwargs": {"enable_thinking": False}})
        budget = SCENE.chats[-1].get("thinking_budget_tokens")
        if "reasoning_control" in SCENE.chats[-1]:
            return "a turn with thinking off can be controlled"
        return None if budget == 0 else f"thinking_budget_tokens {budget}, want 0"

    row("thinking-off:budget-zero", off)


def main() -> int:
    server = ThreadingHTTPServer(("127.0.0.1", 0), Engine)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_address[1]}"
    logging.getLogger("lilbee").addHandler(LOGS)
    auth_mod.session_manager.token = "test-token-" + "x" * 40
    auth_mod.session_manager._initialized = True

    cfg.chat_model = INSTALLED_REF
    cfg.chat_mode = "chat"
    cfg.auto_sync = False
    cfg.show_reasoning = True
    cfg.data_root = Path(_DATA)

    budget_grid(url)
    surface_rows(url)
    request_value_rows(url)
    log_rows(url)
    time_rows(url)
    other_engine_rows(url)
    context_rows(url)

    for state, name, reason in RESULTS:
        print(f"{state} {name} {reason}".rstrip())
    states = [state for state, _, _ in RESULTS]
    print(
        f"SUMMARY rows={len(states)} green={states.count('GREEN')} "
        f"red={states.count('RED')} open={states.count('OPEN')}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

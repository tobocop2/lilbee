"""Thin httpx client for one llama-server OpenAI endpoint (local inference)."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import dataclasses
import functools
import itertools
import json
import logging
import math
import re
import socket
import ssl
import sys
import threading
import time
from collections import Counter
from collections.abc import AsyncIterator, Callable, Generator, Iterator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Literal, TypedDict, TypeVar, overload

import httpx
import numpy as np
import numpy.typing as npt

from lilbee.core.config import active_config
from lilbee.core.tokens import cut_to_tokens, estimate_tokens
from lilbee.core.vectors import Vector
from lilbee.providers.base import (
    NO_ANSWER_MESSAGE,
    REASONING_OPTION,
    ChatResult,
    ChatStreamItem,
    ChatToolResult,
    ChosenSeed,
    ClosableIterator,
    CountUnavailableError,
    EngineStalledError,
    FinishReason,
    PromptTooLongError,
    ProviderError,
    ProviderErrorKind,
    ReasoningDelta,
    StreamFinish,
    StructuredOutputRefusedError,
    TokenUsage,
    ToolCall,
    ToolCallDelta,
    WarmTimeoutError,
)
from lilbee.providers.fleet.adapters import LLM_RERANK_CONCURRENCY
from lilbee.providers.fleet.count_gate import ChatCountGate
from lilbee.providers.fleet.engine_install import engine_install_hint
from lilbee.providers.fleet.engines.base import RequestProfile, UpstreamCheck
from lilbee.providers.fleet.launch_gate import STALL_MARKER
from lilbee.providers.fleet.normalize import ChatMessage, to_alternating
from lilbee.providers.fleet.redact import redact_output
from lilbee.providers.fleet.repeat_guard import RepeatedLineGuard
from lilbee.providers.fleet.rerank_pair import RerankPair, cut_longest_first
from lilbee.providers.fleet.swap_manager import (
    RUNNING_PATH,
    UNLOAD_PATH,
    ready_model_ids,
    starting_model_ids,
)
from lilbee.providers.reasoning import ThinkTagSplitter, message_parts
from lilbee.providers.reasoning_limit import (
    BUDGET_MESSAGE,
    STOP_THINKING_PROMPT,
    EngineLimitWatch,
    ReasoningLimit,
    cut_reasoning,
    reasoning_limit,
    recut_result,
    refuse_reasoning,
    refused_message,
    refused_result,
    require_tool_answer,
    strip_reasoning,
)
from lilbee.providers.roles import RerankMode
from lilbee.providers.truncation import note_cut_to_limit, note_truncated
from lilbee.runtime.asyncio_loop import run_main
from lilbee.runtime.cancellation import CancelSignal, TaskCancelledError, wait_abandoned
from lilbee.runtime.daemon_call import DaemonCall
from lilbee.runtime.sleep_hold import PROCESS_HOLD
from lilbee.runtime.vc_runtime import VC_REDIST_URL, dll_not_found_status

# Shown when a stream breaks after its first frame. The client cannot know why.
_STREAM_INTERRUPTED_MESSAGE = (
    "The model server stopped answering and the answer is cut. Send your message again."
)
# Shown when a stream sends its headers and then no frame within the idle bound.
_STREAM_SILENT_MESSAGE = "The model server sent no answer for {wait:g} s, so the request stopped."

# Fleet clients only ever talk to a loopback llama-server over plain HTTP, so TLS is
# never negotiated. httpx still builds a default SSL context per client (loads the
# system CA bundle, ~13 ms each and slower on macOS via the keychain), which is pure
# overhead paid on every fleet reload. Build one minimal context and share it so a
# reload doesn't reload the CA bundle for each replica.
_LOOPBACK_SSL_CONTEXT = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
_LOOPBACK_SSL_CONTEXT.check_hostname = False
_LOOPBACK_SSL_CONTEXT.verify_mode = ssl.CERT_NONE
# Only on Windows does a stream abort close the socket after its shutdown (see abort_streams).
_CLOSE_AFTER_SHUTDOWN = sys.platform == "win32"
# LLM reranker: score each candidate by the yes/no first-token logprob.
_LLM_RERANK_PROMPT = (
    "Judge whether the document is relevant to the query. "
    "Answer with only 'yes' or 'no'.\n\nQuery: {query}\nDocument: {document}"
)
_LLM_RERANK_TOP_LOGPROBS = 20
_YES_LABEL = "yes"
_NO_LABEL = "no"
_LLM_RERANK_NO_VERDICT_ERROR = (
    "The reranker model never answered 'yes' or 'no', so its relevance scores are "
    "unusable. Its chat template does not fit the relevance prompt. Choose a GGUF "
    "built for reranking, set reranker_type to cross_encoder, or adapt "
    "reranker_prompt to the model's expected format."
)
# Max sequences per /v1/embeddings request. Like the in-process backstop, a
# batch is bounded by BOTH the request token budget (the engine's ``request_tokens``,
# else token_cap) and this sequence count: a corpus of many tiny chunks would otherwise pack one
# request past the server's batch/sequence limit and trip a 500.
_EMBED_N_SEQ_MAX = 64
# TEI 1.9.4 refuses a request body past its --payload-limit (default 2,000,000 bytes) with 413.
# For an engine that cuts inputs by its own tokens, the client packs each embed request so that
# its encoded body stays within the limit less the margin, and cuts a single longer input.
_EMBED_PAYLOAD_LIMIT = 2_000_000
_EMBED_BODY_MARGIN = 4096
# The engine's own count in the body that refuses a prompt past the window.
_REFUSED_PROMPT_TOKENS = re.compile(r'"n_prompt_tokens"\s*:\s*(\d+)')
# llama-swap's error body when the spawned llama-server exited before serving.
_UPSTREAM_DIED_MARKER = "exited prematurely"
# llama-swap's error body when a launch did not pass its health wait, and the wait in
# Go's duration form ("2m0s").
_WARM_TIMEOUT_MARKER = "health check timed out"
# What an engine's 400 or 422 says when it cannot build a grammar from the requested schema.
_SCHEMA_REFUSAL_PATTERN = re.compile(r"schema|grammar", re.IGNORECASE)
_HTTP_BAD_REQUEST = 400
_HTTP_UNPROCESSABLE = 422
_SCHEMA_REFUSAL_STATUSES = frozenset({_HTTP_BAD_REQUEST, _HTTP_UNPROCESSABLE})
_WARM_WAIT_PATTERN = re.compile(r"health check timed out after (?:(\d+)h)?(?:(\d+)m)?(?:(\d+)s)?")
_WARM_TIMEOUT_MESSAGE = "The engine for {model} did not finish starting in time."
_STALLED_MESSAGE = (
    "The engine for {model} stopped making progress while it loaded, so lilbee stopped it. "
    "Try again. If it happens again, check the engine log."
)
# llama-server's exit line when the port lilbee picked was taken by the time
# the server bound it (the pick-then-bind gap spans the whole lazy-spawn wait,
# so a passing ephemeral connection can occupy it). The occupation is
# transient: llama-swap re-spawns on the next request against the same port
# and normally binds.
_BIND_FAILURE_MARKER = "couldn't bind HTTP server socket"


class _ChatToolSpecFunction(TypedDict, total=False):
    """The ``function`` payload of an OpenAI tool definition (wire shape)."""

    name: str
    description: str
    parameters: dict[str, Any]


class ChatTool(TypedDict, total=False):
    """One OpenAI tool definition sent in a chat request (wire shape)."""

    type: str
    function: _ChatToolSpecFunction


# Some GGUF chat templates (Mistral-Nemo, Cohere command-r) reject a standard
# OpenAI tool exchange: they require plain user/assistant turns to alternate and
# raise a Jinja exception on the tool role or two same-role turns in a row. Rather
# than fail a real request and parse the engine's error text, the client probes
# the live template once per server with this representative tool exchange: if the
# server rejects it as sent but renders the to_alternating() form, the model is
# flagged so every later request is reshaped up front. Two assistant tool-call
# turns separated by tool results is the minimal shape that trips strict
# alternation; max_tokens=1 keeps the probe to template rendering, not generation.
_ALTERNATION_PROBE_TOOLS: list[ChatTool] = [
    {
        "type": "function",
        "function": {
            "name": "probe",
            "description": "Probe whether the chat template renders a tool exchange.",
            # A single declared property (rather than an empty object) so a grammar
            # that requires at least one parameter still renders the probe call.
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
    }
]
_ALTERNATION_PROBE_MESSAGES: list[ChatMessage] = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "Look something up."},
    {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": "probe-1",
                "type": "function",
                "function": {"name": "probe", "arguments": '{"query": "x"}'},
            }
        ],
    },
    {"role": "tool", "tool_call_id": "probe-1", "content": "first result"},
    {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": "probe-2",
                "type": "function",
                "function": {"name": "probe", "arguments": '{"query": "x"}'},
            }
        ],
    },
    {"role": "tool", "tool_call_id": "probe-2", "content": "second result"},
    {"role": "user", "content": "Summarize."},
]
_ALTERNATION_PROBE_OPTIONS = {"max_tokens": 1}
# A system message that is not first: a template that raises on it (some GGUF
# templates demand the system message at the start) rejects this exchange.
_INNER_SYSTEM_PROBE_MESSAGES: list[ChatMessage] = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "Hello."},
    {"role": "assistant", "content": "Hi."},
    {"role": "system", "content": "Answer in one word."},
    {"role": "user", "content": "Summarize."},
]
# The probe holds _alternation_lock across its request, so it uses a short, bounded
# timeout rather than the chat default: a slow/wedged replica yields an inconclusive
# (transient) result and a re-probe instead of blocking every first chat on the lock.
_ALTERNATION_PROBE_TIMEOUT_S = 30.0
_UPSTREAM_LOG_TAIL_CHARS = 2000
# Lines of the dead engine's own output that an error shows when no log file holds them.
_DEATH_OUTPUT_LINES = 8
_UPSTREAM_LOG_TIMEOUT_S = 2.0
# Enough reads to cover one replay of llama-swap's 100KB per-model ring at
# httpx's 64KB ceiling per chunk, with room to spare. The route keeps streaming
# live lines afterwards, so without a bound this would cost the read timeout on
# every death.
_UPSTREAM_LOG_MAX_CHUNKS = 8

log = logging.getLogger(__name__)

# What a bad answer from the limit or count route raises; the embed itself already succeeded.
_TRUNCATION_CHECK_FAILURES = (httpx.HTTPError, ProviderError, KeyError, TypeError, ValueError)
# The longest the advisory limit or count request may hold an embed, in seconds.
_TRUNCATION_CHECK_TIMEOUT_S = 5.0
# The longest a read of a device or load-failure route may take, in seconds; the model is loaded.
_UPSTREAM_CHECK_TIMEOUT_S = 10.0


def _message_text(message: Mapping[str, Any]) -> str:
    """The text of one chat message: its content, text parts, and the tool calls it holds."""
    content = message.get("content")
    if isinstance(content, str):
        text = content
    elif isinstance(content, list):
        text = "\n".join(
            part["text"] for part in content if isinstance(part, Mapping) and "text" in part
        )
    else:
        text = ""
    calls = message.get("tool_calls")
    return f"{text}\n{json.dumps(calls, ensure_ascii=False)}" if calls else text


def _wire_bytes(value: Any) -> int:
    """The bytes *value* takes in a request body: httpx encodes ``json=`` with these options."""
    encoded = json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return len(encoded.encode())


def _cut_to_wire_bytes(text: str, budget: int) -> str:
    """The longest head of *text*, on a character boundary, that takes at most *budget* bytes."""
    low, high = 0, len(text)
    while low < high:
        mid = (low + high + 1) // 2
        if _wire_bytes(text[:mid]) <= budget:
            low = mid
        else:
            high = mid - 1
    return text[:low]


_UPSTREAM_DEATH_MESSAGES: dict[ProviderErrorKind, str] = {
    ProviderErrorKind.CAPACITY: "The engine ran out of memory while loading {model}",
    ProviderErrorKind.PORT_CONFLICT: "The engine could not start {model}: its port was taken",
    ProviderErrorKind.CPU_UNSUPPORTED: (
        "The engine for {model} stopped on an instruction this CPU does not have"
    ),
    ProviderErrorKind.GPU_START_FAILED: "The engine for {model} could not start on the GPU",
}
_UPSTREAM_DEATH_DEFAULT = "The engine for {model} stopped before it could answer"
_MISSING_ENGINE_MESSAGE = "The engine program for {model} is missing. {hint}"
# What a launch prints when the engine program is not on disk. Go's exec errors come
# from llama-swap, which cannot start the command (a JSON body escapes the quotes);
# "file does not exist" is the Windows form. The shell lines come from a launch that
# runs through a shell. A missing model file is not here: the engine ran to open it.
_MISSING_ENGINE_PATTERN = re.compile(
    r"fork/exec \S+: no such file or directory"
    r'|exec: \\?".+?\\?": (?:executable file not found|file does not exist)'
    r"|^(?:\S*/)?(?:ba|da|z)?sh: (?:line \d+: |\d+: )?\S+: "
    r"(?:command not found|not found|no such file or directory)",
    re.IGNORECASE | re.MULTILINE,
)
_BROKEN_MODEL_FILE_MESSAGE = (
    "The model file for {model} is incomplete or damaged. "
    "Run 'lilbee model rm {model}', then 'lilbee model pull {model}'."
)
_BROKEN_UNNAMED_MODEL_FILE_MESSAGE = (
    "The model file is incomplete or damaged. "
    "Run 'lilbee model list', remove that model with 'lilbee model rm', then pull it again."
)
_UNSUPPORTED_ARCHITECTURE_MESSAGE = (
    "The engine cannot load {model}: it uses the architecture '{architecture}', "
    "which this lilbee build does not support. Choose another model or update lilbee."
)
# What llama.cpp prints when a GGUF ends before its tensor data does.
_BROKEN_FILE_MARKERS: tuple[str, ...] = (
    "model is corrupted or incomplete",
    "is not within the file bounds",
)


# The dynamic loader's line when a shared library is absent at process start.
_MISSING_LIBRARY_PATTERN = re.compile(
    r"error while loading shared libraries: (\S+): cannot open shared object file"
)


# What llama.cpp prints when a GGUF names an architecture the engine does not know.
_UNSUPPORTED_ARCHITECTURE_PATTERN = re.compile(
    r"unknown model architecture: '([\w.\-]+)'", re.IGNORECASE
)


def unsupported_architecture(tail: str) -> str | None:
    """The architecture the engine does not know, from an engine's output, or ``None``.

    A line that reports a failure the engine works around does not count.
    """
    for line in tail.splitlines():
        if _is_survivable_line(line):
            continue
        found = _UNSUPPORTED_ARCHITECTURE_PATTERN.search(line)
        if found:
            return found.group(1)
    return None


def missing_library(tail: str) -> str | None:
    """The shared library the dynamic loader could not find, from an engine's output."""
    found = _MISSING_LIBRARY_PATTERN.search(tail)
    return found.group(1) if found else None


_WINDOWS_RUNTIME_MISSING_MESSAGE = (
    "The engine could not start because a DLL it needs is missing. The usual cause "
    f"is a missing Microsoft Visual C++ runtime. Install it from {VC_REDIST_URL}."
)


def missing_engine(text: str) -> bool:
    """Whether *text*, an engine's output or a llama-swap body, says the engine is absent."""
    return _MISSING_ENGINE_PATTERN.search(text) is not None


def _model_subject(model: str | None) -> str:
    """The name a message gives the model: its reference, or "the model" without one."""
    return model if model is not None else "the model"


def _missing_engine_message(model: str | None) -> str:
    """The plain line for an engine program that is not on disk, with how to install one."""
    return _MISSING_ENGINE_MESSAGE.format(model=_model_subject(model), hint=engine_install_hint())


def _fixed_death_message(kind: ProviderErrorKind, model: str | None, tail: str = "") -> str | None:
    """The line for a death no HTTP status or log path adds to, or ``None``."""
    if kind is ProviderErrorKind.ENGINE_MISSING:
        return _missing_engine_message(model)
    architecture = unsupported_architecture(tail)
    if kind is ProviderErrorKind.UNSUPPORTED_ARCHITECTURE and architecture is not None:
        return _UNSUPPORTED_ARCHITECTURE_MESSAGE.format(
            model=_model_subject(model), architecture=redact_output(architecture)
        )
    if kind is not ProviderErrorKind.MODEL_FILE_BROKEN:
        return None
    if model is None:
        return _BROKEN_UNNAMED_MODEL_FILE_MESSAGE
    return _BROKEN_MODEL_FILE_MESSAGE.format(model=model)


def _missing_library_message(library: str) -> str:
    """The plain line that names a missing library."""
    return f"The engine needs the library {redact_output(library)}."


def _upstream_death_message(
    kind: ProviderErrorKind,
    status_code: int,
    model: str | None,
    engine_log: Path | None,
    tail: str = "",
) -> str:
    """One plain line for a model server that exited, built from what lilbee knows."""
    library = missing_library(tail)
    if kind is ProviderErrorKind.MISSING_LIBRARY and library is not None:
        # No log path: the loader line reaches only llama-swap's per-model
        # stream, and lilbee keeps no file that holds it.
        return _missing_library_message(library)
    if kind is ProviderErrorKind.MISSING_LIBRARY and dll_not_found_status(tail):
        return _WINDOWS_RUNTIME_MISSING_MESSAGE
    fixed = _fixed_death_message(kind, model, tail)
    if fixed is not None:
        return fixed
    cause = _UPSTREAM_DEATH_MESSAGES.get(kind, _UPSTREAM_DEATH_DEFAULT).format(
        model=_model_subject(model)
    )
    message = f"{cause} (HTTP {status_code})."
    if engine_log is None:
        return message
    if _log_has_output(engine_log):
        return f"{message} The full engine output is in {engine_log}."
    return f"{message} {_no_log_clause(engine_log, tail)}"


def _log_has_output(engine_log: Path) -> bool:
    """Whether *engine_log* is a readable file that holds at least one byte."""
    try:
        return engine_log.stat().st_size > 0
    except OSError:
        return False


def _no_log_clause(engine_log: Path, tail: str) -> str:
    """Say the engine wrote no log at *engine_log*, and show what it printed instead."""
    lines = redact_output(tail).strip().splitlines()[-_DEATH_OUTPUT_LINES:]
    if not lines:
        return f"The engine wrote no log to {engine_log} and printed no output."
    return f"The engine wrote no log to {engine_log}. Its last output:\n" + "\n".join(lines)


# An allocation that failed for lack of memory names what it asked for. A GPU that did not
# start says only "failed to allocate context".
_ALLOC_FAILURE_PATTERN = re.compile(
    r"failed to allocate [^\n]*?(?:buffer|bytes|\bmi?b\b|memory|graph|state)"
)

# What the engine prints when a device allocation fails during load. Every
# backend words it differently and all of them mean the same thing: the plan
# asked for more memory than the device had. Taken from the emit sites in
# upstream rather than guessed, and matched lowercased.
#
# One entry covers CUDA, HIP and MUSA: the vendor headers #define cudaMalloc to
# their own allocator, but the log string in ggml-cuda.cu is a literal, so an
# AMD or Moore Threads build still prints "cudaMalloc failed". A separate
# hipMalloc marker would match nothing.
#
# Vulkan is the one that needs its own wording. It is where every AMD and Intel
# GPU lands, and it says neither "out of memory" nor "failed to allocate".
_OOM_MARKERS: tuple[str, ...] = (
    "out of memory",
    "cudamalloc failed",  # CUDA, HIP and MUSA alike
    "device memory allocation of size",  # ggml-vulkan's fatal allocation failure
    "outofdevicememory",  # a vk::OutOfDeviceMemoryError that reached the log
    "unable to allocate",
    "insufficient memory",
    "out_of_device_memory",  # SYCL, which exits through the runtime's own code
    "out_of_resources",
)

# Lines that report a failure the engine then works around. ggml-vulkan warns
# that pinned memory could not be allocated and falls back to unpinned, and that
# text matches an allocation marker word for word, so a later unrelated death
# would be read as a memory shortfall and answered with a context reduction.
_SURVIVABLE_LINE_MARKERS: tuple[str, ...] = ("warning:", "warn:")


def _is_survivable_line(line: str) -> bool:
    """Whether *line* reports a failure the engine works around."""
    lowered = line.lower()
    return any(marker in lowered for marker in _SURVIVABLE_LINE_MARKERS)


def _is_out_of_memory(line: str) -> bool:
    """Whether the lower-case *line* reports an allocation that memory could not meet."""
    return any(marker in line for marker in _OOM_MARKERS) or bool(
        _ALLOC_FAILURE_PATTERN.search(line)
    )


# What Metal prints when the system gives the process no GPU to use.
_NO_COMMAND_QUEUE_MARKER = "failed to create command queue"

# What an engine prints about an illegal instruction in its own output. A process
# that SIGILL kills without printing leaves no text here and keeps the generic error.
_ILLEGAL_INSTRUCTION_MARKER = "illegal instruction"


def classify_upstream_death(tail: str) -> ProviderErrorKind | None:
    """The kind of failure an engine's dying output describes, or ``None``.

    Return what the engine's own output says first. Return ``ENGINE_MISSING``
    only when that names no cause and the output says the engine program is
    not on disk.
    """
    # A tail can span an earlier failed attempt and a later engine that ran, so
    # a cause the engine printed wins over an exec error.
    kind = _classify_engine_output(tail)
    if kind is None and missing_engine(tail):
        return ProviderErrorKind.ENGINE_MISSING
    return kind


def _classify_engine_output(tail: str) -> ProviderErrorKind | None:
    """The kind of failure the output of an engine that ran describes, or ``None``.

    Return ``MODEL_FILE_BROKEN`` for a weights file the engine cannot read.
    Return ``UNSUPPORTED_ARCHITECTURE`` for a model of an architecture the engine lacks.
    Return ``GPU_START_FAILED`` for a GPU that gave the engine no command queue.
    Return ``CAPACITY`` for a load that ran out of device memory.
    Return ``PORT_CONFLICT`` for a lost port-bind race.
    Return ``CPU_UNSUPPORTED`` for an engine the CPU cannot run.
    Return ``MISSING_LIBRARY`` for a shared library the host lacks.
    Return ``None`` for any other death, so the existing classification stays.
    """
    fatal = [line for line in tail.lower().splitlines() if not _is_survivable_line(line)]
    # In order of precedence. A damaged file comes first: no memory or port change
    # makes it load. An unknown architecture comes before memory for the same reason.
    causes = (
        (
            ProviderErrorKind.MODEL_FILE_BROKEN,
            any(marker in line for line in fatal for marker in _BROKEN_FILE_MARKERS),
        ),
        (ProviderErrorKind.UNSUPPORTED_ARCHITECTURE, unsupported_architecture(tail) is not None),
        (
            ProviderErrorKind.GPU_START_FAILED,
            any(_NO_COMMAND_QUEUE_MARKER in line for line in fatal),
        ),
        (ProviderErrorKind.CAPACITY, any(map(_is_out_of_memory, fatal))),
        (ProviderErrorKind.PORT_CONFLICT, _BIND_FAILURE_MARKER in tail),
        (
            ProviderErrorKind.CPU_UNSUPPORTED,
            any(_ILLEGAL_INSTRUCTION_MARKER in line for line in fatal),
        ),
        (
            ProviderErrorKind.MISSING_LIBRARY,
            missing_library(tail) is not None or dll_not_found_status(tail),
        ),
    )
    return next((kind for kind, found in causes if found), None)


# Deaths where the engine never got as far as reading the model, so an old build is not
# the likely cause.
_NOT_THE_MODEL_KINDS = frozenset(
    {
        ProviderErrorKind.CAPACITY,
        ProviderErrorKind.PORT_CONFLICT,
        ProviderErrorKind.MISSING_LIBRARY,
        ProviderErrorKind.CPU_UNSUPPORTED,
        ProviderErrorKind.GPU_START_FAILED,
        ProviderErrorKind.ENGINE_MISSING,
    }
)


# Deaths a role's rebuild can fix, and a retry against the same launch cannot: a
# memory shortfall needs a smaller plan, a held port needs a different port. Both
# come from rebuilding the role, which re-plans and re-picks.
_REBUILDABLE_KINDS = frozenset({ProviderErrorKind.CAPACITY, ProviderErrorKind.PORT_CONFLICT})


def is_load_capacity_failure(exc: BaseException) -> bool:
    """True when *exc* is an engine that died for lack of device memory on load."""
    return isinstance(exc, ProviderError) and exc.kind is ProviderErrorKind.CAPACITY


def is_rebuildable_failure(exc: BaseException) -> bool:
    """True when rebuilding the role is what stands a chance, not another retry."""
    return isinstance(exc, ProviderError) and exc.kind in _REBUILDABLE_KINDS


def _classify_error(status_code: int, body: str, profile: RequestProfile) -> ProviderErrorKind:
    """Error kind from a llama-server/llama-swap error status and body.

    An input past the server's n_batch is a 500 whose body says "too large to
    process" (CONTEXT_OVERFLOW, so the embed path re-truncates exactly); a dead
    upstream is CONNECTION, so the router can mark the replica unhealthy. The
    body markers win over the status: llama-swap reports a died upstream under
    gateway statuses too, and that case needs the failover path, not a retry
    against the same dead server (except a bind-race death, which
    ``_raise_for_status`` upgrades to SERVER once the upstream tail proves it).
    A bare gateway error (502/503/504) is a
    momentarily-unreachable upstream -- restarting, OOM-killed, mid-swap -- so
    it is SERVER, which the gateway retry treats as transient. A launch that did not
    pass llama-swap's health wait is WARM_TIMEOUT: another request only starts the
    same slow launch again, so nothing retries or rebuilds it.
    """
    if profile.batch_overflow is not None and profile.batch_overflow.search(body):
        return ProviderErrorKind.CONTEXT_OVERFLOW
    if _WARM_TIMEOUT_MARKER in body:
        return ProviderErrorKind.WARM_TIMEOUT
    if _UPSTREAM_DIED_MARKER in body:
        return ProviderErrorKind.CONNECTION
    if status_code in _TRANSIENT_GATEWAY_STATUSES:
        return ProviderErrorKind.SERVER
    return ProviderErrorKind.UNKNOWN


def _request_asked_for_schema(resp: httpx.Response) -> bool:
    """Whether the request that got *resp* carried a ``json_schema`` response format."""
    try:
        payload = json.loads(resp.request.content)
    except (RuntimeError, json.JSONDecodeError):  # RuntimeError: the response has no request
        return False
    reply_format = payload.get("response_format") if isinstance(payload, dict) else None
    return isinstance(reply_format, dict) and reply_format.get("type") == "json_schema"


def _health_wait_s(body: str) -> float | None:
    """The health wait a llama-swap warm-timeout body names, in seconds, or None."""
    found = _WARM_WAIT_PATTERN.search(body)
    if found is None or not any(found.groups()):
        return None
    hours, minutes, seconds = (int(part or 0) for part in found.groups())
    return float(hours * 3600 + minutes * 60 + seconds)


def _stalled_load(tail: str) -> bool:
    """Whether the last line of the engine output says the launch gate stopped a stalled load."""
    lines = tail.strip().splitlines()
    return bool(lines) and STALL_MARKER in lines[-1]


def is_connection_failure(exc: Exception) -> bool:
    """Whether *exc* signals a dead/unreachable replica rather than a model error."""
    if isinstance(exc, httpx.TransportError):
        return True
    # isinstance: only ProviderError carries a kind; other exceptions pass through.
    return isinstance(exc, ProviderError) and exc.kind is ProviderErrorKind.CONNECTION


def _is_transient_probe_failure(exc: Exception) -> bool:
    """Whether a probe failure is transient (dead replica, busy 429, gateway
    error), not a template verdict. llama-swap 429s past its concurrency limit
    and a restarting replica 502s, so neither response must be read as the
    template rejecting the exchange."""
    if is_connection_failure(exc):
        return True
    return isinstance(exc, ProviderError) and exc.kind in _TRANSIENT_KINDS


def _stop_if_abandoned(abandoned: threading.Event | None) -> None:
    """Raise ``TaskCancelledError`` when the call that asked for a probe has given up."""
    if abandoned is not None and abandoned.is_set():
        raise TaskCancelledError


def _has_inner_system(messages: Sequence[Mapping[str, Any]]) -> bool:
    """Whether a system message follows a non-system message."""
    seen_turn = False
    for message in messages:
        if message.get("role") != "system":
            seen_turn = True
        elif seen_turn:
            return True
    return False


def _has_no_text(content: Any) -> bool:
    """Whether a message's *content* holds no text: empty, blank, or only blank text parts."""
    if isinstance(content, list):
        return all(
            isinstance(part, Mapping)
            and part.get("type") == "text"
            and not str(part.get("text") or "").strip()
            for part in content
        )
    return not str(content or "").strip()


def _without_blank_inner_system(
    messages: Sequence[Mapping[str, Any]],
) -> list[Mapping[str, Any]]:
    """*messages* less each system message after the first turn that holds no text."""
    kept: list[Mapping[str, Any]] = []
    seen_turn = False
    for message in messages:
        if message.get("role") != "system":
            seen_turn = True
        elif seen_turn and _has_no_text(message.get("content")):
            continue
        kept.append(message)
    return kept


def _with_note(message: Mapping[str, Any], note: str) -> dict[str, Any]:
    """*message* with *note* in front of its content."""
    folded = dict(message)
    content = message.get("content")
    if isinstance(content, list):
        folded["content"] = [{"type": "text", "text": note}, *content]
    elif content:
        folded["content"] = f"{note}\n\n{content}"
    else:
        folded["content"] = note
    return folded


def _system_text(content: Any) -> str:
    """The text of a system message's content: a string, or the text parts of a list."""
    if not isinstance(content, list):
        return str(content or "")
    parts: list[str] = []
    for part in content:
        part_type = part.get("type") if isinstance(part, Mapping) else type(part).__name__
        if part_type != "text":
            raise ProviderError(
                f"A system message that is not first cannot hold a '{part_type}' part. "
                "Send text only.",
                kind=ProviderErrorKind.BAD_REQUEST,
            )
        parts.append(str(part.get("text") or ""))
    return "\n".join(parts)


def fold_inner_system(messages: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Fold each system message that is not first into the next user turn.

    Leading system messages and every other turn stay as sent. A system message
    with no user turn after it becomes a user turn of its own.
    """
    folded: list[dict[str, Any]] = []
    notes: list[str] = []
    seen_turn = False
    for message in messages:
        role = message.get("role")
        if role == "system" and seen_turn:
            notes.append(_system_text(message.get("content")))
            continue
        if role != "system":
            seen_turn = True
        if role == "user" and notes:
            message = _with_note(message, "\n\n".join(notes))
            notes = []
        folded.append(dict(message))
    if notes:
        folded.append({"role": "user", "content": "\n\n".join(notes)})
    return folded


def _upstream_failure_tail(resp: httpx.Response) -> str:
    """Return (and log) the dead upstream's recent output, or empty when unreadable."""
    with contextlib.suppress(httpx.HTTPError, json.JSONDecodeError, KeyError, TypeError):
        url = str(resp.request.url)
        if f"{_UPSTREAM_PREFIX}/" in url:
            # A native route carries the model in the path, not in the body.
            base, rest = url.split(f"{_UPSTREAM_PREFIX}/", 1)
            model = rest.split("/")[0]
        else:
            base = url.split("/v1/")[0]
            model = json.loads(resp.request.content)["model"]
        tail = _fetch_log_tail(f"{base}/logs/stream/{model}")
        if tail:
            log.warning(
                "%s exited prematurely; recent server output:\n%s", model, redact_output(tail)
            )
            return tail
    return ""


def _fetch_log_tail(url: str) -> str:
    """The last ``_UPSTREAM_LOG_TAIL_CHARS`` of llama-swap's log stream for one model.

    The stream replays the upstream's buffered output then stays open; the read
    timeout is the cutoff once the replay is drained.
    """
    chunks: list[str] = []
    with (
        contextlib.suppress(httpx.HTTPError),
        httpx.stream("GET", url, timeout=_UPSTREAM_LOG_TIMEOUT_S) as stream,
    ):
        for taken, chunk in enumerate(stream.iter_text(), start=1):
            # Bounded by chunk count, not by the tail size. llama-swap replays a
            # model's whole ring in one write and httpx hands over at most 64KB
            # at a time, so stopping at the first chunk past the tail size
            # returned the head of a warm model's log, where the fatal last line
            # never is. Only the tail is retained as the replay goes by, and the
            # route streams live lines afterwards, so the count is what keeps
            # this from waiting out the timeout on every death.
            chunks.append(chunk)
            chunks = ["".join(chunks)[-_UPSTREAM_LOG_TAIL_CHARS:]]
            if taken >= _UPSTREAM_LOG_MAX_CHUNKS:
                break
    return "".join(chunks)[-_UPSTREAM_LOG_TAIL_CHARS:]


# Vectors come back as a base64 float32 buffer: parsing thousands of JSON float
# literals per batch is CPU-bound and holds the GIL, which caps embedding
# throughput below what the GPUs can feed regardless of how many are dispatching.
_EMBED_ENCODING_FORMAT = "base64"
# The engine writes the raw float buffer in host byte order; supported targets are
# all little-endian.
_EMBED_VECTOR_DTYPE = "<f4"
# The route that scores a cross-encoder's pairs on a rank-pooled llama-server.
_CROSS_ENCODER_RERANK_PATH = "/v1/rerank"
# Every this many steps the search for a cut takes the plain middle, not the interpolation.
_CUT_BISECT_EVERY = 3
_UNREADABLE_EMBEDDING_ERROR = (
    "The embedding server returned vectors lilbee could not read. Update the inference engine: "
)
_NO_RERANK_PAIR_ERROR = (
    "The reranker's model file names no start or end token, so its query and "
    "candidate pairs cannot be built. Choose another reranker GGUF."
)
_NO_COUNT_ROUTE_ERROR = "This inference engine has no token count route."
_HEALTH_PATH = "/health"
_CHAT_PATH = "/v1/chat/completions"
_CONTROL_PATH = f"{_CHAT_PATH}/control"
_CONTEXT_OVERFLOW_TEXT = (
    "The conversation exceeds this model's context window. "
    "Start a new conversation or shorten the input."
)
_EMBED_PATH = "/v1/embeddings"
# llama-swap proxies native (non-OpenAI) engine routes only under
# /upstream/<model>/...; the bare tokenize path 404s (it routes /v1/* by the
# body's model field, but a native route carries no such field).
_UPSTREAM_PREFIX = "/upstream"
# Match the in-process tokenizer call (llm.tokenize(text, add_bos=True, special=False)):
# the server adds BOS via add_special, and the chunk-sizing call leaves
# special-token strings unparsed; the chat-prompt count overrides that, because
# the render carries them.
_TOKENIZE_ADD_SPECIAL = True
_TOKENIZE_PARSE_SPECIAL = False
_STREAM_ERROR_MESSAGE = "The model server reported an error and stopped the answer."
_SCHEMA_REFUSED_MESSAGE = "The model server refused the JSON schema."
_HTTP_OK = 200
_HTTP_SERVER_ERROR = 500
_BUSY_MESSAGE = "The model is busy with too many requests. Try again in a moment."
_HTTP_NOT_FOUND = 404
_HTTP_METHOD_NOT_ALLOWED = 405
_HTTP_TOO_MANY_REQUESTS = 429
# Statuses that refuse one request and say nothing of the route: a malformed, oversize or
# unprocessable request, and one past the concurrency limit. Any other error status, such
# as a missing key, a missing route or a failed backend, is true of every request.
_ONE_REQUEST_REFUSALS = frozenset({400, 413, 422, _HTTP_TOO_MANY_REQUESTS})
# Gateway statuses llama-swap returns while an upstream is unreachable
# (502 crashing/restarting, 503 unavailable, 504 gateway timeout). The request
# succeeds once the upstream is back, so these must never terminalize a call.
_TRANSIENT_GATEWAY_STATUSES = frozenset({502, 503, 504})
# Error kinds the gateway retry re-sends: a bare gateway error (upstream
# momentarily unreachable) and a lost port-bind race clear on their own once
# the server is back. A 429 is llama-swap's concurrency limit, which the swap
# config sizes for several lilbee processes at full load, so it is reported,
# not re-sent.
_RETRY_KINDS = frozenset({ProviderErrorKind.SERVER, ProviderErrorKind.PORT_CONFLICT})
# The one kind a chat request sends again: a lost port race is rebuilt at once.
_CHAT_RETRY_KINDS = frozenset({ProviderErrorKind.SERVER})
# Error kinds that leave a template probe undetermined: the retry kinds plus a 429.
_TRANSIENT_KINDS = _RETRY_KINDS | {ProviderErrorKind.RATE_LIMIT}
_DONE_SENTINEL = "[DONE]"
_DATA_PREFIX = "data:"
# llama-server b6000 names a failure in a stream on a line of its own.
_ERROR_PREFIX = "error:"
# OVMS writes the failure of a started stream as a bare object, with no prefix.
_BARE_ERROR_PREFIX = '{"error"'
_ERROR_KEY = '"error"'
_DEFAULT_TIMEOUT_S = 300.0
# The longest silence, in seconds, between two reads of a chat stream's body. The client
# timeout stays the wait for the headers: llama-swap sends no byte while it loads a model,
# and llama-server sends a ":" comment every 30 s once the headers are out. An engine whose
# profile has silent_prefill (Lemonade) starts this bound at its first frame instead.
_STREAM_IDLE_TIMEOUT_S = 120.0
# How often an abortable chat checks its cancel signal.
_CANCEL_POLL_S = 0.1
# Short, separate timeout for /health: a server can wedge under heavy prompt
# processing, and readiness/monitor polls must not block on the request timeout.
_HEALTH_TIMEOUT_S = 5.0
# Retry a gateway error with exponential backoff (capped). llama-swap holds a
# request through a cold load, so a gateway error is a replica restarting, and
# callers fail after this short budget (~15s).
_GATEWAY_RETRIES = 6
_GATEWAY_BACKOFF_BASE_S = 0.5
_GATEWAY_BACKOFF_MAX_S = 8.0
# Half-open recovery: a replica marked unhealthy becomes routable again after
# this cool-down. Recovery is probe-by-traffic and unmetered: every concurrent
# caller sees it routable once cooled down (a success restores it, another
# connection failure re-stamps the cool-down).
_UNHEALTHY_RETRY_S = 30.0
# A truncation check that failed on a dead or busy router waits this long before it asks again.
_TRUNCATION_CHECK_RETRY_S = _UNHEALTHY_RETRY_S
_T = TypeVar("_T")


def _route_is_absent(resp: httpx.Response) -> bool:
    """Whether *resp* means the route is missing rather than the request bad.

    A proxy that knows the path but not the method answers 405. An engine too old
    to carry the route answers 404 with a plain body, while llama-swap answers
    404 with a JSON error envelope for a model it cannot route -- a
    misconfiguration the caller must see, not one to answer with an estimate.
    """
    if resp.status_code == _HTTP_METHOD_NOT_ALLOWED:
        return True
    if resp.status_code != _HTTP_NOT_FOUND:
        return False
    resp.read()  # streaming responses aren't read yet; a no-op for buffered ones
    try:
        body = resp.json()
    except ValueError:
        return True
    return not (isinstance(body, dict) and "error" in body)


class ChatDeadlineError(ProviderError):
    """A bounded chat exceeded its caller-supplied total wall-clock deadline.

    Distinct from a transport/server error so a deadline-bounded caller (vision
    OCR) can word its own timeout message and skip failover without matching
    error strings. Its ``UNKNOWN`` kind keeps it out of ``is_connection_failure``.
    """


@dataclasses.dataclass(frozen=True)
class _StreamError:
    """An error event of a chat stream: its HTTP-like status, its text and its raw body."""

    status: int | None
    message: str
    body: str


class StreamInterruptedError(ProviderError):
    """A chat stream broke after it had sent frames, so its answer is cut."""

    def __init__(self) -> None:
        super().__init__(
            _STREAM_INTERRUPTED_MESSAGE,
            public_message=_STREAM_INTERRUPTED_MESSAGE,
        )


class StreamSilentError(httpx.ReadTimeout):
    """A chat stream sent its headers and then no frame within the idle bound.

    It is a read timeout, so the fleet's retry and restart rules for a timeout apply
    unchanged; only the message is lilbee's own.
    """

    def __init__(self, wait: float, *, request: httpx.Request) -> None:
        super().__init__(_STREAM_SILENT_MESSAGE.format(wait=wait), request=request)


class _SideRouteRefusalError(ProviderError):
    """A side route that is up refused one request, with a status that blames the request."""


class DeviceRefusedError(ProviderError):
    """The engine reports the model on a device other than the one the role was placed on."""


def is_replica_failure(exc: Exception) -> bool:
    """Whether *exc* means this replica cannot serve the request but a sibling might.

    A dead replica, or one whose device check refused it before any request was sent.
    """
    return is_connection_failure(exc) or isinstance(exc, DeviceRefusedError)


def retry_on_gateway_error(
    call: Callable[[], _T],
    *,
    retries: int = _GATEWAY_RETRIES,
    deadline: float | None = None,
    closing: threading.Event | None = None,
    kinds: frozenset[ProviderErrorKind] = _RETRY_KINDS,
) -> _T:
    """Run *call*, retrying gateway errors and a lost port-bind race with capped backoff.

    A replica restarting mid-run answers 502 until it is back; backing off and
    retrying turns that drop into a success. With a *deadline*
    (``time.monotonic`` epoch) the retry waits out the server until that
    deadline; without one, *retries* bounds the attempts. Every other error,
    a 429 included, and the final still-failing response propagate. A *closing*
    event that is set ends the wait for the next try with ``TaskCancelledError``.
    Only an error whose kind is in *kinds* is retried.
    """
    delay = _GATEWAY_BACKOFF_BASE_S
    attempt = 0
    while True:
        try:
            return call()
        except ProviderError as exc:
            if exc.kind not in kinds:
                raise
            attempt += 1
            exhausted = (
                time.monotonic() + delay >= deadline if deadline is not None else attempt >= retries
            )
            if exhausted:
                raise
            if closing is None:
                time.sleep(delay)
            elif closing.wait(delay):
                raise TaskCancelledError from None
            delay = min(delay * 2, _GATEWAY_BACKOFF_MAX_S)


# Numbers each client, so no two clients ever share a serial.
_CLIENT_SERIALS = itertools.count(1)


class LlamaServerClient:
    """Calls one llama-server's OpenAI surface. Tracks in-flight requests so the
    fleet router can pick the least-busy replica."""

    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        http: httpx.Client | None = None,
        async_transport: httpx.AsyncBaseTransport | None = None,
        token_cap: int | None = None,
        chat_ctx: int | None = None,
        timeout: float = _DEFAULT_TIMEOUT_S,
        rerank_mode: RerankMode | None = None,
        rerank_pair: RerankPair | None = None,
        lift_reasoning: bool = False,
        on_prefill: Callable[[tuple[int, int] | None], None] | None = None,
        engine_log: Path | None = None,
        model_ref: str | None = None,
        profile: RequestProfile,
        file_sampling: Callable[[], Mapping[str, Any]] = dict,
        default_options: Callable[[], Mapping[str, Any]] = dict,
        load: Callable[[LlamaServerClient], None] | None = None,
        count_gate: ChatCountGate | None = None,
        on_answer: Callable[[], None] = lambda: None,
    ) -> None:
        # The clock of the chat token counts; without one, a count has no limit.
        self._count_gate = count_gate or ChatCountGate(lambda: False)
        # Called with each success answer, on the thread that reads it.
        self._on_answer = on_answer
        # The sampling values of the model file, for an engine that does not apply them.
        self._file_sampling = file_sampling
        # The options a user chat request gets when neither it nor the model file sets them.
        self._default_options = default_options
        # The request fields and native paths of this server's engine.
        self._profile = profile
        self.serial = next(_CLIENT_SERIALS)
        self._base = base_url.rstrip("/")
        # The file this server's own engine writes its output to; None when the
        # launch writes none or no swap manager fronts the client (the self-check).
        self.engine_log = engine_log
        self._model = model
        # The model as the user knows it (the registry ref); the replica id is not
        # something a person recognises. None names it "the model".
        self.model_ref = model_ref
        # Prefill observer: called with (processed, total) per engine progress
        # frame during a streamed chat's prompt processing, then None once the
        # first generated frame proves the prefill is over.
        self._on_prefill = on_prefill
        # Chat-role clients keep reasoning as parts; the other roles (vision OCR)
        # return the content as the server sent it and drop the reasoning field.
        self._lift_reasoning = lift_reasoning
        self._http = http or httpx.Client(
            base_url=self._base, timeout=timeout, verify=_LOOPBACK_SSL_CONTEXT
        )
        self._timeout = timeout
        # Set by close: an abortable chat ends once its client closes.
        self._closing = threading.Event()
        self._async_transport = async_transport
        self._owns_http = http is None
        # The device gate (see ensure_device). *load* sends the cheapest request that
        # loads the model; the gate runs it before it reads the device. The state stays
        # on this client only: a bind, a replan or a rediscover builds a new client,
        # which checks again.
        self._load = load
        self._device_ok = False
        self._device_refusal: str | None = None
        # The condition guards the state below and is never held across the load: a
        # request that waits for the check waits on the condition, with its lock free.
        self._device_cond = threading.Condition()
        self._device_checking = False
        # The thread that runs the check; its own load request passes the gate.
        self._device_checker: int | None = None
        # Per-slot context for embed/rerank servers: inputs longer than this are
        # token-truncated (via the server's tokenizer) before embedding, mirroring
        # the in-process backstop. None for chat/vision, which don't truncate inputs.
        self._token_cap = token_cap
        # Per-slot context of a chat server whose engine does not bound a prompt itself: the
        # client refuses a longer prompt before it sends it. None for every other client.
        self._chat_ctx = chat_ctx
        # LLM => score candidates by yes/no logprob; None/cross-encoder => rank pooling.
        self._rerank_mode = rerank_mode
        # The special tokens a cross-encoder reads around each query and candidate;
        # None for every other client, and for a GGUF that names no such tokens.
        self._rerank_pair = rerank_pair
        # The tokens of a pair beside its two texts; None until counted.
        self._rerank_frame: int | None = None
        self.in_flight = 0
        # The server's input limit; None until read.
        self._max_input: int | None = None
        # Monotonic time before which the truncation check does not run: a failure sets a
        # cool-down, a route that is absent sets infinity.
        self._check_resume_at = 0.0
        # Whether the check has warned of an unexpected answer; it warns once per client.
        self._check_warned = False
        # The truncation-check requests in flight, one future for each distinct request.
        self._flights_lock = threading.Lock()
        self._flights: dict[tuple[Any, ...], Future[Any]] = {}
        # Whether the count route has answered once; until then one probe runs for the route.
        self._count_route_answered = False
        # Whether an embed or a token count has answered once on this launch.
        self._answered = False
        self._in_flight_lock = threading.Lock()
        # Signalled under the count lock each time a request takes in_flight to zero.
        self._idle = threading.Condition(self._in_flight_lock)
        # Called each time a request takes in_flight to zero; see notify_when_idle.
        self._on_idle: Callable[[], None] | None = None
        # Live SSE responses, so a cancel can sever the transport from another
        # thread: a reader blocked in iter_lines cannot see a cooperative
        # cancel flag, but a shutdown of its socket unblocks it with an error.
        self._active_streams: set[httpx.Response] = set()
        # One event for each chat request that may wait to be sent again; a cancel sets them.
        self._waiting_sends: set[threading.Event] = set()
        # Whether this server's chat template needs OpenAI tool exchanges reshaped
        # into strict user/assistant alternation. Determined lazily by a one-time
        # probe of the live template (see _prepare_chat_messages); None until then.
        # A client is bound to one model for its lifetime, so the template (hence
        # the verdict) is fixed once determined.
        self._needs_alternation: bool | None = None
        self._alternation_lock = threading.Lock()
        # Whether the chat template accepts a system message that is not first.
        # Probed once, the first time a request carries one; None until then.
        self._accepts_inner_system: bool | None = None
        self._inner_system_lock = threading.Lock()
        # Routing health: cleared on a connection-level failure (see _UNHEALTHY_RETRY_S).
        self._healthy = True
        # Monotonic stamp of the last mark_unhealthy; consulted only while unhealthy.
        self._unhealthy_since = 0.0
        # The error line for a request that breaks because the fleet restarts this
        # server, for a settings change or after it stopped answering; None while
        # no such restart runs.
        self.restart_message: str | None = None

    @property
    def model_id(self) -> str:
        """The replica id this client's requests name; the swap manager keys its findings by it."""
        return self._model

    @property
    def profile(self) -> RequestProfile:
        """The request profile of this server's engine."""
        return self._profile

    def sent(self, request: httpx.Request) -> bool:
        """Whether *request* went to this client's server."""
        return str(request.url).startswith(f"{self._base}/")

    @property
    def healthy(self) -> bool:
        """Routable: healthy, or unhealthy past the ``_UNHEALTHY_RETRY_S`` cool-down.

        A client whose engine reported the model on another device is never routable.
        """
        if self._device_refusal is not None:
            return False
        with self._in_flight_lock:
            if self._healthy:
                return True
            return time.monotonic() - self._unhealthy_since >= _UNHEALTHY_RETRY_S

    def _is_context_overflow(self, resp: httpx.Response) -> bool:
        """True when *resp* is the server's answer to an input past its limit."""
        return resp.status_code == self._profile.context_overflow_status and bool(
            self._profile.context_overflow.search(resp.text)
        )

    def _raise_for_status(self, resp: httpx.Response) -> None:
        """Report a success *resp* as an answer; raise the plain error for a failed one.

        The one place a client reports a failed response, so no call site can skip the
        model name and the engine log. ``raise_for_status`` drops the server's error
        body; the body carries the real reason (oversize prompt, decode failure, a
        dead server), which both diagnosis and the user-facing error need.
        """
        if resp.is_success:
            self._on_answer()
            return
        resp.read()  # streaming responses aren't read yet; a no-op for buffered ones
        body = resp.text.strip()
        # llama-server reports an oversize prompt/conversation as a 400 whose body
        # carries the "exceed_context_size_error" type. Tag it CONTEXT_OVERFLOW with a
        # user-facing message so the chat route returns a clean context_length_exceeded
        # (400) instead of a generic internal_error -- a long conversation that fills
        # the window then reads as "too long", not "Internal server error".
        if self._is_context_overflow(resp):
            counted = _REFUSED_PROMPT_TOKENS.search(body)
            raise PromptTooLongError(
                _CONTEXT_OVERFLOW_TEXT,
                prompt_tokens=int(counted.group(1)) if counted else None,
            )
        # llama-swap answers 429 once its concurrency limit for the model is reached.
        # The swap config sizes that limit for several lilbee processes at full load,
        # so a request past it is reported rather than re-sent into the same load.
        if resp.status_code == _HTTP_TOO_MANY_REQUESTS:
            raise ProviderError(_BUSY_MESSAGE, kind=ProviderErrorKind.RATE_LIMIT)
        refusal = self._profile.batch_count_refusal
        if refusal is not None and refusal.search(body):
            raise ProviderError(
                f"{self._profile.label} refused the request for holding too many inputs. "
                "Send fewer inputs in one request.",
                kind=ProviderErrorKind.BAD_REQUEST,
            )
        if (
            resp.status_code in _SCHEMA_REFUSAL_STATUSES
            and _SCHEMA_REFUSAL_PATTERN.search(body)
            and _request_asked_for_schema(resp)
        ):
            raise StructuredOutputRefusedError(
                f"{self._profile.label} refused the JSON schema: {redact_output(body)[:600]}",
                public_message=_SCHEMA_REFUSED_MESSAGE,
            )
        kind = _classify_error(resp.status_code, body, self._profile)
        if kind is ProviderErrorKind.WARM_TIMEOUT:
            raise self._warm_timeout_error(_health_wait_s(body))
        # llama-swap could not start the command, and its body carries the exec error.
        if missing_engine(body):
            raise ProviderError(
                _missing_engine_message(self.model_ref), kind=ProviderErrorKind.ENGINE_MISSING
            )
        # llama-swap masks a dead server as "exited prematurely". The server's own
        # captured output goes to the log (in _upstream_failure_tail) and decides the
        # kind; the message the user sees stays one plain line.
        if _UPSTREAM_DIED_MARKER in body:
            raise self._upstream_death_error(resp, kind)
        detail = f": {redact_output(body)[:600]}" if body else ""
        raise ProviderError(
            f"{self._profile.label} returned HTTP {resp.status_code}{detail}",
            kind=kind,
            public_message=_refused_request_message(resp.status_code),
        )

    def _raise_on_stream_error(self, line: str) -> None:
        """Raise the error of *line* when it is an error event of a stream."""
        event = _stream_error(line)
        if event is None:
            return
        overflow_status = self._profile.context_overflow_status
        if event.status in (None, overflow_status) and self._profile.context_overflow.search(
            event.body
        ):
            counted = _REFUSED_PROMPT_TOKENS.search(event.body)
            raise PromptTooLongError(
                _CONTEXT_OVERFLOW_TEXT,
                prompt_tokens=int(counted.group(1)) if counted else None,
            )
        status = event.status or _HTTP_SERVER_ERROR
        if status == _HTTP_TOO_MANY_REQUESTS:
            raise ProviderError(_BUSY_MESSAGE, kind=ProviderErrorKind.RATE_LIMIT)
        raise ProviderError(
            f"{self._profile.label} stopped with an error: {redact_output(event.message)[:600]}",
            kind=_classify_error(status, event.body, self._profile),
            public_message=_STREAM_ERROR_MESSAGE,
        )

    def _upstream_death_error(self, resp: httpx.Response, kind: ProviderErrorKind) -> ProviderError:
        """The error for an engine that exited, read from its captured output."""
        tail = _upstream_failure_tail(resp)
        if _stalled_load(tail):
            return EngineStalledError(_STALLED_MESSAGE.format(model=_model_subject(self.model_ref)))
        classified = classify_upstream_death(tail)
        if classified is not None:
            kind = classified
        message = _upstream_death_message(
            kind, resp.status_code, self.model_ref, self.engine_log, tail
        )
        public = _upstream_death_message(kind, resp.status_code, self.model_ref, None, tail)
        return ProviderError(
            self._with_load_hint(message, kind),
            kind=kind,
            public_message=self._with_load_hint(public, kind),
        )

    def _with_load_hint(self, message: str, kind: ProviderErrorKind) -> str:
        """*message* with the engine's load hint, unless the model was not the cause."""
        hint = self._profile.load_hint
        if hint is None or kind in _NOT_THE_MODEL_KINDS:
            return message
        sentence = hint()
        return message if sentence is None else f"{message} {sentence}"

    def _warm_timeout_error(self, wait_s: float | None) -> WarmTimeoutError:
        """The error for a launch that did not finish starting within *wait_s* seconds."""
        return WarmTimeoutError(
            _WARM_TIMEOUT_MESSAGE.format(model=_model_subject(self.model_ref)),
            wait_s=wait_s,
        )

    def _first_answer(self, call: Callable[[], _T]) -> _T:
        """Run *call*, again for as long as the engine of this launch is still starting.

        The first request of a launch waits for the engine to start. A request that
        passes the client budget while the engine no longer starts is a warm timeout.
        """
        if self._answered:
            return call()
        while True:
            try:
                result = call()
            except httpx.TimeoutException as exc:
                if self._closing.is_set() or wait_abandoned() or not self._engine_starting():
                    raise self._warm_timeout_error(self._timeout) from exc
                log.info("The engine for %s is still loading.", _model_subject(self.model_ref))
                continue
            self._answered = True
            return result

    def _engine_starting(self) -> bool:
        """Whether llama-swap lists this model as starting now."""
        with contextlib.suppress(httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError):
            listing = self._http.get(f"{self._base}{RUNNING_PATH}", timeout=_HEALTH_TIMEOUT_S)
            return self._model in starting_model_ids(listing.json())
        return False

    def mark_unhealthy(self) -> None:
        """Record a connection-level failure so the router skips this replica."""
        with self._in_flight_lock:
            self._healthy = False
            self._unhealthy_since = time.monotonic()

    def mark_healthy(self) -> None:
        """Restore the replica to the routing pool after a successful call."""
        with self._in_flight_lock:
            self._healthy = True

    def reserve(self) -> None:
        """Mark a routed request assigned to this replica, at selection time.

        The router balances on ``in_flight`` but the per-request tracking only
        bumps it once the HTTP call starts. Under a bulk ingest many threads pick
        a replica at the same instant, all see the momentarily-idlest one at the
        same low count, and pile onto it (a thundering herd that leaves the other
        cards idle). Reserving at selection makes the assignment visible to the
        next picker so requests spread across replicas. Paired with :meth:`release`.
        """
        self._enter()

    def _enter(self) -> None:
        """Count one request in flight and hold the Mac awake for it."""
        PROCESS_HOLD.acquire()
        with self._in_flight_lock:
            self.in_flight += 1

    def release(self) -> None:
        """Release a reservation taken by :meth:`reserve`."""
        self._leave()

    def notify_when_idle(self, callback: Callable[[], None] | None) -> None:
        """Call *callback* each time a request ends and leaves ``in_flight`` at zero.

        The callback runs on the thread that ended the request, after the count
        lock is released. That thread can hold any lock of its caller, so the
        callback must not block on one. None stops the calls.
        """
        with self._in_flight_lock:
            self._on_idle = callback

    def wait_idle(self, timeout: float) -> bool:
        """Wait up to *timeout* seconds for ``in_flight`` to reach zero; whether it did."""
        with self._idle:
            return self._idle.wait_for(lambda: self.in_flight == 0, timeout)

    def _leave(self) -> None:
        """End one request; call the idle callback when it was the last one."""
        with self._in_flight_lock:
            self.in_flight -= 1
            callback = None
            if self.in_flight == 0:
                self._idle.notify_all()
                callback = self._on_idle
        PROCESS_HOLD.release()
        if callback is not None:
            callback()

    def health(self) -> bool:
        """True iff ``GET /health`` returns 200 (liveness, not readiness)."""
        try:
            resp = self._http.get(_HEALTH_PATH, timeout=_HEALTH_TIMEOUT_S)
        except httpx.HTTPError:
            return False
        return resp.status_code == _HTTP_OK

    @overload
    def chat(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        options: dict[str, Any] | None = None,
        stream: Literal[False] = False,
        timeout: float | None = None,
    ) -> str: ...

    @overload
    def chat(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        options: dict[str, Any] | None = None,
        stream: Literal[True],
        timeout: float | None = None,
    ) -> Iterator[str]: ...

    @overload
    def chat(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        options: dict[str, Any] | None = None,
        stream: bool,
        timeout: float | None = None,
    ) -> str | Iterator[str]: ...

    def chat(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        options: dict[str, Any] | None = None,
        stream: bool = False,
        timeout: float | None = None,
    ) -> str | Iterator[str]:
        """Chat completion. Returns the full text, or a token iterator if streaming.

        ``messages`` accepts both plain ``{role, content: str}`` and multipart
        ``content`` lists (vision image parts), so the vision path reuses this.
        ``timeout`` overrides the client default for either path, so a
        caller-enforced deadline (vision OCR) ends the request itself. The
        messages are reshaped as on every chat call (see
        :meth:`_prepare_chat_messages`).
        """
        messages = self._prepare_chat_messages(messages)
        self._refuse_past_window(messages, None)
        payload: dict[str, Any] = {
            "model": self._model,
            "messages": messages,
            **self._wire_options(options),
        }
        request_timeout = timeout if timeout is not None else httpx.USE_CLIENT_DEFAULT
        if stream:
            return self._chat_stream(payload, request_timeout)
        with self._track():
            resp = self._http.post(
                _CHAT_PATH, json={**payload, "stream": False}, timeout=request_timeout
            )
            self._raise_for_status(resp)
            # content is null for a refusal / content-filter stop / empty completion;
            # coerce to "" (like chat_result/chat_tools) so callers never see "None".
            return str(resp.json()["choices"][0]["message"].get("content") or "")

    def _bound_body(self, resp: httpx.Response) -> httpx.Request | None:
        """Bound the body reads of *resp* from the headers on, or from the first frame.

        An engine with a silent prefill sends no byte between its headers and its first
        frame, so its bound starts at the frame and this returns no bounded request.
        """
        return None if self._profile.silent_prefill else _bound_body_reads(resp)

    def _body_lines(self, resp: httpx.Response) -> Iterator[str]:
        """The lines of the body of *resp*, bound as ``_bound_body`` says."""
        if self._profile.silent_prefill:
            return _lines_bound_from_first_frame(resp)
        return resp.iter_lines()

    def _chat_stream(
        self, payload: dict[str, Any], timeout: Any = httpx.USE_CLIENT_DEFAULT
    ) -> Iterator[str]:
        started = False
        ended = False
        bounded: httpx.Request | None = None
        try:
            with (
                self._track(),
                self._http.stream(
                    "POST", _CHAT_PATH, json={**payload, "stream": True}, timeout=timeout
                ) as resp,
            ):
                self._raise_for_status(resp)
                bounded = self._bound_body(resp)
                self._abortable(resp)
                for line in self._body_lines(resp):
                    self._raise_on_stream_error(line)
                    _, delta = _parse_sse_deltas(line, self._profile.reasoning_field)
                    if delta:
                        started = True
                        yield delta
                    ended |= _closes_answer(line)
                _raise_if_cut(started=started, ended=ended)
        except httpx.TransportError as exc:
            _raise_stream_failure(exc, started=started, bounded=bounded)
            raise

    def chat_abortable(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        options: dict[str, Any] | None = None,
        deadline_s: float | None = None,
        cancel: CancelSignal | None = None,
        repeat_guard: RepeatedLineGuard | None = None,
    ) -> ChatResult:
        """Stream a chat completion and return its text and finish reason, or abort it.

        The request runs as an asyncio task on a private loop, so cancelling it
        closes the connection whether or not response headers have arrived, and
        llama-server stops generating for a closed stream. A passed *deadline_s*
        (total seconds, ``None`` for no limit) raises :class:`ChatDeadlineError`;
        a set *cancel*, or a close of this client, raises ``TaskCancelledError``.
        The messages are reshaped as on every chat call (see
        :meth:`_prepare_chat_messages`); the template probe and the window count of that
        reshape run under the same deadline and cancel as the request.
        A *repeat_guard* that sees its run of identical lines ends the stream there: the
        connection closes and the text stops before the run's last line, finish reason ``stop``.
        """
        with self._track(cancel):
            return run_main(
                self._chat_until_stopped(messages, options, deadline_s, cancel, repeat_guard)
            )

    def _abortable_payload(
        self,
        messages: Sequence[Mapping[str, Any]],
        options: dict[str, Any] | None,
        abandoned: threading.Event,
    ) -> dict[str, Any]:
        """The streamed chat body for *messages*, built on a worker thread of the watched call.

        Raises ``TaskCancelledError`` for a call that *abandoned* set, before it stores
        a probe verdict.
        """
        messages = self._prepare_chat_messages(messages, abandoned)
        self._refuse_past_window(messages, None)
        return {
            "model": self._model,
            "messages": messages,
            **self._wire_options(options),
            "stream": True,
        }

    async def _prepare_and_stream(
        self,
        http: httpx.AsyncClient,
        messages: Sequence[Mapping[str, Any]],
        options: dict[str, Any] | None,
        abandoned: threading.Event,
        repeat_guard: RepeatedLineGuard | None,
    ) -> ChatResult:
        """Build the body on a daemon thread, then stream it; one task, so one watch covers both.

        A daemon thread, not the loop's executor: exit joins executor threads, so a hung
        probe there would hold the process after a Ctrl-C.
        """
        loop = asyncio.get_running_loop()
        built = asyncio.Event()

        def build() -> dict[str, Any]:
            try:
                return self._abortable_payload(messages, options, abandoned)
            finally:
                # The loop is closed when the call gave up first; nobody waits for the body then.
                with contextlib.suppress(RuntimeError):
                    loop.call_soon_threadsafe(built.set)

        call = DaemonCall(build, name="lilbee-chat-probe")
        await built.wait()
        return await self._stream_text(http, call.result(), repeat_guard)

    async def _until_stopped(
        self, task: asyncio.Future[Any], cancel: CancelSignal | None = None
    ) -> None:
        """Wait for *task*; raise ``TaskCancelledError`` once *cancel* is set or this closes."""
        while not task.done():
            if self._closing.is_set() or (cancel is not None and cancel.is_set()):
                raise TaskCancelledError
            await asyncio.wait({task}, timeout=_CANCEL_POLL_S)

    def _async_http(self) -> httpx.AsyncClient:
        """An async client for this engine, on the transport of this client."""
        return httpx.AsyncClient(
            base_url=self._base,
            timeout=self._timeout,
            verify=_LOOPBACK_SSL_CONTEXT,
            transport=self._async_transport,
        )

    async def _post_until_closed(self, path: str, body: Mapping[str, Any]) -> None:
        """POST *body* to *path* and check the status; the request ends when this client closes."""
        async with self._async_http() as http:
            post = asyncio.ensure_future(http.post(path, json=body))
            try:
                await self._until_stopped(post)
            finally:
                post.cancel()
                await asyncio.gather(post, return_exceptions=True)
            self._raise_for_status(post.result())

    def _warm_abortable(self, path: str, body: Mapping[str, Any]) -> None:
        """Send one request that loads the upstream; a client close ends it and its retries."""

        def _attempt() -> None:
            with self._track():
                run_main(self._post_until_closed(path, body))

        self._first_answer(lambda: retry_on_gateway_error(_attempt, closing=self._closing))

    def warm_embed(self, text: str) -> None:
        """Load the embed upstream with one input; a close of this client ends the request."""
        self._warm_abortable(_EMBED_PATH, self._embed_request([text]))

    def warm_rerank(self, query: str, candidate: str) -> None:
        """Load the rerank upstream with one pair; a close of this client ends the request.

        The request is the first one that :meth:`rerank` sends for this client's mode.
        """
        if self._profile.rerank_path is not None:
            path = self._native_route(self._profile.rerank_path)
            body = self._profile.rerank_body(query, [candidate], self._profile.rerank_fields)
        elif self._rerank_mode is RerankMode.LLM:
            path, body = _CHAT_PATH, self._llm_rerank_payload(_rerank_template(), query, candidate)
        elif self._rerank_pair is None:
            raise ProviderError(_NO_RERANK_PAIR_ERROR)
        else:
            tokenize = self._require_route(self._profile.tokenize_path, "tokenize")
            path, body = self._native_route(tokenize), _tokenize_body(query, add_special=False)
        self._warm_abortable(path, body)

    async def _chat_until_stopped(
        self,
        messages: Sequence[Mapping[str, Any]],
        options: dict[str, Any] | None,
        deadline_s: float | None,
        cancel: CancelSignal | None,
        repeat_guard: RepeatedLineGuard | None,
    ) -> ChatResult:
        async with self._async_http() as http:
            abandoned = threading.Event()
            chat = asyncio.ensure_future(
                self._prepare_and_stream(http, messages, options, abandoned, repeat_guard)
            )
            try:
                async with asyncio.timeout(deadline_s):
                    await self._until_stopped(chat, cancel)
            except TimeoutError:
                raise ChatDeadlineError(
                    f"{self._profile.label} chat exceeded its {deadline_s:g}s deadline.",
                ) from None
            finally:
                abandoned.set()
                chat.cancel()
                await asyncio.gather(chat, return_exceptions=True)
            return chat.result()

    async def _stream_text(
        self,
        http: httpx.AsyncClient,
        payload: dict[str, Any],
        repeat_guard: RepeatedLineGuard | None,
    ) -> ChatResult:
        splitter = ThinkTagSplitter()
        parts: list[str] = []
        finish = FinishReason.STOP
        ended = False
        bounded: httpx.Request | None = None
        try:
            async with http.stream("POST", _CHAT_PATH, json=payload) as resp:
                if not resp.is_success:
                    await resp.aread()
                self._raise_for_status(resp)
                bounded = self._bound_body(resp)
                lines = (
                    _alines_bound_from_first_frame(resp)
                    if self._profile.silent_prefill
                    else resp.aiter_lines()
                )
                async for line in lines:
                    self._raise_on_stream_error(line)
                    text, reason = _line_text_and_finish(
                        line, splitter, self._profile.reasoning_field, self._lift_reasoning
                    )
                    parts.append(text)
                    ended |= reason is not None or _is_done_line(line)
                    if reason is not None:
                        finish = reason
                    if repeat_guard is not None and repeat_guard.feed(text):
                        return ChatResult(
                            text="".join(parts)[: repeat_guard.cut_at],
                            tool_calls=(),
                            finish_reason=FinishReason.STOP,
                        )
        except httpx.TransportError as exc:
            _raise_stream_failure(exc, started=any(parts), bounded=bounded)
            raise
        parts.extend(item for item in splitter.finish() if isinstance(item, str))
        _raise_if_cut(started=any(parts), ended=ended)
        return ChatResult(text="".join(parts), tool_calls=(), finish_reason=finish)

    def chat_tools(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        tools: list[dict[str, Any]],
        tool_choice: str | dict[str, Any] | None = None,
        options: dict[str, Any] | None = None,
        with_defaults: bool = True,
    ) -> ChatToolResult:
        """Non-streaming chat with function tools; returns content + any tool calls.

        The server is launched with ``--jinja`` so it parses the model's native
        tool-call syntax into structured ``message.tool_calls``. When a model
        instead emits a bare-JSON call as content (a native miss), recover it.
        """
        ask = functools.partial(
            self._tools_once,
            tools=tools,
            tool_choice=tool_choice,
            options=options,
            with_defaults=with_defaults,
        )
        result, reasoning = ask(messages)
        only_reasoned = not result.tool_calls and not result.content.strip() and reasoning
        if only_reasoned and self._refuses_by_resend(options):
            log.warning("%s", refused_message(self._spoken_model))
            result, _ = ask(_with_prompt(messages, STOP_THINKING_PROMPT))
            require_tool_answer(result, self._spoken_model)
        return result

    def _tools_once(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        tools: list[dict[str, Any]],
        tool_choice: str | dict[str, Any] | None,
        options: dict[str, Any] | None,
        with_defaults: bool,
    ) -> tuple[ChatToolResult, tuple[str, ...]]:
        """One tool-call request: the result, and the reasoning the server sent with it."""
        self._refuse_past_window(messages, tools)
        payload: dict[str, Any] = {
            "model": self._model,
            "messages": self._prepare_chat_messages(messages),
            "tools": tools,
            "stream": False,
            **self._wire_options(options, with_defaults=with_defaults),
        }
        if tool_choice is not None:
            payload["tool_choice"] = tool_choice
        with self._track():
            watch = self._engine_limit(
                payload, payload["messages"], tools, tool_choice, options, stream=False
            )
            message = self._post_chat(payload).json()["choices"][0]["message"]
        reasoning, content = _message_parts(
            message, self._profile.reasoning_field, self._lift_reasoning
        )
        _report_finished(watch, reasoning)
        native = _parse_native_tool_calls(message.get("tool_calls"))
        if native:
            return ChatToolResult(content=content, tool_calls=native), reasoning
        return _recover_bare_json_tool_calls(content), reasoning

    def chat_result(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        options: dict[str, Any] | None = None,
        with_defaults: bool = True,
    ) -> ChatResult:
        """Non-streaming chat returning text, tool calls, and a finish reason.

        The server is launched with ``--jinja`` so it parses the model's native
        tool-call syntax into structured ``message.tool_calls``. When a request
        that offered tools gets a bare-JSON call as content (a native miss),
        recover it and report ``tool_calls`` as the finish reason; without tools
        a JSON answer is the answer. Messages are reshaped to
        strict alternation up front when this server's template needs it (see
        :meth:`_prepare_chat_messages`).
        """
        prepared = self._prepare_chat_messages(messages)
        ask = functools.partial(
            self._result_once,
            tools=tools,
            tool_choice=tool_choice,
            with_defaults=with_defaults,
        )
        result = ask(prepared, options=options)

        def again(prompt: str, resent: dict[str, Any] | None) -> ChatResult:
            return ask(self._prepare_chat_messages(_with_prompt(messages, prompt)), options=resent)

        if self._refuses_by_resend(options):
            return refused_result(
                result,
                resend=lambda prompt: again(prompt, options),
                model=self._spoken_model,
            )
        if self._thinking_off(options):
            return dataclasses.replace(result, reasoning=())
        if not self._cuts_reasoning(options):
            return result
        return recut_result(
            result,
            limit=lambda: self._limit_for(
                prepared,
                tools,
                tool_choice,
                options,
                self._wire_options(options, with_defaults=with_defaults),
            ),
            resend=lambda prompt: again(prompt, _without_thinking(options)),
            model=self._spoken_model,
        )

    def _result_once(
        self,
        prepared: Sequence[Mapping[str, Any]],
        *,
        tools: list[dict[str, Any]] | None,
        tool_choice: str | dict[str, Any] | None,
        options: dict[str, Any] | None,
        with_defaults: bool,
    ) -> ChatResult:
        """One non-streaming chat request for messages already shaped for this server."""
        payload = self._chat_payload(
            prepared,
            tools,
            tool_choice,
            options,
            stream=False,
            with_defaults=with_defaults,
        )
        with self._track():
            watch = self._engine_limit(payload, prepared, tools, tool_choice, options, stream=False)
            body = dict(self._post_chat(payload).json())
        choice = body["choices"][0]
        usage = _usage_from_body(body) or TokenUsage()
        message = choice["message"]
        reasoning, content = _message_parts(
            message, self._profile.reasoning_field, self._lift_reasoning
        )
        finish_reason = _coerce_finish_reason(choice.get("finish_reason"))
        _report_finished(watch, reasoning)
        native = _parse_native_tool_calls(message.get("tool_calls"))
        if native:
            return ChatResult(
                text=content,
                tool_calls=tuple(native),
                finish_reason=finish_reason,
                usage=usage,
                reasoning=reasoning,
            )
        recovered = _recover_bare_json_tool_calls(content) if tools else None
        if recovered is not None and recovered.tool_calls:
            return ChatResult(
                text=recovered.content,
                tool_calls=tuple(recovered.tool_calls),
                finish_reason=FinishReason.TOOL_CALLS,
                usage=usage,
                reasoning=reasoning,
            )
        return ChatResult(
            text=content,
            tool_calls=(),
            finish_reason=finish_reason,
            usage=usage,
            reasoning=reasoning,
        )

    def _post_chat(self, payload: dict[str, Any]) -> httpx.Response:
        """The reply to one non-streaming chat request; a gateway error is sent again."""

        def _attempt() -> httpx.Response:
            resp = self._http.post(_CHAT_PATH, json=payload)
            self._raise_for_status(resp)
            return resp

        return self._until_answered(_attempt)

    def _until_answered(self, send: Callable[[], _T]) -> _T:
        """The result of the chat request *send*, sent again after a gateway error.

        ``abort_streams`` and ``close`` end the wait for the next send with
        ``TaskCancelledError``.
        """
        stop = threading.Event()
        with self._in_flight_lock:
            self._waiting_sends.add(stop)
        try:
            return retry_on_gateway_error(send, closing=stop, kinds=_CHAT_RETRY_KINDS)
        finally:
            with self._in_flight_lock:
                self._waiting_sends.discard(stop)

    def _end_waiting_sends(self) -> None:
        """End the wait of each chat request that would be sent again; the caller holds the lock."""
        for waiting in self._waiting_sends:
            waiting.set()

    @contextlib.contextmanager
    def _answering_stream(self, payload: dict[str, Any]) -> Iterator[httpx.Response]:
        """One open chat stream whose status is not an error."""
        with self._http.stream("POST", _CHAT_PATH, json=payload) as resp:
            self._raise_for_status(resp)
            yield resp

    def chat_stream_items(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        options: dict[str, Any] | None = None,
        with_defaults: bool = True,
    ) -> ClosableIterator[ChatStreamItem]:
        """Stream text tokens, reasoning deltas and tool-call deltas from the server's OpenAI SSE.

        Each SSE chunk's ``choices[0].delta`` carries a ``content`` token and/or
        a ``tool_calls`` array; both are surfaced as :data:`ChatStreamItem`
        frames (text strings and :class:`ToolCallDelta`). The dispatch's stream
        translator accumulates the deltas by ``index``. Messages are reshaped to
        strict alternation up front when this server's template needs it (see
        :meth:`_prepare_chat_messages`), so the open never fails on a template
        that rejects the raw tool exchange.

        Not a generator: the up-front probe runs when this is called, not deferred
        to the first iteration, matching the eager non-stream paths.

        When the request offered tools, a model that emits a tool call as
        bare-JSON text instead of native ``tool_calls`` (a native miss, as on the
        non-stream paths) is recovered by wrapping the raw frames; see
        :func:`_recover_bare_json_stream`. Without tools the frames pass through
        as they arrive.
        """
        prepared = self._prepare_chat_messages(messages)
        stream = self._open_chat_stream(prepared, tools, tool_choice, options, with_defaults)

        def asked(prompt: str) -> Sequence[Mapping[str, Any]]:
            return self._prepare_chat_messages(_with_prompt(messages, prompt))

        def again(prompt: str, resent: dict[str, Any] | None) -> Iterator[ChatStreamItem]:
            return self._open_chat_stream(asked(prompt), tools, tool_choice, resent, with_defaults)

        def limit_of(
            sent: Sequence[Mapping[str, Any]], wanted: dict[str, Any] | None
        ) -> ReasoningLimit:
            body = self._wire_options(wanted, with_defaults=with_defaults)
            return self._limit_for(sent, tools, tool_choice, wanted, body)

        if self._refuses_by_resend(options):
            stream = refuse_reasoning(
                stream,
                resend=lambda prompt: again(prompt, options),
                resend_limit=lambda prompt: limit_of(asked(prompt), options),
                model=self._spoken_model,
            )
        elif self._thinking_off(options):
            stream = strip_reasoning(stream)
        elif self._cuts_reasoning(options):
            resent = _without_thinking(options)
            stream = cut_reasoning(
                stream,
                limit=lambda: limit_of(prepared, options),
                resend=lambda prompt: again(prompt, resent),
                resend_limit=lambda prompt: limit_of(asked(prompt), resent),
                model=self._spoken_model,
            )
        return _recover_bare_json_stream(stream) if tools else stream

    def _open_chat_stream(
        self,
        messages: Sequence[Mapping[str, Any]],
        tools: list[dict[str, Any]] | None,
        tool_choice: str | dict[str, Any] | None,
        options: dict[str, Any] | None,
        with_defaults: bool = False,
    ) -> Generator[ChatStreamItem]:
        """Open one SSE chat stream and yield its frames; raises before the first frame."""
        payload = self._chat_payload(
            messages, tools, tool_choice, options, stream=True, with_defaults=with_defaults
        )
        watch: EngineLimitWatch | None = None
        splitter = ThinkTagSplitter()
        on_prefill = self._on_prefill
        prefilling = False
        started = False
        ended = False
        bounded: httpx.Request | None = None
        try:
            with self._track():
                watch = self._engine_limit(
                    payload, messages, tools, tool_choice, options, stream=True
                )
                with contextlib.ExitStack() as opened:
                    # A gateway error has no frame, so a stream is opened again before its first.
                    resp = self._until_answered(
                        lambda: opened.enter_context(self._answering_stream(payload))
                    )
                    bounded = self._bound_body(resp)
                    self._abortable(resp)
                    for line in self._body_lines(resp):
                        self._raise_on_stream_error(line)
                        if on_prefill is not None:
                            progress = _prefill_progress(line)
                            if progress is not None:
                                prefilling = True
                                on_prefill(progress)
                        for item in _parse_sse_stream_items(
                            line, splitter, self._profile.reasoning_field, self._lift_reasoning
                        ):
                            if prefilling and on_prefill is not None:
                                # The first real frame proves prefill is over.
                                prefilling = False
                                on_prefill(None)
                            started = True
                            ended |= isinstance(item, StreamFinish)
                            _watch_item(watch, item, line)
                            yield item
                        ended |= _is_done_line(line)
                    for item in splitter.finish():
                        started = True
                        yield item
                    _raise_if_cut(started=started, ended=ended)
                    _report_finished(watch, ())
        except httpx.TransportError as exc:
            _raise_stream_failure(exc, started=started, bounded=bounded)
            raise
        finally:
            if watch is not None:
                watch.close()
            # A stream that dies or is closed mid-prefill must not leave a
            # stale in-progress reading on the status surface.
            if prefilling and on_prefill is not None:
                on_prefill(None)

    def _chat_payload(
        self,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]] | None,
        tool_choice: str | dict[str, Any] | None,
        options: dict[str, Any] | None,
        *,
        stream: bool,
        with_defaults: bool = False,
    ) -> dict[str, Any]:
        """Build the chat-completions request body shared by the stream and non-stream paths."""
        self._refuse_past_window(messages, tools)
        payload: dict[str, Any] = {"model": self._model, "messages": messages, "stream": stream}
        if stream:
            # include_usage makes llama-server emit a final SSE chunk carrying the
            # token usage (with an empty choices list) just before [DONE].
            payload["stream_options"] = {"include_usage": True}
            payload.update(self._profile.stream_fields)
        if tools is not None:
            payload["tools"] = tools
        if tool_choice is not None:
            payload["tool_choice"] = tool_choice
        payload.update(self._wire_options(options, with_defaults=with_defaults))
        return payload

    @property
    def _spoken_model(self) -> str:
        """The model name a user recognises."""
        return self.model_ref or self._model

    def _thinking_off(self, options: dict[str, Any] | None) -> bool:
        """True for a chat client whose request turns thinking off."""
        template_args = (options or {}).get("chat_template_kwargs") or {}
        return self._lift_reasoning and template_args.get("enable_thinking") is False

    def _thinks(self, options: dict[str, Any] | None) -> bool:
        """True for a chat client whose request leaves thinking on."""
        return self._lift_reasoning and not self._thinking_off(options)

    def _refuses_by_resend(self, options: dict[str, Any] | None) -> bool:
        """True when thinking is off and the engine takes no budget to hold it there."""
        return not self._profile.takes_reasoning_budget and self._thinking_off(options)

    def _cuts_reasoning(self, options: dict[str, Any] | None) -> bool:
        """True when the client, not the engine, must stop the reasoning."""
        return not self._profile.takes_reasoning_budget and self._thinks(options)

    def _limit_for(
        self,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]] | None,
        tool_choice: str | dict[str, Any] | None,
        options: dict[str, Any] | None,
        body: Mapping[str, Any],
    ) -> ReasoningLimit:
        """The reasoning limit of one turn; *body* holds the output cap the server reads."""
        prompt_tokens = (
            self._prompt_tokens(messages, tools, tool_choice, options) if self._chat_ctx else 0
        )
        return reasoning_limit(
            ctx=self._chat_ctx,
            prompt_tokens=prompt_tokens,
            max_tokens=body.get(self._profile.option_names.get("max_tokens", "max_tokens")),
            request=(options or {}).get(REASONING_OPTION),
        )

    def _prompt_tokens(
        self,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]] | None,
        tool_choice: str | dict[str, Any] | None,
        options: dict[str, Any] | None,
    ) -> int:
        """The tokens of the prompt, or an estimate when the server cannot count them."""
        try:
            return self.count_chat_prompt_tokens(
                messages, tools=tools, tool_choice=tool_choice, options=options
            )
        except (NotImplementedError, ProviderError, httpx.HTTPError, KeyError, ValueError) as exc:
            log.debug("Estimating the prompt of %s: %s", self._spoken_model, exc)
            return estimate_tokens("\n".join(_message_text(message) for message in messages))

    def _engine_limit(
        self,
        payload: dict[str, Any],
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]] | None,
        tool_choice: str | dict[str, Any] | None,
        options: dict[str, Any] | None,
        *,
        stream: bool,
    ) -> EngineLimitWatch | None:
        """Put the thinking budget in *payload*, for an engine that takes one.

        A request with thinking off gets a budget of zero and no watch.
        """
        if not self._profile.takes_reasoning_budget:
            return None
        if self._thinking_off(options):
            payload["thinking_budget_tokens"] = 0
        if not self._thinks(options):
            return None
        limit = self._limit_for(messages, tools, tool_choice, options, payload)
        if limit.tokens is not None:
            payload["thinking_budget_tokens"] = limit.tokens
            payload["reasoning_budget_message"] = BUDGET_MESSAGE
        if stream and limit.seconds:
            payload["reasoning_control"] = True
        return EngineLimitWatch(limit, self._spoken_model, self._end_thinking)

    def _end_thinking(self, completion_id: str) -> None:
        """Ask the server to end the thinking of a running turn."""
        resp = self._http.post(
            self._native_route(_CONTROL_PATH),
            json={"id": completion_id, "action": "reasoning_end"},
        )
        resp.raise_for_status()

    def _refuse_past_window(
        self, messages: Sequence[Mapping[str, Any]], tools: Sequence[Mapping[str, Any]] | None
    ) -> None:
        """Raise the context-overflow error for a prompt past the served window, before it is sent.

        Only an engine that names a count route is checked: it accepts any prompt up to the
        model's own length, so the client holds the window. A token is at least one byte, so a
        prompt with no more bytes than the window needs no count; a longer one is counted by the
        engine's tokenizer over the message text and the tool definitions, which leaves out the
        chat template. A count that fails refuses the prompt with an error that says so. The
        count of an abortable chat runs under its cancel and deadline; any other chat waits for
        it, bounded by the client timeout.
        """
        path = self._profile.window_tokenize_path
        if path is None or not self._chat_ctx:
            return
        text = "\n".join(_message_text(message) for message in messages)
        if tools:
            text += "\n" + json.dumps(tools, ensure_ascii=False)
        if len(text.encode("utf-8")) <= self._chat_ctx:
            return
        count = len(self._count_window_tokens(path, text))
        if count > self._chat_ctx:
            raise PromptTooLongError(_CONTEXT_OVERFLOW_TEXT, prompt_tokens=count)

    def _count_window_tokens(self, path: str, text: str) -> list[int]:
        """Token ids of *text* from the engine's count route; a gateway error is retried.

        A failed count raises a ProviderError that says the prompt was not sent, because a
        prompt that cannot be counted cannot be held to the window.
        """

        def _call() -> list[int]:
            resp = self._http.post(
                self._native_route(path),
                json={"model": self._profile.window_tokenize_model, "text": text},
            )
            self._raise_for_status(resp)
            return list(resp.json()["tokens"])

        try:
            with self._track():
                return retry_on_gateway_error(_call)
        except (ProviderError, httpx.HTTPError, KeyError, ValueError) as exc:
            if isinstance(exc, ProviderError):
                kind = exc.kind
            elif isinstance(exc, httpx.HTTPError):
                kind = ProviderErrorKind.CONNECTION
            else:
                kind = ProviderErrorKind.SERVER
            raise ProviderError(
                f"{self._profile.label} could not count the tokens of the prompt, so the "
                f"prompt was not sent: {exc}",
                kind=kind,
            ) from exc

    def _wire_options(
        self, options: dict[str, Any] | None, *, with_defaults: bool = False
    ) -> dict[str, Any]:
        """*options* without the fields this server's engine does not read or enforce.

        With *with_defaults*, the server's default options sit under the model file's values
        and the request's, so either one wins. An internal call asks for none.

        A ``json_schema`` request is a promise that the reply fits the schema, so it is
        refused. A ``json_object`` request is advice, so it is dropped. A ``text`` request
        asks for nothing and goes through. Any other format is refused, because the server
        ignores it.
        """
        defaults = self._default_options() if with_defaults else {}
        given = {**defaults, **self._file_sampling(), **(options or {})}
        wire = {self._profile.option_names.get(k, k): v for k, v in given.items()}
        # The thinking budget goes to the server under its own name, see _engine_limit.
        wire.pop(REASONING_OPTION, None)
        if not self._profile.takes_cache_prompt:
            wire.pop("cache_prompt", None)
        if not self._profile.takes_seed and isinstance(wire.get("seed"), ChosenSeed):
            wire.pop("seed")
        if self._profile.structured_output or "response_format" not in wire:
            return wire
        reply_format = wire["response_format"]
        # The caller's value is untyped: a non-mapping has no type.
        reply_type = reply_format.get("type") if isinstance(reply_format, Mapping) else None
        if reply_type == "json_object":
            del wire["response_format"]
        elif reply_type != "text":
            raise self._refused_reply_format(reply_format, reply_type)
        return wire

    def _refused_reply_format(
        self, reply_format: object, reply_type: object
    ) -> StructuredOutputRefusedError:
        """The 400 for a ``response_format`` this server's engine ignores."""
        label = self._profile.label
        if reply_type == "json_schema":
            message = (
                f"{label} does not enforce a JSON schema. "
                "Use a llama.cpp model for structured output."
            )
        else:
            message = f"{label} does not support response_format {reply_format!r}. Use type text."
        return StructuredOutputRefusedError(message)

    def _prepare_chat_messages(
        self,
        messages: Sequence[Mapping[str, Any]],
        abandoned: threading.Event | None = None,
    ) -> Sequence[Mapping[str, Any]]:
        """Reshape *messages* to strict alternation when this server's template needs it.

        The need is detected once per server by :meth:`_ensure_alternation_probed`
        (a binary accept/reject of a representative tool exchange against the live
        template), then cached, so real requests are normalized up front rather
        than failing and retrying. A lone user message needs no reshape and sends no probe.
        A probe that *abandoned* marks as given up raises ``TaskCancelledError`` and
        stores no verdict.
        """
        if len(messages) == 1 and messages[0].get("role") == "user":
            return messages
        messages = _without_blank_inner_system(messages)
        self._ensure_alternation_probed(abandoned)
        if self._needs_alternation:
            return to_alternating([dict(m) for m in messages])
        if _has_inner_system(messages) and not self._ensure_inner_system_probed(abandoned):
            return fold_inner_system(messages)
        return messages

    def _ensure_inner_system_probed(self, abandoned: threading.Event | None = None) -> bool:
        """Whether the template accepts a system message that is not first.

        Caches only a conclusive verdict. A transient failure counts as "no" for
        this request, so the message is folded and the next request probes again.
        """
        if self._accepts_inner_system is not None:
            return self._accepts_inner_system
        with self._inner_system_lock:
            if self._accepts_inner_system is None:
                _stop_if_abandoned(abandoned)
                verdict = self._chat_probe(_INNER_SYSTEM_PROBE_MESSAGES, tools=None)
                _stop_if_abandoned(abandoned)
                self._accepts_inner_system = verdict
            return bool(self._accepts_inner_system)

    def _ensure_alternation_probed(self, abandoned: threading.Event | None = None) -> None:
        """Probe the live template once to learn whether it needs alternation.

        Caches only a conclusive verdict: a transient unreachable server leaves
        the flag unset so the next request re-probes rather than locking in a
        wrong answer. A probe that *abandoned* marks as given up stores nothing.
        """
        if self._needs_alternation is not None:
            return
        with self._alternation_lock:
            if self._needs_alternation is not None:
                return
            _stop_if_abandoned(abandoned)
            verdict = self._probe_alternation()
            _stop_if_abandoned(abandoned)
            if verdict is not None:
                self._needs_alternation = verdict

    def _probe_alternation(self) -> bool | None:
        """Whether the template needs normalization: ``None`` when undetermined.

        Renders the probe exchange as sent; if the template accepts it, no
        normalization is needed. If it rejects it, normalization is needed only
        when the reshaped exchange is accepted. A transient failure on either
        render is inconclusive (``None``) so no verdict is cached; a genuine
        rejection of both forms is a conclusive ``False`` (the template fault is
        unrelated to alternation, so reshaping would not help).
        """
        raw = self._chat_probe(_ALTERNATION_PROBE_MESSAGES)
        if raw is None:
            return None  # transient; stay undetermined so the next request re-probes
        if raw:
            return False  # the template renders the raw OpenAI exchange as sent
        reshaped = self._chat_probe(to_alternating([dict(m) for m in _ALTERNATION_PROBE_MESSAGES]))
        if reshaped is None:
            return None  # transient on the reshape probe; stay undetermined
        return reshaped

    def _chat_probe(
        self,
        messages: Sequence[Mapping[str, Any]],
        tools: list[ChatTool] | None = _ALTERNATION_PROBE_TOOLS,
    ) -> bool | None:
        """Post the probe exchange: ``True`` rendered, ``False`` rejected, ``None`` undetermined.

        A connection failure or a server-busy (HTTP 429) response is transient and
        unrelated to the template, so it is undetermined: only a clean render or a
        genuine rejection is a verdict the caller may cache.
        """
        payload = self._chat_payload(
            messages, tools, None, _ALTERNATION_PROBE_OPTIONS, stream=False
        )
        try:
            with self._track():
                resp = self._http.post(
                    _CHAT_PATH, json=payload, timeout=_ALTERNATION_PROBE_TIMEOUT_S
                )
                self._raise_for_status(resp)
        except (ProviderError, httpx.TransportError) as exc:
            return None if _is_transient_probe_failure(exc) else False
        return True

    def embed(self, texts: list[str]) -> list[Vector]:
        """Embed a batch via ``/v1/embeddings``."""
        if not texts:
            # Match the in-process embedder; the server rejects an empty input.
            return []
        return self._first_answer(lambda: self._embed_texts(texts))

    def _embed_texts(self, texts: list[str]) -> list[Vector]:
        vectors: list[Vector] = []
        sub_batches = self._truncate_and_subbatch(texts, estimate=True)
        for sub_batch in sub_batches:
            data = self._embed_subbatch(sub_batch)
            vectors.extend(_embedding_vector(item, self._profile) for item in data)
        self._note_cut_inputs([text for batch in sub_batches for text in batch])
        return vectors

    def _note_cut_inputs(self, sent: list[str]) -> None:
        """Record an embed's input count and the server's cuts; a failure never raises."""
        cut, limit = 0, None
        if time.monotonic() >= self._check_resume_at:
            try:
                limit = self._input_limit()
                path = self._profile.input_count_path
                if limit is not None and path is not None:
                    for past in self._counts_past_limit(sent, limit, path):
                        cut += past
            except _TRUNCATION_CHECK_FAILURES:
                # The thread that sent the failed request paused the check before it let go
                # of the request, so every thread that reaches here finds the pause set.
                pass
        note_truncated(cut, len(sent), limit)

    def _counts_past_limit(self, sent: list[str], limit: int, path: str) -> Iterator[int]:
        """Yield how many of *sent* are past *limit*, in parts, so a failure keeps earlier parts.

        Each distinct input is counted once, in parts of the batch limit, and tallied each time
        it was sent.
        """
        times = Counter(sent)
        distinct = list(times)
        step = self._batch_limit or _EMBED_N_SEQ_MAX
        for start in range(0, len(distinct), step):
            part = distinct[start : start + step]
            tokens = self._route_token_counts(path, part)
            yield sum(
                times[text] for text, count in zip(part, tokens, strict=True) if count > limit
            )

    def _pause_truncation_check(self, exc: Exception, route: str | None) -> None:
        """Pause the check after *exc* from *route*, and warn once of an unexpected answer.

        A dead or busy router costs one debug line. An answer the check cannot use is
        a warning, because the inputs the router cuts go unreported. Both pause the
        check for a cool-down; a route the router does not have pauses it for good.
        """
        absent = isinstance(exc, ProviderError) and exc.kind is ProviderErrorKind.NOT_FOUND
        pause = math.inf if absent else _TRUNCATION_CHECK_RETRY_S
        self._check_resume_at = time.monotonic() + pause
        if _is_transient_probe_failure(exc):
            log.debug("Embed truncation check skipped: %s", exc)
        elif not self._check_warned:
            self._check_warned = True
            log.warning(
                "Embed truncation check skipped: the router's %s route gave an unexpected "
                "answer (%s). Embed inputs the router cuts are not reported.",
                route,
                exc,
            )

    def _raise_for_side_route(self, resp: httpx.Response) -> None:
        """Raise for a failed side-route answer; a 404 says the router has no such route."""
        if resp.status_code == httpx.codes.NOT_FOUND:
            shown = redact_output(resp.text.strip())[:200]
            raise ProviderError(
                f"{self._profile.label} has no such route (HTTP 404): {shown}",
                kind=ProviderErrorKind.NOT_FOUND,
                public_message=f"{self._profile.label} has no such route (HTTP 404).",
            )
        try:
            self._raise_for_status(resp)
        except ProviderError as exc:
            if resp.status_code not in _ONE_REQUEST_REFUSALS:
                raise
            raise _SideRouteRefusalError(str(exc), kind=exc.kind) from exc

    def _pausing(self, route: str) -> Callable[[BaseException], None]:
        """A failure hook for ``_single_flight`` that pauses the check when *route* fails."""

        def pause(exc: BaseException) -> None:
            if isinstance(exc, _TRUNCATION_CHECK_FAILURES):
                self._pause_truncation_check(exc, route)

        return pause

    def _single_flight(
        self,
        key: tuple[Any, ...],
        request: Callable[[], _T],
        *,
        on_failure: Callable[[BaseException], None] | None = None,
    ) -> _T:
        """The answer of *request*, sent once for all the threads that ask for *key* together.

        The first thread to ask sends it. A thread that asks while it runs waits for that
        answer, or its failure, so a hung route holds each caller once and takes one
        request, not one for each thread. The slot clears when the request ends, whatever
        way it ends, so a later caller sends a new one. *on_failure* runs before the slot
        clears, so a caller that asks after the clear already finds what it set.
        """
        with self._flights_lock:
            flight = self._flights.get(key)
            leader = flight is None
            if flight is None:
                flight = self._flights[key] = Future()
        if not leader:
            waited: _T = flight.result()
            return waited
        try:
            answer = request()
        except BaseException as exc:
            if on_failure is not None:
                on_failure(exc)
            flight.set_exception(exc)
            raise
        else:
            flight.set_result(answer)
            return answer
        finally:
            with self._flights_lock:
                del self._flights[key]

    def input_limit(self) -> int | None:
        """The server's ``max_input_length``, or None when it reports none or the read fails.

        A failed read pauses the next one for the truncation check's cool-down, so a router
        without the route is not asked again on every call.
        """
        if self._max_input is None and time.monotonic() < self._check_resume_at:
            return None
        try:
            return self._input_limit()
        except _TRUNCATION_CHECK_FAILURES:
            return None

    @property
    def known_input_limit(self) -> int | None:
        """The ``max_input_length`` this client has already read; it never sends a request.

        After a launch did not finish starting, any request starts that launch again, so
        a window read then uses only this.
        """
        return self._max_input

    def _input_limit(self) -> int | None:
        """The server's ``max_input_length``, read once per client."""
        path = self._profile.input_limit_path
        if path is None:
            return self._max_input
        return self._single_flight(
            ("limit",), lambda: self._read_input_limit(path), on_failure=self._pausing(path)
        )

    def _read_input_limit(self, path: str) -> int:
        if self._max_input is None:
            with PROCESS_HOLD.held():
                resp = self._http.get(self._native_route(path), timeout=_TRUNCATION_CHECK_TIMEOUT_S)
            self._raise_for_side_route(resp)
            self._max_input = int(resp.json()["max_input_length"])
        return self._max_input

    def _count_route_tokens(
        self, path: str, inputs: list[str], *, timeout: float | None = None
    ) -> list[list[dict[str, Any]]]:
        """The token lists the route *path* answers for *inputs*, one list for each input.

        Without a *timeout* the request waits as long as the client's own timeout.
        """
        extra: dict[str, Any] = {} if timeout is None else {"timeout": timeout}
        with PROCESS_HOLD.held():
            resp = self._http.post(self._native_route(path), json={"inputs": inputs}, **extra)
        self._raise_for_side_route(resp)
        counts = resp.json()
        if not isinstance(counts, list) or not all(isinstance(tokens, list) for tokens in counts):
            shown = redact_output(resp.text.strip())[:200]
            raise ValueError(f"the body is not a list of token lists: {shown}")
        return counts

    def _route_token_counts(self, path: str, texts: list[str]) -> list[int]:
        """The token count of each of *texts* on the route *path*.

        Threads that count the same texts together share one request. A thread that waits
        for the first probe of other texts sends its own request after it. A failure pauses
        the check before any thread sees it.
        """
        led = False

        def count() -> list[int]:
            answer = self._count_route_tokens(path, texts, timeout=_TRUNCATION_CHECK_TIMEOUT_S)
            if len(answer) != len(texts):
                raise ValueError(f"{len(answer)} token lists for {len(texts)} inputs")
            self._count_route_answered = True
            return [len(tokens) for tokens in answer]

        pausing = self._pausing(path)
        if self._count_route_answered:
            return self._single_flight(("count", tuple(texts)), count, on_failure=pausing)

        def first_probe() -> tuple[tuple[str, ...], list[int]]:
            nonlocal led
            led = True
            return tuple(texts), count()

        # Until the route has answered once, one thread probes it, whatever it counts. The
        # other threads wait for that probe: a failure reaches them. A success serves the
        # threads that count the same texts, and each other thread counts its own.
        # One request at a time goes to a route that has not answered: a slow route gets no
        # parallel counts from the first embeds, and a hung route gets one. A refusal of the
        # probe's request is an answer of a live route, so each waiting thread counts its own.
        try:
            probed_texts, probed = self._single_flight(
                ("first-probe", path), first_probe, on_failure=pausing
            )
        except _SideRouteRefusalError:
            if led:
                raise
        else:
            if probed_texts == tuple(texts):
                return probed
        return self._single_flight(("count", tuple(texts)), count, on_failure=pausing)

    def _embed_subbatch(self, sub_batch: list[str]) -> list[dict[str, Any]]:
        """Embed one estimate-budgeted sub-batch, re-truncating exactly on overflow.

        ``estimate_tokens`` counts ASCII by characters and can under-count token-dense
        ASCII inputs (XML, code), so an estimate-trusted input may still exceed the server's
        context. On that error -- and only that -- redo the batch with exact
        server-side tokenization, which truncates the oversize input to the cap.
        An engine with no tokenize route cannot truncate more exactly than the
        estimate did, so it raises the overflow with no resend.
        """
        try:
            return self._embeddings_call(sub_batch)
        except ProviderError as exc:
            if exc.kind is not ProviderErrorKind.CONTEXT_OVERFLOW:
                raise
            if self._profile.tokenize_path is None:
                raise
            data: list[dict[str, Any]] = []
            for exact in self._truncate_and_subbatch(sub_batch, estimate=False):
                data.extend(self._embeddings_call(exact))
            return data

    def rerank(self, query: str, candidates: list[str]) -> list[float]:
        """Relevance scores, in candidate order.

        The order of the paths is fixed. An engine with a rerank route scores the
        pairs itself, whatever the mode. An LLM reranker scores by its yes/no verdict
        and builds no pair. A cross-encoder (``--pooling rank``) goes through
        ``/v1/rerank``, which refuses a pair past the token cap, so each pair is
        cut to it first (:class:`RerankPair`). Candidates that keep the same length
        of the query go out together, at most ``_EMBED_N_SEQ_MAX`` per request.
        """
        if not candidates:
            return []
        return self._first_answer(lambda: self._rerank_scores(query, candidates))

    def _rerank_scores(self, query: str, candidates: list[str]) -> list[float]:
        """The scores of a non-empty candidate list, by the path the engine serves."""
        if self._profile.rerank_path is not None:
            step = self._batch_limit or len(candidates)
            return self._rerank_route(self._profile.rerank_path, query, candidates, step)
        if self._rerank_mode is RerankMode.LLM:
            return self._rerank_llm(query, candidates)
        pair = self._rerank_pair
        if pair is None:
            raise ProviderError(_NO_RERANK_PAIR_ERROR)
        return self._rerank_cut_pairs(pair, query, candidates)

    def _rerank_cut_pairs(self, pair: RerankPair, query: str, candidates: list[str]) -> list[float]:
        """Cross-encoder scores, in candidate order, with each pair cut to the token cap."""
        room = self._pair_room(pair)
        query_ids = self._text_ids(query)
        texts: list[str] = []
        by_query_length: dict[int, list[int]] = {}
        for index, candidate in enumerate(candidates):
            ids = self._text_ids(candidate)
            query_kept, kept = cut_longest_first(query_ids, ids, room)
            texts.append(self._cut_text(candidate, ids, len(kept)))
            by_query_length.setdefault(len(query_kept), []).append(index)
        step = self._batch_limit or _EMBED_N_SEQ_MAX
        scores = [0.0] * len(candidates)
        for length, indexes in by_query_length.items():
            cut_query = self._cut_text(query, query_ids, length)
            found = self._rerank_route(
                _CROSS_ENCODER_RERANK_PATH, cut_query, [texts[i] for i in indexes], step
            )
            for index, score in zip(indexes, found, strict=True):
                scores[index] = score
        return scores

    def _pair_room(self, pair: RerankPair) -> int | None:
        """The tokens the token cap leaves for the two texts of *pair*; None with no cap."""
        if self._token_cap is None:
            return None
        if self._rerank_frame is None:
            self._rerank_frame = pair.frame_tokens(self._template_tokens)
        return self._token_cap - self._rerank_frame

    def _template_tokens(self, text: str) -> int:
        """The token count of a template's *text*, with its special tokens parsed."""
        return len(self._tokenize(text, add_special=False, parse_special=True))

    def _cut_text(self, text: str, ids: list[int], keep: int) -> str:
        """The longest prefix of *text* found that tokenizes to at most *keep* ids.

        *ids* are the ids of the whole text. The offset is found by interpolation on the
        token counts, with a plain middle on every third step to bound the search.
        """
        if len(ids) <= keep:
            return text
        low, low_count = 0, 0
        high, high_count = len(text), len(ids)
        steps = 0
        while high - low > 1:
            steps += 1
            if steps % _CUT_BISECT_EVERY == 0:
                offset = (low + high) // 2
            else:
                offset = low + (keep - low_count) * (high - low) // (high_count - low_count)
                offset = min(max(offset, low + 1), high - 1)
            found = self._text_ids(text[:offset])
            if found == ids[:keep]:
                return text[:offset]
            if len(found) <= keep:
                low, low_count = offset, len(found)
            else:
                high, high_count = offset, len(found)
        return text[:low]

    def _text_ids(self, text: str) -> list[int]:
        """The token ids of *text* alone: no special tokens added, none parsed from it."""
        return self._tokenize(text, add_special=False)

    def _rerank_route(self, path: str, query: str, candidates: list[str], step: int) -> list[float]:
        """Scores from the engine's rerank route, in candidate order.

        The route goes through the native path of llama-swap, which finds the model
        there. Candidates go out in requests of at most *step*.
        """
        scores: list[float] = []
        overflows: list[str] = []
        batches = 0
        for start in range(0, len(candidates), step):
            batches += 1
            batch_scores, overflow = self._rerank_route_batch(
                path, query, candidates[start : start + step]
            )
            scores.extend(batch_scores)
            if overflow is not None:
                overflows.append(overflow)
        if overflows:
            log.warning(
                "Rerank query and candidate exceed the reranker's token limit in %d of %d "
                "batches; the server truncates the input (%s)",
                len(overflows),
                batches,
                redact_output(overflows[0]),
            )
        return scores

    def _rerank_route_batch(
        self, path: str, query: str, texts: list[str]
    ) -> tuple[list[float], str | None]:
        """Scores for one batch, and the server's overflow answer when it had to truncate."""

        def _post(extra: Mapping[str, Any]) -> httpx.Response:
            return self._http.post(
                self._native_route(path), json=self._profile.rerank_body(query, texts, extra)
            )

        def _call() -> tuple[Any, str | None]:
            with self._track():
                resp = _post(self._profile.rerank_fields)
                overflow = None
                if self._profile.rerank_fields and self._is_context_overflow(resp):
                    overflow = resp.text.strip()
                    resp = _post({})
                self._raise_for_status(resp)
                return resp.json(), overflow

        payload, overflow = retry_on_gateway_error(_call)
        by_index = self._profile.rerank_scores(payload)
        if sorted(by_index) != list(range(len(texts))):
            raise ProviderError(
                f"The reranker did not return one score for each of the {len(texts)} candidates.",
            )
        return [by_index[i] for i in range(len(texts))], overflow

    @property
    def _batch_limit(self) -> int | None:
        """The most inputs one embed or rerank request holds, from the engine's profile."""
        return self._profile.batch_limit

    def _rerank_llm(self, query: str, candidates: list[str]) -> list[float]:
        """Score each candidate by an LLM's yes/no first-token logprob.

        Raises ``ProviderError`` when no candidate yields a verdict.
        """
        template = _rerank_template()
        workers = min(LLM_RERANK_CONCURRENCY, len(candidates))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            scores = list(pool.map(lambda c: self._llm_rerank_one(template, query, c), candidates))
        if all(score is None for score in scores):
            raise ProviderError(_LLM_RERANK_NO_VERDICT_ERROR)
        return [0.0 if score is None else score for score in scores]

    def _llm_rerank_payload(self, template: str, query: str, candidate: str) -> dict[str, Any]:
        """The chat body that scores one *candidate* against *query* under *template*."""
        content = template.format(query=query, document=candidate)
        return {
            "model": self._model,
            "messages": [{"role": "user", "content": content}],
            "max_tokens": 1,
            "temperature": 0,
            "logprobs": True,
            "top_logprobs": _LLM_RERANK_TOP_LOGPROBS,
            "stream": False,
            # Scoring reads the first generated token; a thinking template would
            # spend it opening a <think> block instead of answering.
            "chat_template_kwargs": {"enable_thinking": False},
        }

    def _llm_rerank_one(self, template: str, query: str, candidate: str) -> float | None:
        """One chat request scoring a single candidate's relevance to the query."""
        payload = self._llm_rerank_payload(template, query, candidate)

        def _call() -> dict[str, Any]:
            with self._track():
                resp = self._http.post(_CHAT_PATH, json=payload)
                self._raise_for_status(resp)
                return dict(resp.json())

        return _llm_rerank_score(_first_token_top_logprobs(retry_on_gateway_error(_call)))

    def _embed_request(self, inputs: list[str] | list[list[int]]) -> dict[str, Any]:
        """The body of one ``/v1/embeddings`` request for *inputs*."""
        return {
            "model": self._model,
            "input": inputs,
            **self._profile.embed_fields,
            "encoding_format": _EMBED_ENCODING_FORMAT,
        }

    def _input_bytes_budget(self) -> int:
        """The body bytes the inputs of one embed request may take, a comma each included."""
        envelope = _wire_bytes(self._embed_request([]))
        return _EMBED_PAYLOAD_LIMIT - _EMBED_BODY_MARGIN - envelope

    def _embeddings_call(self, inputs: list[str] | list[list[int]]) -> list[dict[str, Any]]:
        """POST one already-budgeted sub-batch (texts or token ids) to ``/v1/embeddings``."""

        def _call() -> list[dict[str, Any]]:
            with self._track():
                resp = self._http.post(_EMBED_PATH, json=self._embed_request(inputs))
                self._raise_for_status(resp)
                data = resp.json()["data"]
            if len(data) != len(inputs):
                raise ProviderError(
                    f"Embedder returned {len(data)} vectors for {len(inputs)} inputs",
                )
            return list(data)

        return retry_on_gateway_error(_call)

    def _truncate_and_subbatch(self, texts: list[str], *, estimate: bool) -> list[list[str]]:
        """Token-truncate over-cap inputs, then pack into server-sized sub-batches.

        An input longer than ``token_cap`` (the server's per-slot context /
        n_batch) is truncated to it via the server's tokenizer, since the server
        cannot split a pooled embedding sequence. Inputs are then grouped so each
        request stays within both the request token budget (the profile's
        ``request_tokens``, never below ``token_cap``) and the sequence limit (the
        profile's ``batch_limit``, else ``_EMBED_N_SEQ_MAX``), bounding per-request
        size and the gateway-retry window. An engine that cuts inputs itself also
        gets requests whose encoded body stays within its payload limit. No cap
        (chat/vision) sends a single batch untouched, unless the profile sets a
        ``batch_limit``.

        When ``estimate`` is set the per-input token count comes from
        :func:`estimate_tokens`, and ``/tokenize`` is consulted only for the
        rare input whose estimate exceeds the cap -- eliminating a round-trip per
        chunk during bulk ingest. ``estimate=False`` (the overflow redo) tokenizes
        every input exactly.
        """
        limit = self._batch_limit
        if self._token_cap is None:
            if limit is None:
                return [texts]
            return [texts[start : start + limit] for start in range(0, len(texts), limit)]
        cap = self._token_cap
        budget = max(cap, self._profile.request_tokens or 0)
        limit = limit or _EMBED_N_SEQ_MAX
        whole = self._profile.input_limit_path is not None
        byte_budget = self._input_bytes_budget()
        batches: list[list[str]] = []
        current: list[str] = []
        current_tokens = current_bytes = 0
        for text in texts:
            item, item_tokens = self._fit_input(text, cap, estimate=estimate)
            item_bytes = _wire_bytes(item) + 1 if whole else 0
            if current and (
                current_tokens + item_tokens > budget
                or len(current) >= limit
                or current_bytes + item_bytes > byte_budget
            ):
                batches.append(current)
                current = []
                current_tokens = current_bytes = 0
            current.append(item)
            current_tokens += item_tokens
            current_bytes += item_bytes
        if current:
            batches.append(current)
        return batches

    def _fit_input(self, text: str, cap: int, *, estimate: bool) -> tuple[str, int]:
        """Return ``(input, token_count)`` for one sequence, truncating if over cap.

        Estimation short-circuits the common case: an estimate within the cap is
        trusted (no ``/tokenize``); only an over-cap estimate is confirmed against
        the server tokenizer and truncated if it really exceeds the cap. An engine
        that reports its input limit cuts a longer input by its own tokens, so the
        input goes whole, within the payload bound; another engine gets the estimate cut.
        """
        if estimate or self._profile.tokenize_path is None:
            est = estimate_tokens(text)
            if est <= cap:
                return text, est
            if self._profile.tokenize_path is None:
                if self._profile.input_limit_path is not None:
                    room = self._input_bytes_budget() - 1
                    if _wire_bytes(text) > room:
                        text = _cut_to_wire_bytes(text, room)
                    return text, cap
                note_cut_to_limit(f"~{est}", cap)
                return cut_to_tokens(text, cap), cap
        tokens = self._tokenize(text)
        if len(tokens) > cap:
            note_cut_to_limit(str(len(tokens)), cap)
            return self._detokenize(tokens[:cap]), cap
        return text, max(1, len(tokens))

    def _native_route(self, suffix: str) -> str:
        """Path for a native (non-OpenAI) llama-server route through llama-swap.

        llama-swap proxies these only under ``/upstream/<model>/...``; the model
        is carried in the path, not the body (unlike the ``/v1`` OpenAI routes).
        """
        return f"{_UPSTREAM_PREFIX}/{self._model}{suffix}"

    def _ready_upstreams(self) -> set[str]:
        """The model ids that llama-swap lists as running and ready."""
        resp = self._http.get(RUNNING_PATH, timeout=_UPSTREAM_CHECK_TIMEOUT_S)
        self._raise_for_side_route(resp)
        try:
            return ready_model_ids(resp.json())
        except (KeyError, TypeError, AttributeError) as exc:
            raise ValueError(f"llama-swap sent a running list of another shape: {exc}") from exc

    def _read_check(self, check: UpstreamCheck) -> str | None:
        """The error that the engine's reply on the route of *check* shows, or None.

        Read the route only while llama-swap lists the model as running. A reply that
        cannot be read raises a SERVER-kind error, which the gateway retry reads again.
        """
        label = self._profile.label
        try:
            if self._model not in self._ready_upstreams():
                stopped = f"{label} is not running the model."
                raise ProviderError(stopped, kind=ProviderErrorKind.SERVER, public_message=stopped)
            route = self._native_route(check.path)
            resp = self._http.get(route, timeout=_UPSTREAM_CHECK_TIMEOUT_S)
            self._raise_for_side_route(resp)
            body = resp.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise ProviderError(
                str(exc) or type(exc).__name__, kind=ProviderErrorKind.SERVER
            ) from exc
        return check.refusal(body)

    def _confirm_device(self, check: UpstreamCheck) -> None:
        """Raise when the engine's reply on the route of *check* names another device.

        A reply that cannot be read is read again within the gateway retry budget, and
        raises when it stays unreadable: the claim stands only on the engine's own
        report. A reply that names another device raises :class:`DeviceRefusedError`.
        """
        label = self._profile.label
        try:
            refusal = retry_on_gateway_error(lambda: self._read_check(check))
        except ProviderError as exc:
            reason = str(exc).rstrip(".")
            raise ProviderError(
                f"{label} did not report the device of the model: {reason}. Check that the "
                f"{label} server is running, then restart lilbee.",
            ) from exc
        if refusal is not None:
            raise DeviceRefusedError(refusal, kind=ProviderErrorKind.BAD_REQUEST)

    def ensure_device(self, cancel: CancelSignal | None = None) -> None:
        """Raise unless the engine reports the model on the device it was placed on.

        Every request counted in flight runs this first (see :meth:`_track`), so the
        check holds wherever a client is built. The token routes are not counted; no
        engine with a device route serves them. The first request of a client whose
        profile names a device route loads the model, reads the device, and only then
        goes on. A refusal stops the upstream and stays on this client: every later
        request raises it and none reaches the upstream. An unreadable reply raises,
        and the next request reads again.

        A request that waits for another request's check ends with
        ``TaskCancelledError`` once *cancel* is set or this client closes.
        """
        check = self._profile.device_check
        if check is None or self._device_ok or self._device_checker == threading.get_ident():
            return
        self._raise_device_refusal()
        with self._device_cond:
            while self._device_checking:
                if self._closing.is_set() or (cancel is not None and cancel.is_set()):
                    raise TaskCancelledError
                self._device_cond.wait(_CANCEL_POLL_S)
            self._raise_device_refusal()
            if self._device_ok:
                return
            # The reservation keeps a reload on another thread from closing this
            # client between the requests of the check.
            self.reserve()
            self._device_checking = True
            self._device_checker = threading.get_ident()
        try:
            if self._load is not None:
                self._load(self)
            self._confirm_device(check)
            self._device_ok = True
        except DeviceRefusedError as exc:
            self._device_refusal = str(exc)
            self.unload_upstream()
            raise
        finally:
            with self._device_cond:
                self._device_checking = False
                self._device_checker = None
                self._device_cond.notify_all()
            self.release()

    @property
    def needs_device_check(self) -> bool:
        """Whether a request must pass the device gate before it is sent."""
        return self._profile.device_check is not None and not self._device_ok

    def _raise_device_refusal(self) -> None:
        """Raise the stored device refusal of this client, when it has one."""
        if self._device_refusal is not None:
            raise DeviceRefusedError(
                self._device_refusal,
                kind=ProviderErrorKind.BAD_REQUEST,
            )

    def explain_load_failure(self, failure: ProviderError) -> None:
        """Raise the reason the engine reports for the failed load *failure*, when it has one.

        The raised text ends with the engine's own text of *failure*. Returns when the
        profile names no route for it, the reply shows no reason, or the read fails; the
        caller then raises *failure* as it is.
        """
        check = self._profile.load_failure_check
        if check is None:
            return
        try:
            refusal = self._read_check(check)
        except ProviderError as exc:
            log.debug("The reason of the failed load is unreadable: %s", exc)
            return
        if refusal is not None:
            raise ProviderError(
                f"{refusal} {self._profile.label} said: {failure}",
                kind=failure.kind,
            ) from failure

    def unload_upstream(self) -> None:
        """Stop this model's upstream through llama-swap, so it is no longer listed as loaded."""
        try:
            resp = self._http.post(
                f"{UNLOAD_PATH}/{self._model}", timeout=_UPSTREAM_CHECK_TIMEOUT_S
            )
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            log.warning("Could not stop the upstream of %s: %s", self._model, exc)

    def _tokenize(
        self,
        text: str,
        *,
        parse_special: bool = _TOKENIZE_PARSE_SPECIAL,
        add_special: bool = _TOKENIZE_ADD_SPECIAL,
    ) -> list[int]:
        """Token ids for *text*; a gateway error is retried like an embedding."""
        body = _tokenize_body(text, parse_special=parse_special, add_special=add_special)
        return retry_on_gateway_error(lambda: self._tokenize_once(body, None))

    def _tokenize_once(self, body: dict[str, Any], limit: float | None) -> list[int]:
        """Token ids of one tokenize request that waits *limit* seconds for each read."""
        path = self._require_route(self._profile.tokenize_path, "tokenize")
        resp = self._post_count(path, body, limit)
        self._raise_for_status(resp)
        return self._reply_tokens(resp)

    def _post_count(self, path: str, body: dict[str, Any], limit: float | None) -> httpx.Response:
        """Post *body* to a native route; with no *limit*, the client timeout holds."""
        extra: dict[str, Any] = {} if limit is None else {"timeout": limit}
        with PROCESS_HOLD.held():
            return self._http.post(self._native_route(path), json=body, **extra)

    def _reply_tokens(self, resp: httpx.Response) -> list[int]:
        """The token ids of a tokenize reply; an unreadable one is no count."""
        unreadable = f"{self._profile.label} sent a tokenize reply that cannot be read."
        try:
            tokens = resp.json()["tokens"]
        except (ValueError, KeyError, TypeError) as exc:
            raise CountUnavailableError(unreadable) from exc
        # isinstance: the reply is untyped JSON from the engine.
        if not isinstance(tokens, list) or not all(isinstance(t, int) for t in tokens):
            raise CountUnavailableError(unreadable)
        return tokens

    def count_tokens(self, text: str) -> int:
        """Tokens in *text* under the server's tokenizer; ``NotImplementedError`` with no route."""
        tokens = self._first_answer(lambda: self.count_text_tokens(text))
        if tokens is None:
            raise NotImplementedError(_NO_COUNT_ROUTE_ERROR)
        return tokens

    @property
    def counts_tokens(self) -> bool:
        """Whether this server's engine has a route that counts tokens."""
        profile = self._profile
        return profile.tokenize_path is not None or profile.input_count_path is not None

    def count_chat_text_tokens(self, text: str) -> int | None:
        """Tokens in *text* for a chat decision, or None when the engine has no route."""
        if self._profile.tokenize_path is None:
            return None
        body = _tokenize_body(text)
        return self._count_gate.run(lambda limit: len(self._tokenize_once(body, limit)))

    def count_text_tokens(self, text: str) -> int | None:
        """Tokens in *text* under the server's tokenizer, or None when the engine has no route."""
        if self._profile.tokenize_path is not None:
            return len(self._tokenize(text))
        path = self._profile.input_count_path
        if path is None:
            return None
        return len(retry_on_gateway_error(lambda: self._count_route_tokens(path, [text]))[0])

    @staticmethod
    def _require_route(path: str | None, route: str) -> str:
        """*path*, or ``NotImplementedError`` when the engine has no such route."""
        if path is None:
            raise NotImplementedError(f"This inference engine has no {route} route.")
        return path

    def count_chat_prompt_tokens(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        tools: Sequence[Mapping[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        options: dict[str, Any] | None = None,
    ) -> int:
        """Tokens the server prefills for this prompt, template applied.

        The template's role markers and its tool-call preamble are part of the
        prompt the model reads, so the rendered text is what gets tokenized.
        Special-token strings in the rendered text are parsed, matching how the
        server tokenizes its own prompt. The render sends the body the chat paths
        build, messages reshaped to strict alternation when this server's template
        needs it (see :meth:`_prepare_chat_messages`), so it cannot diverge from the
        prompt a chat call prefills. The one-time template probes are part of the
        count. Raises ``CountUnavailableError`` when the engine gives no count.
        """
        self._require_route(self._profile.tokenize_path, "tokenize")

        def _count(limit: float | None) -> int:
            payload = self._chat_payload(
                self._prepare_chat_messages(messages), tools, tool_choice, options, stream=False
            )
            rendered = self._render_chat_prompt(payload, limit)
            return len(self._tokenize_once(_tokenize_body(rendered, parse_special=True), limit))

        return self._count_gate.run(_count)

    def _render_chat_prompt(self, payload: dict[str, Any], limit: float | None) -> str:
        """The prompt text this server's template renders for the chat body *payload*.

        Raises ``NotImplementedError`` when the server has no such route.
        """
        resp = self._post_count(self._profile.apply_template_path, payload, limit)
        if _route_is_absent(resp):
            raise NotImplementedError(
                f"This inference engine has no {self._profile.apply_template_path} route."
            )
        self._raise_for_status(resp)
        try:
            return str(resp.json()["prompt"])
        except (ValueError, KeyError, TypeError) as exc:
            raise CountUnavailableError(
                f"{self._profile.label} sent a rendered prompt that cannot be read."
            ) from exc

    def _detokenize(self, tokens: list[int]) -> str:
        """Text for *tokens*; a gateway error is retried like a tokenize call."""
        path = self._require_route(self._profile.detokenize_path, "detokenize")

        def _call() -> str:
            with PROCESS_HOLD.held():
                resp = self._http.post(self._native_route(path), json={"tokens": tokens})
            self._raise_for_status(resp)
            return str(resp.json()["content"])

        return retry_on_gateway_error(_call)

    def _abortable(self, resp: httpx.Response) -> None:
        """Expose *resp* to ``abort_streams`` until the response closes."""
        # A response read whole on arrival has no connection left and no close
        # to come; httpx types the body sync-or-async, and a sync client's is sync.
        if resp.is_closed or not isinstance(resp.stream, httpx.SyncByteStream):
            return
        resp.stream = _AbortableStream(resp.stream, resp, self)
        with self._in_flight_lock:
            self._active_streams.add(resp)

    def abort_streams(self) -> None:
        """Sever every in-flight SSE response on this replica, and end each wait to send again.

        Each socket is shut down. The shutdown sends the server a FIN, and
        llama-server stops generating when the connection drops. On Linux and
        macOS the shutdown also ends a read that waits in ``iter_lines``. On
        Windows it ends no read that waits, in this thread or another, so the
        socket is closed after it there; the close ends the read at once.
        Elsewhere the socket stays open: on macOS a close right after the
        shutdown can drop the wake-up of a read that waits in another thread.
        A reader whose read ends raises a stream error and closes its own
        response. A response with no socket (a mock transport), or whose
        shutdown fails because the peer is gone, is closed instead.

        The socket calls run under the registry lock, and a response leaves
        the registry under that lock before its close returns the connection
        to the pool, so they never reach a pooled socket. The fallback closes
        run after the lock is released, because a close takes it.
        """
        unsevered: list[httpx.Response] = []
        with self._in_flight_lock:
            self._end_waiting_sends()
            for resp in self._active_streams:
                with contextlib.suppress(Exception):
                    if not _shut_down_socket(resp):
                        unsevered.append(resp)
        for resp in unsevered:
            with contextlib.suppress(Exception):
                resp.close()

    def close(self) -> None:
        """End any abortable chat, and close the underlying client if this instance created it."""
        self._closing.set()
        with self._in_flight_lock:
            self._end_waiting_sends()
        if self._owns_http:
            self._http.close()

    def _track(self, cancel: CancelSignal | None = None) -> _InFlight:
        """Count one request in flight; the device gate runs first and honours *cancel*."""
        self.ensure_device(cancel)
        return _InFlight(self)


class _InFlight:
    """Context manager that atomically bumps the owner's in-flight counter.

    ``+= 1`` is a read-modify-write, so concurrent chat/embed calls would corrupt
    the counter the router balances on; the client's lock makes it atomic.
    """

    def __init__(self, client: LlamaServerClient) -> None:
        self._client = client

    def __enter__(self) -> None:
        self._client._enter()

    def __exit__(self, *_exc: object) -> None:
        self._client._leave()


class _AbortableStream(httpx.SyncByteStream):
    """A response body that leaves the abort registry before it releases its connection.

    httpx closes a response from inside ``iter_raw`` at the last chunk, and the
    close of httpcore's pool stream hands the connection to the next request.
    Deregistering in this close, ahead of the inner close, keeps a late
    ``abort_streams`` off a connection another request may now use.
    """

    def __init__(
        self, inner: httpx.SyncByteStream, resp: httpx.Response, client: LlamaServerClient
    ) -> None:
        self._inner = inner
        self._resp = resp
        self._client = client
        self._closed = False

    def __iter__(self) -> Iterator[bytes]:
        # httpcore's iterators release the connection when they are finalized.
        # The local keeps the inner iterator alive until this close has run:
        # an exception at the yield pops a ``for`` loop's iterator before the
        # except body, and ``yield from`` closes it first on GeneratorExit.
        chunks = iter(self._inner)
        try:
            while (chunk := next(chunks, None)) is not None:
                yield chunk
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        with self._client._in_flight_lock:
            if self._closed:
                return
            self._closed = True
            self._client._active_streams.discard(self._resp)
        self._inner.close()


def _shut_down_socket(resp: httpx.Response) -> bool:
    """Shut down *resp*'s socket, and close it on Windows; False when no socket or no shutdown."""
    network_stream = resp.extensions.get("network_stream")
    sock = network_stream.get_extra_info("socket") if network_stream else None
    if sock is None:
        return False
    try:
        sock.shutdown(socket.SHUT_RDWR)
    except OSError:
        return False
    if _CLOSE_AFTER_SHUTDOWN:
        sock.close()
    return True


def _embedding_vector(item: dict[str, Any], profile: RequestProfile) -> npt.NDArray[np.float32]:
    """Decode one ``/v1/embeddings`` item's vector from its base64 float buffer."""
    embedding = item.get("embedding")
    # Untyped server JSON: a non-string means the encoding format was not honored.
    if not isinstance(embedding, str):
        raise ProviderError(_UNREADABLE_EMBEDDING_ERROR + profile.unreadable_embedding_hint)
    try:
        return np.frombuffer(base64.b64decode(embedding), dtype=_EMBED_VECTOR_DTYPE)
    except ValueError as exc:
        raise ProviderError(
            _UNREADABLE_EMBEDDING_ERROR + profile.unreadable_embedding_hint
        ) from exc


def _rerank_template() -> str:
    """The prompt that an LLM reranker scores a pair under."""
    return active_config().reranker_prompt or _LLM_RERANK_PROMPT


def _tokenize_body(
    text: str,
    *,
    parse_special: bool = _TOKENIZE_PARSE_SPECIAL,
    add_special: bool = _TOKENIZE_ADD_SPECIAL,
) -> dict[str, Any]:
    """The body of one tokenize request for *text*."""
    return {"content": text, "add_special": add_special, "parse_special": parse_special}


def _first_token_top_logprobs(response: dict[str, Any]) -> list[dict[str, Any]]:
    """The first generated token's top_logprobs list from a chat completion, or []."""
    choices = response.get("choices") or []
    if not choices:
        return []
    content = (choices[0].get("logprobs") or {}).get("content") or []
    if not content:
        return []
    return list(content[0].get("top_logprobs") or [])


def _llm_rerank_score(top_logprobs: list[dict[str, Any]]) -> float | None:
    """Softmax of the yes vs no logprobs in a token's top_logprobs (case/space-insensitive).

    ``None`` when neither verdict appears, distinct from the 0.0 of a confident "no".
    """
    yes_lp: float | None = None
    no_lp: float | None = None
    for entry in top_logprobs:
        token = str(entry.get("token", "")).strip().lower()
        logprob = float(entry.get("logprob", 0.0))
        if token == _YES_LABEL and (yes_lp is None or logprob > yes_lp):
            yes_lp = logprob
        elif token == _NO_LABEL and (no_lp is None or logprob > no_lp):
            no_lp = logprob
    if yes_lp is None:
        return None if no_lp is None else 0.0
    if no_lp is None:
        return math.exp(yes_lp)
    yes_e, no_e = math.exp(yes_lp), math.exp(no_lp)
    return yes_e / (yes_e + no_e)


def _parse_sse_deltas(line: str, reasoning_field: str) -> tuple[str, str]:
    """Extract the (reasoning, content) deltas from one OpenAI SSE line."""
    choice = _sse_choice(line)
    if choice is None:
        return "", ""
    delta = choice.get("delta") or {}
    return str(delta.get(reasoning_field) or ""), str(delta.get("content") or "")


def _sse_choice(line: str) -> dict[str, Any] | None:
    """The first choice of one OpenAI SSE line, or None for a line that has none."""
    body = _sse_data_body(line)
    if not body or body == _DONE_SENTINEL:
        return None
    try:
        obj = json.loads(body)
    except json.JSONDecodeError:
        return None
    choices = obj.get("choices") or []
    return choices[0] if choices else None


def _message_parts(
    message: Mapping[str, Any], reasoning_field: str, lift: bool
) -> tuple[tuple[str, ...], str]:
    """A non-streaming message's reasoning parts and its answer text.

    The engine's own reasoning field is the first part. An engine that leaves
    ``<think>`` tags in the content adds one part per block. Without *lift* the
    content comes back as sent and there are no parts.
    """
    if not lift:
        return (), str(message.get("content") or "")
    extracted = str(message.get(reasoning_field) or "")
    return message_parts(extracted, str(message.get("content") or ""))


def _cached_prompt_tokens(usage: Mapping[str, Any]) -> int:
    """Read ``prompt_tokens_details.cached_tokens``, or 0 when the engine omits it."""
    details = usage.get("prompt_tokens_details")
    if not isinstance(details, Mapping):
        return 0
    cached = details.get("cached_tokens")
    return cached if isinstance(cached, int) else 0


def _reasoning_tokens(usage: Mapping[str, Any]) -> int:
    """Read ``completion_tokens_details.reasoning_tokens``, or 0 when the engine omits it."""
    details = usage.get("completion_tokens_details")
    if not isinstance(details, Mapping):
        return 0
    spent = details.get("reasoning_tokens")
    return spent if isinstance(spent, int) else 0


def _usage_from_body(body: Mapping[str, Any]) -> TokenUsage | None:
    """Read the ``usage`` block of an OpenAI response, or ``None`` if absent.

    llama-server reports ``prompt_tokens`` / ``completion_tokens``; a missing or
    malformed block yields ``None`` so callers can decide between a zero default
    (non-streaming) and skipping the frame (streaming terminator).
    """
    usage = body.get("usage")
    if not isinstance(usage, Mapping):
        return None
    prompt = usage.get("prompt_tokens")
    completion = usage.get("completion_tokens")
    return TokenUsage(
        prompt_tokens=prompt if isinstance(prompt, int) else 0,
        completion_tokens=completion if isinstance(completion, int) else 0,
        cached_prompt_tokens=_cached_prompt_tokens(usage),
        reasoning_tokens=_reasoning_tokens(usage),
    )


def _coerce_finish_reason(raw: Any) -> FinishReason:
    """Map a server-supplied finish_reason string to :class:`FinishReason`."""
    return FinishReason.coerce(raw)


def _tool_call_delta_from_chunk(call: Mapping[str, Any], *, fallback_index: int) -> ToolCallDelta:
    """Map one streaming ``delta.tool_calls`` entry to a :class:`ToolCallDelta`.

    Mirrors the SDK path: ``id`` / ``name`` arrive on the opener and accumulate
    by ``index``; empty strings normalise to ``None`` so the dispatch's stream
    translator (which gates on ``is not None``) does not emit spurious openers.
    """
    raw_index = call.get("index")
    index = raw_index if isinstance(raw_index, int) else fallback_index
    call_id = call.get("id")
    fn = call.get("function")
    raw_name = fn.get("name") if isinstance(fn, Mapping) else None
    raw_args = fn.get("arguments") if isinstance(fn, Mapping) else None
    return ToolCallDelta(
        index=index,
        id=str(call_id) if call_id else None,
        name=str(raw_name) if raw_name else None,
        arguments_delta=str(raw_args) if raw_args else None,
    )


_PROMPT_PROGRESS_KEY = "prompt_progress"


def _prefill_progress(line: str) -> tuple[int, int] | None:
    """The ``(processed, total)`` of one SSE line's ``prompt_progress``, or None.

    llama-server emits the block on streamed chats that opt in via
    ``return_progress``; the substring pre-check keeps the extra JSON parse off
    every ordinary token line.
    """
    if _PROMPT_PROGRESS_KEY not in line or not line.startswith(_DATA_PREFIX):
        return None
    body = line[len(_DATA_PREFIX) :].strip()
    try:
        obj = json.loads(body)
    except json.JSONDecodeError:
        return None
    progress = obj.get(_PROMPT_PROGRESS_KEY)
    if not isinstance(progress, Mapping):
        return None
    try:
        return int(progress["processed"]), int(progress["total"])
    except (KeyError, TypeError, ValueError):
        return None


def _bound_body_reads(resp: httpx.Response) -> httpx.Request:
    """Lower the body read timeout of the stream *resp* to the idle bound; its request.

    httpx builds the request's ``timeout`` extension for this one request, and httpcore
    reads the body's read timeout from it at the first body read. The change therefore
    covers this response only and never reaches the pooled connection. A shorter read
    timeout stays as it is.
    """
    timeouts = resp.request.extensions["timeout"]
    read = timeouts["read"]
    timeouts["read"] = _STREAM_IDLE_TIMEOUT_S if read is None else min(read, _STREAM_IDLE_TIMEOUT_S)
    return resp.request


def _lines_bound_from_first_frame(resp: httpx.Response) -> Iterator[str]:
    """The lines of *resp*, with the idle bound running from the first ``data:`` line.

    httpcore reads the body's read timeout once, when the body starts, so no read timeout can
    change after a frame. One watchdog thread serves the whole stream. The reader arms it
    while it waits for a line, once a frame has come, and disarms it when the line is in
    hand, so a slow caller is never cut. Before the first frame, the wait is the client
    timeout.
    """
    dog = _SilenceWatchdog(resp)
    lines = resp.iter_lines()
    seen = False
    try:
        while True:
            if seen:
                dog.arm()
            try:
                line = next(lines, None)
            except httpx.TransportError as exc:
                if dog.cut:
                    raise StreamSilentError(_STREAM_IDLE_TIMEOUT_S, request=resp.request) from exc
                raise
            finally:
                dog.disarm()
            if line is None:
                return
            seen = seen or line.startswith(_DATA_PREFIX)
            yield line
    finally:
        dog.stop()


class _SilenceWatchdog:
    """One thread that shuts the socket of a stream when the reader waits too long for a line.

    The reader moves a deadline with ``arm`` and ``disarm``; each is one lock round, with no
    thread start per line. The thread shuts the socket down only while the deadline is armed
    and has passed, and it does so with the lock held. A reader waits for a line only while
    its response is open, and ``disarm`` returns only after any shutdown has finished, so a
    shutdown never reaches a connection that a later request reuses.
    """

    def __init__(self, resp: httpx.Response) -> None:
        self._resp = resp
        self._cond = threading.Condition()
        self._deadline: float | None = None
        self._stopped = False
        self._thread: threading.Thread | None = None
        self.cut = False
        """Whether the watchdog shut the socket down."""

    def arm(self) -> None:
        """Start the clock: the socket is shut down if ``disarm`` does not follow in time."""
        with self._cond:
            self._deadline = time.monotonic() + _STREAM_IDLE_TIMEOUT_S
            if self._thread is None:
                self._thread = threading.Thread(target=self._run, daemon=True)
                self._thread.start()

    def disarm(self) -> None:
        """Stop the clock."""
        with self._cond:
            self._deadline = None

    def stop(self) -> None:
        """End the thread."""
        with self._cond:
            self._stopped = True
            self._deadline = None
            self._cond.notify_all()
        if self._thread is not None:
            self._thread.join()

    def _run(self) -> None:
        with self._cond:
            while not self._stopped:
                if self._deadline is None:
                    self._cond.wait(_STREAM_IDLE_TIMEOUT_S)
                    continue
                left = self._deadline - time.monotonic()
                if left > 0:
                    self._cond.wait(left)
                    continue
                self.cut = True
                self._deadline = None
                _shut_down_socket(self._resp)


async def _alines_bound_from_first_frame(resp: httpx.Response) -> AsyncIterator[str]:
    """The async form of ``_lines_bound_from_first_frame``: the wait for a line is timed."""
    lines = resp.aiter_lines()
    seen = False
    while True:
        try:
            async with asyncio.timeout(_STREAM_IDLE_TIMEOUT_S if seen else None):
                line = await anext(lines)
        except StopAsyncIteration:
            return
        except TimeoutError as exc:
            raise StreamSilentError(_STREAM_IDLE_TIMEOUT_S, request=resp.request) from exc
        seen = seen or line.startswith(_DATA_PREFIX)
        yield line


def _raise_stream_failure(
    exc: httpx.TransportError, *, started: bool, bounded: httpx.Request | None
) -> None:
    """Raise the error a chat stream that broke with *exc* ends with, if it has one.

    After a frame the answer is cut. A read timeout of the *bounded* request before a
    frame is the server's silence after the headers. Any other failure is left to the
    caller.
    """
    if started:
        raise StreamInterruptedError() from exc
    if bounded is not None and isinstance(exc, httpx.ReadTimeout):
        wait = bounded.extensions["timeout"]["read"]
        raise StreamSilentError(wait, request=bounded) from exc


def _raise_if_cut(*, started: bool, ended: bool) -> None:
    """Raise when a stream's body ended with neither a finish frame nor ``[DONE]``.

    The engine died but its proxy closed the body cleanly, so no transport error
    was raised. A *started* stream has a cut answer; any other got no answer.
    """
    if ended:
        return
    if started:
        raise StreamInterruptedError()
    raise ProviderError(
        NO_ANSWER_MESSAGE, kind=ProviderErrorKind.SERVER, public_message=NO_ANSWER_MESSAGE
    )


def _is_done_line(line: str) -> bool:
    """Whether *line* is the SSE ``data: [DONE]`` sentinel that closes a stream."""
    return _sse_data_body(line) == _DONE_SENTINEL


def _closes_answer(line: str) -> bool:
    """Whether *line* is ``[DONE]`` or a frame with a finish reason."""
    choice = _sse_choice(line)
    return _is_done_line(line) or (choice is not None and choice.get("finish_reason") is not None)


def _sse_data_body(line: str) -> str | None:
    """The stripped payload of an SSE ``data:`` line, or ``None`` for any other line."""
    if not line.startswith(_DATA_PREFIX):
        return None
    return line[len(_DATA_PREFIX) :].strip()


def _refused_request_message(status: int) -> str:
    """What a response says about an HTTP *status* of the model server."""
    verb = "refused the request" if status < _HTTP_SERVER_ERROR else "failed on the request"
    return f"The model server {verb} (HTTP {status})."


def _stream_error(line: str) -> _StreamError | None:
    """The error event *line* holds, or None for any other line."""
    if line.startswith(_ERROR_PREFIX):
        return _stream_error_of(line[len(_ERROR_PREFIX) :].strip(), None)
    bare = line.startswith(_BARE_ERROR_PREFIX)
    body = line if bare else _sse_data_body(line)
    if body is None or _ERROR_KEY not in body:
        return None
    try:
        obj = json.loads(body)
    except json.JSONDecodeError:
        # OVMS puts its text into the object unescaped.
        return _StreamError(None, body, body) if bare else None
    # isinstance: a data line can hold any JSON value.
    if not isinstance(obj, dict) or not obj.get("error"):
        return None
    return _stream_error_of(body, obj["error"])


def _stream_error_of(body: str, error: Any) -> _StreamError:
    """The error event of *body*, whose ``error`` value is *error* when already read."""
    if error is None:
        try:
            error = json.loads(body)
        except json.JSONDecodeError:
            error = body
    # isinstance: engines send an object, a text or anything else.
    if not isinstance(error, dict):
        return _StreamError(None, str(error), body)
    status = error.get("code", error.get("status_code"))
    return _StreamError(
        status if isinstance(status, int) else None, str(error.get("message") or body), body
    )


def _with_prompt(messages: Sequence[Mapping[str, Any]], prompt: str) -> list[Mapping[str, Any]]:
    """*messages* followed by one user message holding *prompt*."""
    return [*messages, {"role": "user", "content": prompt}]


def _without_thinking(options: dict[str, Any] | None) -> dict[str, Any]:
    """*options* with the model's thinking turned off."""
    given = dict(options or {})
    template_args = dict(given.get("chat_template_kwargs") or {})
    given["chat_template_kwargs"] = {**template_args, "enable_thinking": False}
    return given


def _report_finished(watch: EngineLimitWatch | None, reasoning: tuple[str, ...]) -> None:
    """Report a cut the engine made in a turn that is over."""
    if watch is not None:
        watch.reasoning("".join(reasoning), None)
        watch.answered()


def _watch_item(watch: EngineLimitWatch | None, item: ChatStreamItem, line: str) -> None:
    """Show one stream frame to the limit watch."""
    if watch is None:
        return
    if isinstance(item, ReasoningDelta):
        completion_id = _completion_id(line) if watch.needs_completion_id else None
        watch.reasoning(item.text, completion_id)
    elif isinstance(item, str | ToolCallDelta | StreamFinish):
        watch.answered()


def _completion_id(line: str) -> str | None:
    """The completion id the SSE line of a parsed frame carries."""
    completion_id = json.loads(_sse_data_body(line) or "{}").get("id")
    return str(completion_id) if completion_id else None


def _parse_sse_stream_items(
    line: str, splitter: ThinkTagSplitter, reasoning_field: str, lift: bool
) -> Iterator[ChatStreamItem]:
    """Yield the text, reasoning, tool-call and finish frames of one SSE line.

    A chunk can carry a ``content`` token (run through *splitter*, which lifts
    any ``<think>`` block the engine left in it), a ``reasoning_content`` token,
    a ``tool_calls`` delta array, or a mix; each is yielded as
    its own :data:`ChatStreamItem` frame. The chunk that closes the turn carries
    ``choices[0].finish_reason``, surfaced as a :class:`StreamFinish` so the
    dispatch reports ``length`` (and friends), not just the default end-of-turn.
    """
    body = _sse_data_body(line)
    if not body or body == _DONE_SENTINEL:
        return
    try:
        obj = json.loads(body)
    except json.JSONDecodeError:
        return
    choices = obj.get("choices") or []
    if not choices:
        # The include_usage terminator chunk has an empty choices list and the
        # token totals on a top-level ``usage`` block; surface it as the final
        # frame so the dispatch can attach real counts to the stream.
        usage = _usage_from_body(obj)
        if usage is not None:
            yield usage
        return
    delta = choices[0].get("delta") or {}
    if lift:
        yield from splitter.feed_fields(
            str(delta.get(reasoning_field) or ""), str(delta.get("content") or "")
        )
    elif content := str(delta.get("content") or ""):
        yield content
    raw_calls = delta.get("tool_calls") or []
    for i, call in enumerate(raw_calls):
        if isinstance(call, Mapping):
            yield _tool_call_delta_from_chunk(call, fallback_index=i)
    raw_finish = choices[0].get("finish_reason")
    if raw_finish is not None:
        yield StreamFinish(reason=_coerce_finish_reason(raw_finish))


def _line_text_and_finish(
    line: str, splitter: ThinkTagSplitter, reasoning_field: str, lift: bool
) -> tuple[str, FinishReason | None]:
    """The text one SSE line adds, and the finish reason it carries, if any."""
    text = ""
    finish: FinishReason | None = None
    for item in _parse_sse_stream_items(line, splitter, reasoning_field, lift):
        # The frames are a union; a text-only call keeps the text and the finish frame.
        if isinstance(item, StreamFinish):
            finish = item.reason
        elif isinstance(item, str):
            text += item
    return text, finish


def _arguments_to_str(arguments: Any) -> str:
    """Normalize a tool-call ``arguments`` value to a JSON string (OpenAI's shape)."""
    if isinstance(arguments, str):
        return arguments
    if arguments is None:
        return "{}"
    return json.dumps(arguments)


def _parse_native_tool_calls(raw: Any) -> list[ToolCall]:
    """Map a response's ``message.tool_calls`` array to :class:`ToolCall` objects.

    Reads the OpenAI shape (``{"id", "function": {"name", "arguments"}}``) that
    ``--jinja`` produces. Malformed or nameless entries are skipped.
    """
    if not isinstance(raw, list):
        return []
    calls: list[ToolCall] = []
    for idx, entry in enumerate(raw):
        if not isinstance(entry, Mapping):
            continue
        fn = entry.get("function")
        if not isinstance(fn, Mapping):
            continue
        name = fn.get("name")
        if not isinstance(name, str) or not name:
            continue
        call_id = entry.get("id")
        calls.append(
            ToolCall(
                id=call_id if isinstance(call_id, str) and call_id else f"call_{idx}",
                name=name,
                arguments=_arguments_to_str(fn.get("arguments")),
            )
        )
    return calls


def _bare_call_from_mapping(obj: Mapping[str, Any], *, index: int) -> ToolCall | None:
    """Build a ToolCall from a bare ``{"name", "arguments"|"parameters"}`` object."""
    name = obj.get("name")
    if not isinstance(name, str) or not name:
        return None
    arguments = obj.get("arguments")
    if arguments is None:
        arguments = obj.get("parameters")
    return ToolCall(id=f"call_{index}", name=name, arguments=_arguments_to_str(arguments))


def _recover_bare_json_tool_calls(content: str) -> ChatToolResult:
    """Recover a tool call a model emitted as bare-JSON content (a native miss).

    Some models ignore the tool-call protocol and print ``{"name": ...,
    "arguments": {...}}`` (or a list of them) as the message body. When the whole
    content parses as such, treat it as the call(s) and clear the text; otherwise
    return the content unchanged with no calls.
    """
    stripped = content.strip()
    if not stripped or stripped[0] not in "{[":
        return ChatToolResult(content=content, tool_calls=[])
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        return ChatToolResult(content=content, tool_calls=[])
    entries = parsed if isinstance(parsed, list) else [parsed]
    calls = [
        call
        for idx, entry in enumerate(entries)
        if isinstance(entry, Mapping) and (call := _bare_call_from_mapping(entry, index=idx))
    ]
    if not calls:
        return ChatToolResult(content=content, tool_calls=[])
    return ChatToolResult(content="", tool_calls=calls)


# Leading non-whitespace characters that mark streamed text as a potential bare
# JSON tool call (an object or an array of them); any other first char is plain
# text and streams through untouched.
_BARE_CALL_OPENERS = "{["


def _tool_call_delta_from_recovered(call: ToolCall, index: int) -> ToolCallDelta:
    """Shape a recovered bare-JSON :class:`ToolCall` as a single streaming delta.

    Mirrors :func:`_tool_call_delta_from_chunk`: id and name ride the opener (the
    only frame for a recovered call), the arguments JSON is the lone
    ``arguments_delta``, and the position is the index.
    """
    return ToolCallDelta(
        index=index,
        id=call.id or None,
        name=call.name or None,
        arguments_delta=call.arguments or None,
    )


def _recover_bare_json_stream(
    items: Iterator[ChatStreamItem],
) -> ClosableIterator[ChatStreamItem]:
    """Wrap a raw chat stream to recover a tool call emitted as bare-JSON text.

    Some small models print ``{"name": ..., "arguments": {...}}`` as content
    instead of native ``tool_calls``; the non-stream paths recover this via
    :func:`_recover_bare_json_tool_calls`. This applies the same recovery to the
    stream, but only when the model emitted no native :class:`ToolCallDelta` and
    the streamed text looks like a bare call from its first character. Normal text
    still streams token by token: once the buffered head proves not to be a bare
    call it is flushed and all later text passes straight through.
    """
    buffer = ""  # leading text held back as a potential bare call until resolved
    # True once leading text has streamed as plain (or a native call was seen):
    # past that, a later '{'/'[' is content, not a bare call -- never buffer again.
    committed = False
    try:
        for item in items:
            if isinstance(item, ToolCallDelta):
                yield from _flush_plain(buffer)
                buffer, committed = "", True
                yield item
            elif isinstance(item, ReasoningDelta):
                # Reasoning precedes the answer; it never decides whether the answer is a call.
                yield item
            elif isinstance(item, TokenUsage | StreamFinish):
                yield from _recover_buffer(buffer)
                buffer = ""
                yield item
            elif committed or _passthrough_text(buffer, item):
                yield from _flush_plain(buffer)
                buffer = ""
                committed = True
                yield item
            else:
                buffer += item
        yield from _recover_buffer(buffer)
    finally:
        # Forward close to the source generator: if a consumer closes this
        # wrapper mid-stream, a plain for-loop would not propagate GeneratorExit
        # to *items*, leaking the underlying HTTP stream and its in_flight slot.
        # Suppress teardown errors (httpx stream close can raise) so they don't
        # mask the exception that triggered this finally.
        if isinstance(items, Generator):
            with contextlib.suppress(Exception):
                items.close()


def _passthrough_text(buffer: str, text: str) -> bool:
    """Whether *text* should stream through directly rather than buffer.

    True once the accumulated head's first non-whitespace char is known and is not
    a bare-call opener (plain text): the buffer is empty in that case, so the
    caller yields *text* as is. While the head is all whitespace, or once it opens
    with ``{``/``[``, the text is buffered (False) pending recovery.
    """
    head = (buffer + text).lstrip()
    return bool(head) and head[0] not in _BARE_CALL_OPENERS


def _flush_plain(buffer: str) -> Iterator[str]:
    """Yield buffered leading text verbatim (it was not a bare call after all)."""
    if buffer:
        yield buffer


def _recover_buffer(buffer: str) -> Iterator[str | ToolCallDelta]:
    """Resolve the buffered leading text at a terminator or end of stream.

    The buffer reaching here was held as a potential bare call (text starting with
    ``{``/``[`` and no native call seen). Run :func:`_recover_bare_json_tool_calls`:
    emit one delta per recovered call, or yield the text unchanged when it only
    happened to start with ``{``/``[`` but is not a call.
    """
    if not buffer:
        return
    recovered = _recover_bare_json_tool_calls(buffer)
    if not recovered.tool_calls:
        yield buffer
        return
    for index, call in enumerate(recovered.tool_calls):
        yield _tool_call_delta_from_recovered(call, index)

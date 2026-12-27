"""Tests for the multi-GPU httpx llama-server client."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import dataclasses
import json
import os
import re
import subprocess
import sys
import textwrap
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import pairwise
from pathlib import Path

import httpx
import numpy as np
import numpy.typing as npt
import pytest

from lilbee.core.tokens import estimate_tokens
from lilbee.providers.base import (
    ChatResult,
    ChosenSeed,
    FinishReason,
    ProviderError,
    ProviderErrorKind,
    ReasoningDelta,
    StreamFinish,
    StructuredOutputRefusedError,
    TokenUsage,
    aux_options,
)
from lilbee.providers.engine_params import chat_options_to_kwargs
from lilbee.providers.fleet import count_gate as count_gate_mod
from lilbee.providers.fleet.client import (
    _EMBED_BODY_MARGIN,
    _EMBED_PAYLOAD_LIMIT,
    ChatDeadlineError,
    LlamaServerClient,
    StreamInterruptedError,
    _first_token_top_logprobs,
    _llm_rerank_score,
    _parse_sse_deltas,
    _without_blank_inner_system,
    fold_inner_system,
    is_connection_failure,
)
from lilbee.providers.fleet.count_gate import ChatCountGate
from lilbee.providers.fleet.engines import LLAMA
from lilbee.providers.fleet.engines.base import RerankShape
from lilbee.providers.fleet.engines.ik_llama import IK_LLAMA
from lilbee.providers.fleet.engines.lemonade import LEMONADE
from lilbee.providers.fleet.engines.mistral import MISTRAL
from lilbee.providers.fleet.engines.tei import TEI
from lilbee.providers.fleet.rerank_pair import RerankPair
from lilbee.providers.reasoning import ThinkTagSplitter
from lilbee.providers.roles import RerankMode, WorkerRole
from lilbee.runtime.cancellation import TaskCancelledError


def _embed_body(vectors: list[list[float]]) -> dict[str, object]:
    """A ``/v1/embeddings`` response body shaped as the server encodes base64 vectors."""
    return {
        "data": [
            {
                "embedding": base64.b64encode(np.asarray(vec, dtype="<f4").tobytes()).decode(),
                "index": index,
                "object": "embedding",
                "encoding_format": "base64",
            }
            for index, vec in enumerate(vectors)
        ]
    }


def _as_lists(vectors: list[npt.NDArray[np.float32]]) -> list[list[float]]:
    """The float32 vectors ``embed`` returns, as plain lists for value comparison."""
    return [vec.tolist() for vec in vectors]


_STREAM_BODY = (
    'data: {"choices":[{"delta":{"content":"He"}}]}\n\n'
    'data: {"choices":[{"delta":{"content":"llo"}}]}\n\n'
    "data: [DONE]\n\n"
)


def _handler(request: httpx.Request) -> httpx.Response:
    path = request.url.path
    if path == "/health":
        return httpx.Response(200)
    if path == "/v1/chat/completions":
        body = json.loads(request.content)
        if body.get("stream"):
            return httpx.Response(200, text=_STREAM_BODY)
        return httpx.Response(200, json={"choices": [{"message": {"content": "Hello"}}]})
    if path == "/v1/embeddings":
        return httpx.Response(200, json=_embed_body([[0.25, 0.5], [0.75]]))
    return httpx.Response(404)


def _unprobed_client(handler=_handler, adapter=LLAMA) -> LlamaServerClient:
    """A client whose template has not yet been probed for strict alternation."""
    http = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://gpu0")
    return LlamaServerClient(
        "http://gpu0",
        "test-model",
        http=http,
        async_transport=httpx.MockTransport(handler),
        profile=adapter.request_profile(WorkerRole.CHAT),
    )


def _client(handler=_handler) -> LlamaServerClient:
    # Most chat tests are orthogonal to alternation detection; treat the template
    # as already probed-lenient so the one-time probe adds no request. The probe
    # itself is exercised by the dedicated alternation tests below.
    client = _unprobed_client(handler)
    client._needs_alternation = False
    return client


def _raise_for_status(resp: httpx.Response, adapter=LLAMA) -> None:
    """Report *resp* through a client that knows no model and no engine log."""
    _unprobed_client(adapter=adapter)._raise_for_status(resp)


# A BERT-style layout: [CLS] query [SEP] document [SEP].
_TEST_PAIR = RerankPair(head=(101,), middle=(102,), tail=(102,))


def _chars(ids: list[int]) -> str:
    return "".join(chr(i) for i in ids)


def _rank_body(scores: list[float]) -> dict[str, object]:
    """A ``/v1/rerank`` answer as llama-server sends it: best score first."""
    results = [{"index": i, "relevance_score": score} for i, score in enumerate(scores)]
    return {"results": sorted(results, key=lambda item: -item["relevance_score"])}


def _ords(text: str) -> list[int]:
    return [ord(c) for c in text]


def _pair_client(
    handler,
    cap: int | None = None,
    detokenize=_chars,
    tokenize=_ords,
    pair: RerankPair = _TEST_PAIR,
    **changes,
) -> LlamaServerClient:
    """A cross-encoder client whose server tokenizes a text to one id per character."""

    def routed(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/tokenize"):
            text = json.loads(request.content)["content"]
            return httpx.Response(200, json={"tokens": tokenize(text)})
        if request.url.path.endswith("/detokenize"):
            ids = json.loads(request.content)["tokens"]
            return httpx.Response(200, json={"content": detokenize(ids)})
        return handler(request)

    profile = dataclasses.replace(LLAMA.request_profile(WorkerRole.RERANK), **changes)
    http = httpx.Client(transport=httpx.MockTransport(routed), base_url="http://gpu0")
    return LlamaServerClient(
        "http://gpu0", "m", http=http, token_cap=cap, rerank_pair=pair, profile=profile
    )


def test_rerank_scores_a_cross_encoder_on_the_rerank_route() -> None:
    seen: list[tuple[str, dict]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.url.path, json.loads(request.content)))
        return httpx.Response(200, json=_rank_body([0.5, 2.5, -1.0]))

    assert _pair_client(handler).rerank("q", ["a", "b", "c"]) == [0.5, 2.5, -1.0]
    body = {"query": "q", "documents": ["a", "b", "c"], "top_n": 3}
    assert seen == [("/upstream/m/v1/rerank", body)]


def test_rerank_keeps_candidate_order_when_a_long_query_is_cut_two_ways() -> None:
    sent: list[tuple[str, list[str]]] = []
    answers = {"longqu": [1.0, 3.0], "long": [2.0]}

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        sent.append((body["query"], body["documents"]))
        return httpx.Response(200, json=_rank_body(answers[body["query"]]))

    client = _pair_client(handler, cap=11)
    assert client.rerank("longquery", ["ab", "abcdefghij", "cd"]) == [1.0, 2.0, 3.0]
    assert sent == [("longqu", ["ab", "cd"]), ("long", ["abcd"])]


def _utf8_bytes(text: str) -> list[int]:
    return list(text.encode("utf-8"))


def _sent_by_rerank(
    query: str, documents: list[str], **client: object
) -> list[tuple[str, list[str]]]:
    """The query and the documents of each rerank request for one call."""
    sent: list[tuple[str, list[str]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        sent.append((body["query"], body["documents"]))
        return httpx.Response(200, json=_rank_body([0.5] * len(body["documents"])))

    assert _pair_client(handler, **client).rerank(query, documents) == [0.5] * len(documents)
    return sent


def _doubled(ids: list[int]) -> str:
    return _chars(ids) * 2


def test_rerank_sends_a_true_prefix_when_a_token_round_trip_would_grow_the_text() -> None:
    sent = _sent_by_rerank("q", ["abcdefghij"], cap=9, detokenize=_doubled)
    assert sent == [("q", ["abcde"])]


def test_rerank_sends_empty_texts_when_the_cap_leaves_no_room() -> None:
    assert _sent_by_rerank("q", ["ab"], cap=3) == [("", [""])]


@pytest.mark.parametrize(
    ("room", "kept"),
    [(4, "ab"), (5, "ab"), (6, "ab\U0001f350"), (7, "ab\U0001f350c"), (8, "ab\U0001f350cd")],
)
def test_rerank_cuts_before_a_character_whose_tokens_do_not_all_fit(room: int, kept: str) -> None:
    """The pear is four tokens; a cut inside it would leave text that the document does not hold."""
    cap = room + 1 + 3  # the query is one token and the pair has three special tokens
    sent = _sent_by_rerank("q", ["ab\U0001f350cdefghijk"], cap=cap, tokenize=_utf8_bytes)
    assert sent == [("q", [kept])]


def test_rerank_fills_the_room_when_the_ids_of_a_prefix_differ_from_the_whole_text() -> None:
    def tokenize(text: str) -> list[int]:
        return [1000 * len(text) + ord(c) for c in text]

    sent = _sent_by_rerank("q", ["abcdefghijklmnop"], cap=11, tokenize=tokenize)
    assert sent == [("q", ["abcdefg"])]


def _tokenized_by_rerank(query: str, documents: list[str], cap: int, tokenize) -> list[str]:
    """Each text that one rerank call sends to the tokenizer."""
    seen: list[str] = []

    def recorded(text: str) -> list[int]:
        seen.append(text)
        return tokenize(text)

    _sent_by_rerank(query, documents, cap=cap, tokenize=recorded)
    return seen


def test_rerank_finds_the_cut_of_an_even_text_with_one_tokenizer_call() -> None:
    document = "abcdefghij" * 300
    seen = _tokenized_by_rerank("q", [document], 504, _ords)
    assert seen == ["q", document, document[:500]]


@pytest.mark.parametrize(
    ("document", "room"),
    [
        pytest.param("a" * 4000 + "\U0001f350" * 4000, 40, id="dense-tail"),
        pytest.param("\U0001f350" * 4000 + "a" * 4000, 16020, id="dense-head"),
    ],
)
def test_rerank_finds_the_cut_of_an_uneven_text_in_a_bounded_number_of_calls(
    document: str, room: int
) -> None:
    def tokenize(text: str) -> list[int]:
        # One id for 50 letters, so the count says little about where the letters end.
        letters = text.count("a")
        return [len(text)] * (letters // 50 + 4 * (len(text) - letters))

    seen = _tokenized_by_rerank("a" * 50, [document], room + 4, tokenize)
    # Two calls count the whole texts; a search by middles alone takes 13 for 8000 offsets.
    assert 3 <= len(seen) <= 2 + 3 * 13


def test_rerank_cuts_a_long_query_once_for_the_candidates_that_share_its_length() -> None:
    seen = _tokenized_by_rerank("longquery", ["ab", "cd", "ef"], 11, _ords)
    assert seen == ["longquery", "ab", "cd", "ef", "longqu"]


def _templated_pair() -> RerankPair:
    return dataclasses.replace(_TEST_PAIR, template="<Q>{query}<D>{document}<A>")


def test_a_rerank_template_takes_its_tokens_off_the_room_of_the_texts() -> None:
    sent = _sent_by_rerank("q", ["abcdefghij"], cap=15, pair=_templated_pair())
    assert sent == [("q", ["abcde"])]
    assert len("<Q>q<D>abcde<A>") == 15


def test_a_rerank_template_is_counted_once_with_its_special_tokens_parsed() -> None:
    bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if request.url.path.endswith("/tokenize"):
            bodies.append(body)
            return httpx.Response(200, json={"tokens": _ords(body["content"])})
        return httpx.Response(200, json=_rank_body([0.5]))

    client = LlamaServerClient(
        "http://gpu0",
        "m",
        http=httpx.Client(transport=httpx.MockTransport(handler), base_url="http://gpu0"),
        token_cap=64,
        rerank_pair=_templated_pair(),
        profile=LLAMA.request_profile(WorkerRole.RERANK),
    )
    assert client.rerank("q", ["a"]) == client.rerank("q", ["b"]) == [0.5]
    template = {"content": "<Q><D><A>", "add_special": False, "parse_special": True}
    assert [body for body in bodies if body["parse_special"]] == [template]
    assert [b["content"] for b in bodies if not b["parse_special"]] == ["q", "a", "q", "b"]


def test_a_rerank_template_is_not_counted_with_no_token_cap() -> None:
    seen = []

    def tokenize(text: str) -> list[int]:
        seen.append(text)
        return _ords(text)

    sent = _sent_by_rerank("q", ["abc"], pair=_templated_pair(), tokenize=tokenize)
    assert sent == [("q", ["abc"])]
    assert seen == ["q", "abc"]


# llama-swap's two 429 bodies: the pinned v223 and the v265 error envelope.
_SWAP_429_BODIES = [
    {"error": "Too many requests"},
    {"error": {"message": "Too many requests", "type": "concurrency_limit", "code": 429}},
]


@pytest.mark.parametrize("body", _SWAP_429_BODIES, ids=["v223", "v265"])
def test_raise_for_status_maps_429_to_a_busy_rate_limit(body) -> None:
    from lilbee.providers.base import ProviderErrorKind

    with pytest.raises(ProviderError, match="The model is busy") as excinfo:
        _raise_for_status(httpx.Response(429, json=body))
    assert excinfo.value.kind is ProviderErrorKind.RATE_LIMIT
    assert "warming" not in str(excinfo.value)
    assert str(excinfo.value) == "The model is busy with too many requests. Try again in a moment."


def _refusal_text(resp: httpx.Response) -> str:
    with pytest.raises(ProviderError) as excinfo:
        _raise_for_status(resp)
    return str(excinfo.value)


def test_a_failed_answer_with_no_body_names_only_the_status() -> None:
    label = LLAMA.request_profile(WorkerRole.CHAT).label
    assert _refusal_text(httpx.Response(500, text="")) == f"{label} returned HTTP 500"


def test_a_failed_answer_keeps_the_first_600_characters_of_its_body() -> None:
    label = LLAMA.request_profile(WorkerRole.CHAT).label
    message = _refusal_text(httpx.Response(500, text="x" * 700))
    assert message == f"{label} returned HTTP 500: " + "x" * 600


def test_a_warm_timeout_names_the_model_of_the_client() -> None:
    client = _unprobed_client()
    client.model_ref = "org/repo/chat.gguf"
    error = client._warm_timeout_error(30.0)
    assert str(error) == "The engine for org/repo/chat.gguf did not finish starting in time."
    assert error.wait_s == 30.0


@pytest.mark.parametrize("status", [502, 503, 504])
def test_raise_for_status_maps_gateway_errors_to_server(status: int) -> None:
    # llama-swap answers for a momentarily-unreachable upstream (restarting,
    # OOM-killed, mid-swap) with a gateway error; the kind must be retryable,
    # not terminal.
    from lilbee.providers.base import ProviderErrorKind

    with pytest.raises(ProviderError) as excinfo:
        _raise_for_status(httpx.Response(status, text="Bad Gateway"))
    assert excinfo.value.kind is ProviderErrorKind.SERVER


def test_raise_for_status_gateway_premature_exit_stays_connection(monkeypatch) -> None:
    # A 502 whose body carries the died marker keeps its CONNECTION kind (and
    # with it the replica failover path); the gateway status must not shadow it.
    import lilbee.providers.fleet.client as client_mod
    from lilbee.providers.base import ProviderErrorKind

    monkeypatch.setattr(client_mod, "_upstream_failure_tail", lambda _resp: "")
    with pytest.raises(ProviderError) as excinfo:
        _raise_for_status(
            httpx.Response(502, text='{"error": "upstream command exited prematurely"}')
        )
    assert excinfo.value.kind is ProviderErrorKind.CONNECTION


_HEALTH_TIMEOUT_BODY = (
    '{"error":"unable to start process: health check timed out after 2m0s"}'  # llama-swap
)


@pytest.mark.parametrize("status", [500, 502])
def test_a_health_timeout_is_a_warm_timeout_sent_once(status) -> None:
    """A launch that did not pass llama-swap's health wait is not retried: a retry
    starts the same slow launch again."""
    from lilbee.providers.base import ProviderErrorKind, WarmTimeoutError
    from lilbee.providers.fleet.client import is_rebuildable_failure

    calls = {"n": 0}

    def handler(_request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(status, text=_HEALTH_TIMEOUT_BODY)

    client = _tei_client(handler)
    with pytest.raises(WarmTimeoutError) as excinfo:
        client.count_tokens("\n")
    assert excinfo.value.kind is ProviderErrorKind.WARM_TIMEOUT
    assert excinfo.value.wait_s == 120.0
    assert str(excinfo.value) == "The engine for the model did not finish starting in time."
    assert calls["n"] == 1
    assert not is_rebuildable_failure(excinfo.value)
    assert not is_connection_failure(excinfo.value)
    # The window this client knows sends no request: a request would start the launch again.
    assert client.known_input_limit is None
    assert calls["n"] == 1


def test_a_warm_that_later_answers_reports_its_window_again() -> None:
    """A warm failure is the result of one request: the user syncs again in the same
    process, the engine starts, and the client reads and reports its window."""
    from lilbee.providers.base import WarmTimeoutError

    counts = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/info"):
            return httpx.Response(200, json={"max_input_length": 512})
        counts["n"] += 1
        if counts["n"] == 1:
            return httpx.Response(502, text=_HEALTH_TIMEOUT_BODY)
        return httpx.Response(200, json=[[{"id": 1}, {"id": 2}]])

    client = _tei_client(handler)
    with pytest.raises(WarmTimeoutError):
        client.count_tokens("\n")
    assert client.count_tokens("hi") == 2
    assert client.input_limit() == 512


@pytest.mark.parametrize(
    ("body", "wait_s"),
    [
        ("health check timed out after 1h2m3s", 3723.0),
        ("health check timed out after 45s", 45.0),
        ("health check timed out after 1m30s without loading progress", 90.0),
        ("health check timed out", None),
    ],
)
def test_the_health_wait_is_read_from_llama_swaps_duration(body, wait_s) -> None:
    from lilbee.providers.fleet.client import _health_wait_s

    assert _health_wait_s(body) == wait_s


def test_a_timeout_before_a_launchs_first_answer_is_a_warm_timeout() -> None:
    from lilbee.providers.base import WarmTimeoutError

    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        raise httpx.ReadTimeout("timed out", request=request)

    http = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://cpu0")
    client = LlamaServerClient(
        "http://cpu0", "m", http=http, timeout=240.0, profile=TEI.request_profile(WorkerRole.EMBED)
    )
    with pytest.raises(WarmTimeoutError) as excinfo:
        client.embed(["hello"])
    assert excinfo.value.wait_s == 240.0
    assert calls["n"] == 1


def test_a_timeout_after_the_first_answer_stays_a_transport_error() -> None:
    answered = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        answered["n"] += 1
        if answered["n"] == 1:
            return httpx.Response(200, json=[[{"id": 1}, {"id": 2}]])
        raise httpx.ReadTimeout("timed out", request=request)

    client = _tei_client(handler)
    assert client.count_tokens("hi") == 2
    with pytest.raises(httpx.ReadTimeout):
        client.count_tokens("hi")


def test_embed_retries_transient_gateway_error_then_succeeds(monkeypatch) -> None:
    # A 502 while the upstream restarts is retried instead of dropping the input.
    monkeypatch.setattr("lilbee.providers.fleet.client.time.sleep", lambda _s: None)
    calls = {"n": 0}

    def handler(_request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] < 3:
            return httpx.Response(502, text="Bad Gateway")
        return httpx.Response(200, json=_embed_body([[0.25, 0.5]]))

    assert _as_lists(_client(handler).embed(["hello"])) == [[0.25, 0.5]]
    assert calls["n"] == 3


def test_retry_on_gateway_error_deadline_retries_gateway_error(monkeypatch) -> None:
    # The deadline-bound OCR retry rides out a transient 502: the page is
    # re-attempted, not dropped.
    from lilbee.providers.base import ProviderError, ProviderErrorKind
    from lilbee.providers.fleet.client import retry_on_gateway_error

    monkeypatch.setattr("lilbee.providers.fleet.client.time.sleep", lambda _s: None)
    monkeypatch.setattr("lilbee.providers.fleet.client.time.monotonic", lambda: 0.0)
    gateway = ProviderError("HTTP 502", kind=ProviderErrorKind.SERVER)
    calls = {"n": 0}

    def _call() -> str:
        calls["n"] += 1
        if calls["n"] <= 2:
            raise gateway
        return "ok"

    assert retry_on_gateway_error(_call, deadline=100.0) == "ok"
    assert calls["n"] == 3


@pytest.mark.parametrize("body", _SWAP_429_BODIES, ids=["v223", "v265"])
def test_embed_reports_a_429_after_one_request(monkeypatch, body) -> None:
    # llama-swap answers 429 only past its concurrency limit, which the swap
    # config sizes for several processes at full load: re-sending adds to it.
    from lilbee.providers.base import ProviderErrorKind

    monkeypatch.setattr("lilbee.providers.fleet.client.time.sleep", lambda _s: None)
    calls = {"n": 0}

    def handler(_request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(429, json=body, headers={"retry-after": "1"})

    with pytest.raises(ProviderError, match="The model is busy") as excinfo:
        _client(handler).embed(["x"])
    assert excinfo.value.kind is ProviderErrorKind.RATE_LIMIT
    assert calls["n"] == 1


def test_retry_on_gateway_error_does_not_retry_a_rate_limit(monkeypatch) -> None:
    from lilbee.providers.base import ProviderError, ProviderErrorKind
    from lilbee.providers.fleet.client import retry_on_gateway_error

    monkeypatch.setattr("lilbee.providers.fleet.client.time.sleep", lambda _s: None)
    busy = ProviderError("busy", kind=ProviderErrorKind.RATE_LIMIT)
    calls = {"n": 0}

    def _call() -> str:
        calls["n"] += 1
        raise busy

    with pytest.raises(ProviderError) as excinfo:
        retry_on_gateway_error(_call)
    assert excinfo.value is busy
    assert calls["n"] == 1


def test_retry_on_gateway_error_deadline_retries_past_attempt_cap(monkeypatch) -> None:
    # A deadline-bound retry keeps riding out a restarting replica past
    # _GATEWAY_RETRIES until the caller's own deadline, not drop the page.
    from lilbee.providers.base import ProviderError, ProviderErrorKind
    from lilbee.providers.fleet.client import _GATEWAY_RETRIES, retry_on_gateway_error

    monkeypatch.setattr("lilbee.providers.fleet.client.time.sleep", lambda _s: None)
    monkeypatch.setattr("lilbee.providers.fleet.client.time.monotonic", lambda: 0.0)
    gateway = ProviderError("HTTP 502", kind=ProviderErrorKind.SERVER)
    attempts = _GATEWAY_RETRIES + 5  # more 502s than the attempt cap would tolerate
    calls = {"n": 0}

    def _call() -> str:
        calls["n"] += 1
        if calls["n"] <= attempts:
            raise gateway
        return "ok"

    assert retry_on_gateway_error(_call, deadline=100.0) == "ok"
    assert calls["n"] == attempts + 1


def test_retry_on_gateway_error_deadline_gives_up_when_deadline_passes(monkeypatch) -> None:
    from lilbee.providers.base import ProviderError, ProviderErrorKind
    from lilbee.providers.fleet.client import retry_on_gateway_error

    monkeypatch.setattr("lilbee.providers.fleet.client.time.sleep", lambda _s: None)
    clock = {"t": 0.0}
    monkeypatch.setattr("lilbee.providers.fleet.client.time.monotonic", lambda: clock["t"])
    gateway = ProviderError("HTTP 502", kind=ProviderErrorKind.SERVER)
    calls = {"n": 0}

    def _call() -> str:
        calls["n"] += 1
        clock["t"] += 1.0  # each attempt advances the clock toward the deadline
        raise gateway

    with pytest.raises(ProviderError) as excinfo:
        retry_on_gateway_error(_call, deadline=3.0)
    assert excinfo.value.kind is ProviderErrorKind.SERVER
    assert calls["n"] < 10  # bounded by the deadline, not looping forever


def test_gateway_backoff_is_capped(monkeypatch) -> None:
    from lilbee.providers.fleet.client import _GATEWAY_BACKOFF_MAX_S, _GATEWAY_RETRIES

    delays: list[float] = []
    monkeypatch.setattr("lilbee.providers.fleet.client.time.sleep", delays.append)

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="unavailable")

    with pytest.raises(ProviderError):
        _client(handler).embed(["x"])
    assert len(delays) == _GATEWAY_RETRIES - 1
    assert max(delays) <= _GATEWAY_BACKOFF_MAX_S


def test_embed_does_not_retry_non_busy_errors(monkeypatch) -> None:
    # A non-gateway failure (e.g. a malformed 500) must surface immediately,
    # not burn the retry budget.
    monkeypatch.setattr("lilbee.providers.fleet.client.time.sleep", lambda _s: None)
    calls = {"n": 0}

    def handler(_request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(500, text="boom")

    with pytest.raises(ProviderError):
        _client(handler).embed(["x"])
    assert calls["n"] == 1


def test_llm_rerank_retries_a_gateway_error(monkeypatch) -> None:
    monkeypatch.setattr("lilbee.providers.fleet.client.time.sleep", lambda _s: None)
    calls = {"n": 0}

    def handler(_request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] < 2:
            return httpx.Response(502, text="Bad Gateway")
        return _chat_logprobs_response(0.0, -3.0)

    scores = _llm_rerank_client(handler).rerank("q", ["doc"])
    assert calls["n"] == 2
    assert scores[0] > 0.5


def test_llm_rerank_sends_one_request_per_candidate_on_a_429(monkeypatch) -> None:
    monkeypatch.setattr("lilbee.providers.fleet.client.time.sleep", lambda _s: None)
    calls = {"n": 0}

    def handler(_request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(429, json=_SWAP_429_BODIES[1])

    with pytest.raises(ProviderError, match="The model is busy"):
        _llm_rerank_client(handler).rerank("q", ["a", "b", "c"])
    # The first refusal cancels candidates not yet sent, so fewer than three may go out;
    # a re-sent request would push the count past one per candidate.
    assert 1 <= calls["n"] <= 3


def test_llm_rerank_score_softmax_yes_over_no() -> None:
    top = [{"token": "yes", "logprob": 0.0}, {"token": "no", "logprob": -2.0}]
    assert 0.8 < _llm_rerank_score(top) < 1.0


def test_llm_rerank_score_softmax_no_over_yes() -> None:
    top = [{"token": "No", "logprob": 0.0}, {"token": " yes", "logprob": -3.0}]
    assert _llm_rerank_score(top) < 0.2


def test_llm_rerank_score_only_yes_present() -> None:
    assert _llm_rerank_score([{"token": "yes", "logprob": -0.5}]) > 0.0


def test_llm_rerank_score_only_no_present_is_zero() -> None:
    assert _llm_rerank_score([{"token": "no", "logprob": -0.5}]) == 0.0


def test_llm_rerank_score_neither_present_is_none() -> None:
    assert _llm_rerank_score([{"token": "maybe", "logprob": -0.1}]) is None
    assert _llm_rerank_score([]) is None


def test_first_token_top_logprobs_empty_on_missing_fields() -> None:
    assert _first_token_top_logprobs({}) == []
    assert _first_token_top_logprobs({"choices": [{}]}) == []
    assert _first_token_top_logprobs({"choices": [{"logprobs": {"content": []}}]}) == []


def _llm_rerank_client(handler) -> LlamaServerClient:
    http = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://gpu0")
    return LlamaServerClient(
        "http://gpu0",
        "rerank-0",
        http=http,
        rerank_mode=RerankMode.LLM,
        profile=LLAMA.request_profile(WorkerRole.CHAT),
    )


def _think_token_response() -> httpx.Response:
    """What a thinking-capable chat template yields: the verdict is not token 0."""
    return httpx.Response(
        200,
        json={
            "choices": [
                {
                    "logprobs": {
                        "content": [{"top_logprobs": [{"token": "<think>", "logprob": -0.01}]}]
                    }
                }
            ]
        },
    )


def _chat_logprobs_response(yes_lp: float, no_lp: float) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "choices": [
                {
                    "logprobs": {
                        "content": [
                            {
                                "top_logprobs": [
                                    {"token": "yes", "logprob": yes_lp},
                                    {"token": "no", "logprob": no_lp},
                                ]
                            }
                        ]
                    }
                }
            ]
        },
    )


def test_llm_rerank_routes_to_chat_and_ranks_relevant_higher() -> None:
    seen_paths: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_paths.append(request.url.path)
        body = json.loads(request.content)
        assert body["max_tokens"] == 1
        assert body["logprobs"] is True
        content = body["messages"][0]["content"]
        if "relevant doc" in content:
            return _chat_logprobs_response(0.0, -4.0)
        return _chat_logprobs_response(-4.0, 0.0)

    scores = _llm_rerank_client(handler).rerank("q", ["relevant doc", "off-topic"])
    assert seen_paths == ["/v1/chat/completions", "/v1/chat/completions"]
    assert scores[0] > scores[1]


def test_llm_rerank_request_disables_template_thinking() -> None:
    captured: list[object] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content)["chat_template_kwargs"])
        return _chat_logprobs_response(0.0, -1.0)

    _llm_rerank_client(handler).rerank("q", ["doc"])
    assert captured == [{"enable_thinking": False}]


def test_llm_rerank_raises_when_no_candidate_yields_a_verdict() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return _think_token_response()

    with pytest.raises(ProviderError, match=r"yes.*no"):
        _llm_rerank_client(handler).rerank("q", ["one", "two"])


def test_llm_rerank_scores_a_verdictless_candidate_zero_without_raising() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if "answered" in body["messages"][0]["content"]:
            return _chat_logprobs_response(0.0, -4.0)
        return _think_token_response()

    scores = _llm_rerank_client(handler).rerank("q", ["answered", "silent"])
    assert scores[0] > 0.5
    assert scores[1] == 0.0


def test_llm_rerank_uses_prompt_override(monkeypatch) -> None:
    from lilbee.core.config import cfg

    monkeypatch.setattr(cfg, "reranker_prompt", "Q:{query} D:{document}")
    captured: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        captured.append(body["messages"][0]["content"])
        return _chat_logprobs_response(0.0, -1.0)

    _llm_rerank_client(handler).rerank("hello", ["world"])
    assert captured == ["Q:hello D:world"]


def test_rerank_empty_candidates_returns_empty() -> None:
    assert _client().rerank("q", []) == []


def test_in_flight_counter_is_atomic_under_threads() -> None:
    import threading

    c = _client()

    def _work() -> None:
        for _ in range(2000):
            with c._track():
                pass

    threads = [threading.Thread(target=_work) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    # Every enter is balanced by an exit; a lost read-modify-write under the
    # racing threads would leave a non-zero residual.
    assert c.in_flight == 0


class TestHealthHalfOpen:
    def _clocked_client(self, monkeypatch: pytest.MonkeyPatch) -> tuple[LlamaServerClient, dict]:
        from lilbee.providers.fleet import client as client_mod

        clock = {"now": 0.0}
        monkeypatch.setattr(client_mod.time, "monotonic", lambda: clock["now"])
        return _client(), clock

    def test_unhealthy_within_cooldown_is_not_routable(self, monkeypatch) -> None:
        from lilbee.providers.fleet.client import _UNHEALTHY_RETRY_S

        c, clock = self._clocked_client(monkeypatch)
        c.mark_unhealthy()
        clock["now"] = _UNHEALTHY_RETRY_S - 0.1
        assert c.healthy is False

    def test_unhealthy_becomes_routable_after_cooldown(self, monkeypatch) -> None:
        from lilbee.providers.fleet.client import _UNHEALTHY_RETRY_S

        c, clock = self._clocked_client(monkeypatch)
        c.mark_unhealthy()
        clock["now"] = _UNHEALTHY_RETRY_S
        assert c.healthy is True  # half-open: the next routed request is the probe

    def test_refailure_restamps_the_cooldown(self, monkeypatch) -> None:
        from lilbee.providers.fleet.client import _UNHEALTHY_RETRY_S

        c, clock = self._clocked_client(monkeypatch)
        c.mark_unhealthy()
        clock["now"] = _UNHEALTHY_RETRY_S
        c.mark_unhealthy()  # the probe-by-traffic failed again
        clock["now"] = 2 * _UNHEALTHY_RETRY_S - 0.1
        assert c.healthy is False
        clock["now"] = 2 * _UNHEALTHY_RETRY_S
        assert c.healthy is True

    def test_mark_healthy_restores_immediately(self, monkeypatch) -> None:
        c, _clock = self._clocked_client(monkeypatch)
        c.mark_unhealthy()
        c.mark_healthy()
        assert c.healthy is True


def test_health_true_on_200() -> None:
    assert _client().health() is True


def test_health_false_on_non_200() -> None:
    assert _client(lambda _r: httpx.Response(503)).health() is False


def test_health_false_on_transport_error() -> None:
    def _raise(_r: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down")

    assert _client(_raise).health() is False


def test_chat_returns_content() -> None:
    assert _client().chat([{"role": "user", "content": "hi"}]) == "Hello"


def test_chat_coerces_null_content_to_empty_string() -> None:
    """content is null for a refusal / content-filter stop / empty completion;
    chat() must return "" (like chat_result/chat_tools), never the string "None"."""

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": [{"message": {"content": None}}]})

    assert _client(handler).chat([{"role": "user", "content": "hi"}]) == ""


def test_the_idle_callback_runs_when_the_last_request_ends_with_the_count_lock_free() -> None:
    client = _client()
    seen: list[tuple[int, bool]] = []
    client.notify_when_idle(
        lambda: seen.append((client.in_flight, client._in_flight_lock.locked()))
    )
    client.reserve()
    client.reserve()
    client.release()
    assert seen == []
    client.release()
    assert seen == [(0, False)]
    assert list(client.chat([{"role": "user", "content": "hi"}], stream=True)) == ["He", "llo"]
    assert seen == [(0, False), (0, False)]


def test_wait_idle_returns_when_the_last_request_ends_and_not_before() -> None:
    client = _client()
    assert client.wait_idle(0.0) is True
    client.reserve()
    client.reserve()
    client.release()
    assert client.wait_idle(0.05) is False
    ender = threading.Timer(0.05, client.release)
    ender.start()
    assert client.wait_idle(10.0) is True
    ender.join()
    assert client.in_flight == 0


_WAKE_TIMEOUT_S = 30.0


def test_wait_idle_returns_on_the_wake_not_on_the_timeout() -> None:
    """A timeout return also reports True once the count is zero, so time the wake."""
    client = _client()
    client.reserve()
    released_at: list[float] = []
    waiting = threading.Event()
    real_wait = client._idle.wait

    def _signal_then_wait(timeout: float | None = None) -> bool:
        waiting.set()  # the count lock is held, so release() blocks until the wait starts
        return real_wait(timeout)

    client._idle.wait = _signal_then_wait  # type: ignore[method-assign]

    def _end_request() -> None:
        assert waiting.wait(_WAKE_TIMEOUT_S)
        released_at.append(time.monotonic())
        client.release()

    ender = threading.Thread(target=_end_request)
    ender.start()
    assert client.wait_idle(_WAKE_TIMEOUT_S) is True
    returned_at = time.monotonic()
    ender.join()
    assert released_at, "the request never ended"
    assert returned_at - released_at[0] < _WAKE_TIMEOUT_S / 3


def test_wait_idle_waits_out_the_timeout_when_no_wake_comes() -> None:
    """The count reaches zero with no notify, so only the timeout re-checks it."""
    client = _client()
    client.reserve()

    def _zero_without_notify() -> None:
        with client._in_flight_lock:
            client.in_flight = 0

    flipper = threading.Timer(0.05, _zero_without_notify)
    timeout_s = 0.3
    started_at = time.monotonic()
    flipper.start()
    assert client.wait_idle(timeout_s) is True
    elapsed_s = time.monotonic() - started_at
    flipper.join()
    assert elapsed_s >= timeout_s * 0.9


def test_chat_stream_yields_deltas() -> None:
    chunks = list(_client().chat([{"role": "user", "content": "hi"}], stream=True))
    assert chunks == ["He", "llo"]


def test_chat_stream_forwards_caller_timeout() -> None:
    """A caller deadline must reach the streaming request, not be silently dropped."""
    client = _client()
    seen: dict[str, object] = {}
    real_stream = client._http.stream

    def _spy_stream(method, url, **kwargs):
        seen["timeout"] = kwargs.get("timeout")
        return real_stream(method, url, **kwargs)

    client._http.stream = _spy_stream  # type: ignore[method-assign]
    list(client.chat([{"role": "user", "content": "hi"}], stream=True, timeout=7.5))
    assert seen["timeout"] == 7.5


def test_chat_abortable_accumulates_streamed_content() -> None:
    client = _client()
    result = client.chat_abortable([{"role": "user", "content": "hi"}], deadline_s=5.0)
    assert result == ChatResult(text="Hello", tool_calls=(), finish_reason=FinishReason.STOP)
    assert client.in_flight == 0  # slot released on the normal exit


@pytest.mark.parametrize(
    "messages",
    [
        [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "yo"},
            {"role": "user", "content": "again"},
        ],
        [{"role": "user", "content": "hi"}],
    ],
    ids=["conversation", "lone-user"],
)
def test_chat_abortable_streams_the_model_and_the_messages(messages: list[dict]) -> None:
    """The body of an abortable chat names the served model, which routes it on a swap proxy."""
    sent: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return httpx.Response(200, text=_STREAM_BODY)

    _client(handler).chat_abortable(messages)
    assert [(body["model"], body["messages"], body["stream"]) for body in sent] == [
        ("test-model", messages, True)
    ]


@pytest.mark.parametrize("reason", list(FinishReason), ids=str)
def test_chat_abortable_reports_why_the_stream_stopped(reason: FinishReason) -> None:
    """The finish frame's reason comes back with the text, so a cut reply is told apart."""
    body = (
        'data: {"choices":[{"delta":{"content":"half a"}}]}\n\n'
        f'data: {{"choices":[{{"delta":{{}},"finish_reason":"{reason}"}}]}}\n\n'
        'data: {"choices":[],"usage":{"prompt_tokens":3,"completion_tokens":2}}\n\n'
        "data: [DONE]\n\n"
    )
    client = _client(lambda _request: httpx.Response(200, text=body))
    result = client.chat_abortable([{"role": "user", "content": "hi"}])
    assert result == ChatResult(text="half a", tool_calls=(), finish_reason=reason)


def test_chat_abortable_counts_in_flight_while_the_request_runs() -> None:
    """The router balances on in_flight, so a vision page counts while the server has it."""
    seen: list[int] = []
    clients: list[LlamaServerClient] = []

    def handler(_request: httpx.Request) -> httpx.Response:
        seen.append(clients[0].in_flight)
        return httpx.Response(200, text=_STREAM_BODY)

    clients.append(_client(handler))
    assert clients[0].chat_abortable([{"role": "user", "content": "hi"}]).text == "Hello"
    assert seen == [1]
    assert clients[0].in_flight == 0


def _headers_held():
    """An async handler that sends no response headers for ten seconds."""

    async def handler(_request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(10.0)
        return httpx.Response(200, text=_STREAM_BODY)

    return handler


def test_chat_abortable_raises_and_releases_slot_on_deadline() -> None:
    """A blown deadline surfaces ChatDeadlineError at once, before any header arrives."""
    client = _client(_headers_held())
    started = time.monotonic()
    with pytest.raises(ChatDeadlineError, match=r"exceeded its 0\.2s deadline"):
        client.chat_abortable([{"role": "user", "content": "hi"}], deadline_s=0.2)
    assert time.monotonic() - started < 2.0
    assert client.in_flight == 0


@pytest.mark.parametrize("deadline_s", [None, 30.0], ids=["no-deadline", "deadline"])
def test_chat_abortable_stops_before_headers_once_cancelled(deadline_s: float | None) -> None:
    """A cancel set while the server holds its headers aborts the request at once."""
    client = _client(_headers_held())
    cancel = threading.Event()
    threading.Timer(0.2, cancel.set).start()
    started = time.monotonic()
    with pytest.raises(TaskCancelledError):
        client.chat_abortable(
            [{"role": "user", "content": "hi"}], deadline_s=deadline_s, cancel=cancel
        )
    assert time.monotonic() - started < 2.0
    assert client.in_flight == 0


def test_chat_abortable_stops_before_headers_once_the_client_closes() -> None:
    """A close while the server holds its headers ends the request at once."""
    client = _client(_headers_held())
    threading.Timer(0.2, client.close).start()
    started = time.monotonic()
    with pytest.raises(TaskCancelledError):
        client.chat_abortable([{"role": "user", "content": "hi"}])
    assert time.monotonic() - started < 2.0
    assert client.in_flight == 0


def test_chat_abortable_surfaces_a_server_error_body() -> None:
    """The error body of a streamed response is read before it is reported."""

    async def body():
        yield b"decode failed"

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, content=body())

    with pytest.raises(ProviderError, match="decode failed"):
        _client(handler).chat_abortable([{"role": "user", "content": "hi"}])


_CONVERSATION = [
    {"role": "user", "content": "hi"},
    {"role": "assistant", "content": "yo"},
    {"role": "user", "content": "again"},
]
_INNER_SYSTEM_CONVERSATION = [
    {"role": "system", "content": "sys"},
    {"role": "user", "content": "hi"},
    {"role": "system", "content": "later"},
    {"role": "user", "content": "again"},
]
_PROBE_ABORT_S = 1.5


def _held_probe_client(*, probed_alternation: bool = False):
    """A client whose template probe holds its reply until the returned event is set.

    The chat request itself answers at once, so only the probe can make a call wait.
    """
    release = threading.Event()
    probes: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if json.loads(request.content).get("stream"):
            return httpx.Response(200, text=_STREAM_BODY)
        probes.append(1)
        assert release.wait(timeout=10.0)
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    client = _unprobed_client(handler)
    if probed_alternation:
        client._needs_alternation = False
    return client, release, probes


def _wait_for(predicate: Callable[[], bool]) -> None:
    deadline = time.monotonic() + 5.0
    while not predicate():
        assert time.monotonic() < deadline, "the probe thread never reached the request"
        time.sleep(0.01)


def _abort_after_probe_starts(stop: Callable[[], None], probes: list[int]) -> None:
    """Call *stop* from a timer once the probe request is in flight."""

    def fire() -> None:
        _wait_for(lambda: bool(probes))
        stop()

    threading.Thread(target=fire, daemon=True).start()


@pytest.mark.parametrize("messages", [_CONVERSATION, _INNER_SYSTEM_CONVERSATION])
def test_chat_abortable_stops_at_a_cancel_while_a_probe_hangs(messages: list[dict]) -> None:
    """A cancel ends the call within a second while the template probe has not answered."""
    client, release, probes = _held_probe_client(probed_alternation=messages is not _CONVERSATION)
    cancel = threading.Event()
    _abort_after_probe_starts(cancel.set, probes)
    started = time.monotonic()
    try:
        with pytest.raises(TaskCancelledError):
            client.chat_abortable(messages, cancel=cancel)
        assert time.monotonic() - started < _PROBE_ABORT_S
        assert client.in_flight == 1  # the abandoned probe still holds its slot
    finally:
        release.set()
    _wait_for(lambda: client.in_flight == 0)


@pytest.mark.parametrize("messages", [_CONVERSATION, _INNER_SYSTEM_CONVERSATION])
def test_chat_abortable_stops_at_a_deadline_while_a_probe_hangs(messages: list[dict]) -> None:
    """A deadline ends the call at the deadline while the template probe has not answered."""
    client, release, _probes = _held_probe_client(probed_alternation=messages is not _CONVERSATION)
    started = time.monotonic()
    try:
        with pytest.raises(ChatDeadlineError, match=r"exceeded its 0\.3s deadline"):
            client.chat_abortable(messages, deadline_s=0.3)
        assert time.monotonic() - started < _PROBE_ABORT_S
    finally:
        release.set()
    _wait_for(lambda: client.in_flight == 0)


def test_chat_abortable_stops_at_a_close_while_a_probe_hangs() -> None:
    """A close of the client ends the call while the template probe has not answered."""
    client, release, probes = _held_probe_client()
    _abort_after_probe_starts(client.close, probes)
    started = time.monotonic()
    try:
        with pytest.raises(TaskCancelledError):
            client.chat_abortable(_CONVERSATION)
        assert time.monotonic() - started < _PROBE_ABORT_S
    finally:
        release.set()


@pytest.mark.parametrize("messages", [_CONVERSATION, _INNER_SYSTEM_CONVERSATION])
def test_an_aborted_probe_stores_no_verdict(messages: list[dict]) -> None:
    """A probe that answers after its call was cancelled does not fill the verdict cache."""
    client, release, probes = _held_probe_client(probed_alternation=messages is not _CONVERSATION)
    cancel = threading.Event()
    _abort_after_probe_starts(cancel.set, probes)
    with pytest.raises(TaskCancelledError):
        client.chat_abortable(messages, cancel=cancel)
    release.set()
    _wait_for(lambda: client.in_flight == 0)
    assert client._needs_alternation is (False if messages is not _CONVERSATION else None)
    assert client._accepts_inner_system is None


class _CountedLock:
    """A lock that counts its releases, so a test can wait for the next holder to leave."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._guard = threading.Lock()
        self._held = False
        self.releases = 0

    def __enter__(self) -> None:
        self._lock.acquire()

    def __exit__(self, *_exc: object) -> None:
        self.releases += 1
        self._lock.release()

    def hold(self) -> None:
        """Take the lock for the test, which gives it back once through ``release_once``."""
        self._lock.acquire()
        self._held = True

    def release_once(self) -> None:
        with self._guard:
            if self._held:
                self._held = False
                self.releases += 1
                self._lock.release()


def test_a_cancelled_call_waiting_on_the_probe_lock_sends_no_probe() -> None:
    """A call that gave up while another call held the probe lock never starts a probe."""
    client, release, probes = _held_probe_client()
    lock = _CountedLock()
    client._alternation_lock = lock  # type: ignore[assignment]
    cancel = threading.Event()
    lock.hold()
    # A call that waits for the lock on the loop thread never sees the cancel; free it at 3 s.
    safety = threading.Timer(3.0, lock.release_once)
    safety.start()
    try:
        threading.Timer(0.2, cancel.set).start()
        with pytest.raises(TaskCancelledError):
            client.chat_abortable(_CONVERSATION, cancel=cancel)
    finally:
        safety.cancel()
        lock.release_once()
    release.set()
    _wait_for(lambda: lock.releases == 2)
    assert probes == []
    assert client._needs_alternation is None


def test_a_cancelled_call_waiting_on_the_inner_system_lock_sends_no_probe() -> None:
    """A call that gave up while another call held the inner-system lock never starts a probe."""
    client, release, probes = _held_probe_client(probed_alternation=True)
    lock = _CountedLock()
    client._inner_system_lock = lock  # type: ignore[assignment]
    cancel = threading.Event()
    lock.hold()
    safety = threading.Timer(3.0, lock.release_once)
    safety.start()
    try:
        threading.Timer(0.2, cancel.set).start()
        with pytest.raises(TaskCancelledError):
            client.chat_abortable(_INNER_SYSTEM_CONVERSATION, cancel=cancel)
    finally:
        safety.cancel()
        lock.release_once()
    release.set()
    _wait_for(lambda: lock.releases == 2)
    assert probes == []
    assert client._accepts_inner_system is None


def test_chat_abortable_waits_for_another_device_check_only_until_cancelled() -> None:
    """The device gate of an abortable chat honours the cancel of that chat."""
    http = httpx.Client(transport=httpx.MockTransport(_handler), base_url="http://gpu0")
    client = LlamaServerClient(
        "http://gpu0",
        "test-model",
        http=http,
        async_transport=httpx.MockTransport(_handler),
        profile=LEMONADE.request_profile(WorkerRole.CHAT),
    )
    with client._device_cond:
        client._device_checking = True  # another thread's check holds the gate

    def end_the_check() -> None:
        with client._device_cond:
            client._device_checking = False
            client._device_cond.notify_all()

    cancel = threading.Event()
    threading.Timer(0.2, cancel.set).start()
    # A gate that ignores the cancel waits for the check; end it at 3 s so that it fails, not hangs.
    safety = threading.Timer(3.0, end_the_check)
    safety.start()
    started = time.monotonic()
    try:
        with pytest.raises(TaskCancelledError):
            client.chat_abortable([{"role": "user", "content": "hi"}], cancel=cancel)
        assert time.monotonic() - started < _PROBE_ABORT_S
    finally:
        safety.cancel()
        end_the_check()


_HUNG_PROBE_SCRIPT = textwrap.dedent(
    """
    import http.server, os, signal, threading
    from lilbee.providers.fleet import client as client_module
    from lilbee.providers.fleet.client import LlamaServerClient
    from lilbee.providers.fleet.engines import LLAMA
    from lilbee.providers.roles import WorkerRole

    class Hang(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            threading.Event().wait()

        def log_message(self, *_args):
            pass

    # The probe never times out here, so a process that waits for it never ends.
    client_module._ALTERNATION_PROBE_TIMEOUT_S = 3600.0
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Hang)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    client = LlamaServerClient(
        f"http://127.0.0.1:{server.server_port}",
        "m",
        profile=LLAMA.request_profile(WorkerRole.CHAT),
    )
    # A shell can start the test run with SIGINT ignored, and the child inherits that.
    signal.signal(signal.SIGINT, signal.default_int_handler)
    threading.Timer(1.0, lambda: os.kill(os.getpid(), signal.SIGINT)).start()
    messages = [
        {"role": "user", "content": "a"},
        {"role": "assistant", "content": "b"},
        {"role": "user", "content": "c"},
    ]
    try:
        client.chat_abortable(messages)
    except KeyboardInterrupt:
        print("interrupted", flush=True)
    """
)


@pytest.mark.skipif(sys.platform == "win32", reason="the test sends SIGINT to a child process")
def test_a_ctrl_c_during_a_hung_probe_does_not_hold_the_process_open(tmp_path) -> None:
    """The process ends after Ctrl-C while the template probe still waits for its reply."""
    script = tmp_path / "hung_probe.py"
    script.write_text(_HUNG_PROBE_SCRIPT, encoding="utf-8")
    done = subprocess.run(
        [sys.executable, "-I", str(script)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        # Under the test's own limit, so a process that stays open fails here.
        timeout=30,
        env={**os.environ, "PYTHONUNBUFFERED": "1"},
        stdin=subprocess.DEVNULL,
    )
    assert done.stdout.strip() == "interrupted", done.stderr[-500:]


def test_chat_abortable_reshapes_a_conversation_after_the_probe() -> None:
    """A call that is not stopped reshapes its messages by the probe verdict and caches it."""
    sent: list[list[dict]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/chat/completions" and not _is_probe(request):
            sent.append(json.loads(request.content)["messages"])
        return _strict_alternation_handler(request)

    client = _unprobed_client(handler)
    assert client.chat_abortable(_TOOL_LOOP_MESSAGES, deadline_s=5.0).text == "hi"
    assert client._needs_alternation is True
    roles = [m["role"] for m in sent[-1] if m["role"] != "system"]
    assert "tool" not in roles
    assert all(earlier != later for earlier, later in pairwise(roles))


def test_chat_result_reads_usage_from_response() -> None:
    """chat_result threads llama-server's usage block into ChatResult. (F4)"""

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/chat/completions":
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": "Hi"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 7, "completion_tokens": 3},
                },
            )
        return httpx.Response(404)

    result = _client(handler).chat_result([{"role": "user", "content": "hi"}])
    assert result.text == "Hi"
    assert result.usage.prompt_tokens == 7
    assert result.usage.completion_tokens == 3


def test_chat_result_usage_defaults_to_zero_when_absent() -> None:
    result = _client().chat_result([{"role": "user", "content": "hi"}])
    assert result.usage.prompt_tokens == 0
    assert result.usage.completion_tokens == 0
    assert result.usage.cached_prompt_tokens == 0


def test_chat_result_reads_cached_prompt_tokens_from_usage_details() -> None:
    """llama-server's prompt_tokens_details.cached_tokens reaches ChatResult."""

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/chat/completions":
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": "Hi"}, "finish_reason": "stop"}],
                    "usage": {
                        "prompt_tokens": 423,
                        "completion_tokens": 8,
                        "prompt_tokens_details": {"cached_tokens": 404},
                    },
                },
            )
        return httpx.Response(404)

    result = _client(handler).chat_result([{"role": "user", "content": "hi"}])
    assert result.usage.cached_prompt_tokens == 404
    # The breakdown must not move the full prompt count.
    assert result.usage.prompt_tokens == 423


def test_chat_result_cached_prompt_tokens_zero_when_details_malformed() -> None:
    """A details block that is not a mapping of ints reports no reuse."""

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/chat/completions":
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": "Hi"}, "finish_reason": "stop"}],
                    "usage": {
                        "prompt_tokens": 7,
                        "completion_tokens": 3,
                        "prompt_tokens_details": "nope",
                    },
                },
            )
        return httpx.Response(404)

    result = _client(handler).chat_result([{"role": "user", "content": "hi"}])
    assert result.usage.cached_prompt_tokens == 0
    assert result.usage.prompt_tokens == 7


def test_chat_result_cached_prompt_tokens_zero_when_count_not_an_int() -> None:
    """A non-integer cached count reports no reuse rather than guessing."""

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/chat/completions":
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": "Hi"}, "finish_reason": "stop"}],
                    "usage": {
                        "prompt_tokens": 7,
                        "completion_tokens": 3,
                        "prompt_tokens_details": {"cached_tokens": None},
                    },
                },
            )
        return httpx.Response(404)

    result = _client(handler).chat_result([{"role": "user", "content": "hi"}])
    assert result.usage.cached_prompt_tokens == 0


def test_chat_stream_items_yields_usage_terminator_frame() -> None:
    """The include_usage terminator chunk surfaces as a final TokenUsage frame. (F4)"""
    body = (
        'data: {"choices":[{"delta":{"content":"Hi"}}]}\n\n'
        'data: {"choices":[],"usage":{"prompt_tokens":4,"completion_tokens":1}}\n\n'
        "data: [DONE]\n\n"
    )

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/chat/completions":
            return httpx.Response(200, text=body)
        return httpx.Response(404)

    frames = list(_client(handler).chat_stream_items([{"role": "user", "content": "hi"}]))
    assert frames[0] == "Hi"
    assert frames[-1] == TokenUsage(prompt_tokens=4, completion_tokens=1)


def test_chat_stream_items_usage_terminator_carries_cached_prompt_tokens() -> None:
    """The streamed terminator reports cache reuse the same way the body does."""
    usage = (
        '{"prompt_tokens":423,"completion_tokens":8,"prompt_tokens_details":{"cached_tokens":404}}'
    )
    body = (
        'data: {"choices":[{"delta":{"content":"Hi"}}]}\n\n'
        f'data: {{"choices":[],"usage":{usage}}}\n\n'
        "data: [DONE]\n\n"
    )

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/chat/completions":
            return httpx.Response(200, text=body)
        return httpx.Response(404)

    frames = list(_client(handler).chat_stream_items([{"role": "user", "content": "hi"}]))
    assert frames[-1] == TokenUsage(
        prompt_tokens=423, completion_tokens=8, cached_prompt_tokens=404
    )


def test_chat_stream_items_requests_include_usage() -> None:
    """The stream request opts into include_usage so the server emits usage."""
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/chat/completions":
            seen.update(json.loads(request.content))
            return httpx.Response(200, text="data: [DONE]\n\n")
        return httpx.Response(404)

    list(_client(handler).chat_stream_items([{"role": "user", "content": "hi"}]))
    assert seen["stream_options"] == {"include_usage": True}


def test_embed_returns_vectors() -> None:
    got = _client().embed(["a", "b"])
    assert [vec.tolist() for vec in got] == [[0.25, 0.5], [0.75]]


def test_embed_returns_float32_arrays_not_python_float_lists() -> None:
    got = _client().embed(["a", "b"])
    assert all(isinstance(vec, np.ndarray) and vec.dtype == np.float32 for vec in got)


def test_embed_requests_base64_encoded_vectors() -> None:
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen["encoding_format"] = body.get("encoding_format")
        return httpx.Response(200, json=_embed_body([[0.25, -0.5]]))

    got = _client(handler).embed(["a"])
    assert [vec.tolist() for vec in got] == [[0.25, -0.5]]
    assert seen["encoding_format"] == "base64"


def test_embed_decodes_base64_vectors_exactly() -> None:
    vectors = [[0.1, -2.5, 3.75], [1e-7, 6.0e3, -0.0]]

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_embed_body(vectors))

    decoded = _client(handler).embed(["a", "b"])
    expected = np.asarray(vectors, dtype="<f4")
    assert all(np.array_equal(got, want) for got, want in zip(decoded, expected, strict=True))


@pytest.mark.parametrize(
    "embedding",
    [
        pytest.param([0.1, 0.2], id="server_ignored_the_requested_encoding"),
        pytest.param(base64.b64encode(b"abc").decode(), id="buffer_is_not_whole_float32s"),
        pytest.param("not!base64!", id="not_base64_text"),
    ],
)
def test_embed_raises_on_unreadable_embedding(embedding: object) -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"data": [{"embedding": embedding}]})

    with pytest.raises(ProviderError, match="could not read"):
        _client(handler).embed(["a"])


def test_embed_empty_returns_empty_without_request() -> None:
    # The server rejects an empty input; in-process returns [] for no texts.
    def handler(_request: httpx.Request) -> httpx.Response:
        raise AssertionError("embed([]) must not hit the server")

    assert _client(handler).embed([]) == []


def _capped_client(handler, cap: int) -> LlamaServerClient:
    http = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://gpu0")
    return LlamaServerClient(
        "http://gpu0", "m", http=http, token_cap=cap, profile=LLAMA.request_profile(WorkerRole.CHAT)
    )


def test_embed_truncates_oversize_input_via_server_tokenizer() -> None:
    # Mirrors the in-process backstop: an input longer than the context is
    # token-truncated before embedding so the server does not error.
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if request.url.path.endswith("/tokenize"):
            # 5 tokens for the long text, more than the cap of 3
            return httpx.Response(200, json={"tokens": [10, 11, 12, 13, 14]})
        if request.url.path.endswith("/detokenize"):
            seen["detok_tokens"] = body["tokens"]
            return httpx.Response(200, json={"content": "trunc"})
        seen["embedded"] = body["input"]
        return httpx.Response(200, json=_embed_body([[0.5]]))

    out = _capped_client(handler, cap=3).embed(["a very long input"])
    assert _as_lists(out) == [[0.5]]
    assert seen["detok_tokens"] == [10, 11, 12]  # first cap tokens
    assert seen["embedded"] == ["trunc"]


def test_an_input_cut_to_the_cap_is_counted_and_one_within_it_is_not() -> None:
    from lilbee.providers.truncation import cut_inputs_in_scope, truncation_scope

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/tokenize"):
            count = 5 if b"long" in request.content else 2
            return httpx.Response(200, json={"tokens": list(range(count))})
        if request.url.path.endswith("/detokenize"):
            return httpx.Response(200, json={"content": "cut"})
        return httpx.Response(200, json=_embed_body([[0.5], [0.5]]))

    with truncation_scope():
        _capped_client(handler, cap=3).embed(["a long input", "short"])
        assert cut_inputs_in_scope() == 1


def test_the_warning_for_an_input_cut_to_the_cap_counts_each_input_once(caplog) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/tokenize"):
            count = 5 if b"long" in request.content else 2
            return httpx.Response(200, json={"tokens": list(range(count))})
        if request.url.path.endswith("/detokenize"):
            return httpx.Response(200, json={"content": "cut"})
        return httpx.Response(200, json=_embed_body([[0.5], [0.5]]))

    from lilbee.providers.truncation import truncation_scope

    with caplog.at_level("WARNING"), truncation_scope():
        _capped_client(handler, cap=3).embed(["a long input", "short"])
    [record] = caplog.records
    assert "1 of 2 embed inputs" in record.getMessage()
    assert "3-token limit" in record.getMessage()


def _every_input_is_long(request: httpx.Request) -> httpx.Response:
    if request.url.path.endswith("/tokenize"):
        return httpx.Response(200, json={"tokens": list(range(5))})
    if request.url.path.endswith("/detokenize"):
        return httpx.Response(200, json={"content": "cut"})
    return httpx.Response(200, json=_embed_body([[0.5], [0.5]]))


def test_every_input_cut_to_the_cap_in_one_run_is_counted() -> None:
    from lilbee.providers.truncation import cut_inputs_in_scope, truncation_scope

    with truncation_scope():
        _capped_client(_every_input_is_long, cap=3).embed(["one long input", "two long inputs"])
        assert cut_inputs_in_scope() == 2


def test_a_cut_to_the_cap_outside_a_run_logs_one_warning_for_each_input(caplog) -> None:
    with caplog.at_level("WARNING"):
        _capped_client(_every_input_is_long, cap=3).embed(["one long input", "two long inputs"])
    messages = [r.getMessage() for r in caplog.records]
    assert messages == ["Truncating oversize embed input: 5 tokens > cap 3"] * 2


def test_a_cut_to_the_cap_in_a_run_logs_a_debug_line_for_each_input(caplog) -> None:
    from lilbee.providers.truncation import truncation_scope

    with caplog.at_level("DEBUG", logger="lilbee.providers.truncation"), truncation_scope():
        _capped_client(_every_input_is_long, cap=3).embed(["one long input", "two long inputs"])
        cut_lines = [
            (r.levelname, r.getMessage())
            for r in caplog.records
            if r.name == "lilbee.providers.truncation"
        ]
    assert cut_lines == [("DEBUG", "Truncating oversize embed input: 5 tokens > cap 3")] * 2


def test_the_warning_of_a_run_names_the_limit_of_its_first_cut(caplog) -> None:
    from lilbee.providers.truncation import truncation_scope

    texts = ["one long input", "two long inputs"]
    with caplog.at_level("WARNING"), truncation_scope():
        _capped_client(_every_input_is_long, cap=3).embed(texts)
        _capped_client(_every_input_is_long, cap=4).embed(texts)
    [record] = caplog.records
    assert "4 of 4 embed inputs" in record.getMessage()
    assert "3-token limit" in record.getMessage()


def _tei_embed_client(handler, cap: int) -> LlamaServerClient:
    http = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://cpu0")
    return LlamaServerClient(
        "http://cpu0", "m", http=http, token_cap=cap, profile=TEI.request_profile(WorkerRole.EMBED)
    )


def _tei_handler(token_count: int, paths: list[str], embedded: list[list[str]]):
    def handler(request: httpx.Request) -> httpx.Response:
        paths.append(request.url.path)
        if request.url.path.endswith("/tokenize"):
            return httpx.Response(200, json=[[{"id": i} for i in range(token_count)]])
        embedded.append(json.loads(request.content)["input"])
        return httpx.Response(200, json=_embed_body([[0.5]]))

    return handler


def test_a_tei_input_within_the_cap_but_past_the_estimate_reaches_the_server_whole() -> None:
    from lilbee.providers.truncation import cut_inputs_in_scope, truncation_scope

    paths: list[str] = []
    embedded: list[list[str]] = []
    text = "word " * 8  # 40 characters: an estimate of 14 tokens, past the cap of 10
    with truncation_scope():
        _tei_embed_client(_tei_handler(8, paths, embedded), cap=10).embed([text])
        assert cut_inputs_in_scope() == 0
    assert embedded == [[text]]


def test_a_tei_input_within_the_estimate_makes_no_count_request() -> None:
    paths: list[str] = []
    embedded: list[list[str]] = []
    _tei_embed_client(_tei_handler(8, paths, embedded), cap=10).embed(["short"])
    assert paths[0] == "/v1/embeddings"  # the server-cut check after the embed may follow


def _tei_limit_handler(limit: int, tokens_of, counted: list[list[str]], embedded: list[str]):
    """A TEI router with an input limit of *limit* that counts ``tokens_of(text)`` tokens."""

    def handler(request: httpx.Request) -> httpx.Response:
        route = request.url.path.rsplit("/", 1)[-1]
        if route == "info":
            return httpx.Response(200, json={"max_input_length": limit})
        inputs = json.loads(request.content)["input" if route == "embeddings" else "inputs"]
        if route == "tokenize":
            counted.append(inputs)
            return httpx.Response(200, json=[[{"id": 1}] * tokens_of(text) for text in inputs])
        embedded.extend(inputs)
        return httpx.Response(200, json=_embed_body([[0.5]] * len(inputs)))

    return handler


@pytest.mark.parametrize(
    ("text", "tokens_of", "cap"),
    [
        ("word " * 8, lambda text: 12, 10),
        ("語" * 2000, len, 640),  # one token a character: past the cap after any character cut
    ],
    ids=["english", "cjk"],
)
def test_a_tei_input_past_the_cap_reaches_the_server_whole_and_is_counted_once(
    text, tokens_of, cap
) -> None:
    """The server cuts the input at its own token limit; the client neither cuts nor recounts."""
    from lilbee.providers.truncation import cut_inputs_in_scope, truncation_scope

    counted: list[list[str]] = []
    embedded: list[str] = []
    handler = _tei_limit_handler(cap, tokens_of, counted, embedded)
    with truncation_scope():
        _tei_embed_client(handler, cap=cap).embed([text])
        assert cut_inputs_in_scope() == 1
    assert embedded == [text]
    assert counted == [[text]]


def test_a_tei_client_reads_the_input_limit_from_info_once() -> None:
    reads: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        reads.append(request.url.path)
        return httpx.Response(200, json={"max_input_length": 400})

    client = _tei_embed_client(handler, cap=640)
    assert client.known_input_limit is None
    assert client.input_limit() == 400
    assert client.input_limit() == 400
    assert client.known_input_limit == 400
    assert reads == ["/upstream/m/info"]


def test_a_tei_client_whose_info_read_fails_reports_no_limit_and_waits_out_the_pause() -> None:
    reads: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        reads.append(request.url.path)
        return httpx.Response(503, text="restarting")

    client = _tei_embed_client(handler, cap=640)
    assert client.input_limit() is None
    assert client.input_limit() is None
    assert reads == ["/upstream/m/info"]


def test_a_client_without_an_info_route_reports_no_input_limit() -> None:
    http = httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(500)))
    profile = LLAMA.request_profile(WorkerRole.EMBED)
    client = LlamaServerClient("http://cpu0", "m", http=http, token_cap=504, profile=profile)
    assert client.input_limit() is None


_BODY_BOUND = _EMBED_PAYLOAD_LIMIT - _EMBED_BODY_MARGIN


def _wire_handler(bodies: list[tuple[int, list[str]]]):
    """A TEI router with a limit of 640 that records each embed body's size and inputs."""

    def handler(request: httpx.Request) -> httpx.Response:
        route = request.url.path.rsplit("/", 1)[-1]
        if route == "info":
            return httpx.Response(200, json={"max_input_length": 640})
        inputs = json.loads(request.content)["input" if route == "embeddings" else "inputs"]
        if route == "tokenize":
            return httpx.Response(200, json=[[{"id": 1}] * 641 for _ in inputs])
        bodies.append((len(request.content), inputs))
        return httpx.Response(200, json=_embed_body([[0.5]] * len(inputs)))

    return handler


def _text_of_wire_bytes(unit: str, wire: int) -> str:
    """A text of *unit* and ``a`` that takes exactly *wire* bytes in a JSON body, with quotes."""
    count, pad = divmod(wire - 2, len(json.dumps(unit, ensure_ascii=False).encode()) - 2)
    return unit * count + "a" * pad


@pytest.mark.parametrize("unit", ['"', "\x01", "語"], ids=["quotes", "control", "cjk"])
@pytest.mark.parametrize("over", [0, 1], ids=["at-the-bound", "one-byte-over"])
def test_a_tei_input_is_cut_so_its_escaped_body_fits_the_payload_limit(unit, over) -> None:
    """The bound counts the escaped bytes of the body that goes out, not the text."""
    from lilbee.providers.truncation import cut_inputs_in_scope, truncation_scope

    bodies: list[tuple[int, list[str]]] = []
    client = _tei_embed_client(_wire_handler(bodies), cap=640)
    fits = _text_of_wire_bytes(unit, client._input_bytes_budget() - 1)
    with truncation_scope():
        client.embed([fits + "a" * over])
        assert cut_inputs_in_scope() == 1  # the server cuts the sent input by its tokens
    assert bodies == [(_BODY_BOUND - 1, [fits])]


@pytest.mark.parametrize("over", [0, 1], ids=["largest-that-fits", "one-byte-more"])
def test_tei_inputs_share_a_request_only_while_the_escaped_body_fits(over) -> None:
    """Two inputs of quotes fill the body to the bound; one byte more moves the second out."""
    bodies: list[tuple[int, list[str]]] = []
    client = _tei_embed_client(_wire_handler(bodies), cap=640)
    budget = client._input_bytes_budget()
    first = _text_of_wire_bytes('"', budget // 2 - 1)
    second = _text_of_wire_bytes('"', budget - budget // 2 - 1) + "a" * over
    assert len(client.embed([first, second])) == 2
    sent = [inputs for _, inputs in bodies]
    assert sent == ([[first], [second]] if over else [[first, second]])
    assert max(size for size, _ in bodies) <= _BODY_BOUND - 1


def _embed_in_batches(texts: list[str]) -> list[tuple[int, list[str]]]:
    """Embed *texts* through a TEI client; return the body size and inputs of each request."""
    bodies: list[tuple[int, list[str]]] = []
    assert len(_tei_embed_client(_wire_handler(bodies), cap=640).embed(texts)) == len(texts)
    return bodies


def test_a_body_over_two_million_bytes_is_split_in_two_requests() -> None:
    """Two inputs of 998,000 bytes make a body of about 1,996,100: past 1,995,904, so split."""
    first, second = _text_of_wire_bytes("a", 998_000), _text_of_wire_bytes("b", 998_000)
    bodies = _embed_in_batches([first, second])
    assert [inputs for _, inputs in bodies] == [[first], [second]]
    assert all(size <= 1_995_904 for size, _ in bodies)


def test_a_body_just_under_the_bound_goes_in_one_request() -> None:
    """Two inputs of 997,000 bytes make a body of about 1,994,100: inside 1,995,904, so one."""
    first, second = _text_of_wire_bytes("a", 997_000), _text_of_wire_bytes("b", 997_000)
    bodies = _embed_in_batches([first, second])
    assert [inputs for _, inputs in bodies] == [[first, second]]
    assert 1_990_000 < bodies[0][0] <= 1_995_904


def test_inputs_of_about_half_the_budget_make_a_batch_each() -> None:
    """Each input of 1,000,000 bytes is past half the budget, so no two share a request."""
    texts = [_text_of_wire_bytes(letter, 1_000_000) for letter in "abc"]
    bodies = _embed_in_batches(texts)
    assert [inputs for _, inputs in bodies] == [[texts[0]], [texts[1]], [texts[2]]]
    assert all(1_000_000 < size <= 1_995_904 for size, _ in bodies)


def test_the_byte_count_starts_again_after_each_batch() -> None:
    """Four inputs of 900,000 bytes pair up; a count kept past a batch splits the last two."""
    texts = [_text_of_wire_bytes(letter, 900_000) for letter in "abcd"]
    bodies = _embed_in_batches(texts)
    assert [inputs for _, inputs in bodies] == [texts[:2], texts[2:]]
    assert all(1_800_000 < size <= 1_995_904 for size, _ in bodies)


def test_a_full_batch_does_not_count_against_the_next_one() -> None:
    """A batch of 1,990,000 bytes is full; the two inputs of 100,000 after it share a request."""
    big, small_a, small_b = (
        _text_of_wire_bytes("a", 1_990_000),
        _text_of_wire_bytes("b", 100_000),
        _text_of_wire_bytes("c", 100_000),
    )
    bodies = _embed_in_batches([big, small_a, small_b])
    assert [inputs for _, inputs in bodies] == [[big], [small_a, small_b]]


def _tei_full_chunks_handler(requests: Counter[str], embedded: list[str], failure=None):
    """A TEI router: each chunk of about 2048 characters is 500 tokens, within the cap of 640."""

    def handler(request: httpx.Request) -> httpx.Response:
        route = request.url.path.rsplit("/", 1)[-1]
        requests[route] += 1
        if route == "info":
            return httpx.Response(200, json={"max_input_length": 640})
        body = json.loads(request.content)
        if route == "tokenize":
            if failure is not None:
                raise failure
            return httpx.Response(200, json=[[{"id": 1}] * 500 for _ in body["inputs"]])
        embedded.extend(body["input"])
        return httpx.Response(200, json=_embed_body([[0.5]] * len(body["input"])))

    return handler


def _hundred_full_chunks() -> list[str]:
    return [f"chunk {i} " + "word " * 408 for i in range(100)]


def test_an_embed_of_a_hundred_full_chunks_counts_them_in_two_requests() -> None:
    requests: Counter[str] = Counter()
    embedded: list[str] = []
    chunks = _hundred_full_chunks()
    assert all(2040 <= len(chunk) <= 2060 for chunk in chunks)
    _tei_embed_client(_tei_full_chunks_handler(requests, embedded), cap=640).embed(chunks)
    assert embedded == chunks
    assert requests["tokenize"] == 2  # 100 inputs, 64 to a request, none asked for again
    assert requests["info"] == 1


def test_identical_wide_inputs_are_counted_once_and_each_one_is_tallied(caplog) -> None:
    from lilbee.providers.truncation import cut_inputs_in_scope, truncation_scope

    # Both texts are past the estimate and within the cap of 10. The server's limit is 6.
    past_limit, within_limit = "long " * 8, "wide " * 8
    tokens = {past_limit: 8, within_limit: 5}
    texts = [past_limit, within_limit, past_limit, within_limit, past_limit]
    counted: list[list[str]] = []
    embedded: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        route = request.url.path.rsplit("/", 1)[-1]
        if route == "info":
            return httpx.Response(200, json={"max_input_length": 6})
        inputs = json.loads(request.content)["input" if route == "embeddings" else "inputs"]
        if route == "tokenize":
            counted.append(inputs)
            return httpx.Response(200, json=[[{"id": 1}] * tokens[text] for text in inputs])
        embedded.extend(inputs)
        return httpx.Response(200, json=_embed_body([[0.5]] * len(inputs)))

    with caplog.at_level("WARNING"), truncation_scope():
        vectors = _tei_embed_client(handler, cap=10).embed(texts)
        assert cut_inputs_in_scope() == 3
    assert len(vectors) == 5
    assert counted == [[past_limit, within_limit]]
    assert embedded == texts
    [record] = caplog.records
    assert "3 of 5 embed inputs" in record.getMessage()
    assert "6-token limit" in record.getMessage()


@pytest.mark.parametrize(
    "failure",
    [
        httpx.ConnectError("refused"),
        httpx.ReadTimeout("timed out"),
        None,
    ],
    ids=["refused", "timeout", "server-error"],
)
def test_a_failed_count_request_sends_the_wide_inputs_whole(failure, caplog) -> None:
    from lilbee.providers.truncation import cut_inputs_in_scope, truncation_scope

    requests: Counter[str] = Counter()
    embedded: list[str] = []
    inner = _tei_full_chunks_handler(requests, embedded, failure or httpx.ReadError("x"))

    def handler(request: httpx.Request) -> httpx.Response:
        if failure is None and request.url.path.endswith("/tokenize"):
            return httpx.Response(500, json={"error": "boom"})
        return inner(request)

    chunks = _hundred_full_chunks()[:3]
    with truncation_scope():
        vectors = _tei_embed_client(handler, cap=640).embed(chunks)
        cut = cut_inputs_in_scope()
    assert len(vectors) == 3
    assert embedded == chunks  # the server cuts an input past its limit by its own tokens
    assert cut == 0  # the paused check counts nothing
    assert requests["tokenize"] <= 1  # one failed request; the cool-down skips the later ones


def test_a_count_answer_of_the_wrong_length_sends_the_wide_inputs_whole(caplog) -> None:
    from lilbee.providers.truncation import cut_inputs_in_scope, truncation_scope

    requests: Counter[str] = Counter()
    embedded: list[str] = []
    inner = _tei_full_chunks_handler(requests, embedded)

    def handler(request: httpx.Request) -> httpx.Response:
        answer = inner(request)
        if request.url.path.endswith("/tokenize"):
            return httpx.Response(200, json=answer.json()[:1])
        return answer

    chunks = _hundred_full_chunks()[:3]
    client = _tei_embed_client(handler, cap=640)
    with caplog.at_level("WARNING"), truncation_scope():
        assert len(client.embed(chunks)) == 3
        assert len(client.embed(chunks)) == 3  # in the pause: no second count request
        assert cut_inputs_in_scope() == 0  # the paused check counts nothing
    assert embedded == chunks * 2
    assert requests["tokenize"] == 1
    skipped = [r.getMessage() for r in caplog.records if "check skipped" in r.getMessage()]
    assert len(skipped) == 1
    assert "the router's /tokenize route gave an unexpected answer" in skipped[0]
    assert "1 token lists for 3 inputs" in skipped[0]


class _CountRouter:
    """A TEI router that counts a word a token and records the requests of each route.

    ``wide`` holds the inputs of each count request sent before the first embed;
    ``later`` holds those of the count requests after it, and ``timeouts`` the read
    timeout of every count request. ``fail_at`` makes that count request, by its place
    from one, answer 500.
    """

    def __init__(self, limit: int = 100, fail_at: int | None = None) -> None:
        self.limit = limit
        self.fail_at = fail_at
        self.wide: list[list[str]] = []
        self.timeouts: list[float | None] = []
        self.later: list[list[str]] = []
        self.embedded: list[list[str]] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        route = request.url.path.rsplit("/", 1)[-1]
        if route == "info":
            return httpx.Response(200, json={"max_input_length": self.limit})
        body = json.loads(request.content)
        if route == "tok":
            return httpx.Response(200, json={"tokens": list(range(len(body["content"].split())))})
        if route == "tokenize":
            inputs = body["inputs"]
            self.timeouts.append(request.extensions["timeout"]["read"])
            if self.embedded:
                self.later.append(inputs)
            else:
                self.wide.append(inputs)
            if len(self.wide) + len(self.later) == self.fail_at:
                return httpx.Response(500, json={"error": "boom"})
            return httpx.Response(200, json=[[{"id": 1}] * len(text.split()) for text in inputs])
        self.embedded.append(body["input"])
        return httpx.Response(200, json=_embed_body([[0.5]] * len(body["input"])))


def _count_client(router: _CountRouter, cap: int = 10, **changes) -> LlamaServerClient:
    """A TEI embed client whose own timeout is 60 seconds, with *changes* to its profile."""
    http = httpx.Client(transport=httpx.MockTransport(router), base_url="http://cpu0", timeout=60.0)
    profile = dataclasses.replace(TEI.request_profile(WorkerRole.EMBED), **changes)
    return LlamaServerClient("http://cpu0", "m", http=http, token_cap=cap, profile=profile)


def _wide_texts(count: int) -> list[str]:
    """Distinct texts of 8 words: an estimate of 13 tokens, past the cap of 10."""
    return [f"t{i} " + "word " * 7 for i in range(count)]


def test_the_check_after_the_embed_sends_at_most_the_batch_limit_in_one_request() -> None:
    router = _CountRouter()
    texts = _wide_texts(5)
    _count_client(router, batch_limit=2).embed(texts)
    assert router.wide == []
    assert router.later == [texts[0:2], texts[2:4], texts[4:5]]


def test_the_check_after_the_embed_with_no_batch_limit_sends_64_inputs_in_one_request() -> None:
    router = _CountRouter()
    texts = _wide_texts(65)
    _count_client(router, batch_limit=None).embed(texts)
    assert router.later == [texts[:64], texts[64:]]


@pytest.mark.parametrize("count", [64, 65], ids=["at-the-limit", "one-past"])
def test_no_tei_request_holds_more_inputs_than_the_launch_argv_allows(count) -> None:
    """The client splits at the same figure the launch argv gives --max-client-batch-size."""
    router = _CountRouter()
    texts = _wide_texts(count)
    _count_client(router, cap=640).embed(texts)
    sizes = [len(batch) for batch in router.embedded + router.later]
    assert max(sizes) <= TEI.request_profile(WorkerRole.EMBED).batch_limit == 64
    assert sum(len(batch) for batch in router.embedded) == count


def test_the_check_after_the_embed_asks_for_an_answer_within_five_seconds() -> None:
    router = _CountRouter()
    _count_client(router).embed(_wide_texts(1))
    assert router.timeouts == [5.0]


def test_an_input_the_count_finds_at_exactly_the_cap_is_sent_whole_and_not_cut() -> None:
    from lilbee.providers.truncation import cut_inputs_in_scope, truncation_scope

    router = _CountRouter()
    text = "word " * 10  # 50 characters: an estimate of 17 tokens, and 10 tokens counted
    with truncation_scope():
        _count_client(router).embed([text])
        assert cut_inputs_in_scope() == 0
    assert router.embedded == [[text]]


def test_inputs_past_the_estimate_are_packed_at_the_cap() -> None:
    """Each input is 5 tokens with an estimate of 14: each one takes the budget of 10."""
    router = _CountRouter()
    texts = ["abcdefg " * 5, "hijklmn " * 5]
    _count_client(router, request_tokens=None).embed(texts)
    assert router.embedded == [[texts[0]], [texts[1]]]


def test_three_inputs_past_the_cap_fill_a_request_budget_of_three_caps() -> None:
    """Each input counts as the cap of 10, not its estimate of 14, so 3 fit a budget of 30."""
    router = _CountRouter()
    texts = ["abcdefg " * 5, "hijklmn " * 5, "opqrstu " * 5]
    _count_client(router, request_tokens=30).embed(texts)
    assert router.embedded == [texts]


def test_only_an_input_past_the_server_limit_is_counted_as_cut() -> None:
    from lilbee.providers.truncation import cut_inputs_in_scope, truncation_scope

    router = _CountRouter(limit=6)
    at_limit, past_limit, short = "words " * 6, "words " * 7, "a b"  # estimates of 12, 14, 1
    with truncation_scope():
        _count_client(router).embed([at_limit, past_limit, short])
        assert cut_inputs_in_scope() == 1
    assert router.wide == []
    assert router.later == [[at_limit, past_limit, short]]


def test_a_tokenize_route_keeps_an_input_its_tokenizer_counts_within_the_cap() -> None:
    """8 words are 8 tokens to the tokenizer, within the cap of 10, though the estimate is 13."""
    router = _CountRouter()
    texts = _wide_texts(2)
    _count_client(router, tokenize_path="/tok", input_count_path=None, input_limit_path=None).embed(
        texts
    )
    assert router.embedded == [texts]


def test_a_profile_cannot_have_both_a_tokenize_route_and_an_input_limit_route() -> None:
    """With both, one cut input counts twice: the client cuts it, then the check counts it cut.

    The client cuts to the cap by its own tokenizer; the check then counts the cut text past a
    server limit below the cap. The profile refuses the pair, so the second count cannot happen.
    """
    with pytest.raises(ValueError, match="tokenize_path"):
        dataclasses.replace(TEI.request_profile(WorkerRole.EMBED), tokenize_path="/tok")


def test_an_input_with_an_estimate_of_exactly_the_cap_is_not_cut() -> None:
    """On an engine with no input limit route, an estimate at the cap is no cut."""
    from lilbee.providers.truncation import cut_inputs_in_scope, truncation_scope

    router = _CountRouter()
    text = "abcdefghi " * 3  # 30 characters: an estimate of 10 tokens
    with truncation_scope():
        _count_client(router, input_limit_path=None).embed([text])
        assert cut_inputs_in_scope() == 0
    assert router.embedded == [[text]]


def test_a_failed_part_of_the_check_keeps_the_tally_of_the_parts_before_it() -> None:
    from lilbee.providers.truncation import cut_inputs_in_scope, truncation_scope

    router = _CountRouter(limit=4, fail_at=2)
    first, second = "abcdefg " * 5, "hijklmn " * 5  # 5 tokens each, estimates of 14
    with truncation_scope():
        _count_client(router, batch_limit=1).embed([first, second])
        assert cut_inputs_in_scope() == 1
    assert router.embedded == [[first], [second]]
    assert router.later == [[first], [second]]


def test_a_cut_by_the_estimate_outside_a_run_warns_with_the_size_and_the_cap(caplog) -> None:
    """Twelve words in 60 characters: an estimate of 20, on an engine with no limit route."""
    router = _CountRouter()
    with caplog.at_level("WARNING"):
        _count_client(router, input_count_path=None, input_limit_path=None).embed(["word " * 12])
    messages = [r.getMessage() for r in caplog.records]
    assert messages == ["Truncating oversize embed input: ~20 tokens > cap 10"]


def test_a_server_cut_outside_a_run_warns_with_the_count_and_the_limit(caplog) -> None:
    """Twelve words: 12 tokens counted, past the server's limit of 10."""
    router = _CountRouter(limit=10)
    with caplog.at_level("WARNING"):
        _count_client(router).embed(["word " * 12])
    [record] = caplog.records
    assert record.getMessage().startswith("1 of 1 embed inputs are past the embedder's 10-token")
    assert router.embedded == [["word " * 12]]


def test_a_chunk_of_the_chunkers_estimate_with_its_prefix_is_whole_up_to_a_size() -> None:
    """No-route engine: cap = chunk_size + headroom (640); a full chunk is 1536 characters."""
    from lilbee.providers.engine_params import INPUT_HEADROOM_TOKENS

    cap = 512 + INPUT_HEADROOM_TOKENS
    chunk = "x" * (512 * 3)  # exactly the chunker's estimate of 512 tokens
    embedded: list[list[str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        embedded.append(json.loads(request.content)["input"])
        return httpx.Response(200, json=_embed_body([[0.5]]))

    client = _no_route_client(handler, cap=cap)
    title_and_sentence = "T" * (INPUT_HEADROOM_TOKENS * 3)  # 384 characters: the headroom
    client.embed([title_and_sentence + chunk])
    assert embedded[-1] == [title_and_sentence + chunk]
    client.embed([title_and_sentence + "S" + chunk])  # one character past the headroom
    assert embedded[-1] == [(title_and_sentence + "S" + chunk)[: cap * 3]]


def test_an_engine_with_no_count_route_never_cuts_a_chunk_its_estimate_sized() -> None:
    from lilbee.providers.truncation import cut_inputs_in_scope, truncation_scope

    embedded: list[list[str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/embeddings"
        embedded.append(json.loads(request.content)["input"])
        return httpx.Response(200, json=_embed_body([[0.5]]))

    chunk = "x" * 30  # an estimate of 10 tokens, the chunker's count for an engine with no route
    with truncation_scope():
        _no_route_client(handler, cap=10).embed([chunk])
        assert cut_inputs_in_scope() == 0
    assert embedded == [[chunk]]


def test_embed_keeps_input_within_cap_unchanged() -> None:
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/tokenize"):
            return httpx.Response(200, json={"tokens": [1, 2]})  # 2 <= cap 3
        if request.url.path.endswith("/detokenize"):
            raise AssertionError("must not detokenize an input within the cap")
        seen["embedded"] = json.loads(request.content)["input"]
        return httpx.Response(200, json=_embed_body([[0.5]]))

    assert _as_lists(_capped_client(handler, cap=3).embed(["short"])) == [[0.5]]
    assert seen["embedded"] == ["short"]  # original text passed through


def test_embed_tokenize_request_matches_in_process_flags() -> None:
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/tokenize"):
            seen.update(json.loads(request.content))
            return httpx.Response(200, json={"tokens": [1]})
        return httpx.Response(200, json=_embed_body([[0.1]]))

    # A long input whose char estimate exceeds the cap forces the /tokenize probe.
    _capped_client(handler, cap=2).embed(["x" * 30])
    assert seen["add_special"] is True
    assert seen["parse_special"] is False


def test_embed_estimates_tokens_without_per_input_tokenize() -> None:
    # Bulk ingest must not pay a /tokenize round-trip per chunk: a normal-sized
    # input's token count is estimated from its char length, so /tokenize is
    # never hit and every input embeds in one pass.
    sent: list[list[str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith(("/tokenize", "/detokenize")):
            raise AssertionError("normal-sized chunks must not hit the server tokenizer")
        inputs = json.loads(request.content)["input"]
        sent.append(list(inputs))
        return httpx.Response(200, json=_embed_body([[0.5] for _ in inputs]))

    chunks = ["a normal chunk of text"] * 5
    out = _capped_client(handler, cap=8192).embed(chunks)
    assert len(out) == 5
    assert [c for batch in sent for c in batch] == chunks  # order preserved


def test_rerank_scores_all_pairs_in_one_request() -> None:
    # Per-pair requests only add HTTP round trips: the server queues one task
    # per input, so the whole candidate pool goes out as a single POST.
    posts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        posts.append(request.url.path)
        documents = json.loads(request.content)["documents"]
        return httpx.Response(200, json=_rank_body([float(i) for i in range(len(documents))]))

    candidates = [f"candidate chunk {i} " + "text " * 20 for i in range(48)]
    scores = _pair_client(handler, cap=200).rerank("q", candidates)
    assert scores == [float(i) for i in range(48)]
    assert posts == ["/upstream/m/v1/rerank"]


def test_rerank_cuts_an_oversize_pair_to_the_cap_before_it_sends_it() -> None:
    sent: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.extend(json.loads(request.content)["documents"])
        return httpx.Response(200, json=_rank_body([0.875]))

    assert _pair_client(handler, cap=6).rerank("q", ["candidate"]) == [0.875]
    assert sent == ["ca"]


def test_embed_surfaces_server_error_body() -> None:
    # raise_for_status drops the body, so a 500 used to surface as a bare
    # "Internal Server Error" with no cause. We must include the server's message.
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="input is too large to process. increase the n_batch")

    with pytest.raises(ProviderError, match="too large to process"):
        _client(handler).embed(["a"])


def test_raise_for_status_tags_context_overflow_400() -> None:
    # llama-server reports an oversize prompt as a 400 carrying the
    # exceed_context_size_error type. It must surface as CONTEXT_OVERFLOW with a
    # user-facing message, not a generic internal error.
    from lilbee.providers.base import ProviderErrorKind

    resp = httpx.Response(400, text='{"error":{"type":"exceed_context_size_error"}}')
    with pytest.raises(ProviderError) as excinfo:
        _raise_for_status(resp)
    assert excinfo.value.kind is ProviderErrorKind.CONTEXT_OVERFLOW
    assert "context window" in str(excinfo.value).lower()


# The 400 body mistral.rs 0.9.5 returned for a prompt past its window, as recorded.
_MISTRALRS_OVERFLOW_BODY = (
    '{"error":{"message":"Prompt sequence length is greater than 40960, '
    'perhaps consider using `truncate_sequence`?",'
    '"type":"invalid_request_error","param":null,"code":null}}'
)


def test_raise_for_status_tags_recorded_prompt_length_400_as_overflow() -> None:
    from lilbee.providers.base import ProviderErrorKind

    with pytest.raises(ProviderError, match="context window") as excinfo:
        _raise_for_status(httpx.Response(400, text=_MISTRALRS_OVERFLOW_BODY), MISTRAL)
    assert excinfo.value.kind is ProviderErrorKind.CONTEXT_OVERFLOW


@pytest.mark.parametrize(
    ("status", "body", "kind"),
    [
        pytest.param(
            400,
            '{"error":{"code":400,"message":"request (9000 tokens) exceeds the available context '
            'size (4096 tokens), try increasing it","type":"exceed_context_size_error",'
            '"n_prompt_tokens":9000,"n_ctx":4096}}',
            "context_overflow",
            id="400-exceed-context-size",
        ),
        pytest.param(
            500,
            '{"error":{"code":500,"message":"input (136 tokens) is too large to process. '
            'increase the physical batch size","type":"server_error"}}',
            "context_overflow",
            id="500-too-large-to-process",
        ),
        pytest.param(502, "Bad Gateway", "server", id="502-gateway"),
        pytest.param(503, "Service Unavailable", "server", id="503-gateway"),
        pytest.param(504, "Gateway Timeout", "server", id="504-gateway"),
    ],
)
def test_an_engine_error_body_says_whether_a_retry_can_help(
    status: int, body: str, kind: str
) -> None:
    """An overflow repeats on every retry; a gateway error is transient and is retried."""
    from lilbee.providers.base import ProviderErrorKind

    with pytest.raises(ProviderError) as excinfo:
        _raise_for_status(httpx.Response(status, text=body))

    assert excinfo.value.kind is ProviderErrorKind(kind)
    assert excinfo.value.repeats_on_retry is (kind == "context_overflow")


@pytest.mark.parametrize(
    "body",
    [
        '{"error":{"message":"Unknown field `foo`","type":"invalid_request_error"}}',
        '{"error":{"message":"Sequence length must be positive","type":"invalid_request_error"}}',
        '{"error":{"message":"Prompt sequence length is invalid","type":"invalid_request_error"}}',
    ],
)
def test_raise_for_status_keeps_unrelated_400_a_bad_request(body: str) -> None:
    from lilbee.providers.base import ProviderErrorKind

    with pytest.raises(ProviderError) as excinfo:
        _raise_for_status(httpx.Response(400, text=body))
    assert excinfo.value.kind is not ProviderErrorKind.CONTEXT_OVERFLOW


def test_prompt_length_text_on_a_non_400_is_not_an_overflow() -> None:
    from lilbee.providers.base import ProviderErrorKind

    with pytest.raises(ProviderError) as excinfo:
        _raise_for_status(httpx.Response(500, text=_MISTRALRS_OVERFLOW_BODY))
    assert excinfo.value.kind is not ProviderErrorKind.CONTEXT_OVERFLOW


_PREMATURE_BODY = (
    '{"src":"llama-swap", "error": "unspecific error: upstream command exited prematurely"}'
)


def _premature_exit_response() -> httpx.Response:
    request = httpx.Request(
        "POST", "http://127.0.0.1:9100/v1/embeddings", json={"model": "embed-0"}
    )
    return httpx.Response(
        500,
        text=_PREMATURE_BODY,
        request=request,
    )


def test_raise_for_status_surfaces_upstream_tail_on_premature_exit(monkeypatch, caplog) -> None:
    # llama-swap masks the dead server's stderr behind "exited prematurely"; the
    # client fetches the upstream's captured output, logs it, AND surfaces it in
    # the raised error so the real exit reason reaches the caller.
    import lilbee.providers.fleet.client as client_mod

    seen: dict[str, str] = {}

    class _FakeStream:
        def __enter__(self) -> _FakeStream:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def iter_text(self):
            # llama-swap's shape: the whole ring replayed first, the fatal line
            # last in it, then the route stays open for live lines.
            yield "x" * 65536
            yield "x" * 30000 + "E srv start: couldn't bind HTTP server socket, port: 5801\n"
            for _ in range(6):
                yield "live chatter\n"
            raise AssertionError("must stop reading once the chunk cap is reached")

    def _fake_stream(method: str, url: str, timeout: float) -> _FakeStream:
        seen["url"] = url
        return _FakeStream()

    monkeypatch.setattr(client_mod.httpx, "stream", _fake_stream)
    with caplog.at_level("WARNING"), pytest.raises(ProviderError) as excinfo:
        _raise_for_status(_premature_exit_response())
    assert seen["url"] == "http://127.0.0.1:9100/logs/stream/embed-0"
    # The captured server output goes to the log; the error stays one plain line.
    assert "couldn't bind HTTP server socket" in caplog.text
    assert (
        str(excinfo.value) == "The engine could not start the model: its port was taken (HTTP 500)."
    )


def test_the_log_warning_for_a_dead_engine_hides_credentials_in_its_output(
    monkeypatch, caplog
) -> None:
    import lilbee.providers.fleet.client as client_mod
    from lilbee.providers.fleet.client import _upstream_failure_tail

    output = (
        "srv load: fetching https://user:hunter2pass@models.example/m.gguf\n"
        "request header Authorization: Bearer abc123tokenvalue\n"
        "E srv start: couldn't bind HTTP server socket, port: 5801\n"
    )
    monkeypatch.setattr(client_mod, "_fetch_log_tail", lambda _url: output)
    with caplog.at_level("WARNING"):
        tail = _upstream_failure_tail(_premature_exit_response())
    assert "hunter2pass" not in caplog.text
    assert "abc123tokenvalue" not in caplog.text
    assert "couldn't bind HTTP server socket" in caplog.text
    assert "[redacted]" in caplog.text
    # The returned tail stays raw: death classification reads it.
    assert tail == output


def test_raise_for_status_bind_race_death_is_a_port_conflict(monkeypatch) -> None:
    # A member that died because it lost the pick-then-bind port race is not a
    # dead server: llama-swap re-spawns it on the next request and the port is
    # normally free again by then. The death classifies as PORT_CONFLICT, which
    # retry_on_gateway_error re-sends to re-drive the spawn, rather than
    # CONNECTION which writes the only replica off as unhealthy. Naming it
    # separately is what lets a port held for good reach a rebuild.
    import lilbee.providers.fleet.client as client_mod
    from lilbee.providers.base import ProviderErrorKind

    monkeypatch.setattr(
        client_mod,
        "_upstream_failure_tail",
        lambda resp: "E srv start: couldn't bind HTTP server socket, port: 58425",
    )
    with pytest.raises(ProviderError) as excinfo:
        _raise_for_status(_premature_exit_response())
    assert excinfo.value.kind is ProviderErrorKind.PORT_CONFLICT
    assert "couldn't bind" not in str(excinfo.value)


def test_raise_for_status_non_bind_death_stays_connection(monkeypatch) -> None:
    # An exit reason that is neither a bind race nor a memory shortfall (a missing
    # CUDA runtime, a corrupt model file) keeps the CONNECTION kind, so the
    # failover path still marks the replica unhealthy.
    import lilbee.providers.fleet.client as client_mod
    from lilbee.providers.base import ProviderErrorKind

    monkeypatch.setattr(
        client_mod,
        "_upstream_failure_tail",
        lambda resp: "error loading model: tensor 'blk.0.attn_q.weight' has invalid shape",
    )
    with pytest.raises(ProviderError) as excinfo:
        _raise_for_status(_premature_exit_response())
    assert excinfo.value.kind is ProviderErrorKind.CONNECTION


def test_raise_for_status_truncated_model_file_names_the_file_and_the_fix(monkeypatch) -> None:
    import lilbee.providers.fleet.client as client_mod
    from lilbee.providers.base import ProviderErrorKind

    monkeypatch.setattr(
        client_mod,
        "_upstream_failure_tail",
        lambda resp: (
            "llama_model_load: error loading model: tensor 'blk.3.ffn_up.weight' data is not "
            "within the file bounds, model is corrupted or incomplete"
        ),
    )
    with pytest.raises(ProviderError) as excinfo:
        _raise_for_status(_premature_exit_response())
    assert excinfo.value.kind is ProviderErrorKind.MODEL_FILE_BROKEN
    assert "incomplete or damaged" in str(excinfo.value)
    assert "lilbee model rm'" in str(excinfo.value)


def test_broken_model_file_message_names_the_model() -> None:
    from lilbee.providers.base import ProviderErrorKind
    from lilbee.providers.fleet.client import _upstream_death_message

    text = _upstream_death_message(ProviderErrorKind.MODEL_FILE_BROKEN, 500, "o/r/m.gguf", None)
    assert "o/r/m.gguf" in text
    assert "lilbee model rm o/r/m.gguf" in text
    assert "lilbee model pull o/r/m.gguf" in text


def test_broken_file_marker_wins_over_a_memory_marker() -> None:
    from lilbee.providers.base import ProviderErrorKind
    from lilbee.providers.fleet.client import classify_upstream_death

    tail = "failed to allocate buffer\ntensor 'x' data is not within the file bounds"
    assert classify_upstream_death(tail) is ProviderErrorKind.MODEL_FILE_BROKEN


_LOAD_FAILURE_TAIL = "\n".join(
    [f"llama_model_loader: - kv {i:3d}: general.key{i} str = v{i}" for i in range(11)]
    + ["llama_model_load: error loading model: unknown model architecture: 'gemma4-assistant'"]
)


def test_raise_for_status_unsupported_architecture_says_so_and_the_log_keeps_the_dump(
    monkeypatch, caplog
) -> None:
    # The death shows the model and the architecture, and none of the engine's own
    # text or a status; the full output goes to the log.
    import lilbee.providers.fleet.client as client_mod
    from lilbee.providers.base import ProviderErrorKind

    class _Stream:
        def __enter__(self) -> _Stream:
            return self

        def __exit__(self, *exc: object) -> None:
            return None

        def iter_text(self):
            yield _LOAD_FAILURE_TAIL

    monkeypatch.setattr(client_mod.httpx, "stream", lambda method, url, timeout: _Stream())
    with caplog.at_level("WARNING"), pytest.raises(ProviderError) as excinfo:
        _raise_for_status(_premature_exit_response())
    assert str(excinfo.value) == (
        "The engine cannot load the model: it uses the architecture 'gemma4-assistant', "
        "which this lilbee build does not support. Choose another model or update lilbee."
    )
    assert excinfo.value.kind is ProviderErrorKind.UNSUPPORTED_ARCHITECTURE
    assert "llama_model_loader" in caplog.text
    assert "unknown model architecture" in caplog.text


def test_an_unsupported_architecture_message_names_the_model_and_the_architecture() -> None:
    from pathlib import Path

    from lilbee.providers.base import ProviderErrorKind
    from lilbee.providers.fleet.client import _upstream_death_message

    text = _upstream_death_message(
        ProviderErrorKind.UNSUPPORTED_ARCHITECTURE,
        500,
        "o/r/m.gguf",
        Path("/data/logs/engine.log"),
        _LOAD_FAILURE_TAIL,
    )
    assert text == (
        "The engine cannot load o/r/m.gguf: it uses the architecture 'gemma4-assistant', "
        "which this lilbee build does not support. Choose another model or update lilbee."
    )
    assert "HTTP" not in text
    assert "engine.log" not in text


def test_an_unsupported_architecture_kind_without_the_line_keeps_the_generic_message() -> None:
    from lilbee.providers.base import ProviderErrorKind
    from lilbee.providers.fleet.client import _upstream_death_message

    text = _upstream_death_message(ProviderErrorKind.UNSUPPORTED_ARCHITECTURE, 500, None, None, "")
    assert text == "The engine for the model stopped before it could answer (HTTP 500)."


def test_classify_unsupported_architecture_line() -> None:
    from lilbee.providers.base import ProviderErrorKind
    from lilbee.providers.fleet.client import classify_upstream_death, unsupported_architecture

    assert classify_upstream_death(_LOAD_FAILURE_TAIL) is ProviderErrorKind.UNSUPPORTED_ARCHITECTURE
    assert unsupported_architecture(_LOAD_FAILURE_TAIL) == "gemma4-assistant"


@pytest.mark.parametrize("architecture", ["Qwen35MoE", "mamba2-hybrid.v3", "x_y-9"])
def test_the_architecture_name_keeps_its_case_and_its_punctuation(architecture: str) -> None:
    from lilbee.providers.fleet.client import unsupported_architecture

    tail = f"error loading model: unknown model architecture: '{architecture}'"
    assert unsupported_architecture(tail) == architecture


def test_an_architecture_line_in_a_warning_is_not_a_death_cause() -> None:
    from lilbee.providers.fleet.client import classify_upstream_death, unsupported_architecture

    tail = "WARNING: unknown model architecture: 'fakearch', trying a fallback"
    assert unsupported_architecture(tail) is None
    assert classify_upstream_death(tail) is None


def test_a_warning_line_before_the_death_line_does_not_hide_the_cause() -> None:
    from lilbee.providers.base import ProviderErrorKind
    from lilbee.providers.fleet.client import classify_upstream_death, unsupported_architecture

    tail = (
        "warning: unknown model architecture: 'fallback-arch', trying a fallback\n"
        "llama_model_load: error loading model: unknown model architecture: 'gemma4-assistant'"
    )
    assert unsupported_architecture(tail) == "gemma4-assistant"
    assert classify_upstream_death(tail) is ProviderErrorKind.UNSUPPORTED_ARCHITECTURE


@pytest.mark.parametrize("quoted", ["/home/u/models/x.gguf", "two words", "a/b c", ""])
def test_a_quoted_name_outside_the_name_characters_gives_the_generic_answer(quoted: str) -> None:
    from lilbee.providers.fleet.client import classify_upstream_death, unsupported_architecture

    tail = f"error loading model: unknown model architecture: '{quoted}'"
    assert unsupported_architecture(tail) is None
    assert classify_upstream_death(tail) is None


def test_the_architecture_line_matches_in_any_letter_case() -> None:
    from lilbee.providers.fleet.client import unsupported_architecture

    assert unsupported_architecture("Unknown Model Architecture: 'Fake-Arch'") == "Fake-Arch"


def test_a_tail_without_the_architecture_line_has_no_architecture() -> None:
    from lilbee.providers.fleet.client import unsupported_architecture

    assert unsupported_architecture("llama_model_load: error loading model: bad") is None


def test_the_architecture_marker_wins_over_a_memory_marker() -> None:
    from lilbee.providers.base import ProviderErrorKind
    from lilbee.providers.fleet.client import classify_upstream_death

    tail = "failed to allocate buffer\nunknown model architecture: 'fakearch'"
    assert classify_upstream_death(tail) is ProviderErrorKind.UNSUPPORTED_ARCHITECTURE


def test_the_broken_file_marker_wins_over_the_architecture_marker() -> None:
    from lilbee.providers.base import ProviderErrorKind
    from lilbee.providers.fleet.client import classify_upstream_death

    tail = "unknown model architecture: 'fakearch'\ntensor 'x' data is not within the file bounds"
    assert classify_upstream_death(tail) is ProviderErrorKind.MODEL_FILE_BROKEN


def test_raise_for_status_out_of_memory_death_says_so_in_one_line(monkeypatch) -> None:
    import lilbee.providers.fleet.client as client_mod
    from lilbee.providers.base import ProviderErrorKind

    monkeypatch.setattr(
        client_mod, "_upstream_failure_tail", lambda resp: "cudaMalloc failed: out of memory"
    )
    with pytest.raises(ProviderError) as excinfo:
        _raise_for_status(_premature_exit_response())
    assert excinfo.value.kind is ProviderErrorKind.CAPACITY
    assert str(excinfo.value) == "The engine ran out of memory while loading the model (HTTP 500)."


def test_a_death_from_a_missing_engine_program_says_how_to_install_it(monkeypatch) -> None:
    import lilbee.providers.fleet.client as client_mod
    from lilbee.providers.base import ProviderErrorKind
    from lilbee.providers.fleet.engine_install import engine_install_hint

    monkeypatch.setattr(
        client_mod,
        "_upstream_failure_tail",
        lambda resp: "sh: 1: /opt/engine/llama-server: not found",
    )
    with pytest.raises(ProviderError) as excinfo:
        _raise_for_status(_premature_exit_response())
    assert excinfo.value.kind is ProviderErrorKind.ENGINE_MISSING
    assert str(excinfo.value) == (
        f"The engine program for the model is missing. {engine_install_hint()}"
    )


@pytest.mark.parametrize(
    "reason",
    [
        "fork/exec /opt/engine/llama-server: no such file or directory",
        'exec: "llama-server": executable file not found in $PATH',
    ],
)
def test_a_launch_that_finds_no_engine_program_is_a_missing_engine(reason: str) -> None:
    # llama-swap cannot start the command and returns Go's exec error in its body;
    # no engine ran, so there is no "exited prematurely" and no log to read.
    from lilbee.providers.base import ProviderErrorKind
    from lilbee.providers.fleet.engine_install import engine_install_hint

    body = json.dumps({"error": f"unable to start process: start() failed for command: {reason}"})
    with pytest.raises(ProviderError) as excinfo:
        _raise_for_status(httpx.Response(502, text=body))
    assert excinfo.value.kind is ProviderErrorKind.ENGINE_MISSING
    assert str(excinfo.value) == (
        f"The engine program for the model is missing. {engine_install_hint()}"
    )


def test_raise_for_status_premature_exit_survives_log_fetch_failure(monkeypatch) -> None:
    # A dead log stream must not mask the original ProviderError.
    import lilbee.providers.fleet.client as client_mod

    def _refuse(method: str, url: str, timeout: float) -> object:
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(client_mod.httpx, "stream", _refuse)
    with pytest.raises(ProviderError) as excinfo:
        _raise_for_status(_premature_exit_response())
    # An unreadable tail changes nothing; the plain error still propagates.
    assert (
        str(excinfo.value) == "The engine for the model stopped before it could answer (HTTP 500)."
    )


def test_a_clients_death_error_names_its_model_and_engine_log(monkeypatch, tmp_path) -> None:
    """The client, not each caller, puts the model ref and its engine log in the plain line."""
    import lilbee.providers.fleet.client as client_mod

    monkeypatch.setattr(client_mod, "_upstream_failure_tail", lambda resp: "")
    log = tmp_path / "engine-chat-0.log"
    log.write_text("engine output\n", encoding="utf-8")
    client = LlamaServerClient(
        "http://x",
        "chat-0",
        model_ref="acme/m-GGUF/m.gguf",
        engine_log=log,
        profile=LLAMA.request_profile(WorkerRole.CHAT),
    )
    with pytest.raises(ProviderError) as excinfo:
        client._raise_for_status(_premature_exit_response())
    assert str(excinfo.value) == (
        "The engine for acme/m-GGUF/m.gguf stopped before it could answer (HTTP 500). "
        f"The full engine output is in {log}."
    )


def test_a_death_with_no_engine_log_shows_what_the_engine_printed(monkeypatch, tmp_path) -> None:
    """A log that was never written is not named as the place to read; the output is shown."""
    import lilbee.providers.fleet.client as client_mod

    printed = "\n".join(f"line {n}" for n in range(1, 13))
    monkeypatch.setattr(client_mod, "_upstream_failure_tail", lambda resp: printed)
    log = tmp_path / "engine-chat-0.log"
    client = LlamaServerClient(
        "http://x",
        "chat-0",
        model_ref="acme/m-GGUF/m.gguf",
        engine_log=log,
        profile=LLAMA.request_profile(WorkerRole.CHAT),
    )
    with pytest.raises(ProviderError) as excinfo:
        client._raise_for_status(_premature_exit_response())
    assert str(excinfo.value) == (
        "The engine for acme/m-GGUF/m.gguf stopped before it could answer (HTTP 500). "
        f"The engine wrote no log to {log}. Its last output:\n"
        + "\n".join(f"line {n}" for n in range(5, 13))
    )


def test_a_death_with_no_engine_log_and_no_output_says_so(monkeypatch, tmp_path) -> None:
    import lilbee.providers.fleet.client as client_mod

    monkeypatch.setattr(client_mod, "_upstream_failure_tail", lambda resp: "")
    log = tmp_path / "engine-chat-0.log"
    client = LlamaServerClient(
        "http://x",
        "chat-0",
        model_ref="acme/m-GGUF/m.gguf",
        engine_log=log,
        profile=LLAMA.request_profile(WorkerRole.CHAT),
    )
    with pytest.raises(ProviderError) as excinfo:
        client._raise_for_status(_premature_exit_response())
    assert str(excinfo.value) == (
        "The engine for acme/m-GGUF/m.gguf stopped before it could answer (HTTP 500). "
        f"The engine wrote no log to {log} and printed no output."
    )


def test_a_death_with_an_empty_engine_log_shows_what_the_engine_printed(
    monkeypatch, tmp_path
) -> None:
    """A log that exists but holds no bytes is no better to read than a missing one."""
    import lilbee.providers.fleet.client as client_mod

    monkeypatch.setattr(client_mod, "_upstream_failure_tail", lambda resp: "ggml_vulkan: no device")
    log = tmp_path / "engine-chat-0.log"
    log.write_text("", encoding="utf-8")
    client = LlamaServerClient(
        "http://x",
        "chat-0",
        model_ref="acme/m-GGUF/m.gguf",
        engine_log=log,
        profile=LLAMA.request_profile(WorkerRole.CHAT),
    )
    with pytest.raises(ProviderError) as excinfo:
        client._raise_for_status(_premature_exit_response())
    assert str(excinfo.value) == (
        "The engine for acme/m-GGUF/m.gguf stopped before it could answer (HTTP 500). "
        f"The engine wrote no log to {log}. Its last output:\nggml_vulkan: no device"
    )


def test_a_death_with_an_unreadable_engine_log_path_does_not_raise_os_error(
    monkeypatch, tmp_path
) -> None:
    import lilbee.providers.fleet.client as client_mod

    monkeypatch.setattr(client_mod, "_upstream_failure_tail", lambda resp: "")
    log = tmp_path / "engine-chat-0.log"
    log.write_text("engine output\n", encoding="utf-8")
    real_stat = Path.stat

    def denied(self, *args, **kwargs):
        if self == log:
            raise PermissionError(13, "denied")
        return real_stat(self, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", denied)
    client = LlamaServerClient(
        "http://x",
        "chat-0",
        model_ref="acme/m-GGUF/m.gguf",
        engine_log=log,
        profile=LLAMA.request_profile(WorkerRole.CHAT),
    )
    with pytest.raises(ProviderError) as excinfo:
        client._raise_for_status(_premature_exit_response())
    assert str(excinfo.value).endswith(f"The engine wrote no log to {log} and printed no output.")


def test_a_death_with_no_engine_log_hides_credentials_in_the_output(monkeypatch, tmp_path) -> None:
    import lilbee.providers.fleet.client as client_mod

    printed = (
        "Authorization: Bearer hf_abcdefghijklmnop\n"
        "key AKIAABCDEFGHIJKLMNOP leaked\n"
        "HF_TOKEN=hf_zzzzzzzzzzzz\n"
        "ggml_vulkan: no device"
    )
    monkeypatch.setattr(client_mod, "_upstream_failure_tail", lambda resp: printed)
    log = tmp_path / "engine-chat-0.log"
    client = LlamaServerClient(
        "http://x",
        "chat-0",
        model_ref="acme/m-GGUF/m.gguf",
        engine_log=log,
        profile=LLAMA.request_profile(WorkerRole.CHAT),
    )
    with pytest.raises(ProviderError) as excinfo:
        client._raise_for_status(_premature_exit_response())
    assert str(excinfo.value).endswith(
        f"The engine wrote no log to {log}. Its last output:\n"
        "Authorization: [redacted]\n"
        "key [redacted] leaked\n"
        "[redacted]\n"
        "ggml_vulkan: no device"
    )


def _death_text_for(tail: str, tmp_path: Path) -> str:
    """The error text of a premature exit whose engine kept no log and printed *tail*."""
    import lilbee.providers.fleet.client as client_mod

    return client_mod._upstream_death_message(
        ProviderErrorKind.CONNECTION, 500, "acme/m-GGUF/m.gguf", tmp_path / "none.log", tail
    )


@pytest.mark.parametrize(
    "line",
    [
        "tokens: 512",
        "n_tokens = 12",
        "max_tokens: 4096",
        "llm_load_vocab: tokenizer: llama",
        "sampler token = 5",
        "secret_sauce: on",
        "Basic setup done",
    ],
)
def test_an_engine_line_that_is_not_a_credential_is_shown_whole(line: str, tmp_path) -> None:
    text = _death_text_for(f"{line}\nggml_vulkan: no device", tmp_path)
    assert text.endswith(f"Its last output:\n{line}\nggml_vulkan: no device")


@pytest.mark.parametrize("name", ["token", "password", "api_key"])
def test_a_secret_name_at_a_line_end_does_not_hide_the_next_line(name: str, tmp_path) -> None:
    text = _death_text_for(f"loading {name}:\ntokenizer failed", tmp_path)
    assert text.endswith(f"Its last output:\nloading {name}:\ntokenizer failed")


@pytest.mark.parametrize(
    ("secret_line", "shown"),
    [
        ('{"api_key": "sk-abcdefghijklmnopqrstuv"}', "{[redacted]}"),
        ('{"access_token": "abc123"}', "{[redacted]}"),
        ("key sk-abcdefghijklmnopqrstuv end", "key [redacted] end"),
        ("key ghp_abcdefghijklmnopqrstuvwx end", "key [redacted] end"),
        ("key hf_abcdefghijkl end", "key [redacted] end"),
        ("Authorization: Basic dXNlcjpwYXNzd29yZA==", "Authorization: [redacted]"),
        ("fetch https://user:pw@host/x", "fetch https://[redacted]@host/x"),
        ("jwt eyJhbGciOi.eyJzdWIiOi.c2lnbmF0dXJl end", "jwt [redacted] end"),
        ("Authorization: Bearer", "Authorization: Bearer"),
        ("token: abcdefghijklmnopqrstuv", "[redacted]"),
        ("password=hunter2", "[redacted]"),
    ],
)
def test_a_credential_in_the_engine_output_is_hidden(
    secret_line: str, shown: str, tmp_path
) -> None:
    text = _death_text_for(secret_line, tmp_path)
    assert text.endswith(f"Its last output:\n{shown}")


def test_a_whitespace_only_engine_output_counts_as_no_output(tmp_path) -> None:
    text = _death_text_for("\n  \n\t\n", tmp_path)
    assert text.endswith(f"wrote no log to {tmp_path / 'none.log'} and printed no output.")


def test_the_architecture_and_library_a_death_names_are_redacted(tmp_path) -> None:
    import lilbee.providers.fleet.client as client_mod

    arch = client_mod._upstream_death_message(
        ProviderErrorKind.UNSUPPORTED_ARCHITECTURE,
        500,
        "acme/m-GGUF/m.gguf",
        None,
        "unknown model architecture: 'sk-abcdefghijklmnopqrstuv'",
    )
    assert "sk-abcdefghijklmnopqrstuv" not in arch
    assert "the architecture '[redacted]'" in arch
    lib = client_mod._upstream_death_message(
        ProviderErrorKind.MISSING_LIBRARY,
        500,
        "acme/m-GGUF/m.gguf",
        None,
        "error while loading shared libraries: hf_abcdefghijkl: cannot open shared object file",
    )
    assert lib == "The engine needs the library [redacted]."


def test_a_one_byte_engine_log_counts_as_a_log(monkeypatch, tmp_path) -> None:
    import lilbee.providers.fleet.client as client_mod

    monkeypatch.setattr(client_mod, "_upstream_failure_tail", lambda resp: "")
    log = tmp_path / "engine-chat-0.log"
    log.write_text("x", encoding="utf-8")
    client = LlamaServerClient(
        "http://x",
        "chat-0",
        model_ref="acme/m-GGUF/m.gguf",
        engine_log=log,
        profile=LLAMA.request_profile(WorkerRole.CHAT),
    )
    with pytest.raises(ProviderError) as excinfo:
        client._raise_for_status(_premature_exit_response())
    assert str(excinfo.value).endswith(f"The full engine output is in {log}.")


def _failed_request(body: bytes) -> httpx.Response:
    request = httpx.Request("POST", "http://h:1/v1/chat/completions", content=body)
    return httpx.Response(500, request=request)


@pytest.mark.parametrize(
    "body",
    [
        pytest.param(b"not json", id="body-is-not-json"),
        pytest.param(b"{}", id="body-has-no-model"),
        pytest.param(b"[1]", id="body-is-not-an-object"),
    ],
)
def test_a_failure_tail_is_empty_when_the_request_names_no_model(monkeypatch, body: bytes) -> None:
    import lilbee.providers.fleet.client as client_mod

    monkeypatch.setattr(client_mod, "_fetch_log_tail", lambda url: "never read")
    assert client_mod._upstream_failure_tail(_failed_request(body)) == ""


def test_a_failure_tail_is_empty_when_the_log_stream_fails(monkeypatch) -> None:
    import lilbee.providers.fleet.client as client_mod

    def refuse(url: str) -> str:
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(client_mod, "_fetch_log_tail", refuse)
    assert client_mod._upstream_failure_tail(_failed_request(b'{"model": "m"}')) == ""


def test_a_failure_tail_is_empty_when_the_log_stream_is_empty(monkeypatch) -> None:
    import lilbee.providers.fleet.client as client_mod

    monkeypatch.setattr(client_mod, "_fetch_log_tail", lambda url: "")
    assert client_mod._upstream_failure_tail(_failed_request(b'{"model": "m"}')) == ""


def test_the_failure_tail_of_a_native_route_reads_the_model_from_the_path(monkeypatch) -> None:
    import lilbee.providers.fleet.client as client_mod

    asked: list[str] = []
    monkeypatch.setattr(client_mod, "_fetch_log_tail", lambda url: asked.append(url) or "out")
    resp = httpx.Response(
        500, request=httpx.Request("POST", "http://h:1/upstream/rerank-0/v1/rerank", json={"q": 1})
    )
    assert client_mod._upstream_failure_tail(resp) == "out"
    assert asked == ["http://h:1/logs/stream/rerank-0"]


def test_the_warning_for_a_dead_upstream_hides_credentials_and_the_tail_stays_raw(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    import lilbee.providers.fleet.client as client_mod

    raw = "fetch https://user:hunter2pass@host/x failed"
    monkeypatch.setattr(client_mod, "_fetch_log_tail", lambda url: raw)
    with caplog.at_level("WARNING", logger=client_mod.__name__):
        tail = client_mod._upstream_failure_tail(_failed_request(b'{"model": "m"}'))
    assert tail == raw
    assert "exited prematurely" in caplog.text
    assert "hunter2pass" not in caplog.text
    assert "[redacted]" in caplog.text


_DEAD_MODEL_REF = "acme/m-GGUF/m.gguf"
_CHAT_MESSAGES = [{"role": "user", "content": "hi"}]
_TOOLS = [{"type": "function", "function": {"name": "f", "parameters": {}}}]
_LONG_TEXT = "x" * 400


def _dead_engine_handler(request: httpx.Request) -> httpx.Response:
    """Every route answers the premature-exit 500."""
    return httpx.Response(500, text=_PREMATURE_BODY)


def _dead_after_tokenize_handler(request: httpx.Request) -> httpx.Response:
    """Tokenize works, so a request that then needs the next route reaches it."""
    if request.url.path.endswith("/tokenize"):
        return httpx.Response(200, json={"tokens": [1, 2, 3]})
    return _dead_engine_handler(request)


def _drain(result: Iterable[object] | str) -> None:
    """Consume a streamed result so the request actually runs."""
    if not isinstance(result, str):
        for _ in result:
            pass


def _dead_engine_client(tmp_path, handler, **kwargs) -> tuple[LlamaServerClient, object]:
    log = tmp_path / "engine-chat-0.log"
    log.write_text("engine output\n", encoding="utf-8")
    transport = httpx.MockTransport(handler)
    client = LlamaServerClient(
        "http://gpu0",
        "chat-0",
        http=httpx.Client(transport=transport, base_url="http://gpu0"),
        async_transport=transport,
        model_ref=_DEAD_MODEL_REF,
        engine_log=log,
        profile=LLAMA.request_profile(WorkerRole.CHAT),
        **kwargs,
    )
    client._needs_alternation = False
    return client, log


_CLIENT_REQUESTS = {
    "chat": ({}, lambda c: c.chat(_CHAT_MESSAGES)),
    "chat_stream": ({}, lambda c: _drain(c.chat(_CHAT_MESSAGES, stream=True))),
    "chat_abortable": ({}, lambda c: c.chat_abortable(_CHAT_MESSAGES)),
    "chat_tools": ({}, lambda c: c.chat_tools(_CHAT_MESSAGES, tools=_TOOLS)),
    "chat_result": ({}, lambda c: c.chat_result(_CHAT_MESSAGES)),
    "chat_stream_items": ({}, lambda c: _drain(c.chat_stream_items(_CHAT_MESSAGES))),
    "embed": ({}, lambda c: c.embed(["a"])),
    "rerank_rank_pooling": ({"rerank_pair": _TEST_PAIR}, lambda c: c.rerank("q", ["a"])),
    "rerank_llm": ({"rerank_mode": RerankMode.LLM}, lambda c: c.rerank("q", ["a"])),
    "count_tokens": ({}, lambda c: c.count_tokens("a")),
    "count_text_tokens": ({}, lambda c: c.count_text_tokens("a")),
    "count_chat_prompt_tokens": ({}, lambda c: c.count_chat_prompt_tokens(_CHAT_MESSAGES)),
    "embed_truncation_detokenize": ({"token_cap": 1}, lambda c: c.embed([_LONG_TEXT])),
}
_AFTER_TOKENIZE = {"embed_truncation_detokenize"}


@pytest.mark.parametrize("name", sorted(_CLIENT_REQUESTS))
def test_each_client_request_into_a_dead_engine_names_the_model_and_its_log(
    name, monkeypatch, tmp_path
) -> None:
    """Every request path ends in the one plain line that names the model and its log."""
    import lilbee.providers.fleet.client as client_mod

    monkeypatch.setattr(client_mod, "_upstream_failure_tail", lambda resp: "")
    monkeypatch.setattr(client_mod.time, "sleep", lambda _s: None)
    kwargs, request = _CLIENT_REQUESTS[name]
    handler = _dead_after_tokenize_handler if name in _AFTER_TOKENIZE else _dead_engine_handler
    client, log = _dead_engine_client(tmp_path, handler, **kwargs)
    with pytest.raises(ProviderError) as excinfo:
        request(client)
    assert str(excinfo.value) == (
        f"The engine for {_DEAD_MODEL_REF} stopped before it could answer (HTTP 500). "
        f"The full engine output is in {log}."
    )


def test_chat_stream_surfaces_server_error_body() -> None:
    # On a streaming request the response body isn't read yet, so the error path
    # must read it before extracting the message (the ResponseNotRead branch).
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="model is still loading")

    with pytest.raises(ProviderError, match="model is still loading"):
        list(_client(handler).chat([{"role": "user", "content": "hi"}], stream=True))


_ALTERNATION_BODY = (
    "Jinja Exception: After the optional system message, conversation roles "
    "must alternate user/assistant/user/assistant/..."
)
_TOOL_LOOP_MESSAGES = [
    {"role": "system", "content": "sys"},
    {"role": "user", "content": "find foo"},
    {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"function": {"name": "grep", "arguments": "{}"}}],
    },
    {"role": "tool", "content": "a.py:1", "tool_call_id": "c1"},
    {"role": "assistant", "content": "It is in a.py."},
]


def _template_rejects(messages: list[dict]) -> bool:
    """Whether a strict-alternation template refuses *messages*.

    It refuses the tool role and two same-role turns in a row after the system
    block, and renders anything else.
    """
    convo = [m["role"] for m in messages if m["role"] != "system"]
    return "tool" in convo or any(earlier == later for earlier, later in pairwise(convo))


def _strict_alternation_handler(request: httpx.Request) -> httpx.Response:
    """Answer a chat request as a server whose template requires strict alternation."""
    if request.url.path == "/health":
        return httpx.Response(200)
    body = json.loads(request.content)
    if _template_rejects(body["messages"]):
        return httpx.Response(500, text=_ALTERNATION_BODY)
    if body.get("stream"):
        return httpx.Response(
            200, text='data: {"choices":[{"delta":{"content":"hi"}}]}\n\ndata: [DONE]\n\n'
        )
    return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})


def _is_probe(request: httpx.Request) -> bool:
    """Whether *request* is the alternation probe (its tool is named ``probe``)."""
    tools = json.loads(request.content).get("tools") or []
    return bool(tools) and tools[0]["function"]["name"] == "probe"


def test_chat_result_normalizes_when_template_requires_alternation() -> None:
    # The probe finds the template rejects the raw tool exchange but renders the
    # normalized one, so the real (non-probe) request is reshaped before sending.
    sent: list[list[dict]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/chat/completions" and not _is_probe(request):
            sent.append(json.loads(request.content)["messages"])
        return _strict_alternation_handler(request)

    client = _unprobed_client(handler)
    result = client.chat_result(_TOOL_LOOP_MESSAGES)

    assert result.text == "ok"
    assert client._needs_alternation is True
    convo_roles = [m["role"] for m in sent[-1] if m["role"] != "system"]
    assert "tool" not in convo_roles
    for earlier, later in pairwise(convo_roles):
        assert earlier != later


def test_chat_result_merges_system_and_opens_on_user_under_alternation() -> None:
    sent: list[list[dict]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/chat/completions" and not _is_probe(request):
            body = json.loads(request.content)["messages"]
            sent.append(body)
            roles = [m["role"] for m in body]
            if roles.count("system") > 1 or roles[roles.index("system") + 1] != "user":
                return httpx.Response(500, text=_ALTERNATION_BODY)
        return _strict_alternation_handler(request)

    client = _unprobed_client(handler)
    result = client.chat_result(
        [
            {"role": "system", "content": "sys A"},
            {"role": "system", "content": "sys B"},
            {"role": "assistant", "content": "earlier"},
            {"role": "user", "content": "q"},
        ]
    )

    assert result.text == "ok"
    assert sent[-1] == [
        {"role": "system", "content": "sys A\nsys B"},
        {"role": "user", "content": "Earlier assistant message: earlier\nq"},
    ]


def test_chat_result_keeps_raw_messages_when_template_accepts_tool_exchange() -> None:
    # A lenient template renders the raw exchange, so the probe leaves messages
    # untouched and the tool role survives into the real request.
    sent: list[list[dict]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/chat/completions" and not _is_probe(request):
            sent.append(json.loads(request.content)["messages"])
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    client = _unprobed_client(handler)
    result = client.chat_result(_TOOL_LOOP_MESSAGES)

    assert result.text == "ok"
    assert client._needs_alternation is False
    assert any(m["role"] == "tool" for m in sent[-1])


def test_chat_stream_items_normalizes_when_template_requires_alternation() -> None:
    # The stream path reshapes up front too, so the open never hits the rejection.
    sent: list[list[dict]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/chat/completions" and not _is_probe(request):
            sent.append(json.loads(request.content)["messages"])
        return _strict_alternation_handler(request)

    frames = list(_unprobed_client(handler).chat_stream_items(_TOOL_LOOP_MESSAGES))

    assert frames == ["hi"]
    convo_roles = [m["role"] for m in sent[-1] if m["role"] != "system"]
    assert "tool" not in convo_roles


def test_alternation_probe_runs_once_and_is_cached() -> None:
    # The probe (raw + normalized) fires once; a second chat reuses the verdict.
    probes: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/chat/completions" and _is_probe(request):
            probes.append(1)
        return _strict_alternation_handler(request)

    client = _unprobed_client(handler)
    client.chat_result(_TOOL_LOOP_MESSAGES)
    client.chat_result(_TOOL_LOOP_MESSAGES)

    assert client._needs_alternation is True
    assert len(probes) == 2  # one raw + one normalized, from the single probe round


def test_alternation_probe_skips_when_another_thread_resolved_it() -> None:
    # Double-checked locking: if another caller resolves the verdict between the
    # outer check and the lock, the inner re-check returns without re-probing.
    client = _unprobed_client()

    class _ResolvingLock:
        def __enter__(self) -> object:
            client._needs_alternation = False
            return self

        def __exit__(self, *_exc: object) -> bool:
            return False

    client._alternation_lock = _ResolvingLock()  # type: ignore[assignment]
    client._ensure_alternation_probed()
    assert client._needs_alternation is False


def test_alternation_probe_inconclusive_when_server_unreachable() -> None:
    # A connection failure during the probe must not cache a verdict; once the
    # server recovers, the next probe re-runs and resolves it.
    state = {"up": False}

    def handler(request: httpx.Request) -> httpx.Response:
        if not state["up"]:
            raise httpx.ConnectError("replica down")
        return _strict_alternation_handler(request)

    client = _unprobed_client(handler)
    client._ensure_alternation_probed()
    assert client._needs_alternation is None

    state["up"] = True
    client._ensure_alternation_probed()
    assert client._needs_alternation is True


def test_alternation_probe_inconclusive_when_server_busy() -> None:
    # A 429 (llama-swap's concurrency limit) during the probe is transient, not a
    # template verdict: it must not be cached, and the next probe resolves it.
    state = {"busy": True}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200)
        if state["busy"]:
            return httpx.Response(429)
        return _strict_alternation_handler(request)

    client = _unprobed_client(handler)
    client._ensure_alternation_probed()
    assert client._needs_alternation is None

    state["busy"] = False
    client._ensure_alternation_probed()
    assert client._needs_alternation is True


def test_alternation_probe_inconclusive_when_reshape_probe_is_busy() -> None:
    # The raw exchange is rejected but the reshaped probe hits a transient 429;
    # the verdict stays undetermined rather than caching a wrong False.
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200)
        convo = [m["role"] for m in json.loads(request.content)["messages"]]
        if "tool" in convo:
            return httpx.Response(500, text=_ALTERNATION_BODY)
        return httpx.Response(429)

    client = _unprobed_client(handler)
    client._ensure_alternation_probed()
    assert client._needs_alternation is None


def test_alternation_probe_skips_normalization_when_reshape_also_rejected() -> None:
    # If even the normalized exchange is rejected (an unrelated template fault),
    # the probe leaves the model un-normalized rather than guessing.
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200)
        return httpx.Response(500, text="decode failure")

    client = _unprobed_client(handler)
    client._ensure_alternation_probed()
    assert client._needs_alternation is False


def test_chat_result_propagates_server_error_after_probe() -> None:
    # With no normalization flagged, the real request's error surfaces unchanged.
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200)
        return httpx.Response(500, text="decode failure")

    with pytest.raises(ProviderError, match="decode failure"):
        _unprobed_client(handler).chat_result(_TOOL_LOOP_MESSAGES)


def test_embed_subbatches_when_token_budget_exceeded() -> None:
    # Sub-batching still fits the server's n_batch, now driven by the char-length
    # token estimate rather than /tokenize. With the cap at 4 tokens and the
    # estimate at ~1 token per 3 chars, each 7-char input estimates to 3 tokens,
    # so two cannot share a request (3+3 > 4) and each lands on its own.
    sent: list[list[str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith(("/tokenize", "/detokenize")):
            raise AssertionError("estimation must not hit the server tokenizer here")
        inputs = json.loads(request.content)["input"]
        sent.append(list(inputs))
        return httpx.Response(200, json=_embed_body([[0.0] for _ in inputs]))

    out = _no_budget_client(handler, cap=4).embed(["x" * 7, "y" * 7, "z" * 7])
    assert sent == [["x" * 7], ["y" * 7], ["z" * 7]]  # 3+3 > 4, so never two per request
    assert len(out) == 3  # one vector per input, order preserved


def _no_budget_client(handler, cap: int) -> LlamaServerClient:
    """A client whose engine sets no request token budget, so a request follows the cap."""
    profile = dataclasses.replace(LLAMA.request_profile(WorkerRole.EMBED), request_tokens=None)
    http = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://gpu0")
    return LlamaServerClient("http://gpu0", "m", http=http, token_cap=cap, profile=profile)


def test_embed_fills_a_request_to_the_engine_budget_not_the_input_cap() -> None:
    # Each 1800-character input is about 600 tokens, under the per-input cap of 640. The
    # llama.cpp request budget holds three of them (1800 <= 2048), not one.
    sizes: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith(("/tokenize", "/detokenize")):
            raise AssertionError("the estimate is under the cap, so no tokenize call")
        inputs = json.loads(request.content)["input"]
        sizes.append(len(inputs))
        return httpx.Response(200, json=_embed_body([[0.0] for _ in inputs]))

    texts = [c * 1800 for c in "abcd"]
    out = _capped_client(handler, cap=640).embed(texts)
    assert sizes == [3, 1]
    assert len(out) == 4


def test_a_cap_above_the_engine_budget_sets_the_request_budget() -> None:
    # The budget is the larger of the cap and the engine figure, so the cap rules here.
    sizes: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        inputs = json.loads(request.content)["input"]
        sizes.append(len(inputs))
        return httpx.Response(200, json=_embed_body([[0.0] for _ in inputs]))

    # cap 5000 is above the 2048 engine budget; two 3000-character inputs (1000 tokens each) share
    _capped_client(handler, cap=5000).embed(["a" * 3000, "b" * 3000])
    assert sizes == [2]


@pytest.mark.parametrize("engine", [LLAMA, IK_LLAMA, TEI])
def test_engines_that_queue_the_inputs_of_a_request_declare_a_request_budget(engine) -> None:
    assert engine.request_profile(WorkerRole.EMBED).request_tokens == 2048


def test_an_engine_with_no_measured_request_limit_keeps_a_request_within_the_input_cap() -> None:
    assert MISTRAL.request_profile(WorkerRole.EMBED).request_tokens is None


def test_embed_subbatches_when_sequence_count_exceeded() -> None:
    # Many tiny chunks (1 token each) stay under the token budget but must still
    # split at _EMBED_N_SEQ_MAX sequences per request.
    from lilbee.providers.fleet.client import _EMBED_N_SEQ_MAX

    sizes: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if request.url.path.endswith("/tokenize"):
            return httpx.Response(200, json={"tokens": [1]})  # 1 token each
        sizes.append(len(body["input"]))
        return httpx.Response(200, json=_embed_body([[0.0] for _ in body["input"]]))

    n = _EMBED_N_SEQ_MAX + 5
    out = _capped_client(handler, cap=100_000).embed([f"t{i}" for i in range(n)])
    assert sizes == [_EMBED_N_SEQ_MAX, 5]  # capped at the sequence limit per request
    assert len(out) == n


def test_embed_requests_no_normalization() -> None:
    # Match in-process create_embedding (normalize=False): the server defaults to
    # L2, so we must send embd_normalize=-1 or the stored vectors diverge.
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(json.loads(request.content))
        return httpx.Response(200, json=_embed_body([[0.1]]))

    _client(handler).embed(["a"])
    assert seen["embd_normalize"] == -1


def test_in_flight_resets_after_chat() -> None:
    c = _client()
    assert c.chat([{"role": "user", "content": "hi"}]) == "Hello"
    assert c.in_flight == 0


def test_close_closes_owned_client() -> None:
    c = LlamaServerClient(
        "http://gpu0", "m", profile=LLAMA.request_profile(WorkerRole.CHAT)
    )  # owns its httpx.Client
    c.close()
    assert c._http.is_closed


def test_loopback_ssl_context_is_shared_and_unverified() -> None:
    """Loopback clients reuse one minimal SSL context instead of rebuilding the
    default (CA-loading) one on every reload."""
    import ssl

    from lilbee.providers.fleet.client import _LOOPBACK_SSL_CONTEXT

    assert _LOOPBACK_SSL_CONTEXT.verify_mode == ssl.CERT_NONE
    assert _LOOPBACK_SSL_CONTEXT.check_hostname is False


def test_owned_client_uses_shared_context_not_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """Creating a client must reuse the shared context and never call the expensive
    create_default_context on the reload path."""
    import lilbee.providers.fleet.client as client_mod

    captured: dict[str, object] = {}
    real_client = httpx.Client

    def _spy_client(**kwargs: object) -> httpx.Client:
        captured.update(kwargs)
        return real_client(transport=httpx.MockTransport(_handler))

    monkeypatch.setattr(client_mod.httpx, "Client", _spy_client)
    monkeypatch.setattr(client_mod.ssl, "create_default_context", _boom_create_default_context)
    LlamaServerClient("http://gpu0", "m", profile=LLAMA.request_profile(WorkerRole.CHAT))
    assert captured["verify"] is client_mod._LOOPBACK_SSL_CONTEXT


def _boom_create_default_context(*_a: object, **_k: object) -> object:
    raise AssertionError("create_default_context must not be called on the reload path")


def test_close_leaves_injected_client_open() -> None:
    http = httpx.Client(transport=httpx.MockTransport(_handler))
    c = LlamaServerClient(
        "http://gpu0", "m", http=http, profile=LLAMA.request_profile(WorkerRole.CHAT)
    )
    c.close()
    assert not http.is_closed


class TestParseSseDeltas:
    def test_non_data_line_is_empty(self) -> None:
        assert _parse_sse_deltas(
            "event: message", reasoning_field=LLAMA.request_profile(WorkerRole.CHAT).reasoning_field
        ) == ("", "")

    def test_done_sentinel_is_empty(self) -> None:
        assert _parse_sse_deltas(
            "data: [DONE]", reasoning_field=LLAMA.request_profile(WorkerRole.CHAT).reasoning_field
        ) == ("", "")

    def test_invalid_json_is_empty(self) -> None:
        assert _parse_sse_deltas(
            "data: {not json",
            reasoning_field=LLAMA.request_profile(WorkerRole.CHAT).reasoning_field,
        ) == ("", "")

    def test_no_choices_is_empty(self) -> None:
        assert _parse_sse_deltas(
            'data: {"choices": []}',
            reasoning_field=LLAMA.request_profile(WorkerRole.CHAT).reasoning_field,
        ) == ("", "")

    def test_extracts_content(self) -> None:
        line = 'data: {"choices":[{"delta":{"content":"hi"}}]}'
        assert _parse_sse_deltas(
            line, reasoning_field=LLAMA.request_profile(WorkerRole.CHAT).reasoning_field
        ) == ("", "hi")

    def test_extracts_reasoning(self) -> None:
        line = 'data: {"choices":[{"delta":{"reasoning_content":"hmm"}}]}'
        assert _parse_sse_deltas(
            line, reasoning_field=LLAMA.request_profile(WorkerRole.CHAT).reasoning_field
        ) == ("hmm", "")


def _tools() -> list[dict]:
    return [{"type": "function", "function": {"name": "get_weather", "parameters": {}}}]


def test_chat_tools_parses_native_tool_calls() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert body["tools"]  # tools are forwarded to the server
        assert body["stream"] is False
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "c1",
                                    "type": "function",
                                    "function": {
                                        "name": "get_weather",
                                        "arguments": '{"city":"SF"}',
                                    },
                                }
                            ],
                        }
                    }
                ]
            },
        )

    result = _client(handler).chat_tools([{"role": "user", "content": "weather?"}], tools=_tools())
    assert result.content == ""
    assert len(result.tool_calls) == 1
    assert result.tool_calls[0].id == "c1"
    assert result.tool_calls[0].name == "get_weather"
    assert result.tool_calls[0].arguments == '{"city":"SF"}'


def test_chat_tools_forwards_tool_choice() -> None:
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "hi"}}]})

    _client(handler).chat_tools(
        [{"role": "user", "content": "x"}], tools=_tools(), tool_choice="required"
    )
    assert seen["tool_choice"] == "required"


def test_chat_tools_text_only_response_has_no_calls() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": [{"message": {"content": "just text"}}]})

    result = _client(handler).chat_tools([{"role": "user", "content": "x"}], tools=_tools())
    assert result.content == "just text"
    assert result.tool_calls == []


def test_chat_tools_recovers_bare_json_call() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"message": {"content": '{"name":"get_weather","arguments":{"city":"SF"}}'}}
                ]
            },
        )

    result = _client(handler).chat_tools([{"role": "user", "content": "x"}], tools=_tools())
    assert result.content == ""
    assert result.tool_calls[0].name == "get_weather"
    assert result.tool_calls[0].arguments == '{"city": "SF"}'


def test_parse_native_tool_calls_skips_malformed() -> None:
    from lilbee.providers.fleet.client import _parse_native_tool_calls

    raw = [
        "notadict",
        {"function": "notamap"},
        {"function": {"name": ""}},  # empty name -> skipped
        {"function": {"name": "f", "arguments": {"a": 1}}},  # dict args -> json string
        {"id": "x", "function": {"name": "g", "arguments": "{}"}},
    ]
    calls = _parse_native_tool_calls(raw)
    assert [c.name for c in calls] == ["f", "g"]
    assert calls[0].id == "call_3"  # synthetic id keeps the source index
    assert calls[0].arguments == '{"a": 1}'
    assert calls[1].id == "x"


def test_parse_native_tool_calls_non_list_returns_empty() -> None:
    from lilbee.providers.fleet.client import _parse_native_tool_calls

    assert _parse_native_tool_calls(None) == []
    assert _parse_native_tool_calls("nope") == []


def test_arguments_to_str_variants() -> None:
    from lilbee.providers.fleet.client import _arguments_to_str

    assert _arguments_to_str('{"a":1}') == '{"a":1}'
    assert _arguments_to_str(None) == "{}"
    assert _arguments_to_str({"a": 1}) == '{"a": 1}'


def test_recover_bare_json_list_of_calls() -> None:
    from lilbee.providers.fleet.client import _recover_bare_json_tool_calls

    result = _recover_bare_json_tool_calls('[{"name":"a"},{"parameters":{"x":1},"name":"b"}]')
    assert [c.name for c in result.tool_calls] == ["a", "b"]
    assert result.tool_calls[0].arguments == "{}"  # no args/params -> empty object
    assert result.tool_calls[1].arguments == '{"x": 1}'


@pytest.mark.parametrize("content", ["hello world", '{"name": ', '{"foo": 1}', "   "])
def test_recover_bare_json_leaves_non_calls_as_text(content: str) -> None:
    from lilbee.providers.fleet.client import _recover_bare_json_tool_calls

    result = _recover_bare_json_tool_calls(content)
    assert result.content == content
    assert result.tool_calls == []


def test_chat_result_text_only_carries_finish_reason() -> None:
    from lilbee.providers.base import FinishReason

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "hi there"}, "finish_reason": "stop"}]},
        )

    result = _client(handler).chat_result([{"role": "user", "content": "x"}])
    assert result.text == "hi there"
    assert result.tool_calls == ()
    assert result.finish_reason is FinishReason.STOP


def test_chat_result_surfaces_native_tool_calls_and_finish_reason() -> None:
    from lilbee.providers.base import FinishReason

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert body["tools"]  # tools forwarded
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "c1",
                                    "type": "function",
                                    "function": {
                                        "name": "get_weather",
                                        "arguments": '{"city":"SF"}',
                                    },
                                }
                            ],
                        },
                        "finish_reason": "tool_calls",
                    }
                ]
            },
        )

    result = _client(handler).chat_result([{"role": "user", "content": "weather?"}], tools=_tools())
    assert result.text == ""
    assert result.finish_reason is FinishReason.TOOL_CALLS
    assert len(result.tool_calls) == 1
    assert result.tool_calls[0].name == "get_weather"
    assert result.tool_calls[0].arguments == '{"city":"SF"}'


def test_chat_result_recovers_bare_json_call_as_tool_calls_finish() -> None:
    from lilbee.providers.base import FinishReason

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {"content": '{"name":"get_weather","arguments":{"city":"SF"}}'},
                        "finish_reason": "stop",
                    }
                ]
            },
        )

    result = _client(handler).chat_result([{"role": "user", "content": "x"}], tools=_tools())
    # A bare-JSON native miss is recovered as a tool call and re-flagged TOOL_CALLS.
    assert result.text == ""
    assert result.finish_reason is FinishReason.TOOL_CALLS
    assert result.tool_calls[0].name == "get_weather"


_BARE_CALL = '{"name":"get_weather","arguments":{"city":"SF"}}'
# JSON a user asked for, which has a "name" key and so parses as a call.
_ASKED_FOR_JSON = '{"name": "Ada", "age": 36}'


@pytest.mark.parametrize("tools", [None, []], ids=["omitted", "empty"])
@pytest.mark.parametrize("content", [_BARE_CALL, f"[{_BARE_CALL}]", _ASKED_FOR_JSON])
def test_chat_result_without_tools_returns_json_as_text(tools, content: str) -> None:
    # With no tools offered there is no call to recover: a JSON answer is the answer.
    from lilbee.providers.base import FinishReason

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": content}, "finish_reason": "stop"}]},
        )

    result = _client(handler).chat_result([{"role": "user", "content": "x"}], tools=tools)
    assert result.text == content
    assert result.tool_calls == ()
    assert result.finish_reason is FinishReason.STOP


@pytest.mark.parametrize("wire", ["max_tokens", "MAX_TOKENS", "model_length"])
def test_chat_result_reads_another_engines_token_limit_string_as_length(wire: str) -> None:
    from lilbee.providers.base import FinishReason

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "x"}, "finish_reason": wire}]},
        )

    result = _client(handler).chat_result([{"role": "user", "content": "x"}])
    assert result.finish_reason is FinishReason.LENGTH


def test_chat_result_unknown_finish_reason_is_unknown() -> None:
    from lilbee.providers.base import FinishReason

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "x"}, "finish_reason": "weird"}]},
        )

    result = _client(handler).chat_result([{"role": "user", "content": "x"}])
    assert result.finish_reason is FinishReason.UNKNOWN


def test_chat_stream_items_yields_text_and_tool_call_deltas() -> None:
    from lilbee.providers.base import ToolCallDelta

    stream_body = (
        'data: {"choices":[{"delta":{"content":"He"}}]}\n\n'
        'data: {"choices":[{"delta":{"tool_calls":['
        '{"index":0,"id":"c1","function":{"name":"get_weather","arguments":""}}]}}]}\n\n'
        'data: {"choices":[{"delta":{"tool_calls":['
        '{"index":0,"function":{"arguments":"{\\"city\\""}}]}}]}\n\n'
        'data: {"choices":[{"delta":{"tool_calls":['
        '{"index":0,"function":{"arguments":":\\"SF\\"}"}}]}}]}\n\n'
        "data: [DONE]\n\n"
    )

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert body["stream"] is True
        assert body["tools"]
        return httpx.Response(200, text=stream_body)

    items = list(
        _client(handler).chat_stream_items(
            [{"role": "user", "content": "weather?"}], tools=_tools()
        )
    )
    assert items[0] == "He"
    deltas = [i for i in items if isinstance(i, ToolCallDelta)]
    # Opener carries id+name; subsequent frames accumulate arguments by index.
    assert deltas[0].index == 0
    assert deltas[0].id == "c1"
    assert deltas[0].name == "get_weather"
    assert deltas[1].name is None  # continuation frames have no name
    assert "".join(d.arguments_delta or "" for d in deltas) == '{"city":"SF"}'


def test_chat_stream_items_text_only() -> None:
    items = list(_client().chat_stream_items([{"role": "user", "content": "hi"}]))
    assert items == ["He", "llo"]


def _content_sse(content: str) -> str:
    """One OpenAI SSE chunk carrying *content* as a text delta."""
    return f"data: {json.dumps({'choices': [{'delta': {'content': content}}]})}\n\n"


def _stream_handler(stream_body: str):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/chat/completions":
            return httpx.Response(200, text=stream_body)
        return httpx.Response(404)

    return handler


def test_chat_stream_items_recovers_bare_json_tool_call() -> None:
    """A model that streams a bare-JSON call as text yields recovered deltas, no
    raw JSON leaking to the client."""
    from lilbee.providers.base import ToolCallDelta

    # Split the bare-JSON call across chunks so the buffer must reassemble the
    # full call before parsing.
    # A leading whitespace-only token (common from small models) must not resolve
    # the buffer as plain text: it stays buffered until the '{' arrives.
    head = '{"name": "lilbee_search", '
    tail = '"arguments": {"query": "cats"}}'
    body = _content_sse("  ") + _content_sse(head) + _content_sse(tail) + "data: [DONE]\n\n"
    items = list(
        _client(_stream_handler(body)).chat_stream_items(
            [{"role": "user", "content": "find cats"}], tools=_tools()
        )
    )
    assert not any(isinstance(i, str) for i in items), "raw JSON text must not leak"
    deltas = [i for i in items if isinstance(i, ToolCallDelta)]
    assert len(deltas) == 1
    assert deltas[0].index == 0
    assert deltas[0].name == "lilbee_search"
    assert json.loads(deltas[0].arguments_delta or "") == {"query": "cats"}


def test_recover_bare_json_stream_forwards_close_to_source() -> None:
    # Closing the wrapper must close the source generator, or the
    # underlying HTTP stream and its in_flight slot leak until GC.
    from lilbee.providers.fleet.client import _recover_bare_json_stream

    source_closed = {"value": False}

    def source():
        try:
            yield "hello "
            yield "world"
        finally:
            source_closed["value"] = True

    wrapped = _recover_bare_json_stream(source())
    assert next(wrapped) == "hello "  # plain text streams straight through
    wrapped.close()
    assert source_closed["value"]


def test_chat_stream_items_streams_normal_text_incrementally() -> None:
    """Plain text is not buffered to the end; tokens arrive one frame at a time."""
    body = _content_sse("He") + _content_sse("llo") + _content_sse(" there") + "data: [DONE]\n\n"
    items = list(
        _client(_stream_handler(body)).chat_stream_items([{"role": "user", "content": "hi"}])
    )
    # Each content token is its own frame (incremental), not one coalesced blob.
    assert items == ["He", "llo", " there"]


def test_chat_stream_items_midstream_brace_does_not_rebuffer() -> None:
    """A '{' or '[' token that appears AFTER plain text already streamed must keep
    streaming token-by-token. Bare-call recovery only applies to the leading text;
    once committed to plain text the wrapper must never buffer again, or an answer
    containing a JSON/code example freezes mid-stream and dumps at the end."""
    body = (
        _content_sse("Here is ")
        + _content_sse("a config: ")
        + _content_sse("{\n")
        + _content_sse('  "k": 1\n}')
        + _content_sse(" -- done")
        + "data: [DONE]\n\n"
    )
    items = list(
        _client(_stream_handler(body)).chat_stream_items(
            [{"role": "user", "content": "show config"}], tools=_tools()
        )
    )
    # Every token is its own frame; nothing coalesces after the brace token.
    assert items == ["Here is ", "a config: ", "{\n", '  "k": 1\n}', " -- done"]


def test_chat_stream_items_leading_whitespace_then_text_keeps_order() -> None:
    """A whitespace-only first token is buffered (its first non-ws char is unknown),
    then flushed in order once plain text resolves it -- not reordered to the end."""
    body = _content_sse("  ") + _content_sse("Hello") + _content_sse(" world") + "data: [DONE]\n\n"
    items = list(
        _client(_stream_handler(body)).chat_stream_items([{"role": "user", "content": "hi"}])
    )
    # The leading whitespace stays first; subsequent tokens stream through in order.
    assert items == ["  ", "Hello", " world"]
    assert "".join(i for i in items if isinstance(i, str)) == "  Hello world"


def test_chat_stream_items_text_starting_with_brace_is_not_recovered() -> None:
    """Text that opens with '{' but is not a tool call streams through as text."""
    body = _content_sse("{not really") + _content_sse(" a call}") + "data: [DONE]\n\n"
    items = list(
        _client(_stream_handler(body)).chat_stream_items(
            [{"role": "user", "content": "x"}], tools=_tools()
        )
    )
    from lilbee.providers.base import ToolCallDelta

    assert not any(isinstance(i, ToolCallDelta) for i in items)
    assert "".join(i for i in items if isinstance(i, str)) == "{not really a call}"


@pytest.mark.parametrize("tools", [None, []], ids=["omitted", "empty"])
def test_chat_stream_items_without_tools_streams_json_as_text_at_once(tools) -> None:
    # With no tools offered a JSON answer is text: no delta, and the first token
    # reaches the caller before the stream ends instead of being held back.
    from lilbee.providers.base import ToolCallDelta

    head = '{"name": "lilbee_search", '
    tail = '"arguments": {"query": "cats"}}'
    body = _content_sse(head) + _content_sse(tail) + "data: [DONE]\n\n"
    stream = _client(_stream_handler(body)).chat_stream_items(
        [{"role": "user", "content": "x"}], tools=tools
    )
    first = next(stream)
    rest = list(stream)
    assert first == head
    assert not any(isinstance(i, ToolCallDelta) for i in rest)
    assert first + "".join(i for i in rest if isinstance(i, str)) == head + tail


def test_chat_stream_items_native_tool_calls_pass_through_untouched() -> None:
    """Native tool_calls deltas are forwarded as is with no double-recovery. The
    leading text opens with '{' so it is buffered as a candidate, then flushed
    verbatim when the native delta proves it was just text."""
    from lilbee.providers.base import ToolCallDelta

    native_delta = {
        "choices": [
            {
                "delta": {
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": "c1",
                            "function": {"name": "get_weather", "arguments": '{"city":"SF"}'},
                        }
                    ]
                }
            }
        ]
    }
    body = (
        _content_sse("{thinking} ") + f"data: {json.dumps(native_delta)}\n\n" + "data: [DONE]\n\n"
    )
    items = list(
        _client(_stream_handler(body)).chat_stream_items(
            [{"role": "user", "content": "weather?"}], tools=_tools()
        )
    )
    # The buffered '{...}' lead is flushed as text; exactly one native delta, not recovered.
    assert items[0] == "{thinking} "
    deltas = [i for i in items if isinstance(i, ToolCallDelta)]
    assert len(deltas) == 1
    assert deltas[0].id == "c1"
    assert deltas[0].name == "get_weather"


def test_chat_stream_items_recovery_still_emits_usage_terminator_last() -> None:
    """The usage terminator is emitted after a recovered bare-JSON call."""
    from lilbee.providers.base import ToolCallDelta

    call_text = '{"name": "lilbee_search", "arguments": {"query": "x"}}'
    usage_chunk = '{"choices":[],"usage":{"prompt_tokens":5,"completion_tokens":2}}'
    body = _content_sse(call_text) + f"data: {usage_chunk}\n\n" + "data: [DONE]\n\n"
    items = list(
        _client(_stream_handler(body)).chat_stream_items(
            [{"role": "user", "content": "x"}], tools=_tools()
        )
    )
    assert isinstance(items[0], ToolCallDelta)
    assert items[0].name == "lilbee_search"
    assert items[-1] == TokenUsage(prompt_tokens=5, completion_tokens=2)


def test_chat_result_forwards_tool_choice() -> None:
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "hi"}}]})

    _client(handler).chat_result(
        [{"role": "user", "content": "x"}], tools=_tools(), tool_choice="required"
    )
    assert seen["tool_choice"] == "required"


def test_chat_stream_items_forwards_tool_choice() -> None:
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(json.loads(request.content))
        return httpx.Response(200, text="data: [DONE]\n\n")

    list(
        _client(handler).chat_stream_items(
            [{"role": "user", "content": "x"}], tools=_tools(), tool_choice={"type": "function"}
        )
    )
    assert seen["tool_choice"] == {"type": "function"}


def test_coerce_finish_reason_non_string_is_stop() -> None:
    from lilbee.providers.base import FinishReason
    from lilbee.providers.fleet.client import _coerce_finish_reason

    # A missing finish_reason (None) or a non-string is STOP; an unknown
    # string is UNKNOWN; a known value maps to its member.
    assert _coerce_finish_reason(None) is FinishReason.STOP
    assert _coerce_finish_reason(42) is FinishReason.STOP
    assert _coerce_finish_reason("not_a_reason") is FinishReason.UNKNOWN
    assert _coerce_finish_reason("length") is FinishReason.LENGTH


def test_parse_sse_stream_items_skips_malformed_json() -> None:
    from lilbee.providers.fleet.client import _parse_sse_stream_items

    assert (
        list(
            _parse_sse_stream_items(
                "data: {not json",
                ThinkTagSplitter(),
                reasoning_field=LLAMA.request_profile(WorkerRole.CHAT).reasoning_field,
                lift=True,
            )
        )
        == []
    )


def test_parse_sse_stream_items_skips_empty_choices() -> None:
    from lilbee.providers.fleet.client import _parse_sse_stream_items

    assert (
        list(
            _parse_sse_stream_items(
                'data: {"choices": []}',
                ThinkTagSplitter(),
                reasoning_field=LLAMA.request_profile(WorkerRole.CHAT).reasoning_field,
                lift=True,
            )
        )
        == []
    )


def test_parse_sse_stream_items_emits_finish_frame_on_length() -> None:
    from lilbee.providers.base import FinishReason, StreamFinish
    from lilbee.providers.fleet.client import _parse_sse_stream_items

    line = 'data: {"choices": [{"delta": {"content": "x"}, "finish_reason": "length"}]}'
    items = list(
        _parse_sse_stream_items(
            line,
            ThinkTagSplitter(),
            reasoning_field=LLAMA.request_profile(WorkerRole.CHAT).reasoning_field,
            lift=True,
        )
    )
    assert items == ["x", StreamFinish(reason=FinishReason.LENGTH)]


def test_parse_sse_stream_items_no_finish_frame_without_reason() -> None:
    from lilbee.providers.base import StreamFinish
    from lilbee.providers.fleet.client import _parse_sse_stream_items

    line = 'data: {"choices": [{"delta": {"content": "x"}, "finish_reason": null}]}'
    items = list(
        _parse_sse_stream_items(
            line,
            ThinkTagSplitter(),
            reasoning_field=LLAMA.request_profile(WorkerRole.CHAT).reasoning_field,
            lift=True,
        )
    )
    assert not any(isinstance(i, StreamFinish) for i in items)


def test_tokenize_and_detokenize_use_upstream_route() -> None:
    """llama-swap proxies the native /tokenize + /detokenize routes only under
    /upstream/<model>/...; the bare paths 404 (bb-4pw)."""
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.path)
        if request.url.path.endswith("/tokenize"):
            return httpx.Response(200, json={"tokens": [1, 2, 3]})
        if request.url.path.endswith("/detokenize"):
            return httpx.Response(200, json={"content": "hi"})
        return httpx.Response(404)

    client = _client(handler)
    client._tokenize("hello")
    client._detokenize([1, 2, 3])
    assert "/upstream/test-model/tokenize" in seen
    assert "/upstream/test-model/detokenize" in seen


def test_detokenize_retries_transient_gateway_error_then_succeeds(monkeypatch) -> None:
    monkeypatch.setattr("lilbee.providers.fleet.client.time.sleep", lambda _s: None)
    bodies: list[object] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        if len(bodies) < 3:
            return httpx.Response(502, text="Bad Gateway")
        return httpx.Response(200, json={"content": "hi"})

    assert _client(handler)._detokenize([1, 2, 3]) == "hi"
    assert bodies == [{"tokens": [1, 2, 3]}] * 3


def test_detokenize_without_route_names_the_missing_route() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        raise AssertionError("no request may be sent without a route")

    with pytest.raises(NotImplementedError, match="no detokenize route"):
        _no_route_client(handler)._detokenize([1])


def test_embed_truncation_survives_a_gateway_error_on_detokenize(monkeypatch) -> None:
    """The capped embed path re-detokenizes the cut tokens; a 503 there is retried."""
    monkeypatch.setattr("lilbee.providers.fleet.client.time.sleep", lambda _s: None)
    detokenize_calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if request.url.path.endswith("/tokenize"):
            return httpx.Response(200, json={"tokens": list(range(12))})
        if request.url.path.endswith("/detokenize"):
            detokenize_calls["n"] += 1
            if detokenize_calls["n"] == 1:
                return httpx.Response(503, text="Service Unavailable")
            return httpx.Response(200, json={"content": "cut"})
        return httpx.Response(200, json=_embed_body([[0.5] for _ in body["input"]]))

    assert _as_lists(_capped_client(handler, cap=10).embed([_LONG_TEXT])) == [[0.5]]
    assert detokenize_calls["n"] == 2


def test_count_tokens_returns_tokenize_length() -> None:
    """count_tokens is the length of the server's /tokenize result."""

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/tokenize"):
            return httpx.Response(200, json={"tokens": [1, 2, 3, 4]})
        return httpx.Response(404)

    client = _client(handler)
    assert client.count_tokens("hello world") == 4


def test_count_text_tokens_is_the_tokenize_length_of_the_text_sent() -> None:
    sent: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/tokenize"):
            sent.append(json.loads(request.content))
            return httpx.Response(200, json={"tokens": [1, 2, 3]})
        return httpx.Response(404)

    assert _client(handler).count_text_tokens("hello world") == 3
    assert [body["content"] for body in sent] == ["hello world"]


def test_count_tokens_is_the_server_count_of_the_text_sent_not_the_estimate() -> None:
    sent: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/tokenize"):
            sent.append(json.loads(request.content))
            return httpx.Response(200, json={"tokens": list(range(40))})
        return httpx.Response(404)

    assert _client(handler).count_tokens("hello world") == 40
    assert [body["content"] for body in sent] == ["hello world"]


def test_count_tokens_retries_a_gateway_error_then_succeeds(monkeypatch) -> None:
    """A restarting replica's 502s are retried for a count as they are for an embed."""
    monkeypatch.setattr("lilbee.providers.fleet.client.time.sleep", lambda _s: None)
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if request.url.path.endswith("/tokenize"):
            if calls["n"] < 3:
                return httpx.Response(502, text="Bad Gateway")
            return httpx.Response(200, json={"tokens": [1, 2, 3, 4]})
        return httpx.Response(404)

    assert _client(handler).count_tokens("hello world") == 4
    assert calls["n"] == 3  # two 502s retried, third succeeds


def test_count_tokens_reports_a_429_after_one_request(monkeypatch) -> None:
    from lilbee.providers.base import ProviderErrorKind

    monkeypatch.setattr("lilbee.providers.fleet.client.time.sleep", lambda _s: None)
    calls = {"n": 0}

    def handler(_request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(429, json=_SWAP_429_BODIES[0])

    with pytest.raises(ProviderError) as excinfo:
        _client(handler).count_tokens("hello")
    assert excinfo.value.kind is ProviderErrorKind.RATE_LIMIT
    assert calls["n"] == 1


def test_embed_retries_with_exact_tokenize_on_context_overflow() -> None:
    """A token-dense input the char estimate trusts can overflow the context; embed
    retries that batch with exact server-side tokenization so it truncates (bb-54r)."""
    calls = {"embed": 0, "tokenize": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/tokenize"):
            calls["tokenize"] += 1
            return httpx.Response(200, json={"tokens": list(range(20))})
        if path.endswith("/detokenize"):
            return httpx.Response(200, json={"content": "t"})
        if path == "/v1/embeddings":
            calls["embed"] += 1
            if calls["embed"] == 1:
                return httpx.Response(400, text='{"error":{"type":"exceed_context_size_error"}}')
            return httpx.Response(200, json=_embed_body([[0.5]]))
        return httpx.Response(404)

    # cap=10 so "dense" (est 2) is trusted and sent untruncated on the first try.
    out = _capped_client(handler, 10).embed(["dense"])
    assert _as_lists(out) == [[0.5]]
    assert calls["embed"] == 2  # first overflowed, retry succeeded
    assert calls["tokenize"] >= 1  # retry used exact tokenization


def test_embed_retries_exact_on_batch_overflow_500() -> None:
    """An input past the server's n_batch is a 500 saying "too large to process"
    (not the 400 context shape); it must take the same exact-tokenize retry."""
    calls = {"embed": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/tokenize"):
            return httpx.Response(200, json={"tokens": list(range(20))})
        if path.endswith("/detokenize"):
            return httpx.Response(200, json={"content": "t"})
        if path == "/v1/embeddings":
            calls["embed"] += 1
            if calls["embed"] == 1:
                return httpx.Response(
                    500,
                    text='{"error":{"code":500,"message":"input (136 tokens) is too large'
                    ' to process. increase the physical batch size","type":"server_error"}}',
                )
            return httpx.Response(200, json=_embed_body([[0.5]]))
        return httpx.Response(404)

    assert _as_lists(_capped_client(handler, 10).embed(["dense"])) == [[0.5]]
    assert calls["embed"] == 2


def test_embed_does_not_retry_on_non_overflow_error() -> None:
    """A non-overflow embed error propagates without a tokenize-retry."""

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/embeddings":
            return httpx.Response(500, text="boom")
        return httpx.Response(404)

    with pytest.raises(ProviderError, match="500"):
        _capped_client(handler, 10).embed(["x"])


def test_raise_for_status_tags_premature_exit_as_connection(monkeypatch) -> None:
    import lilbee.providers.fleet.client as client_mod
    from lilbee.providers.base import ProviderErrorKind

    monkeypatch.setattr(client_mod, "_upstream_failure_tail", lambda _resp: "")
    with pytest.raises(ProviderError) as excinfo:
        _raise_for_status(_premature_exit_response())
    assert excinfo.value.kind is ProviderErrorKind.CONNECTION


class TestIsConnectionFailure:
    def test_true_for_httpx_transport_errors(self) -> None:
        from lilbee.providers.fleet.client import is_connection_failure

        assert is_connection_failure(httpx.ConnectError("refused")) is True

    def test_true_for_connection_kind_provider_error(self) -> None:
        from lilbee.providers.base import ProviderErrorKind
        from lilbee.providers.fleet.client import is_connection_failure

        exc = ProviderError("dead", kind=ProviderErrorKind.CONNECTION)
        assert is_connection_failure(exc) is True

    def test_false_for_model_level_errors(self) -> None:
        from lilbee.providers.fleet.client import is_connection_failure

        assert is_connection_failure(ProviderError("bad")) is False
        assert is_connection_failure(ValueError("nope")) is False


class TestClientHealthFlag:
    def test_starts_healthy_and_flips_with_marks(self) -> None:
        client = _client()
        assert client.healthy is True
        client.mark_unhealthy()
        assert client.healthy is False
        client.mark_healthy()
        assert client.healthy is True


def test_chat_forwards_per_request_timeout() -> None:
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["timeout"] = request.extensions.get("timeout")
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    _client(handler).chat([{"role": "user", "content": "hi"}], timeout=7.5)
    assert seen["timeout"] == {"connect": 7.5, "read": 7.5, "write": 7.5, "pool": 7.5}


def _reasoning_handler(request: httpx.Request) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "choices": [
                {
                    "message": {
                        "content": "The answer.",
                        "reasoning_content": "Let me think.",
                    },
                    "finish_reason": "stop",
                }
            ]
        },
    )


def _reasoning_client(handler) -> LlamaServerClient:
    http = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://gpu0")
    return LlamaServerClient(
        "http://gpu0",
        "m",
        http=http,
        profile=LLAMA.request_profile(WorkerRole.CHAT),
        lift_reasoning=True,
    )


def _plain_client(handler) -> LlamaServerClient:
    http = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://gpu0")
    return LlamaServerClient(
        "http://gpu0", "m", http=http, profile=LLAMA.request_profile(WorkerRole.VISION)
    )


def _options_client(handler, *, default_options=None) -> LlamaServerClient:
    http = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://gpu0")
    client = LlamaServerClient(
        "http://gpu0",
        "m",
        http=http,
        async_transport=httpx.MockTransport(handler),
        profile=LLAMA.request_profile(WorkerRole.CHAT),
        lift_reasoning=True,
        default_options=lambda: default_options or {},
    )
    client._needs_alternation = False
    return client


def _frames_body(*deltas: dict) -> str:
    frames = [f"data: {json.dumps({'choices': [{'delta': d}]})}\n\n" for d in deltas]
    last = json.dumps({"choices": [{"delta": {}, "finish_reason": "stop"}]})
    return "".join(frames) + f"data: {last}\n\ndata: [DONE]\n\n"


def _reply_handler(body: dict, seen: list[dict] | None = None):
    def handler(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(json.loads(request.content))
        return httpx.Response(200, json=body)

    return handler


def test_an_abortable_stream_of_a_lifting_client_reads_the_engine_reasoning_field() -> None:
    body = _frames_body(
        {"reasoning_content": "plan", "content": ""},
        {"content": "\n\n<think>x</think>Answer"},
    )
    client = _options_client(lambda _r: httpx.Response(200, text=body))
    assert client.chat_abortable([{"role": "user", "content": "q"}]).text == "Answer"


def test_chat_result_keeps_the_usage_of_a_native_tool_call() -> None:
    message = {
        "content": "",
        "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}
        ],
    }
    body = {
        "choices": [{"message": message, "finish_reason": "tool_calls"}],
        "usage": {
            "prompt_tokens": 5,
            "completion_tokens": 7,
            "completion_tokens_details": {"reasoning_tokens": "n/a"},
        },
    }
    result = _options_client(_reply_handler(body)).chat_result([{"role": "user", "content": "q"}])
    assert result.usage == TokenUsage(prompt_tokens=5, completion_tokens=7)


def test_chat_result_keeps_the_usage_of_a_recovered_bare_json_call() -> None:
    message = {"content": '{"name":"get_weather","arguments":{"city":"SF"}}'}
    body = {
        "choices": [{"message": message, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 3, "completion_tokens": 4},
    }
    tools = [{"type": "function", "function": {"name": "get_weather", "parameters": {}}}]
    result = _options_client(_reply_handler(body)).chat_result(
        [{"role": "user", "content": "q"}], tools=tools
    )
    assert result.usage == TokenUsage(prompt_tokens=3, completion_tokens=4)


def test_chat_result_sends_the_server_default_options() -> None:
    seen: list[dict] = []
    body = {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}
    client = _options_client(_reply_handler(body, seen), default_options={"temperature": 0.25})
    client.chat_result([{"role": "user", "content": "q"}])
    assert seen[-1]["temperature"] == 0.25


def test_a_chat_stream_sends_the_server_default_options() -> None:
    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(200, text=_frames_body({"content": "ok"}))

    client = _options_client(handler, default_options={"temperature": 0.25})
    list(client.chat_stream_items([{"role": "user", "content": "q"}]))
    assert seen[-1]["temperature"] == 0.25


def test_a_lifted_message_with_null_content_has_empty_text() -> None:
    message = {"content": None, "reasoning_content": "plan"}
    body = {"choices": [{"message": message, "finish_reason": "stop"}]}
    result = _options_client(_reply_handler(body)).chat_result([{"role": "user", "content": "q"}])
    assert (result.text, result.reasoning) == ("", ("plan",))


def test_a_client_that_does_not_lift_returns_literal_think_tags_as_content() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        content = "<think>table</think>cell text"
        body = {"choices": [{"message": {"content": content}, "finish_reason": "stop"}]}
        return httpx.Response(200, json=body)

    result = _plain_client(handler).chat_result([{"role": "user", "content": "q"}])
    assert result.text == "<think>table</think>cell text"
    assert result.reasoning == ()


def test_a_client_that_does_not_lift_drops_the_reasoning_field_in_a_stream() -> None:
    items = list(
        _plain_client(_reasoning_sse_handler).chat_stream_items([{"role": "user", "content": "q"}])
    )
    assert [i for i in items if isinstance(i, (str, ReasoningDelta))] == ["4"]


def _abortable_client(handler, role: WorkerRole, *, lift_reasoning: bool) -> LlamaServerClient:
    http = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://gpu0")
    client = LlamaServerClient(
        "http://gpu0",
        "m",
        http=http,
        async_transport=httpx.MockTransport(handler),
        profile=LLAMA.request_profile(role),
        lift_reasoning=lift_reasoning,
    )
    client._needs_alternation = False
    return client


def _content_stream_handler(*contents: str):
    def handler(request: httpx.Request) -> httpx.Response:
        frames = [
            f"data: {json.dumps({'choices': [{'delta': {'content': c}}]})}\n\n" for c in contents
        ]
        return httpx.Response(200, text="".join(frames) + "data: [DONE]\n\n")

    return handler


def test_an_abortable_stream_of_a_client_that_does_not_lift_keeps_literal_think_tags() -> None:
    handler = _content_stream_handler("<think>table</think>", "cell text")
    client = _abortable_client(handler, WorkerRole.VISION, lift_reasoning=False)
    result = client.chat_abortable([{"role": "user", "content": "q"}])
    assert result.text == "<think>table</think>cell text"


def test_an_abortable_stream_sends_the_tail_the_splitter_holds_at_the_end() -> None:
    handler = _content_stream_handler("The answer is <thi")
    client = _abortable_client(handler, WorkerRole.CHAT, lift_reasoning=True)
    result = client.chat_abortable([{"role": "user", "content": "q"}])
    assert result.text == "The answer is <thi"


def test_chat_result_drops_the_blank_line_after_the_reasoning_field() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        message = {"content": "\n\nThe answer.", "reasoning_content": "\nplan\n"}
        body = {"choices": [{"message": message, "finish_reason": "stop"}]}
        return httpx.Response(200, json=body)

    result = _reasoning_client(handler).chat_result([{"role": "user", "content": "q"}])
    assert result.reasoning == ("plan",)
    assert result.text == "The answer."


def test_chat_result_keeps_reasoning_as_a_part() -> None:
    result = _reasoning_client(_reasoning_handler).chat_result([{"role": "user", "content": "q"}])
    assert result.text == "The answer."
    assert result.reasoning == ("Let me think.",)


def test_chat_result_splits_inline_think_tags_into_parts() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        content = "<think>first</think>mid<think>second</think>The answer."
        body = {"choices": [{"message": {"content": content}, "finish_reason": "stop"}]}
        return httpx.Response(200, json=body)

    result = _reasoning_client(handler).chat_result([{"role": "user", "content": "q"}])
    assert result.reasoning == ("first", "second")
    assert result.text == "midThe answer."


def test_chat_str_return_is_content_only() -> None:
    out = _reasoning_client(_reasoning_handler).chat([{"role": "user", "content": "q"}])
    assert out == "The answer."


def _reasoning_sse_handler(request: httpx.Request) -> httpx.Response:
    lines = (
        'data: {"choices":[{"delta":{"reasoning_content":"hmm "}}]}\n\n'
        'data: {"choices":[{"delta":{"reasoning_content":"ok"}}]}\n\n'
        'data: {"choices":[{"delta":{"content":"4"}}]}\n\n'
        "data: [DONE]\n\n"
    )
    return httpx.Response(200, content=lines.encode())


def test_chat_stream_str_path_carries_no_reasoning() -> None:
    c = _reasoning_client(_reasoning_sse_handler)
    text = "".join(c.chat([{"role": "user", "content": "2+2?"}], stream=True))
    assert text == "4"


def test_chat_stream_items_yields_reasoning_deltas_then_text() -> None:
    c = _reasoning_client(_reasoning_sse_handler)
    items = [i for i in c.chat_stream_items([{"role": "user", "content": "2+2?"}])]
    assert [i for i in items if isinstance(i, (str, ReasoningDelta))] == [
        ReasoningDelta("hmm "),
        ReasoningDelta("ok"),
        "4",
    ]


def _unterminated_reasoning_sse_handler(request: httpx.Request) -> httpx.Response:
    # Reasoning streams but the answer never starts (e.g. token budget exhausted).
    lines = 'data: {"choices":[{"delta":{"reasoning_content":"endless"}}]}\n\ndata: [DONE]\n\n'
    return httpx.Response(200, content=lines.encode())


def test_chat_stream_items_unterminated_reasoning_has_no_answer_text() -> None:
    c = _reasoning_client(_unterminated_reasoning_sse_handler)
    items = list(c.chat_stream_items([{"role": "user", "content": "q"}]))
    assert [i for i in items if isinstance(i, (str, ReasoningDelta))] == [ReasoningDelta("endless")]


def test_chat_stream_items_splits_think_tags_split_across_chunks() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        lines = (
            'data: {"choices":[{"delta":{"content":"<thi"}}]}\n\n'
            'data: {"choices":[{"delta":{"content":"nk>plan</think>ans"}}]}\n\n'
            'data: {"choices":[{"delta":{"content":"wer"}}]}\n\n'
            "data: [DONE]\n\n"
        )
        return httpx.Response(200, content=lines.encode())

    items = list(_reasoning_client(handler).chat_stream_items([{"role": "user", "content": "q"}]))
    parts = [i for i in items if isinstance(i, (str, ReasoningDelta))]
    assert "".join(i.text for i in parts if isinstance(i, ReasoningDelta)) == "plan"
    assert "".join(i for i in parts if isinstance(i, str)) == "answer"


def test_chat_result_usage_keeps_the_reasoning_token_count() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = {
            "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
            "usage": {
                "prompt_tokens": 5,
                "completion_tokens": 30,
                "completion_tokens_details": {"reasoning_tokens": 22},
            },
        }
        return httpx.Response(200, json=body)

    result = _reasoning_client(handler).chat_result([{"role": "user", "content": "q"}])
    assert result.usage.reasoning_tokens == 22
    assert result.usage.completion_tokens == 30


def test_chat_result_usage_reasoning_tokens_default_to_zero_when_the_engine_omits_them() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = {
            "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 3},
        }
        return httpx.Response(200, json=body)

    result = _reasoning_client(handler).chat_result([{"role": "user", "content": "q"}])
    assert result.usage.reasoning_tokens == 0


def test_stream_usage_frame_keeps_the_reasoning_token_count() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        lines = (
            'data: {"choices":[{"delta":{"content":"4"}}]}\n\n'
            'data: {"choices":[],"usage":{"prompt_tokens":5,"completion_tokens":9,'
            '"completion_tokens_details":{"reasoning_tokens":7}}}\n\n'
            "data: [DONE]\n\n"
        )
        return httpx.Response(200, content=lines.encode())

    items = list(_reasoning_client(handler).chat_stream_items([{"role": "user", "content": "q"}]))
    usage = [i for i in items if isinstance(i, TokenUsage)]
    assert [u.reasoning_tokens for u in usage] == [7]


def _streamed_body_handler(request: httpx.Request) -> httpx.Response:
    """Serve the chat stream as a streamed body, so httpx does not read it on arrival."""
    if request.url.path == "/v1/chat/completions" and json.loads(request.content).get("stream"):
        return httpx.Response(200, content=iter([_STREAM_BODY.encode()]))
    return _handler(request)


def test_stream_tracks_the_live_response_until_drained() -> None:
    """The SSE response is registered while iterating and dropped when done."""
    client = _client(_streamed_body_handler)
    tokens = client.chat([{"role": "user", "content": "hi"}], stream=True)
    assert next(tokens) == "He"
    assert len(client._active_streams) == 1
    assert "".join(tokens) == "llo"
    assert client._active_streams == set()


def test_abort_streams_closes_registered_responses() -> None:
    from unittest.mock import MagicMock

    client = _client()
    resp = MagicMock()
    resp.extensions = {}
    client._active_streams.add(resp)
    client.abort_streams()
    resp.close.assert_called_once_with()


@pytest.mark.parametrize("windows", [True, False], ids=["windows", "posix"])
def test_abort_streams_shuts_down_the_socket_closes_it_on_windows_and_leaves_the_response(
    monkeypatch: pytest.MonkeyPatch, windows: bool
) -> None:
    """On Windows a shutdown ends no read that waits, so the socket is closed after it there."""
    import socket
    from unittest.mock import MagicMock, call

    from lilbee.providers.fleet import client as client_mod

    monkeypatch.setattr(client_mod, "_CLOSE_AFTER_SHUTDOWN", windows)
    client = _client()
    resp = MagicMock()
    sock = resp.extensions.get.return_value.get_extra_info.return_value
    client._active_streams.add(resp)
    client.abort_streams()
    resp.extensions.get.assert_called_once_with("network_stream")
    resp.extensions.get.return_value.get_extra_info.assert_called_once_with("socket")
    closes = [call.close()] if windows else []
    assert sock.mock_calls == [call.shutdown(socket.SHUT_RDWR), *closes]
    resp.close.assert_not_called()


def test_the_socket_is_closed_after_a_shutdown_only_on_windows() -> None:
    import sys

    from lilbee.providers.fleet import client as client_mod

    assert client_mod._CLOSE_AFTER_SHUTDOWN is (sys.platform == "win32")


def test_an_aborted_stream_on_windows_closes_its_socket_so_the_next_read_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The abort closes the stream's real socket, and the reader's next read is a read error.

    The socket has a read timeout, as every stream's does. On Windows a read on such a socket
    after a shutdown alone waits for the server; on a closed socket it fails at once.
    """
    from lilbee.providers.fleet import client as client_mod

    monkeypatch.setattr(client_mod, "_CLOSE_AFTER_SHUTDOWN", True)
    server = _HeadersOnlyServer()
    http = httpx.Client(base_url=server.url, timeout=httpx.Timeout(30.0))
    client = LlamaServerClient(
        server.url, "test-model", http=http, profile=LLAMA.request_profile(WorkerRole.CHAT)
    )
    with http.stream("POST", "/v1/chat/completions", json={"stream": True}) as resp:
        client._abortable(resp)
        sock = resp.extensions["network_stream"].get_extra_info("socket")
        client.abort_streams()
        assert sock.fileno() == -1
        with pytest.raises(httpx.ReadError):
            next(resp.iter_raw())
    server.close()


def test_abort_streams_survives_close_errors() -> None:
    """A response that fails to close must not break the sweep."""
    from unittest.mock import MagicMock

    client = _client()
    failing, healthy = MagicMock(), MagicMock()
    failing.extensions = healthy.extensions = {}
    failing.close.side_effect = RuntimeError("already closed")
    client._active_streams.update({failing, healthy})
    client.abort_streams()  # must not raise
    healthy.close.assert_called_once_with()


@pytest.mark.parametrize("windows", [True, False], ids=["windows", "posix"])
def test_abort_streams_closes_the_response_when_the_shutdown_fails(
    monkeypatch: pytest.MonkeyPatch, windows: bool
) -> None:
    """A shutdown that raises ENOTCONN closes the response and not the socket, on every OS."""
    import errno
    import socket
    from unittest.mock import MagicMock, call

    from lilbee.providers.fleet import client as client_mod

    monkeypatch.setattr(client_mod, "_CLOSE_AFTER_SHUTDOWN", windows)
    client = _client()
    resp = MagicMock()
    sock = resp.extensions.get.return_value.get_extra_info.return_value
    sock.shutdown.side_effect = OSError(errno.ENOTCONN, "not connected")
    client._active_streams.add(resp)
    client.abort_streams()
    assert sock.mock_calls == [call.shutdown(socket.SHUT_RDWR)]
    resp.close.assert_called_once_with()


class _ReleaseHookLock:
    """A lock that runs a hook once, on the given thread, right after a release."""

    def __init__(self, thread_id: int, hook: Callable[[], None]) -> None:
        self._lock = threading.Lock()
        self._thread_id = thread_id
        self._hook: Callable[[], None] | None = hook

    def __enter__(self) -> None:
        self._lock.acquire()

    def __exit__(self, *_exc: object) -> None:
        self._lock.release()
        if self._hook is not None and threading.get_ident() == self._thread_id:
            hook, self._hook = self._hook, None
            hook()


def test_abort_streams_never_shuts_a_socket_the_reader_already_released(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A reader that finishes while an abort runs gets no shutdown on its pooled socket.

    The abort's first lock release lets the reader leave the registry and
    finish before the abort goes on; every shutdown must then target a
    response that is still registered.
    """
    from unittest.mock import MagicMock

    client = _client()
    resp = MagicMock(is_closed=False)
    resp.stream = MagicMock(spec=httpx.SyncByteStream)
    sock = resp.extensions.get.return_value.get_extra_info.return_value
    still_registered: list[bool] = []
    sock.shutdown.side_effect = lambda _how: still_registered.append(resp in client._active_streams)
    registered = threading.Event()
    abort_released = threading.Event()
    reader_done = threading.Event()

    def _let_the_reader_finish() -> None:
        abort_released.set()
        assert reader_done.wait(timeout=10)

    monkeypatch.setattr(
        client, "_in_flight_lock", _ReleaseHookLock(threading.get_ident(), _let_the_reader_finish)
    )

    def _read() -> None:
        client._abortable(resp)
        registered.set()
        abort_released.wait(timeout=10)
        resp.stream.close()  # what the response's own close calls
        reader_done.set()

    reader = threading.Thread(target=_read, daemon=True)
    reader.start()
    assert registered.wait(timeout=10)
    client.abort_streams()
    reader.join(timeout=10)
    assert reader_done.is_set()
    assert client._active_streams == set()
    assert still_registered == [True]


def test_chat_stream_items_requests_return_progress() -> None:
    """The stream request opts into the engine's prefill-progress frames."""
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/chat/completions":
            seen.update(json.loads(request.content))
            return httpx.Response(200, text="data: [DONE]\n\n")
        return httpx.Response(404)

    list(_client(handler).chat_stream_items([{"role": "user", "content": "hi"}]))
    assert seen["return_progress"] is True


def _prefill_client(handler, events: list) -> LlamaServerClient:
    """A probed-lenient client whose constructor carries the prefill callback."""
    http = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://gpu0")
    client = LlamaServerClient(
        "http://gpu0",
        "test-model",
        http=http,
        on_prefill=events.append,
        profile=LLAMA.request_profile(WorkerRole.CHAT),
    )
    client._needs_alternation = False
    return client


def test_chat_stream_prefill_progress_reaches_callback_not_the_frames() -> None:
    """Progress chunks drive on_prefill and never surface as stream frames.

    The callback sees each (processed, total) and then None at the FIRST
    generated token, not at stream end: pulled one frame at a time, the clear
    has already landed while later frames are still pending.
    """
    body = (
        'data: {"choices":[{"delta":{"content":""}}],'
        '"prompt_progress":{"total":320,"cache":0,"processed":128,"time_ms":50}}\n\n'
        'data: {"choices":[{"delta":{"content":""}}],'
        '"prompt_progress":{"total":320,"cache":0,"processed":320,"time_ms":90}}\n\n'
        'data: {"choices":[{"delta":{"content":"Hi"}}]}\n\n'
        'data: {"choices":[{"delta":{"content":" there"}}]}\n\n'
        "data: [DONE]\n\n"
    )

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/chat/completions":
            return httpx.Response(200, text=body)
        return httpx.Response(404)

    events: list[tuple[int, int] | None] = []
    stream = client_iter = iter(
        _prefill_client(handler, events).chat_stream_items([{"role": "user", "content": "hi"}])
    )
    first = next(client_iter)
    assert first == "Hi"
    assert events == [(128, 320), (320, 320), None]
    assert list(stream) == [" there"]
    assert events == [(128, 320), (320, 320), None]


def test_chat_stream_prefill_cleared_when_the_stream_ends_without_a_token() -> None:
    """A stream that ends mid-prefill (death or truncation) still clears the reading."""
    body = (
        'data: {"choices":[{"delta":{"content":""}}],'
        '"prompt_progress":{"total":320,"cache":0,"processed":128,"time_ms":50}}\n\n'
        "data: [DONE]\n\n"
    )

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/chat/completions":
            return httpx.Response(200, text=body)
        return httpx.Response(404)

    events: list[tuple[int, int] | None] = []
    list(_prefill_client(handler, events).chat_stream_items([{"role": "user", "content": "hi"}]))
    assert events == [(128, 320), None]


class TestPrefillProgressParsing:
    @pytest.mark.parametrize(
        "line,expected",
        [
            ('data: {"prompt_progress":{"total":320,"cache":0,"processed":128}}', (128, 320)),
            ("data: not-json prompt_progress", None),
            ('data: {"prompt_progress":"128/320"}', None),
            ('data: {"prompt_progress":{"total":320}}', None),
            ('data: {"prompt_progress":{"total":"a","processed":"b"}}', None),
            ('data: {"choices":[{"delta":{"content":"hi"}}]}', None),
            ('{"prompt_progress":{"total":320,"processed":128}}', None),
        ],
        ids=[
            "well-formed",
            "unparseable-json",
            "non-mapping-progress",
            "missing-processed",
            "non-numeric-counts",
            "ordinary-token-line",
            "no-data-prefix",
        ],
    )
    def test_parses_only_well_formed_progress_lines(self, line, expected) -> None:
        from lilbee.providers.fleet.client import _prefill_progress

        assert _prefill_progress(line) == expected


def test_count_chat_prompt_tokens_renders_then_tokenizes() -> None:
    """The counted text is the template's render, with its special tokens parsed."""
    seen: dict[str, dict] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if request.url.path.endswith("/apply-template"):
            seen["render"] = body
            return httpx.Response(200, json={"prompt": "<|im_start|>user\nhi<|im_end|>\n"})
        if request.url.path.endswith("/tokenize"):
            seen["tokenize"] = body
            return httpx.Response(200, json={"tokens": [1, 2, 3, 4, 5]})
        raise AssertionError(f"unexpected route {request.url.path}")

    messages = [{"role": "user", "content": "hi"}]
    tools = [{"type": "function", "function": {"name": "search"}}]
    count = _client(handler).count_chat_prompt_tokens(
        messages, tools=tools, tool_choice="auto", options={"chat_template_kwargs": {"a": 1}}
    )

    assert count == 5
    assert seen["render"]["messages"] == messages
    assert seen["render"]["tools"] == tools
    assert seen["render"]["tool_choice"] == "auto"
    assert seen["render"]["chat_template_kwargs"] == {"a": 1}
    assert seen["tokenize"]["content"] == "<|im_start|>user\nhi<|im_end|>\n"
    assert seen["tokenize"]["parse_special"] is True


def test_count_chat_prompt_tokens_reports_an_engine_without_the_route() -> None:
    """An engine too old to render the prompt lets the caller estimate instead."""

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/apply-template"):
            return httpx.Response(404, text="File Not Found")
        raise AssertionError("must not tokenize without a rendered prompt")

    with pytest.raises(NotImplementedError, match="apply-template"):
        _client(handler).count_chat_prompt_tokens([{"role": "user", "content": "hi"}])


def test_count_chat_prompt_tokens_reports_a_proxy_that_refuses_the_method() -> None:
    """A proxy answering 405 carries no render route either, so the caller estimates."""

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/apply-template"):
            return httpx.Response(405, json={"error": {"message": "method not allowed"}})
        raise AssertionError("must not tokenize without a rendered prompt")

    with pytest.raises(NotImplementedError, match="apply-template"):
        _client(handler).count_chat_prompt_tokens([{"role": "user", "content": "hi"}])


def test_count_chat_prompt_tokens_surfaces_an_unroutable_model() -> None:
    """A proxy that cannot route the model is an error, not a missing route."""

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/apply-template"):
            return httpx.Response(404, json={"error": {"message": "model not found"}})
        raise AssertionError("must not tokenize without a rendered prompt")

    with pytest.raises(ProviderError, match="model not found"):
        _client(handler).count_chat_prompt_tokens([{"role": "user", "content": "hi"}])


def test_count_chat_prompt_tokens_surfaces_a_template_rejection() -> None:
    """A body the template refuses is a bad request, not a missing capability."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json={"error": {"message": "template rejected the messages"}})

    with pytest.raises(ProviderError, match="template rejected"):
        _client(handler).count_chat_prompt_tokens([{"role": "assistant", "content": "hi"}])


def test_count_chat_prompt_tokens_renders_what_the_chat_call_sends() -> None:
    """A template that needs alternation gets the same messages on both paths.

    The chat call is the control: it shows the template answers this exchange,
    so a count-path failure would be a difference between the paths rather than
    a request the template refuses outright.
    """
    rendered: list[list[dict]] = []
    chat_sent: list[list[dict]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/apply-template"):
            messages = json.loads(request.content)["messages"]
            if _template_rejects(messages):
                return httpx.Response(400, json={"error": {"message": _ALTERNATION_BODY}})
            rendered.append(messages)
            return httpx.Response(200, json={"prompt": "<|im_start|>ok<|im_end|>\n"})
        if path.endswith("/tokenize"):
            return httpx.Response(200, json={"tokens": [1, 2, 3]})
        if path == "/v1/chat/completions" and not _is_probe(request):
            chat_sent.append(json.loads(request.content)["messages"])
        return _strict_alternation_handler(request)

    client = _unprobed_client(handler)
    count = client.count_chat_prompt_tokens(_TOOL_LOOP_MESSAGES)
    chat = client.chat_result(_TOOL_LOOP_MESSAGES)

    assert count == 3
    assert chat.text == "ok"
    assert client._needs_alternation is True
    assert rendered[-1] == chat_sent[-1]
    assert "tool" not in [m["role"] for m in rendered[-1]]


def test_chat_abortable_stops_reading_once_the_run_is_cancelled() -> None:
    """A cancel set mid-stream closes the response and frees the slot."""
    from unittest.mock import MagicMock

    async def trickle(_request: httpx.Request) -> httpx.Response:
        async def frames():
            yield b'data: {"choices":[{"delta":{"content":"a"}}]}\n\n'
            await asyncio.sleep(10.0)
            yield b"data: [DONE]\n\n"

        return httpx.Response(200, content=frames())

    client = _client(trickle)
    cancel = MagicMock()
    cancel.is_set.side_effect = [False, False, True]
    started = time.monotonic()
    with pytest.raises(TaskCancelledError):
        client.chat_abortable([{"role": "user", "content": "hi"}], deadline_s=5.0, cancel=cancel)
    assert time.monotonic() - started < 2.0
    assert client.in_flight == 0


class _LoopbackServer:
    """A one-connection loopback server; a subclass writes ``_serve``."""

    def __init__(self) -> None:
        import socket

        self._sock = socket.socket()
        self._sock.bind(("127.0.0.1", 0))
        self._sock.listen(1)
        self.url = f"http://127.0.0.1:{self._sock.getsockname()[1]}"
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    def _serve(self) -> None:
        raise NotImplementedError

    def close(self) -> None:
        self._thread.join(timeout=5)
        self._sock.close()


class _ClosingServer(_LoopbackServer):
    """A loopback server that answers a chat stream, then closes mid-body.

    ``frames`` is the number of SSE frames it sends before it drops the socket
    without the closing chunk, as an engine does when its owner moves its group.
    ``mode`` ``"reset"`` drops the socket with a reset. ``"silent"`` keeps it open
    and sends nothing more, so the client read times out.
    """

    def __init__(self, frames: int, mode: str = "close") -> None:
        self._frames = frames
        self._mode = mode
        self._release = threading.Event()
        super().__init__()

    def _serve(self) -> None:
        import socket
        import struct

        conn, _ = self._sock.accept()
        with conn:
            conn.recv(65536)
            conn.sendall(
                b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                b"Transfer-Encoding: chunked\r\n\r\n"
            )
            for _ in range(self._frames):
                frame = b'data: {"choices":[{"delta":{"content":"Hi"}}]}\n\n'
                conn.sendall(f"{len(frame):x}\r\n".encode() + frame + b"\r\n")
            if self._mode == "silent":
                self._release.wait(timeout=5)
            elif self._mode == "reset":
                time.sleep(0.05)
                conn.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
            else:
                time.sleep(0.05)

    def close(self) -> None:
        self._release.set()
        super().close()


class _HeadersOnlyServer(_LoopbackServer):
    """A loopback server that sends a chat stream's headers and then no body.

    It then waits for the client to leave and sets ``client_gone`` when its
    read sees the connection close.
    """

    def __init__(self) -> None:
        self.client_gone = threading.Event()
        super().__init__()

    def _serve(self) -> None:
        conn, _ = self._sock.accept()
        with conn:
            conn.settimeout(30)
            conn.recv(65536)
            conn.sendall(
                b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                b"Transfer-Encoding: chunked\r\n\r\n"
            )
            with contextlib.suppress(OSError):
                while conn.recv(65536):  # the rest of the request, then the client's FIN
                    pass
                self.client_gone.set()


def test_abort_streams_wakes_a_reader_blocked_after_headers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A cancel stops a read that waits on a silent body and drops the connection."""
    server = _HeadersOnlyServer()
    http = httpx.Client(base_url=server.url, timeout=httpx.Timeout(30.0))
    client = LlamaServerClient(
        server.url, "test-model", http=http, profile=LLAMA.request_profile(WorkerRole.CHAT)
    )
    client._needs_alternation = False
    registered = threading.Event()
    register = client._abortable

    def _register_then_signal(resp: httpx.Response) -> None:
        register(resp)
        registered.set()

    monkeypatch.setattr(client, "_abortable", _register_then_signal)
    reader_done = threading.Event()
    caught: list[BaseException] = []

    def _read() -> None:
        try:
            list(client.chat_stream_items([{"role": "user", "content": "hi"}]))
        except BaseException as exc:
            caught.append(exc)
        finally:
            reader_done.set()

    reader = threading.Thread(target=_read, daemon=True)
    reader.start()
    assert registered.wait(timeout=10)
    client.abort_streams()
    assert reader_done.wait(timeout=10)
    assert server.client_gone.wait(timeout=10)
    server.close()
    assert len(caught) == 1
    assert isinstance(caught[0], httpx.TransportError)
    assert not isinstance(caught[0], httpx.TimeoutException)
    assert client._active_streams == set()


class _KeepAliveServer:
    """A loopback server that answers each request on a connection with a whole SSE body.

    ``accepted`` counts connections, so a test sees whether a request reused a pooled one.
    """

    _BODY = b'data: {"choices":[{"delta":{"content":"Hi"}}]}\n\ndata: [DONE]\n\n'

    def __init__(self) -> None:
        import socket

        self.accepted = 0
        self._sock = socket.socket()
        self._sock.bind(("127.0.0.1", 0))
        self._sock.listen(4)
        self.url = f"http://127.0.0.1:{self._sock.getsockname()[1]}"
        threading.Thread(target=self._accept, daemon=True).start()

    def _accept(self) -> None:
        while True:
            try:
                conn, _ = self._sock.accept()
            except OSError:
                return
            self.accepted += 1
            threading.Thread(target=self._serve, args=(conn,), daemon=True).start()

    def _serve(self, conn) -> None:
        import re

        head = (
            b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
            + f"Content-Length: {len(self._BODY)}\r\n\r\n".encode()
        )
        buf = b""
        with conn, contextlib.suppress(OSError):
            while True:
                while b"\r\n\r\n" not in buf:
                    chunk = conn.recv(65536)
                    if not chunk:
                        return
                    buf += chunk
                request_head, _, buf = buf.partition(b"\r\n\r\n")
                match = re.search(rb"(?i)content-length:\s*(\d+)", request_head)
                length = int(match.group(1)) if match else 0
                while len(buf) < length:
                    chunk = conn.recv(65536)
                    if not chunk:
                        return
                    buf += chunk
                buf = buf[length:]
                conn.sendall(head + self._BODY)

    def close(self) -> None:
        self._sock.close()


_READ_LOOPS: dict[str, Callable[[LlamaServerClient], list[object]]] = {
    "chat_stream_items": lambda c: list(c.chat_stream_items([{"role": "user", "content": "hi"}])),
    "chat_stream": lambda c: list(c.chat([{"role": "user", "content": "hi"}], stream=True)),
}


def _spy_on_connection_release(
    monkeypatch: pytest.MonkeyPatch,
    client: LlamaServerClient,
    after: Callable[[], None] = lambda: None,
) -> list[tuple[bool, bool]]:
    """Record ``(pooled, registered)`` each time httpcore ends a response on its connection.

    ``pooled`` is whether httpcore keeps the connection for reuse; ``registered`` is
    whether the client still exposes a response to ``abort_streams`` at that moment.
    ``after`` runs once the connection is released.
    """
    import h11
    from httpcore._sync import http11

    seen: list[tuple[bool, bool]] = []
    original = http11.HTTP11Connection._response_closed

    def _spy(conn: http11.HTTP11Connection) -> None:
        state = conn._h11_state
        pooled = state.our_state is h11.DONE and state.their_state is h11.DONE
        seen.append((pooled, bool(client._active_streams)))
        original(conn)
        after()

    monkeypatch.setattr(http11.HTTP11Connection, "_response_closed", _spy)
    return seen


@pytest.mark.parametrize("loop", sorted(_READ_LOOPS))
def test_a_finished_stream_leaves_the_abort_registry_before_its_connection_is_pooled(
    monkeypatch: pytest.MonkeyPatch, loop: str
) -> None:
    """httpx closes the response at its last chunk, inside the read loop; it deregisters first."""
    server = _KeepAliveServer()
    client = _real_client(server.url)
    seen = _spy_on_connection_release(monkeypatch, client)
    try:
        assert _READ_LOOPS[loop](client)
    finally:
        client._http.close()
        server.close()
    assert seen == [(True, False)]
    assert client._active_streams == set()


@pytest.mark.parametrize("loop", sorted(_READ_LOOPS))
def test_a_late_abort_after_a_finished_stream_spares_the_pooled_connection(
    monkeypatch: pytest.MonkeyPatch, loop: str
) -> None:
    """An abort that lands right after a normal end leaves the next request its connection."""
    server = _KeepAliveServer()
    client = _real_client(server.url)
    aborts: list[None] = []

    def _late_abort() -> None:
        if not aborts:
            aborts.append(None)
            client.abort_streams()

    _spy_on_connection_release(monkeypatch, client, after=_late_abort)
    try:
        first = _READ_LOOPS[loop](client)
        second = _READ_LOOPS[loop](client)
    finally:
        client._http.close()
        server.close()
    assert aborts == [None]
    assert first == second
    assert first
    assert server.accepted == 1


def test_a_stream_closed_early_leaves_the_registry_before_its_connection_closes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A generator closed mid-stream deregisters before httpcore drops the unfinished connection."""
    server = _KeepAliveServer()
    client = _real_client(server.url)
    seen = _spy_on_connection_release(monkeypatch, client)
    tokens = client.chat([{"role": "user", "content": "hi"}], stream=True)
    try:
        assert next(tokens) == "Hi"
    finally:
        tokens.close()
        client._http.close()
        server.close()
    assert seen == [(False, False)]
    assert client._active_streams == set()


def test_abort_streams_closes_a_socketless_stream_outside_the_registry_lock() -> None:
    """The fallback close deregisters under the registry lock, so the sweep must not hold it."""
    client = _client(_streamed_body_handler)
    tokens = client.chat([{"role": "user", "content": "hi"}], stream=True)
    assert next(tokens) == "He"
    assert len(client._active_streams) == 1
    aborter = threading.Thread(target=client.abort_streams, daemon=True)
    aborter.start()
    aborter.join(timeout=10)
    assert not aborter.is_alive()
    assert client._active_streams == set()
    tokens.close()


def test_abortable_stream_closes_its_inner_stream_once() -> None:
    """Two closes that race past httpx's own closed check release the connection once."""
    from unittest.mock import MagicMock

    from lilbee.providers.fleet.client import _AbortableStream

    client = _client()
    resp = MagicMock()
    inner = MagicMock(spec=httpx.SyncByteStream)
    inner.__iter__.return_value = iter([b"a", b"b"])
    stream = _AbortableStream(inner, resp, client)
    client._active_streams.add(resp)
    assert list(stream) == [b"a", b"b"]
    stream.close()
    stream.close()
    inner.close.assert_called_once_with()
    assert client._active_streams == set()


def test_a_response_read_whole_on_arrival_is_not_registered() -> None:
    """A closed response has no connection to abort and no close left to deregister it."""
    client = _client()
    assert list(client.chat([{"role": "user", "content": "hi"}], stream=True)) == ["He", "llo"]
    assert client._active_streams == set()


def _real_client(url: str) -> LlamaServerClient:
    client = LlamaServerClient(
        url,
        "test-model",
        http=httpx.Client(base_url=url),
        profile=LLAMA.request_profile(WorkerRole.CHAT),
    )
    client._needs_alternation = False
    return client


def test_stream_cut_after_first_frame_says_the_answer_is_cut() -> None:
    server = _ClosingServer(frames=2)
    stream = _real_client(server.url).chat_stream_items([{"role": "user", "content": "hi"}])
    assert next(stream) == "Hi"
    with pytest.raises(StreamInterruptedError) as caught:
        list(stream)
    server.close()
    assert "stopped answering" in str(caught.value)
    assert "restarted" not in str(caught.value)
    assert "Send your message again" in str(caught.value)
    assert not isinstance(caught.value, httpx.HTTPError)
    assert not is_connection_failure(caught.value)
    assert isinstance(caught.value.__cause__, httpx.TransportError)


def test_stream_cut_by_a_read_timeout_keeps_its_cause_and_text() -> None:
    """The engine is alive but silent: nothing restarted, and the text says so."""
    server = _ClosingServer(frames=1, mode="silent")
    http = httpx.Client(base_url=server.url, timeout=httpx.Timeout(0.2))
    client = LlamaServerClient(
        server.url, "test-model", http=http, profile=LLAMA.request_profile(WorkerRole.CHAT)
    )
    client._needs_alternation = False
    stream = client.chat_stream_items([{"role": "user", "content": "hi"}])
    assert next(stream) == "Hi"
    with pytest.raises(StreamInterruptedError) as caught:
        list(stream)
    server.close()
    assert isinstance(caught.value.__cause__, httpx.ReadTimeout)
    assert "stopped answering" in str(caught.value)
    assert "restarted" not in str(caught.value)


def test_stream_cut_by_a_reset_keeps_its_cause_and_text() -> None:
    server = _ClosingServer(frames=1, mode="reset")
    stream = _real_client(server.url).chat_stream_items([{"role": "user", "content": "hi"}])
    assert next(stream) == "Hi"
    with pytest.raises(StreamInterruptedError) as caught:
        list(stream)
    server.close()
    assert isinstance(caught.value.__cause__, httpx.TransportError)
    assert "stopped answering" in str(caught.value)
    assert "restarted" not in str(caught.value)


class _CleanEndServer(_LoopbackServer):
    """A loopback server whose chat body ends cleanly, with the chosen closing frames.

    It sends one text frame, then ``finish`` and ``sentinel`` as asked, then the
    chunked terminator. A proxy that outlives a killed engine ends its body like
    this when ``finish`` and ``sentinel`` are both off.
    """

    def __init__(self, *, finish: bool, sentinel: bool, text: bool = True) -> None:
        self._text = text
        self._finish = finish
        self._sentinel = sentinel
        super().__init__()

    def _serve(self) -> None:
        conn, _ = self._sock.accept()
        with conn:
            conn.recv(65536)
            conn.sendall(
                b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                b"Transfer-Encoding: chunked\r\n\r\n"
            )
            frames = [b'data: {"choices":[{"delta":{"content":"Hi"}}]}\n\n'] if self._text else []
            if self._finish:
                frames.append(b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n')
            if self._sentinel:
                frames.append(b"data: [DONE]\n\n")
            for frame in frames:
                conn.sendall(f"{len(frame):x}\r\n".encode() + frame + b"\r\n")
            conn.sendall(b"0\r\n\r\n")
            # Close only after the client has read the body, so no reset hides it.
            conn.settimeout(1.0)
            with contextlib.suppress(OSError):
                conn.recv(65536)


@pytest.mark.parametrize(
    ("finish", "sentinel"), [(True, True), (True, False), (False, True)], ids=lambda v: str(v)
)
def test_stream_with_a_finish_or_a_sentinel_ends_as_complete(finish: bool, sentinel: bool) -> None:
    server = _CleanEndServer(finish=finish, sentinel=sentinel)
    items = list(_real_client(server.url).chat_stream_items([{"role": "user", "content": "hi"}]))
    server.close()
    assert items[0] == "Hi"
    assert any(isinstance(i, StreamFinish) for i in items) is finish


def test_stream_ending_with_no_finish_and_no_sentinel_is_cut() -> None:
    server = _CleanEndServer(finish=False, sentinel=False)
    stream = _real_client(server.url).chat_stream_items([{"role": "user", "content": "hi"}])
    assert next(stream) == "Hi"
    with pytest.raises(StreamInterruptedError) as caught:
        list(stream)
    server.close()
    assert "The model server stopped answering and the answer is cut." in str(caught.value)
    assert "Send your message again." in str(caught.value)


def test_stream_with_no_frame_at_all_is_an_error_not_a_cut_answer() -> None:
    server = _CleanEndServer(finish=False, sentinel=False, text=False)
    with pytest.raises(ProviderError, match="stopped before it answered") as caught:
        list(_real_client(server.url).chat_stream_items([{"role": "user", "content": "hi"}]))
    server.close()
    assert not isinstance(caught.value, StreamInterruptedError)


def test_stream_cut_before_first_frame_keeps_the_transport_error() -> None:
    """Nothing was sent, so the caller can still rediscover the engine and retry."""
    server = _ClosingServer(frames=0)
    stream = _real_client(server.url).chat_stream_items([{"role": "user", "content": "hi"}])
    with pytest.raises(httpx.TransportError):
        next(stream)
    server.close()


def _no_route_client(handler, cap: int | None = None, **changes) -> LlamaServerClient:
    """A client whose engine has no tokenize or detokenize route, plus any other profile changes."""
    profile = dataclasses.replace(
        LLAMA.request_profile(WorkerRole.EMBED), tokenize_path=None, detokenize_path=None, **changes
    )
    http = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://gpu0")
    return LlamaServerClient("http://gpu0", "m", http=http, token_cap=cap, profile=profile)


def test_embed_without_tokenize_route_truncates_by_characters() -> None:
    posts: list[str] = []
    sent: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        posts.append(request.url.path)
        sent.extend(json.loads(request.content)["input"])
        return httpx.Response(200, json=_embed_body([[0.5]]))

    out = _no_route_client(handler, cap=4).embed(["x" * 100])
    assert _as_lists(out) == [[0.5]]
    assert posts == ["/v1/embeddings"]
    assert sent == ["x" * 12]


def test_embed_without_tokenize_route_keeps_input_within_cap() -> None:
    sent: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.extend(json.loads(request.content)["input"])
        return httpx.Response(200, json=_embed_body([[0.5]]))

    _no_route_client(handler, cap=4).embed(["x" * 12])
    assert sent == ["x" * 12]


def _overflowing_handler(calls: list[list[str]]):
    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(json.loads(request.content)["input"])
        return httpx.Response(400, json={"error": {"type": "exceed_context_size_error"}})

    return handler


def test_embed_without_tokenize_route_raises_the_overflow_without_a_resend() -> None:
    from lilbee.providers.base import ProviderErrorKind

    calls: list[list[str]] = []
    with pytest.raises(ProviderError) as excinfo:
        _no_route_client(_overflowing_handler(calls), cap=4).embed(["x" * 12])
    assert excinfo.value.kind is ProviderErrorKind.CONTEXT_OVERFLOW
    assert calls == [["x" * 12]]


def test_rerank_without_tokenize_route_names_the_missing_route() -> None:
    calls: list[list[str]] = []
    client = _no_route_client(_overflowing_handler(calls), cap=100)
    client._rerank_pair = _TEST_PAIR
    with pytest.raises(NotImplementedError, match="no tokenize route"):
        client.rerank("q", ["alpha"])
    assert calls == []


def test_tokenize_without_tokenize_route_names_the_missing_route() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError(f"no request expected, got {request.url.path}")

    with pytest.raises(NotImplementedError, match="no tokenize route"):
        _no_route_client(handler)._tokenize("hello")


def test_embed_with_tokenize_but_no_detokenize_route_names_the_missing_route() -> None:
    paths: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        paths.append(request.url.path)
        if request.url.path.endswith("/tokenize"):
            return httpx.Response(200, json={"tokens": list(range(20))})
        raise AssertionError(f"no request expected, got {request.url.path}")

    profile = dataclasses.replace(LLAMA.request_profile(WorkerRole.EMBED), detokenize_path=None)
    http = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://gpu0")
    client = LlamaServerClient("http://gpu0", "m", http=http, token_cap=4, profile=profile)
    with pytest.raises(NotImplementedError, match="no detokenize route"):
        client.embed(["x" * 100])
    assert paths == ["/upstream/m/tokenize"]


def test_embed_redo_after_overflow_sends_the_input_truncated_by_the_server_tokenizer() -> None:
    sent: list[list[str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/detokenize"):
            assert json.loads(request.content)["tokens"] == list(range(10))
            return httpx.Response(200, json={"content": "cut"})
        if path.endswith("/tokenize"):
            assert json.loads(request.content)["content"] == "dense"
            return httpx.Response(200, json={"tokens": list(range(20))})
        sent.append(json.loads(request.content)["input"])
        if len(sent) == 1:
            return httpx.Response(400, json={"error": {"type": "exceed_context_size_error"}})
        return httpx.Response(200, json=_embed_body([[0.5]]))

    out = _capped_client(handler, 10).embed(["dense"])
    assert _as_lists(out) == [[0.5]]
    assert sent == [["dense"], ["cut"]]


def test_rerank_does_not_resend_a_pair_the_server_refused() -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        return httpx.Response(400, json={"error": {"message": "exceed_context_size"}})

    with pytest.raises(ProviderError):
        _pair_client(handler, 10).rerank("q", ["dense"])
    assert calls == ["/upstream/m/v1/rerank"]


def test_count_text_tokens_without_tokenize_route_is_none() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError(f"no request expected, got {request.url.path}")

    assert _no_route_client(handler).count_text_tokens("x" * 10) is None
    assert _no_route_client(handler).count_chat_text_tokens("x" * 10) is None


def test_count_tokens_without_a_count_route_raises_not_implemented() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError(f"no request expected, got {request.url.path}")

    with pytest.raises(NotImplementedError, match="no token count route"):
        _no_route_client(handler).count_tokens("x" * 10)


@pytest.mark.parametrize(("text", "tokens"), [("x" * 10, 4), ("猫" * 10, 10), ("д" * 9, 6)])
def test_chunk_sizing_on_an_engine_with_no_count_route_uses_the_sizing_estimate(
    text: str, tokens: int
) -> None:
    from lilbee.data.extract.backends.tokenizer import LilbeeTokenizerBackend

    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError(f"no request expected, got {request.url.path}")

    backend = LilbeeTokenizerBackend(count_fn=_no_route_client(handler).count_tokens)
    assert backend.count_tokens(text) == tokens


def test_the_embed_window_on_an_engine_with_no_count_route_holds_the_bytes_bound() -> None:
    from unittest.mock import MagicMock

    from lilbee.app.services import set_services
    from lilbee.data.extract.chunk import bound_embed_tokens, count_embed_tokens

    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError(f"no request expected, got {request.url.path}")

    services = MagicMock()
    services.provider.count_tokens = _no_route_client(handler).count_tokens
    set_services(services)
    try:
        assert bound_embed_tokens("猫" * 10) == 30
        assert count_embed_tokens("猫" * 10) == 10
    finally:
        set_services(None)


def _tei_client(handler) -> LlamaServerClient:
    http = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://cpu0")
    return LlamaServerClient(
        "http://cpu0", "m", http=http, profile=TEI.request_profile(WorkerRole.EMBED)
    )


def test_tei_count_is_the_length_of_the_batch_route_token_list() -> None:
    sent: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append({"path": request.url.path, "body": json.loads(request.content)})
        return httpx.Response(200, json=[[{"id": i} for i in range(7)]])

    assert _tei_client(handler).count_tokens("hello world") == 7
    assert sent == [{"path": "/upstream/m/tokenize", "body": {"inputs": ["hello world"]}}]


def test_tei_count_retries_a_gateway_error(monkeypatch) -> None:
    monkeypatch.setattr("lilbee.providers.fleet.client.time.sleep", lambda _s: None)
    calls = {"n": 0}

    def handler(_request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(502, text="Bad Gateway")
        return httpx.Response(200, json=[[{"id": 1}, {"id": 2}]])

    assert _tei_client(handler).count_text_tokens("hi") == 2
    assert calls["n"] == 2


def test_tei_count_refuses_an_unexpected_body() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"tokens": [1]})

    with pytest.raises(ValueError, match="not a list of token lists"):
        _tei_client(handler).count_text_tokens("hi")


def test_count_chat_prompt_tokens_without_tokenize_route_asks_for_an_estimate() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError(f"no request expected, got {request.url.path}")

    with pytest.raises(NotImplementedError, match="no tokenize route"):
        _no_route_client(handler).count_chat_prompt_tokens([{"role": "user", "content": "hi"}])


def test_rerank_with_route_posts_query_and_texts_and_orders_scores_by_index() -> None:
    seen: list[tuple[str, dict[str, object]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.url.path, json.loads(request.content)))
        return httpx.Response(200, json=[{"index": 1, "score": 0.9}, {"index": 0, "score": 0.1}])

    client = _no_route_client(handler, rerank_path="/rerank", rerank_shape=RerankShape.TEXTS)
    scores = client.rerank("q", ["alpha", "beta"])
    assert scores == [0.1, 0.9]
    assert seen == [("/upstream/m/rerank", {"query": "q", "texts": ["alpha", "beta"]})]


def test_rerank_in_the_documents_shape_posts_cohere_fields_and_reads_relevance_scores() -> None:
    seen: list[tuple[str, dict[str, object]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.url.path, json.loads(request.content)))
        return httpx.Response(
            200,
            json={
                "results": [
                    {"index": 1, "relevance_score": 0.9},
                    {"index": 0, "relevance_score": 0.1},
                ]
            },
        )

    scores = _no_route_client(
        handler,
        rerank_path="/v3/rerank",
        rerank_shape=RerankShape.DOCUMENTS,
        rerank_model="default_model",
    ).rerank("q", ["alpha", "beta"])
    assert scores == [0.1, 0.9]
    assert seen == [
        (
            "/upstream/m/v3/rerank",
            {
                "model": "default_model",
                "query": "q",
                "documents": ["alpha", "beta"],
                "top_n": 2,
            },
        )
    ]


def test_rerank_in_the_documents_shape_without_a_model_name_sends_none() -> None:
    seen: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(200, json={"results": [{"index": 0, "relevance_score": 0.5}]})

    _no_route_client(handler, rerank_path="/v3/rerank", rerank_shape=RerankShape.DOCUMENTS).rerank(
        "q", ["alpha"]
    )
    assert "model" not in seen[0]


def test_rerank_in_the_documents_shape_refuses_an_answer_missing_a_candidate() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"results": [{"index": 0, "relevance_score": 0.5}]})

    with pytest.raises(ProviderError, match="one score for each of the 2 candidates"):
        _no_route_client(
            handler, rerank_path="/v3/rerank", rerank_shape=RerankShape.DOCUMENTS
        ).rerank("q", ["alpha", "beta"])


def test_rerank_with_route_splits_candidates_at_the_batch_limit() -> None:
    sizes: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        texts = json.loads(request.content)["texts"]
        sizes.append(len(texts))
        return httpx.Response(
            200, json=[{"index": i, "score": float(text)} for i, text in enumerate(texts)]
        )

    candidates = [str(i) for i in range(5)]
    client = _no_route_client(
        handler, rerank_path="/rerank", rerank_shape=RerankShape.TEXTS, batch_limit=2
    )
    scores = client.rerank("q", candidates)
    assert sizes == [2, 2, 1]
    assert scores == [0.0, 1.0, 2.0, 3.0, 4.0]


def test_rerank_of_a_cross_encoder_splits_pairs_at_the_batch_limit() -> None:
    sizes: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        documents = json.loads(request.content)["documents"]
        sizes.append(len(documents))
        return httpx.Response(200, json=_rank_body([float(len(text)) for text in documents]))

    candidates = ["a" * n for n in range(1, 6)]
    scores = _pair_client(handler, batch_limit=2).rerank("", candidates)
    assert sizes == [2, 2, 1]
    assert scores == [float(len(c)) for c in candidates]


def test_embed_raises_on_a_vector_count_mismatch() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_embed_body([[0.5]]))

    with pytest.raises(ProviderError, match="1 vectors for 2 inputs"):
        _client(handler).embed(["a", "b"])


def test_rerank_with_route_refuses_an_answer_missing_a_candidate() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=[{"index": 0, "score": 0.1}, {"index": 0, "score": 0.2}])

    client = _no_route_client(handler, rerank_path="/rerank", rerank_shape=RerankShape.TEXTS)
    with pytest.raises(ProviderError, match="one score for each of the 2 candidates"):
        client.rerank("q", ["alpha", "beta"])


def test_rerank_with_route_and_no_candidates_sends_nothing() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("no request expected")

    assert _no_route_client(handler, rerank_path="/rerank").rerank("q", []) == []


def test_llama_profile_keeps_tokenize_routes_and_has_no_rerank_route() -> None:
    profile = LLAMA.request_profile(WorkerRole.RERANK)
    assert (profile.tokenize_path, profile.detokenize_path) == ("/tokenize", "/detokenize")
    assert profile.rerank_path is None


_MESSAGES = [{"role": "user", "content": "hi"}]
_CHAT_CALLS = {
    "chat": lambda c, o: c.chat(_MESSAGES, options=o),
    "chat_stream": lambda c, o: list(c.chat(_MESSAGES, options=o, stream=True)),
    "chat_result": lambda c, o: c.chat_result(_MESSAGES, options=o),
    "chat_stream_items": lambda c, o: list(c.chat_stream_items(_MESSAGES, options=o)),
    "chat_abortable": lambda c, o: c.chat_abortable(_MESSAGES, options=o),
    "chat_tools": lambda c, o: c.chat_tools(_MESSAGES, tools=[], options=o),
}


def _body_sent_by(engine, call: str, seed: int = ChosenSeed(42), **extra) -> dict:
    """The chat body that *call* sends to *engine*'s server for an internal call's options."""
    bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        bodies.append(body)
        if body.get("stream"):
            return httpx.Response(200, text=_STREAM_BODY)
        return httpx.Response(200, json={"choices": [{"message": {"content": "Hello"}}]})

    http = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://gpu0")
    client = LlamaServerClient(
        "http://gpu0",
        "m",
        http=http,
        async_transport=httpx.MockTransport(handler),
        profile=engine.request_profile(WorkerRole.CHAT),
    )
    client._needs_alternation = False
    options = chat_options_to_kwargs(aux_options(64, seed=seed, cache_prompt=False, **extra))
    _CHAT_CALLS[call](client, options)
    return bodies[-1]


@pytest.mark.parametrize("call", list(_CHAT_CALLS))
def test_the_mlx_server_gets_the_repeat_penalty_under_its_own_name(call) -> None:
    """mlx-lm reads ``repetition_penalty`` and ignores ``repeat_penalty``."""
    from lilbee.providers.fleet.engines.mlx import MLX

    body = _body_sent_by(MLX, call, repeat_penalty=1.3)
    assert body["repetition_penalty"] == 1.3
    assert "repeat_penalty" not in body


@pytest.mark.parametrize("call", list(_CHAT_CALLS))
def test_a_llama_engine_gets_a_request_min_p(call) -> None:
    body = _body_sent_by(LLAMA, call, min_p=0.5)
    assert body["min_p"] == 0.5


@pytest.mark.parametrize("call", list(_CHAT_CALLS))
def test_a_fresh_config_makes_a_request_with_no_sampling_field(call, tmp_path) -> None:
    """A default Config adds no sampling field to the body, so the model file decides."""
    import os
    from unittest import mock

    from conftest import clean_env
    from lilbee.core.config import Config

    with mock.patch.dict(os.environ, clean_env(tmp_path), clear=True):
        options = Config().generation_options()
    body = _body_sent_by(LLAMA, call, **options)
    assert not {"repeat_penalty", "min_p", "temperature", "top_p", "top_k"} & body.keys()


@pytest.mark.parametrize("call", list(_CHAT_CALLS))
def test_a_llama_engine_keeps_the_repeat_penalty_name(call) -> None:
    body = _body_sent_by(LLAMA, call, repeat_penalty=1.3)
    assert body["repeat_penalty"] == 1.3
    assert "repetition_penalty" not in body


@pytest.mark.parametrize("engine", [MISTRAL, TEI], ids=["mistral.rs", "tei"])
@pytest.mark.parametrize("call", list(_CHAT_CALLS))
def test_the_prompt_cache_flag_reaches_no_other_engine(engine, call) -> None:
    """cache_prompt is a llama-server field, so no other engine gets it."""
    assert "cache_prompt" not in _body_sent_by(engine, call)


@pytest.mark.parametrize("engine", [MISTRAL, TEI], ids=["mistral.rs", "tei"])
@pytest.mark.parametrize("call", list(_CHAT_CALLS))
def test_a_seed_lilbee_chose_reaches_no_engine_that_takes_none(engine, call) -> None:
    assert "seed" not in _body_sent_by(engine, call)


@pytest.mark.parametrize("engine", [MISTRAL, TEI], ids=["mistral.rs", "tei"])
@pytest.mark.parametrize("call", list(_CHAT_CALLS))
def test_a_seed_the_user_set_reaches_every_engine(engine, call) -> None:
    body = _body_sent_by(engine, call, seed=7)
    assert body["seed"] == 7
    assert "cache_prompt" not in body


@pytest.mark.parametrize("call", list(_CHAT_CALLS))
def test_a_llama_engine_gets_the_prompt_cache_flag(call) -> None:
    body = _body_sent_by(LLAMA, call)
    assert body["cache_prompt"] is False
    assert body["seed"] == 42


@pytest.mark.parametrize(
    "tail",
    ["proxy: upstream exited: signal: illegal instruction (core dumped)", "Illegal instruction"],
)
def test_raise_for_status_death_on_an_illegal_instruction_names_the_cpu(monkeypatch, tail) -> None:
    import lilbee.providers.fleet.client as client_mod
    from lilbee.providers.base import ProviderErrorKind

    monkeypatch.setattr(client_mod, "_upstream_failure_tail", lambda resp: tail)
    with pytest.raises(ProviderError) as excinfo:
        _raise_for_status(_premature_exit_response())
    assert excinfo.value.kind is ProviderErrorKind.CPU_UNSUPPORTED
    assert "this CPU" in str(excinfo.value)
    assert ProviderErrorKind.CPU_UNSUPPORTED not in client_mod._RETRY_KINDS
    assert ProviderErrorKind.CPU_UNSUPPORTED not in client_mod._REBUILDABLE_KINDS


def test_an_allocation_failure_beside_an_illegal_instruction_stays_capacity() -> None:
    from lilbee.providers.base import ProviderErrorKind
    from lilbee.providers.fleet.client import classify_upstream_death

    tail = "cudaMalloc failed\nsignal: illegal instruction"
    assert classify_upstream_death(tail) is ProviderErrorKind.CAPACITY


_LOADER_LINE = (
    "/engine/llama-server: error while loading shared libraries: {lib}: "
    "cannot open shared object file: No such file or directory\n"
)


def _log_stream_returning(monkeypatch, chunks: list[str]) -> None:
    import lilbee.providers.fleet.client as client_mod

    class _FakeStream:
        def __enter__(self) -> _FakeStream:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def iter_text(self):
            yield from chunks

    monkeypatch.setattr(client_mod.httpx, "stream", lambda method, url, timeout: _FakeStream())


@pytest.mark.parametrize("library", ["libfoo.so.3", "libgomp.so.1"])
def test_a_missing_library_is_named_without_a_package_hint(monkeypatch, library: str) -> None:
    from pathlib import Path

    from lilbee.providers.base import ProviderErrorKind

    _log_stream_returning(monkeypatch, [_LOADER_LINE.format(lib=library)])
    client = _unprobed_client()
    client.engine_log = Path("/logs/embed-0.log")
    with pytest.raises(ProviderError) as excinfo:
        client._raise_for_status(_premature_exit_response())
    assert excinfo.value.kind is ProviderErrorKind.MISSING_LIBRARY
    assert str(excinfo.value) == f"The engine needs the library {library}."


def test_a_missing_library_is_named_when_the_client_has_no_engine_log(monkeypatch) -> None:
    from lilbee.providers.base import ProviderErrorKind

    _log_stream_returning(monkeypatch, [_LOADER_LINE.format(lib="libfoo.so.3")])
    with pytest.raises(ProviderError) as excinfo:
        _raise_for_status(_premature_exit_response())
    assert excinfo.value.kind is ProviderErrorKind.MISSING_LIBRARY
    assert str(excinfo.value) == "The engine needs the library libfoo.so.3."


def test_a_death_without_the_loader_line_keeps_the_generic_message(monkeypatch) -> None:
    from lilbee.providers.base import ProviderErrorKind

    _log_stream_returning(monkeypatch, ["error while loading model file\n"])
    with pytest.raises(ProviderError) as excinfo:
        _raise_for_status(_premature_exit_response())
    assert excinfo.value.kind is ProviderErrorKind.CONNECTION
    assert (
        str(excinfo.value) == "The engine for the model stopped before it could answer (HTTP 500)."
    )


def test_the_loader_line_survives_the_log_tail_window(monkeypatch) -> None:
    # The fetched tail is the last 2000 characters of the replayed ring; the
    # loader line is the engine's last output when it dies at load.
    from lilbee.providers.base import ProviderErrorKind

    _log_stream_returning(
        monkeypatch, ["x" * 70000, _LOADER_LINE.format(lib="libgomp.so.1") + "proxy: exited\n"]
    )
    with pytest.raises(ProviderError) as excinfo:
        _raise_for_status(_premature_exit_response())
    assert excinfo.value.kind is ProviderErrorKind.MISSING_LIBRARY
    assert "libgomp.so.1" in str(excinfo.value)


def test_the_linux_loader_line_names_the_missing_library() -> None:
    from lilbee.providers.base import ProviderErrorKind
    from lilbee.providers.fleet.client import classify_upstream_death, missing_library

    tail = _LOADER_LINE.format(lib="libgomp.so.1")
    assert classify_upstream_death(tail) is ProviderErrorKind.MISSING_LIBRARY
    assert missing_library(tail) == "libgomp.so.1"
    assert classify_upstream_death("cannot open shared object file") is None
    assert missing_library("cannot open shared object file") is None


_WINDOWS_DEATH_TAILS = (
    "llama-swap: process [chat-0] exit status 0xc0000135",
    "llama-swap: process [chat-0] exited with code 3221225781",
    "llama-swap: process [chat-0] exit status 0XC0000135",
)


@pytest.mark.parametrize("tail", _WINDOWS_DEATH_TAILS)
def test_windows_dll_not_found_death_is_a_missing_library(tail: str) -> None:
    from lilbee.providers.base import ProviderErrorKind
    from lilbee.providers.fleet.client import classify_upstream_death

    assert classify_upstream_death(tail) is ProviderErrorKind.MISSING_LIBRARY
    assert classify_upstream_death("exit status 0xc0000136") is None
    assert classify_upstream_death("exit status 13221225781") is None
    assert classify_upstream_death("exit status 0xc00001350") is None
    assert classify_upstream_death("exit status 32212257810") is None


@pytest.mark.parametrize("tail", _WINDOWS_DEATH_TAILS)
def test_windows_dll_not_found_message_names_the_runtime(tail: str) -> None:
    from lilbee.providers.base import ProviderErrorKind
    from lilbee.providers.fleet.client import _upstream_death_message, classify_upstream_death

    kind = classify_upstream_death(tail)
    assert kind is ProviderErrorKind.MISSING_LIBRARY
    text = _upstream_death_message(kind, 500, "m", None, tail)
    assert "Visual C++" in text
    assert "latest-supported-vc-redist" in text
    assert "HTTP 500" not in text


def test_a_memory_death_that_also_prints_the_status_is_not_a_missing_runtime() -> None:
    from lilbee.providers.base import ProviderErrorKind
    from lilbee.providers.fleet.client import _upstream_death_message, classify_upstream_death

    tail = "cudaMalloc failed: out of memory\nllama-swap: process [chat-0] exit status 0xc0000135"
    kind = classify_upstream_death(tail)
    assert kind is ProviderErrorKind.CAPACITY
    text = _upstream_death_message(kind, 500, "m", None, tail)
    assert "Visual C++" not in text


def test_a_missing_library_is_not_retried_or_rebuilt() -> None:
    # Only an install fixes it: a retry or a rebuilt role dies the same way.
    import lilbee.providers.fleet.client as client_mod
    from lilbee.providers.base import ProviderErrorKind

    kind = ProviderErrorKind.MISSING_LIBRARY
    error = ProviderError("The engine needs the library libfoo.so.3.", kind=kind)
    assert kind not in client_mod._RETRY_KINDS
    assert kind not in client_mod._TRANSIENT_KINDS
    assert kind not in client_mod._REBUILDABLE_KINDS
    assert not client_mod.is_rebuildable_failure(error)
    assert not client_mod.is_load_capacity_failure(error)


_SCHEMA_FORMAT = {
    "type": "json_schema",
    "json_schema": {"name": "city", "strict": True, "schema": {"type": "object"}},
}


def _recording_client(engine) -> tuple[LlamaServerClient, list[dict[str, object]]]:
    sent: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "{}"}}]})

    http = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://gpu0")
    client = LlamaServerClient(
        "http://gpu0",
        "test-model",
        http=http,
        async_transport=httpx.MockTransport(handler),
        profile=engine.request_profile(WorkerRole.CHAT),
    )
    client._needs_alternation = False
    return client, sent


def _rejecting_client(engine, body: str) -> LlamaServerClient:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, text=body)

    return LlamaServerClient(
        "http://gpu0",
        "test-model",
        http=httpx.Client(transport=httpx.MockTransport(handler), base_url="http://gpu0"),
        async_transport=httpx.MockTransport(handler),
        profile=engine.request_profile(WorkerRole.CHAT),
    )


@pytest.mark.parametrize(
    "body",
    [
        '{"error": {"message": "Failed to parse grammar", "type": "invalid_request_error"}}',
        '{"error": {"message": "JSON schema conversion failed: unsupported type"}}',
    ],
)
def test_an_engine_400_on_a_schema_request_is_a_structured_output_refusal(body: str) -> None:
    from lilbee.providers.base import ProviderErrorKind, StructuredOutputRefusedError

    client = _rejecting_client(LLAMA, body)
    client._needs_alternation = False
    with pytest.raises(StructuredOutputRefusedError) as refused:
        client.chat_result(
            [{"role": "user", "content": "hi"}], options={"response_format": _SCHEMA_FORMAT}
        )
    assert refused.value.kind is ProviderErrorKind.BAD_REQUEST
    assert "refused the JSON schema" in str(refused.value)


@pytest.mark.parametrize(
    ("body", "options"),
    [
        ('{"error": {"message": "Failed to parse grammar"}}', {}),
        (
            '{"error": {"message": "Failed to parse grammar"}}',
            {"response_format": {"type": "text"}},
        ),
        ('{"error": {"message": "invalid role in messages"}}', {"response_format": _SCHEMA_FORMAT}),
    ],
)
def test_an_engine_400_that_is_not_about_the_schema_stays_a_plain_error(
    body: str, options: dict[str, object]
) -> None:
    from lilbee.providers.base import StructuredOutputRefusedError

    client = _rejecting_client(LLAMA, body)
    client._needs_alternation = False
    with pytest.raises(ProviderError) as failed:
        client.chat_result([{"role": "user", "content": "hi"}], options=options)
    assert not isinstance(failed.value, StructuredOutputRefusedError)


def test_a_response_with_no_request_asked_for_no_schema() -> None:
    from lilbee.providers.fleet.client import _request_asked_for_schema

    assert _request_asked_for_schema(httpx.Response(400)) is False


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        (b"not json", False),
        (b"[1, 2]", False),
        (b'{"messages": []}', False),
        (b'{"response_format": {"type": "json_object"}}', False),
        (b'{"response_format": {"type": "json_schema"}}', True),
    ],
)
def test_request_asked_for_schema_reads_the_sent_body(content: bytes, expected: bool) -> None:
    from lilbee.providers.fleet.client import _request_asked_for_schema

    request = httpx.Request("POST", "http://gpu0/v1/chat/completions", content=content)
    assert _request_asked_for_schema(httpx.Response(400, request=request)) is expected


def test_json_schema_refused_on_mlx() -> None:
    from lilbee.providers.base import ProviderErrorKind, StructuredOutputRefusedError
    from lilbee.providers.fleet.engines.mlx import MLX

    client, sent = _recording_client(MLX)
    with pytest.raises(ProviderError) as refused:
        client.chat_result(
            [{"role": "user", "content": "hi"}], options={"response_format": _SCHEMA_FORMAT}
        )
    assert isinstance(refused.value, StructuredOutputRefusedError)
    assert refused.value.kind is ProviderErrorKind.BAD_REQUEST
    assert str(refused.value) == (
        "mlx-lm does not enforce a JSON schema. Use a llama.cpp model for structured output."
    )
    assert sent == []


def test_json_object_dropped_on_mlx() -> None:
    from lilbee.providers.fleet.engines.mlx import MLX

    options = {"max_tokens": 8, "response_format": {"type": "json_object"}}
    mlx, mlx_sent = _recording_client(MLX)
    mlx.chat_result([{"role": "user", "content": "hi"}], options=dict(options))
    assert "response_format" not in mlx_sent[0]
    assert mlx_sent[0]["max_tokens"] == 8
    llama, llama_sent = _recording_client(LLAMA)
    llama.chat_result([{"role": "user", "content": "hi"}], options=dict(options))
    assert llama_sent[0]["response_format"] == {"type": "json_object"}
    assert options["response_format"] == {"type": "json_object"}


def test_text_response_format_reaches_the_mlx_server_as_sent() -> None:
    from lilbee.providers.fleet.engines.mlx import MLX

    messages = [{"role": "user", "content": "hi"}]
    mlx, mlx_sent = _recording_client(MLX)
    mlx.chat_result(messages, options={"response_format": {"type": "text"}})
    assert mlx_sent[0]["response_format"] == {"type": "text"}


@pytest.mark.parametrize("reply_format", [{"type": "xml"}, {}, "json"])
def test_unsupported_response_format_refused_on_mlx_and_sent_on_llama(
    reply_format: object,
) -> None:
    from lilbee.providers.base import ProviderErrorKind
    from lilbee.providers.fleet.engines.mlx import MLX

    messages = [{"role": "user", "content": "hi"}]
    mlx, mlx_sent = _recording_client(MLX)
    with pytest.raises(ProviderError) as refused:
        mlx.chat_result(messages, options={"response_format": reply_format})
    assert str(refused.value) == (
        f"mlx-lm does not support response_format {reply_format!r}. Use type text."
    )
    assert refused.value.kind is ProviderErrorKind.BAD_REQUEST
    assert mlx_sent == []
    llama, llama_sent = _recording_client(LLAMA)
    llama.chat_result(messages, options={"response_format": reply_format})
    assert llama_sent[0]["response_format"] == reply_format


def test_json_schema_passes_through_on_llama() -> None:
    client, sent = _recording_client(LLAMA)
    client.chat_result(
        [{"role": "user", "content": "hi"}], options={"response_format": _SCHEMA_FORMAT}
    )
    assert sent[0]["response_format"] == _SCHEMA_FORMAT


def _call_chat(client, how: str, options: dict[str, object]) -> None:
    messages = [{"role": "user", "content": "hi"}]
    if how == "chat":
        client.chat(messages, options=options)
    elif how == "chat_stream":
        list(client.chat(messages, options=options, stream=True))
    elif how == "chat_tools":
        client.chat_tools(messages, tools=[], options=options)
    elif how == "chat_abortable":
        client.chat_abortable(messages, options=options)
    else:
        list(client.chat_stream_items(messages, options=options))


@pytest.mark.parametrize(
    "how", ["chat", "chat_stream", "chat_tools", "chat_abortable", "chat_stream_items"]
)
def test_every_chat_entry_point_keeps_a_schema_off_the_mlx_wire(how: str) -> None:
    from lilbee.providers.fleet.engines.mlx import MLX

    client, sent = _recording_client(MLX)
    with pytest.raises(ProviderError, match="does not enforce a JSON schema"):
        _call_chat(client, how, {"response_format": _SCHEMA_FORMAT})
    assert sent == []


class _RecordedRequests:
    """The request paths a local engine server received, and its answer delay."""

    def __init__(self, delay_s: float) -> None:
        self.paths: list[str] = []
        self.release = threading.Event()
        self.delay_s = delay_s


@contextlib.contextmanager
def _local_engine(delay_s: float = 0.0) -> Iterator[tuple[str, _RecordedRequests]]:
    """A real loopback server that answers chat requests; yields its base URL and what it saw."""
    seen = _RecordedRequests(delay_s)

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            # requestline keeps the target as sent; the server's own path drops a leading "//".
            seen.paths.append(self.requestline.split()[1])
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.release.wait(seen.delay_s)
            if body.get("stream"):
                payload, kind = _STREAM_BODY.encode(), "text/event-stream"
            else:
                payload = json.dumps({"choices": [{"message": {"content": "Hello"}}]}).encode()
                kind = "application/json"
            with contextlib.suppress(OSError):
                self.send_response(200)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        def log_message(self, *args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", seen
    finally:
        seen.release.set()
        server.shutdown()
        server.server_close()
        thread.join()


def _wire_client(base_url: str, **kwargs: float) -> LlamaServerClient:
    """A client that owns its HTTP clients and talks to *base_url* over a socket."""
    client = LlamaServerClient(
        base_url, "m", profile=LLAMA.request_profile(WorkerRole.CHAT), **kwargs
    )
    client._needs_alternation = False
    return client


_HI = [{"role": "user", "content": "hi"}]
_WIRE_CALLS = {
    "chat": lambda client: client.chat(_HI),
    "chat_abortable": lambda client: client.chat_abortable(_HI).text,
}


@pytest.mark.parametrize("how", sorted(_WIRE_CALLS))
@pytest.mark.parametrize("slashes", ["//", "///"])
def test_a_base_url_with_trailing_slashes_reaches_the_server_as_one_route(
    how: str, slashes: str
) -> None:
    """The server receives the chat route with no doubled slash, on both HTTP clients."""
    with _local_engine() as (url, seen):
        assert _WIRE_CALLS[how](_wire_client(url + slashes)) == "Hello"
    assert seen.paths == ["/v1/chat/completions"]


@pytest.mark.parametrize("how", sorted(_WIRE_CALLS))
def test_the_client_timeout_ends_a_request_the_server_answers_late(how: str) -> None:
    """A server that answers after the client timeout makes the request fail, on both clients."""
    with _local_engine(delay_s=1.5) as (url, seen):
        client = _wire_client(url, timeout=0.2)
        with pytest.raises(httpx.ReadTimeout):
            _WIRE_CALLS[how](client)
    assert seen.paths == ["/v1/chat/completions"]


def _replying_client(engine, status: int, body: str) -> LlamaServerClient:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, text=body)

    return LlamaServerClient(
        "http://gpu0",
        "test-model",
        http=httpx.Client(transport=httpx.MockTransport(handler), base_url="http://gpu0"),
        async_transport=httpx.MockTransport(handler),
        profile=engine.request_profile(WorkerRole.CHAT),
    )


def _ask_for_schema(client: LlamaServerClient) -> None:
    client._needs_alternation = False
    client.chat_result(
        [{"role": "user", "content": "hi"}], options={"response_format": _SCHEMA_FORMAT}
    )


def test_an_upper_case_schema_or_grammar_body_is_a_structured_output_refusal() -> None:
    for body in ("INVALID SCHEMA", "BAD GRAMMAR"):
        with pytest.raises(StructuredOutputRefusedError):
            _ask_for_schema(_replying_client(LLAMA, 400, body))


def test_a_422_whose_body_names_the_schema_is_a_refusal() -> None:
    with pytest.raises(StructuredOutputRefusedError) as refused:
        _ask_for_schema(_replying_client(LLAMA, 422, "Failed to parse the schema"))
    assert "refused the JSON schema: Failed to parse the schema" in str(refused.value)


def test_a_422_whose_body_does_not_name_the_schema_is_not_a_refusal() -> None:
    with pytest.raises(ProviderError) as failed:
        _ask_for_schema(_replying_client(LLAMA, 422, "Too many inputs in one request"))
    assert not isinstance(failed.value, StructuredOutputRefusedError)


@pytest.mark.parametrize("status", [400, 422])
def test_a_schema_refusal_stays_plain_when_the_request_asked_for_no_schema(status: int) -> None:
    client = _replying_client(LLAMA, status, "Failed to parse the schema")
    client._needs_alternation = False
    with pytest.raises(ProviderError) as failed:
        client.chat_result([{"role": "user", "content": "hi"}])
    assert not isinstance(failed.value, StructuredOutputRefusedError)


def test_a_413_whose_body_names_the_schema_is_not_a_refusal() -> None:
    with pytest.raises(ProviderError) as failed:
        _ask_for_schema(_replying_client(LLAMA, 413, "Failed to parse the schema"))
    assert not isinstance(failed.value, StructuredOutputRefusedError)


def test_the_refusal_message_names_the_engine_and_holds_600_characters_of_the_body() -> None:
    body = "schema" + "z" * 694
    assert len(body) == 700
    with pytest.raises(StructuredOutputRefusedError) as refused:
        _ask_for_schema(_replying_client(LLAMA, 400, body))
    label = LLAMA.request_profile(WorkerRole.CHAT).label
    assert str(refused.value) == f"{label} refused the JSON schema: {body[:600]}"


_BODY_SECRETS = "fetched https://user:hunter2pass@models.example/m Bearer abc123tokenvalue "


def test_the_error_text_for_a_failed_answer_hides_credentials_in_its_body() -> None:
    message = _refusal_text(httpx.Response(500, text=_BODY_SECRETS + "x" * 700))
    assert "hunter2pass" not in message
    assert "abc123tokenvalue" not in message
    assert "[redacted]" in message


def test_the_error_text_for_a_schema_refusal_hides_credentials_in_its_body() -> None:
    body = "invalid schema " + _BODY_SECRETS
    with pytest.raises(StructuredOutputRefusedError) as refused:
        _ask_for_schema(_replying_client(LLAMA, 400, body))
    assert "hunter2pass" not in str(refused.value)
    assert "abc123tokenvalue" not in str(refused.value)
    assert "[redacted]" in str(refused.value)


def _credential_at(cut: int, lead: str = "") -> str:
    """Text after *lead* whose URL password sits just before the at-sign at index *cut*."""
    prefix = "https://user:hunter2pass"
    return lead + "a" * (cut - len(lead) - len(prefix)) + prefix + "@models.example/m"


def test_a_credential_straddling_the_cut_of_a_failed_answer_is_hidden() -> None:
    message = _refusal_text(httpx.Response(500, text=_credential_at(600)))
    assert "hunter2pass" not in message
    assert "[redacted]" in message


def test_a_credential_straddling_the_cut_of_a_schema_refusal_is_hidden() -> None:
    lead = "invalid schema "
    with pytest.raises(StructuredOutputRefusedError) as refused:
        _ask_for_schema(_replying_client(LLAMA, 400, _credential_at(600, lead)))
    assert "hunter2pass" not in str(refused.value)
    assert "[redacted]" in str(refused.value)


def test_a_credential_straddling_the_cut_of_a_missing_route_answer_is_hidden() -> None:
    client = _tei_client(lambda _request: httpx.Response(200))
    with pytest.raises(ProviderError, match="no such route") as refused:
        client._raise_for_side_route(httpx.Response(404, text=_credential_at(200)))
    assert "hunter2pass" not in str(refused.value)
    assert "[redacted]" in str(refused.value)


def test_a_credential_straddling_the_cut_of_an_unexpected_token_body_is_hidden() -> None:
    lead = '{"note": "'
    body = _credential_at(200, lead) + '"}'
    client = _tei_client(lambda _request: httpx.Response(200, text=body))
    with pytest.raises(ValueError, match="not a list of token lists") as refused:
        client.count_text_tokens("hi")
    assert "hunter2pass" not in str(refused.value)
    assert "[redacted]" in str(refused.value)


_NOTE_CONVO = [
    {"role": "system", "content": "be brief"},
    {"role": "user", "content": "first"},
    {"role": "assistant", "content": "answer"},
    {"role": "system", "content": "note"},
    {"role": "user", "content": "second"},
]
_FOLDED_CONVO = [
    {"role": "system", "content": "be brief"},
    {"role": "user", "content": "first"},
    {"role": "assistant", "content": "answer"},
    {"role": "user", "content": "note\n\nsecond"},
]


def _inner_system_server(accepts: bool, probe_status: int = 200):
    """A fake server and the chat bodies it saw; it rejects a system message that is not first."""
    seen: list[list[dict]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        messages = json.loads(request.content)["messages"]
        seen.append(messages)
        roles = [m["role"] for m in messages]
        first_turn = next(i for i, role in enumerate(roles) if role != "system")
        inner = "system" in roles[first_turn:]
        if inner and not accepts:
            return httpx.Response(500, text="System message must be at the beginning.")
        if inner and probe_status != 200:
            return httpx.Response(probe_status)
        if json.loads(request.content).get("stream"):
            return httpx.Response(
                200, text='data: {"choices":[{"delta":{"content":"ok"}}]}\n\ndata: [DONE]\n\n'
            )
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    return handler, seen


def test_chat_folds_an_inner_system_message_when_the_template_rejects_it() -> None:
    handler, seen = _inner_system_server(accepts=False)
    client = _client(handler)

    assert client.chat_result(_NOTE_CONVO).text == "ok"

    assert client._accepts_inner_system is False
    assert seen[-1] == _FOLDED_CONVO
    assert len(seen) == 2  # one probe, one request


def test_chat_keeps_an_inner_system_message_when_the_template_accepts_it() -> None:
    handler, seen = _inner_system_server(accepts=True)
    client = _client(handler)

    assert client.chat_result(_NOTE_CONVO).text == "ok"

    assert client._accepts_inner_system is True
    assert seen[-1] == _NOTE_CONVO


def test_chat_probes_the_inner_system_message_once_per_server() -> None:
    handler, seen = _inner_system_server(accepts=False)
    client = _client(handler)

    client.chat_result(_NOTE_CONVO)
    client.chat_result(_NOTE_CONVO)

    assert len(seen) == 3  # one probe, two requests


def test_chat_folds_and_probes_again_when_the_probe_cannot_run() -> None:
    handler, seen = _inner_system_server(accepts=True, probe_status=429)
    client = _client(handler)

    assert client.chat_result(_NOTE_CONVO).text == "ok"

    assert client._accepts_inner_system is None
    assert seen[0][3] == {"role": "system", "content": "Answer in one word."}  # the probe
    assert seen[-1] == _FOLDED_CONVO

    client.chat_result(_NOTE_CONVO)
    assert len(seen) == 4  # the next request probes again


def test_chat_without_an_inner_system_message_sends_no_probe() -> None:
    handler, seen = _inner_system_server(accepts=False)
    client = _client(handler)

    client.chat_result([*_NOTE_CONVO[:3], {"role": "user", "content": "second"}])

    assert len(seen) == 1
    assert client._accepts_inner_system is None


def test_fold_inner_system_leaves_leading_system_messages_and_other_turns() -> None:
    messages = [
        {"role": "system", "content": "a"},
        {"role": "system", "content": "b"},
        {"role": "user", "content": "q"},
    ]
    assert fold_inner_system(messages) == messages


def test_fold_inner_system_joins_notes_into_the_next_user_turn() -> None:
    messages = [
        {"role": "user", "content": "q"},
        {"role": "system", "content": "n1"},
        {"role": "assistant", "content": "a"},
        {"role": "system", "content": "n2"},
        {"role": "user", "content": "r"},
    ]
    assert fold_inner_system(messages) == [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "a"},
        {"role": "user", "content": "n1\n\nn2\n\nr"},
    ]


def test_fold_inner_system_makes_a_trailing_note_a_user_turn() -> None:
    messages = [{"role": "user", "content": "q"}, {"role": "system", "content": "n"}]
    assert fold_inner_system(messages) == [
        {"role": "user", "content": "q"},
        {"role": "user", "content": "n"},
    ]


def test_fold_inner_system_prepends_a_text_part_to_a_list_content_user_turn() -> None:
    image = {"type": "image_url", "image_url": {"url": "data:x"}}
    messages = [
        {"role": "user", "content": "q"},
        {"role": "system", "content": "n"},
        {"role": "user", "content": [image]},
    ]
    assert fold_inner_system(messages)[-1]["content"] == [{"type": "text", "text": "n"}, image]


def test_fold_inner_system_replaces_an_empty_user_content_with_the_note() -> None:
    messages = [
        {"role": "user", "content": "q"},
        {"role": "system", "content": "n"},
        {"role": "user", "content": ""},
    ]
    assert fold_inner_system(messages)[-1] == {"role": "user", "content": "n"}


def test_fold_inner_system_joins_the_text_parts_of_a_list_content_note() -> None:
    note = {
        "role": "system",
        "content": [{"type": "text", "text": "one"}, {"type": "text", "text": "two"}],
    }
    messages = [{"role": "user", "content": "q"}, note, {"role": "user", "content": "r"}]
    assert fold_inner_system(messages)[-1]["content"] == "one\ntwo\n\nr"


def test_fold_inner_system_refuses_a_note_with_a_part_that_is_not_text() -> None:
    note = {"role": "system", "content": [{"type": "image_url", "image_url": {"url": "data:x"}}]}
    messages = [{"role": "user", "content": "q"}, note]
    with pytest.raises(ProviderError, match="cannot hold a 'image_url' part") as refused:
        fold_inner_system(messages)
    assert refused.value.kind is ProviderErrorKind.BAD_REQUEST


def test_chat_sends_one_request_when_alternation_is_flagged_and_a_note_is_inner() -> None:
    # A server flagged for alternation takes the alternation path only: to_alternating folds
    # the note, and the inner-system probe never runs.
    sent: list[list[dict]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content)["messages"])
        return _strict_alternation_handler(request)

    client = _unprobed_client(handler)
    client._needs_alternation = True
    note = {"role": "system", "content": "note"}
    messages = [*_TOOL_LOOP_MESSAGES[:-1], note, _TOOL_LOOP_MESSAGES[-1]]

    assert client.chat_result(messages).text == "ok"

    assert len(sent) == 1
    assert [m["role"] for m in sent[0]].count("system") == 1
    assert client._accepts_inner_system is None


def test_fold_inner_system_folds_notes_split_by_a_user_turn_into_their_own_turns() -> None:
    messages = [
        {"role": "user", "content": "q"},
        {"role": "system", "content": "n1"},
        {"role": "user", "content": "r"},
        {"role": "system", "content": "n2"},
        {"role": "user", "content": "s"},
    ]
    assert fold_inner_system(messages) == [
        {"role": "user", "content": "q"},
        {"role": "user", "content": "n1\n\nr"},
        {"role": "user", "content": "n2\n\ns"},
    ]


def test_fold_inner_system_joins_two_trailing_notes_into_one_user_turn() -> None:
    messages = [
        {"role": "user", "content": "q"},
        {"role": "system", "content": "n1"},
        {"role": "system", "content": "n2"},
    ]
    assert fold_inner_system(messages) == [
        {"role": "user", "content": "q"},
        {"role": "user", "content": "n1\n\nn2"},
    ]


@pytest.mark.parametrize("empty", [None, "", "  \n\t", [], [{"type": "text", "text": " "}]])
def test_blank_inner_system_is_dropped_when_it_ends_the_conversation(empty) -> None:
    messages = [{"role": "user", "content": "q"}, {"role": "system", "content": empty}]
    assert _without_blank_inner_system(messages) == [{"role": "user", "content": "q"}]


@pytest.mark.parametrize("empty", [None, "", " \n"])
def test_blank_inner_system_is_dropped_before_a_user_turn(empty) -> None:
    messages = [
        {"role": "user", "content": "q"},
        {"role": "system", "content": empty},
        {"role": "user", "content": "r"},
    ]
    assert _without_blank_inner_system(messages) == [
        {"role": "user", "content": "q"},
        {"role": "user", "content": "r"},
    ]


def test_blank_inner_system_keeps_a_note_whose_list_content_holds_a_text_part() -> None:
    note = {"role": "system", "content": [{"type": "text", "text": "keep"}]}
    messages = [{"role": "user", "content": "q"}, note]
    assert _without_blank_inner_system(messages) == messages


@pytest.mark.parametrize("part", [{"type": "text", "text": ""}, {"type": "text"}])
def test_blank_inner_system_drops_a_note_whose_text_part_has_no_text(part) -> None:
    messages = [{"role": "user", "content": "q"}, {"role": "system", "content": [part]}]
    assert _without_blank_inner_system(messages) == [{"role": "user", "content": "q"}]


def test_blank_inner_system_leaves_the_notes_around_it_to_the_fold() -> None:
    messages = [
        {"role": "user", "content": "q"},
        {"role": "system", "content": "n1"},
        {"role": "system", "content": ""},
        {"role": "system", "content": "n2"},
        {"role": "user", "content": "r"},
    ]
    kept = _without_blank_inner_system(messages)
    assert fold_inner_system(kept)[-1] == {"role": "user", "content": "n1\n\nn2\n\nr"}


def test_blank_inner_system_keeps_a_leading_blank_system_and_a_note_with_an_image_part() -> None:
    leading = {"role": "system", "content": ""}
    image_note = {"role": "system", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}
    messages = [leading, {"role": "user", "content": "q"}, image_note]
    assert _without_blank_inner_system(messages) == messages


def test_fold_inner_system_refuses_a_non_text_part_in_an_otherwise_empty_note() -> None:
    note = {
        "role": "system",
        "content": [{"type": "text", "text": ""}, {"type": "image_url", "image_url": {"url": "x"}}],
    }
    with pytest.raises(ProviderError, match="cannot hold a 'image_url' part"):
        fold_inner_system([{"role": "user", "content": "q"}, note])


def test_fold_inner_system_keeps_an_empty_trailing_note_empty() -> None:
    messages = [{"role": "user", "content": "q"}, {"role": "system", "content": None}]
    assert fold_inner_system(messages)[-1] == {"role": "user", "content": ""}


def test_fold_inner_system_keeps_an_empty_text_part_of_a_note_empty() -> None:
    note = {"role": "system", "content": [{"type": "text", "text": "one"}, {"type": "text"}]}
    messages = [{"role": "user", "content": "q"}, note]
    assert fold_inner_system(messages)[-1] == {"role": "user", "content": "one\n"}


def test_fold_inner_system_refuses_a_note_part_that_is_a_bare_string() -> None:
    note = {"role": "system", "content": ["plain"]}
    messages = [{"role": "user", "content": "q"}, note]
    with pytest.raises(ProviderError, match="cannot hold a 'str' part") as refused:
        fold_inner_system(messages)
    assert refused.value.kind is ProviderErrorKind.BAD_REQUEST


def test_chat_inner_system_probe_sends_no_tools_and_asks_for_one_token() -> None:
    bodies: list[dict] = []
    handler, _ = _inner_system_server(accepts=False)

    def recording(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return handler(request)

    _client(recording).chat_result(_NOTE_CONVO)

    probe = bodies[0]
    assert probe["messages"] == [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Hello."},
        {"role": "assistant", "content": "Hi."},
        {"role": "system", "content": "Answer in one word."},
        {"role": "user", "content": "Summarize."},
    ]
    assert "tools" not in probe
    assert probe["max_tokens"] == 1
    assert probe["stream"] is False
    assert bodies[1]["messages"] == _FOLDED_CONVO


def _wire_payloads(handler_for_reply):
    """A handler that answers like *handler_for_reply* and the non-probe chat bodies it saw."""
    sent: list[list[dict]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/chat/completions" and not _is_probe(request):
            sent.append(json.loads(request.content)["messages"])
        return handler_for_reply(request)

    return handler, sent


_CHAT_ENTRY_POINTS = {
    "chat": lambda c, m: c.chat(m),
    "chat_stream": lambda c, m: "".join(c.chat(m, stream=True)),
    "chat_abortable": lambda c, m: c.chat_abortable(m),
    "chat_result": lambda c, m: c.chat_result(m),
    "chat_stream_items": lambda c, m: list(c.chat_stream_items(m)),
}


def test_every_chat_entry_point_sends_the_same_reshaped_messages() -> None:
    wire: dict[str, list[list[dict]]] = {}
    for entry, call in _CHAT_ENTRY_POINTS.items():
        handler, wire[entry] = _wire_payloads(_strict_alternation_handler)
        call(_unprobed_client(handler), _TOOL_LOOP_MESSAGES)

    assert set(wire) == set(_CHAT_ENTRY_POINTS)
    for entry, sent in wire.items():
        assert len(sent) == 1, entry
        assert not _template_rejects(sent[0]), entry
        assert sent[0] == wire["chat_stream_items"][0], entry


@pytest.mark.parametrize("entry", _CHAT_ENTRY_POINTS)
def test_every_chat_entry_point_sends_a_lone_user_message_as_it_is_with_no_probe(entry) -> None:
    requests: list[list[dict]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/chat/completions":
            requests.append(json.loads(request.content)["messages"])
        return _strict_alternation_handler(request)

    client = _unprobed_client(handler)
    messages = [{"role": "user", "content": "hi"}]

    _CHAT_ENTRY_POINTS[entry](client, messages)

    assert requests == [messages]
    assert client._needs_alternation is None


@pytest.mark.parametrize("entry", _CHAT_ENTRY_POINTS)
def test_every_chat_entry_point_folds_an_inner_system_message_the_template_refuses(entry) -> None:
    handler, seen = _inner_system_server(accepts=False)

    _CHAT_ENTRY_POINTS[entry](_client(handler), _NOTE_CONVO)

    assert len(seen) == 2  # one probe, one request
    assert seen[-1] == _FOLDED_CONVO


@pytest.mark.parametrize("entry", _CHAT_ENTRY_POINTS)
def test_every_chat_entry_point_drops_an_empty_inner_system_message(entry) -> None:
    handler, seen = _inner_system_server(accepts=False)
    empty_note = [*_NOTE_CONVO[:3], {"role": "system", "content": " "}, _NOTE_CONVO[4]]

    _CHAT_ENTRY_POINTS[entry](_client(handler), empty_note)

    assert seen[-1] == [*_FOLDED_CONVO[:3], {"role": "user", "content": "second"}]


@pytest.mark.parametrize("entry", _CHAT_ENTRY_POINTS)
def test_every_chat_entry_point_drops_a_blank_inner_system_message_on_a_strict_server(
    entry,
) -> None:
    handler, sent = _wire_payloads(_strict_alternation_handler)
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "one"},
        {"role": "system", "content": "  \n\t"},
        {"role": "user", "content": "two"},
    ]

    _CHAT_ENTRY_POINTS[entry](_unprobed_client(handler), messages)

    assert sent == [[{"role": "system", "content": "sys"}, {"role": "user", "content": "one\ntwo"}]]


_SAME_ROLE_CONVOS = {
    "two user turns": (
        [{"role": "user", "content": "a"}, {"role": "user", "content": "b"}],
        [{"role": "user", "content": "a\nb"}],
    ),
    "assistant first": (
        [{"role": "assistant", "content": "x"}, {"role": "user", "content": "y"}],
        [{"role": "user", "content": "Earlier assistant message: x\ny"}],
    ),
}


@pytest.mark.parametrize("convo", _SAME_ROLE_CONVOS)
@pytest.mark.parametrize("entry", _CHAT_ENTRY_POINTS)
def test_every_chat_entry_point_reshapes_a_two_message_conversation(entry, convo) -> None:
    handler, sent = _wire_payloads(_strict_alternation_handler)
    messages, reshaped = _SAME_ROLE_CONVOS[convo]

    _CHAT_ENTRY_POINTS[entry](_unprobed_client(handler), messages)

    assert sent == [reshaped]


_NATIVE_WEATHER_CALL = {
    "id": "c1",
    "type": "function",
    "function": {"name": "get_weather", "arguments": '{"city":"SF"}'},
}
_BARE_WEATHER_CALL = '{"name":"get_weather","arguments":{"city":"SF"}}'


def _message_handler(message: dict, finish_reason: str = "stop"):
    def handler(request: httpx.Request) -> httpx.Response:
        body = {"choices": [{"message": message, "finish_reason": finish_reason}]}
        return httpx.Response(200, json=body)

    return handler


@pytest.mark.parametrize(
    ("message", "answer"),
    [
        pytest.param(
            {"content": "\n\nThe answer.", "reasoning_content": "plan"}, "The answer.", id="field"
        ),
        pytest.param({"content": "<think>plan</think>The answer."}, "The answer.", id="tags"),
    ],
)
def test_chat_tools_lifts_the_reasoning_out_of_the_answer(message: dict, answer: str) -> None:
    client = _reasoning_client(_message_handler(message))
    result = client.chat_tools([{"role": "user", "content": "q"}], tools=_tools())
    assert result.content == answer


def test_chat_result_keeps_the_reasoning_beside_a_native_tool_call() -> None:
    from lilbee.providers.base import FinishReason

    message = {"content": "", "reasoning_content": "plan", "tool_calls": [_NATIVE_WEATHER_CALL]}
    client = _reasoning_client(_message_handler(message, "tool_calls"))
    result = client.chat_result([{"role": "user", "content": "q"}], tools=_tools())
    assert result.reasoning == ("plan",)
    assert [call.name for call in result.tool_calls] == ["get_weather"]
    assert result.finish_reason is FinishReason.TOOL_CALLS


def test_chat_result_keeps_the_reasoning_beside_a_recovered_bare_json_call() -> None:
    from lilbee.providers.base import FinishReason

    message = {"content": _BARE_WEATHER_CALL, "reasoning_content": "plan"}
    client = _reasoning_client(_message_handler(message))
    result = client.chat_result([{"role": "user", "content": "q"}], tools=_tools())
    assert result.reasoning == ("plan",)
    assert result.text == ""
    assert [call.name for call in result.tool_calls] == ["get_weather"]
    assert result.finish_reason is FinishReason.TOOL_CALLS


def test_chat_stream_items_releases_text_held_for_a_partial_tag_at_the_end() -> None:
    body = _content_sse("ab") + _content_sse("<th") + "data: [DONE]\n\n"
    items = list(
        _reasoning_client(_stream_handler(body)).chat_stream_items(
            [{"role": "user", "content": "q"}]
        )
    )
    assert [i for i in items if isinstance(i, (str, ReasoningDelta))] == ["ab", "<th"]


def test_a_stream_cut_after_only_held_text_still_counts_as_started() -> None:
    """The held ``<th`` is the one frame the stream sent, so a body with no end is a cut."""
    items: list[object] = []
    stream = _reasoning_client(_stream_handler(_content_sse("<th"))).chat_stream_items(
        [{"role": "user", "content": "q"}]
    )
    with pytest.raises(StreamInterruptedError):
        for item in stream:
            items.append(item)
    assert items == ["<th"]


def test_chat_stream_items_passes_reasoning_before_a_recovered_bare_json_call() -> None:
    from lilbee.providers.base import ToolCallDelta

    body = (
        'data: {"choices":[{"delta":{"reasoning_content":"plan"}}]}\n\n'
        + _content_sse(_BARE_WEATHER_CALL)
        + 'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
        + "data: [DONE]\n\n"
    )
    items = list(
        _reasoning_client(_stream_handler(body)).chat_stream_items(
            [{"role": "user", "content": "q"}], tools=_tools()
        )
    )
    assert items[0] == ReasoningDelta("plan")
    (call,) = [i for i in items if isinstance(i, ToolCallDelta)]
    assert call.name == "get_weather"
    assert json.loads(call.arguments_delta or "") == {"city": "SF"}
    assert not any(isinstance(i, str) for i in items)
    assert isinstance(items[-1], StreamFinish)


def _stub_without_a_tokenize_route():
    from types import SimpleNamespace

    profile = SimpleNamespace(tokenize_path=None, input_limit_path=None)
    return SimpleNamespace(_profile=profile)


@pytest.mark.parametrize(
    "text",
    ["東京の人口は約千四百万人で、日本の首都です。" * 80, "北京的人口约为两千万人。" * 120],
)
def test_a_cjk_input_is_cut_to_the_cap_when_the_engine_has_no_tokenize_route(text: str) -> None:
    cap = 512
    sent, count = LlamaServerClient._fit_input(
        _stub_without_a_tokenize_route(), text, cap, estimate=True
    )
    assert count == cap
    assert len(sent) == cap // 3


def test_a_latin_input_is_cut_to_three_characters_per_token_without_a_tokenize_route() -> None:
    sent, count = LlamaServerClient._fit_input(
        _stub_without_a_tokenize_route(), "word " * 1000, 100, estimate=True
    )
    assert (len(sent), count) == (300, 100)


@pytest.mark.parametrize(
    "reply",
    [
        {"text": "<html>502</html>"},
        {"json": {}},
        {"json": [1, 2]},
        {"json": {"tokens": 5}},
        {"json": {"tokens": None}},
        {"json": {"tokens": "abc"}},
        {"json": {"tokens": ["a", "b"]}},
    ],
    ids=["html", "empty", "list", "number", "null", "string", "strings"],
)
def test_a_tokenize_reply_that_cannot_be_read_is_a_failed_count(reply) -> None:
    client = _client(lambda request: httpx.Response(200, **reply))
    with pytest.raises(ProviderError, match="cannot be read"):
        client.count_text_tokens("hello")


def test_a_count_with_a_limit_times_out_as_a_failed_count(monkeypatch) -> None:
    seen: list[object] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.extensions["timeout"]["read"])
        raise httpx.ReadTimeout("slow", request=request)

    client = _client(handler)
    client._count_gate = ChatCountGate(lambda: True)
    # Not 5 seconds: that is also the HTTP library's default.
    monkeypatch.setattr(count_gate_mod, "_CHAT_COUNT_LIMIT_S", 2.0)
    with pytest.raises(ProviderError, match="gave no token count"):
        client.count_chat_text_tokens("hello")
    assert seen == [2.0]


def test_a_count_with_no_limit_keeps_the_timeout_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    with pytest.raises(httpx.ReadTimeout):
        _client(handler).count_text_tokens("hello")
    with pytest.raises(httpx.ReadTimeout):
        _client(handler).count_chat_text_tokens("hello")


def test_a_prompt_count_on_a_cold_engine_keeps_the_client_timeout() -> None:
    seen: list[tuple[str, object]] = []
    client = _thinking_client(_turn_handler(seen, hung=None, sent=[]))
    client._count_gate = ChatCountGate(lambda: False)
    assert client.count_chat_prompt_tokens([{"role": "user", "content": "hi"}]) == 3
    assert seen == [("apply-template", 600.0), ("tokenize", 600.0)]


def test_each_client_has_its_own_serial() -> None:
    assert _client().serial != _client().serial


def test_a_client_counts_tokens_when_its_engine_has_a_count_route() -> None:
    assert _client().counts_tokens
    assert _tei_client(_handler).counts_tokens
    assert not _no_route_client(_handler).counts_tokens


def _turn_handler(seen: list[tuple[str, object]], *, hung: str | None, sent: list[dict]):
    """A chat server whose *hung* count route never answers; records each request."""

    def handler(request: httpx.Request) -> httpx.Response:
        route = request.url.path.rsplit("/", 1)[-1]
        seen.append((route, request.extensions["timeout"]["read"]))
        if route == hung:
            raise httpx.ReadTimeout("hung", request=request)
        if route == "apply-template":
            return httpx.Response(200, json={"prompt": "rendered"})
        if route == "tokenize":
            return httpx.Response(200, json={"tokens": [1, 2, 3]})
        sent.append(json.loads(request.content))
        return httpx.Response(
            200, json={"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}
        )

    return handler


def _thinking_client(handler) -> LlamaServerClient:
    # A request timeout far from the count limit, so a count sent without the limit shows.
    http = httpx.Client(
        transport=httpx.MockTransport(handler), base_url="http://gpu0", timeout=600.0
    )
    client = LlamaServerClient(
        "http://gpu0",
        "m",
        http=http,
        chat_ctx=4096,
        lift_reasoning=True,
        profile=LLAMA.request_profile(WorkerRole.CHAT),
        count_gate=ChatCountGate(lambda: True),
    )
    client._needs_alternation = False
    return client


@pytest.mark.parametrize(
    ("hung", "count_routes"),
    [("tokenize", ["apply-template", "tokenize"]), ("apply-template", ["apply-template"])],
)
def test_a_hung_count_holds_a_turn_for_the_limit_and_the_next_turn_sends_none(
    hung: str, count_routes: list[str]
) -> None:
    seen: list[tuple[str, object]] = []
    sent: list[dict] = []
    client = _thinking_client(_turn_handler(seen, hung=hung, sent=sent))
    messages = [{"role": "user", "content": "hi"}]

    for _ in range(2):
        assert client.chat_result(messages).text == "ok"

    assert [route for route, _ in seen] == [*count_routes, "completions", "completions"]
    assert [timeout for route, timeout in seen if route != "completions"] == [4.0] * len(
        count_routes
    )
    assert sent[0] == sent[1]


def test_a_count_is_asked_again_once_the_pause_ends(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(count_gate_mod, "_CHAT_COUNT_RETRY_S", 0.0)
    seen: list[tuple[str, object]] = []
    client = _thinking_client(_turn_handler(seen, hung="tokenize", sent=[]))
    for _ in range(2):
        client.chat_result([{"role": "user", "content": "hi"}])
    assert [route for route, _ in seen].count("tokenize") == 2


def test_a_turn_on_a_working_route_renders_and_counts_once_before_the_chat() -> None:
    seen: list[tuple[str, object]] = []
    client = _thinking_client(_turn_handler(seen, hung=None, sent=[]))
    for _ in range(2):
        client.chat_result([{"role": "user", "content": "hi"}])
    assert [route for route, _ in seen] == ["apply-template", "tokenize", "completions"] * 2


def test_a_refused_thinking_count_is_estimated(monkeypatch) -> None:
    client = _thinking_client(lambda request: httpx.Response(200, json={}))
    refusal = ProviderError("refused", kind=ProviderErrorKind.BAD_REQUEST)

    def _refuse(*_args, **_kwargs):
        raise refusal

    monkeypatch.setattr(client, "count_chat_prompt_tokens", _refuse)

    tokens = client._prompt_tokens([{"role": "user", "content": "hi there"}], None, None, None)

    assert tokens == estimate_tokens("hi there")


def test_a_gpu_that_did_not_start_is_not_reported_as_out_of_memory(monkeypatch) -> None:
    import lilbee.providers.fleet.client as client_mod
    from lilbee.providers.base import ProviderErrorKind

    tail = (
        "E ggml_metal_init: error: failed to create command queue\n"
        "E ggml_backend_metal_device_init_backend: error: failed to allocate context\n"
    )
    monkeypatch.setattr(client_mod, "_upstream_failure_tail", lambda resp: tail)
    with pytest.raises(ProviderError) as excinfo:
        _raise_for_status(_premature_exit_response())
    assert excinfo.value.kind is ProviderErrorKind.GPU_START_FAILED
    assert "could not start on the GPU" in str(excinfo.value)
    assert "memory" not in str(excinfo.value)
    assert ProviderErrorKind.GPU_START_FAILED not in client_mod._RETRY_KINDS
    assert ProviderErrorKind.GPU_START_FAILED not in client_mod._REBUILDABLE_KINDS
    assert ProviderErrorKind.GPU_START_FAILED in client_mod._NOT_THE_MODEL_KINDS


@pytest.mark.parametrize(("status", "verb"), [(499, "refused"), (500, "failed on")])
def test_a_refused_request_tells_a_client_who_failed(status: int, verb: str) -> None:
    with pytest.raises(ProviderError) as caught:
        _raise_for_status(httpx.Response(status, text="no"))

    assert caught.value.client_message == f"The model server {verb} the request (HTTP {status})."


@pytest.mark.parametrize(
    "tail",
    [
        "cudaMalloc failed: out of memory",
        "llama-server: error while loading shared libraries: libfoo.so.1: cannot open "
        "shared object file: No such file or directory",
        "couldn't bind HTTP server socket, port: 5801",
    ],
    ids=["memory", "library", "port"],
)
def test_a_dead_engine_tells_a_client_what_the_log_line_says(monkeypatch, tail: str) -> None:
    import lilbee.providers.fleet.client as client_mod

    monkeypatch.setattr(client_mod, "_upstream_failure_tail", lambda _resp: tail)
    client = _unprobed_client()
    client.model_ref = "acme/garden-GGUF/garden.gguf"
    client._profile = dataclasses.replace(client._profile, load_hint=lambda: "Try another build.")

    with pytest.raises(ProviderError) as caught:
        client._raise_for_status(_premature_exit_response())

    assert caught.value.client_message == str(caught.value)
    assert "Try another build." not in caught.value.client_message


def test_a_request_with_too_many_inputs_is_a_bad_request() -> None:
    client = _unprobed_client()
    client._profile = dataclasses.replace(
        client._profile, batch_count_refusal=re.compile("too many")
    )

    with pytest.raises(ProviderError, match="too many inputs") as caught:
        client._raise_for_status(httpx.Response(400, text="too many"))

    assert caught.value.kind is ProviderErrorKind.BAD_REQUEST

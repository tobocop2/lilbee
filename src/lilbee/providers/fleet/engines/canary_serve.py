"""Run one engine on a model file and ask it the canary inputs of a role."""

from __future__ import annotations

import contextlib
import os
import socket
import subprocess
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx

from lilbee.data.store.canary import CANARY_TEXTS
from lilbee.providers.base import ProviderError
from lilbee.providers.fleet.child_guard import release_death_pipe, spawn_bound_child
from lilbee.providers.fleet.engines.base import EngineAdapter, LaunchRequest
from lilbee.providers.roles import RerankMode, RoleTarget, WorkerRole

_HOST = "127.0.0.1"
_READY_TIMEOUT_S = 600.0
_READY_POLL_S = 1.0
_REQUEST_TIMEOUT_S = 600.0
_STOP_WAIT_S = 30.0
_CTX = 2048
_ALL_LAYERS = 999
_EMBED_PATH = "/v1/embeddings"
_RERANK_PATH = "/v1/rerank"
_HEALTH_PATH = "/health"
_PLACEHOLDER_MODEL = "canary"

RERANK_SETS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "How does photosynthesis make sugar?",
        (
            "Photosynthesis converts carbon dioxide and water into glucose using sunlight.",
            "Plants take in light and build sugars from air and water.",
            "The stock market fell sharply on Tuesday.",
            "Glucose is a simple sugar with the formula C6H12O6.",
            "A binary search halves the list at each step.",
            "Leaves are green because of chlorophyll.",
            "The train to Madrid leaves at nine.",
            "Cats sleep for most of the day.",
        ),
    ),
    (
        "Which function finds a value in a sorted list?",
        (
            "def binary_search(items, target): return bisect.bisect_left(items, target)",
            "A sorted list lets you find a value in logarithmic time.",
            "Invoice 4471: 3 units at $19.99.",
            "The river bank was quiet in the evening.",
            "Use bisect to insert into a sorted list.",
            "Photosynthesis needs light.",
            "Sorting algorithms include quicksort and mergesort.",
            "Tokyo cherry trees bloom in spring.",
        ),
    ),
    (
        "Wann ist die Bibliothek geoeffnet?",
        (
            "La bibliotheque municipale ouvre ses portes a neuf heures chaque matin.",
            "The library opens at nine every morning.",
            "Der Bundestag verabschiedete ein neues Gesetz.",
            "Die Bibliothek ist von neun bis siebzehn Uhr geoeffnet.",
            "Moscow is the largest city in Russia.",
            "Cairo lies on the banks of the Nile.",
            "Bring your library card.",
            "Das Wetter ist heute schoen.",
        ),
    ),
    (
        "How long does the fast train take from Madrid to Barcelona?",
        (
            "El tren de alta velocidad conecta Madrid con Barcelona en menos de tres horas.",
            "The high speed train covers the route in under three hours.",
            "Barcelona is known for its architecture.",
            "Flights between the two cities take about an hour.",
            "Invoice 4471 is due on 2026-11-30.",
            "The quick brown fox jumps over the lazy dog.",
            "Madrid is the capital of Spain.",
            "Bananas are rich in potassium.",
        ),
    ),
)
"""The canary inputs of the rerank role: a query and the candidates to score for it."""

Answer = list[list[float]]
"""The answer of one canary run: one vector per text, or one list of scores per rerank set."""


class CanaryUnansweredError(Exception):
    """An engine did not answer the canary; the text says what happened."""


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind((_HOST, 0))
        return int(sock.getsockname()[1])


def _request(
    adapter: EngineAdapter, model: Path, role: WorkerRole, target: RoleTarget, port: int
) -> tuple[list[str], dict[str, str]]:
    """The command and environment that start *adapter* on *model* for *role* on *target*."""
    binary = adapter.binary()
    meta = adapter.model_meta(model)
    spec = adapter.role_spec(role, RerankMode.CROSS_ENCODER, meta)
    argv = adapter.launch_argv(
        spec,
        LaunchRequest(
            binary=binary,
            model_path=model,
            devices=(),
            n_gpu_layers=0 if target is RoleTarget.CPU else _ALL_LAYERS,
            slots=1,
            ctx_per_slot=_CTX,
            target=target,
        ),
    )
    return [*argv, "--port", str(port)], {**os.environ, **adapter.runtime_env(binary)}


def _wait_ready(proc: subprocess.Popen[bytes], url: str) -> None:
    """Return when the server answers its health route; raise when it exits or never answers."""
    deadline = time.monotonic() + _READY_TIMEOUT_S
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise CanaryUnansweredError("the engine stopped while it loaded the model")
        with contextlib.suppress(httpx.HTTPError):
            reply = httpx.get(url + _HEALTH_PATH, timeout=_READY_POLL_S, trust_env=False)
            if reply.status_code == httpx.codes.OK:
                return
        time.sleep(_READY_POLL_S)
    raise CanaryUnansweredError("the engine did not become ready")


@contextlib.contextmanager
def _served(
    adapter: EngineAdapter, model: Path, role: WorkerRole, target: RoleTarget
) -> Iterator[str]:
    """The URL of *adapter* serving *model*; the server stops when the block ends."""
    port = _free_port()
    try:
        argv, env = _request(adapter, model, role, target, port)
        proc = spawn_bound_child(
            argv, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )
    except (ProviderError, OSError) as exc:
        raise CanaryUnansweredError(f"the engine cannot start: {exc}") from exc
    try:
        url = f"http://{_HOST}:{port}"
        _wait_ready(proc, url)
        yield url
    finally:
        proc.terminate()
        try:
            proc.wait(_STOP_WAIT_S)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        release_death_pipe(proc.pid)


def _post(url: str, path: str, body: dict[str, Any]) -> Any:
    try:
        reply = httpx.post(url + path, json=body, timeout=_REQUEST_TIMEOUT_S, trust_env=False)
        reply.raise_for_status()
        return reply.json()
    except (httpx.HTTPError, ValueError) as exc:
        raise CanaryUnansweredError(f"the engine failed a request: {exc}") from exc


def _embed(url: str) -> Answer:
    """One vector for each canary text, asked one text at a time."""
    vectors: Answer = []
    for text in CANARY_TEXTS:
        data = _post(url, _EMBED_PATH, {"input": text, "model": _PLACEHOLDER_MODEL})["data"]
        vectors.append([float(x) for x in data[0]["embedding"]])
    return vectors


def _rerank(url: str) -> Answer:
    """The scores of each rerank set, in the order of its candidates."""
    sets: Answer = []
    for query, documents in RERANK_SETS:
        body = {"query": query, "documents": list(documents), "model": _PLACEHOLDER_MODEL}
        results = _post(url, _RERANK_PATH, body)["results"]
        scores = [0.0] * len(documents)
        for item in results:
            scores[item["index"]] = float(item["relevance_score"])
        sets.append(scores)
    return sets


def ask(adapter: EngineAdapter, role: WorkerRole, model: Path, target: RoleTarget) -> Answer:
    """Start *adapter* on *model*, answer the canary inputs of *role*, and stop it."""
    with _served(adapter, model, role, target) as url:
        try:
            return _embed(url) if role is WorkerRole.EMBED else _rerank(url)
        except (KeyError, IndexError, TypeError) as exc:
            raise CanaryUnansweredError(
                f"the engine gave an answer that cannot be read: {exc!r}"
            ) from exc

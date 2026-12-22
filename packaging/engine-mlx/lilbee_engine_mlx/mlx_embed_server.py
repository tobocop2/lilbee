"""lilbee's embed and rerank server of the mlx pack, built on mlx-lm and mlx only.

One process loads one model for one task:

- ``--task embed`` serves ``POST /v1/embeddings`` in the OpenAI shape. The tokenizer adds its
  own special tokens, as in the model card; for Qwen3-Embedding that is ``<|endoftext|>`` at the
  end. A vector is the final hidden state of the last token, normalised to length 1 (the pooling
  of Qwen3-Embedding).
- ``--task rerank`` serves ``POST /v1/rerank`` in the Cohere shape. A score is the probability
  of "yes" against "no" after the prompt of Qwen3-Reranker.

Both tasks also serve ``POST /tokenize`` and ``POST /detokenize`` in the shape of llama-server,
so the client can cut an input to the window by exact token counts.

After the load, the server prints one line to stderr that names the MLX device, for example
``mlx device: Device(gpu, 0) (Apple M3 Pro)``.

``--list-devices`` alone prints the GPU that the runtime uses as one JSON line and exits, as
llama-server does: ``{"metal": true, "name": ..., "working_set": ...}`` when the default device
reports a working set, else ``{"metal": false}``. It loads no model.

``GET /health`` answers once the model is loaded; the port opens only then. SIGTERM stops the
server. The server imports mlx, mlx-lm, numpy and the standard library, and never
mlx-embeddings, whose licence is GPL-3.0.
"""

from __future__ import annotations

import argparse
import base64
import json
import signal
import sys
import threading
from collections.abc import Callable, Sequence
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Protocol

import numpy as np

TASK_EMBED = "embed"
TASK_RERANK = "rerank"
ROUTES = {TASK_EMBED: "/v1/embeddings", TASK_RERANK: "/v1/rerank"}
TOKENIZE = "/tokenize"
DETOKENIZE = "/detokenize"
"""The routes of the llama.cpp server that the client reads to cut an input to the window."""
FAMILIES = {TASK_EMBED: "Qwen3-Embedding", TASK_RERANK: "Qwen3-Reranker"}
"""The one model family that each task implements."""
MODEL_TYPE = "qwen3"
"""The ``model_type`` in config.json of both families."""
DEVICE_LINE = "mlx device:"
"""The start of the startup line that names the device; the output check of the recorder reads it."""
HEALTH = "/health"
SERVED_NAME = "default_model"
OVERFLOW = "the input holds {count} tokens, which exceeds the window of {limit} tokens"
"""The 400 answer to an input past the window; the adapter's profile matches its words."""

RERANK_PREFIX = (
    "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query "
    'and the Instruct provided. Note that the answer can only be "yes" or "no".'
    "<|im_end|>\n<|im_start|>user\n"
)
RERANK_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
RERANK_INSTRUCTION = "Given a web search query, retrieve relevant passages that answer the query"
"""The default instruction of the Qwen3-Reranker model card."""
_YES = "yes"
_NO = "no"


class Backend(Protocol):
    """The model calls of the server; the only part that needs mlx."""

    def encode(self, text: str, special: bool) -> list[int]:
        """The token ids of *text*; with *special*, plus the tokens of the tokenizer's template."""
        ...

    def decode(self, ids: Sequence[int]) -> str:
        """The text of the token *ids*."""
        ...

    def token_id(self, token: str) -> int:
        """The id of one vocabulary token."""
        ...

    def last_hidden(self, batch: Sequence[Sequence[int]]) -> np.ndarray:
        """The final hidden state at the last token of each sequence, as float32 rows."""
        ...

    def last_logits(self, batch: Sequence[Sequence[int]], picks: Sequence[int]) -> np.ndarray:
        """The logits of the *picks* token ids at the last token of each sequence."""
        ...


class MlxBackend:
    """A model folder loaded by mlx-lm; the batch is padded on the right.

    A causal model reads no token after a position, so right padding leaves the state at
    each sequence's own last token unchanged. The service passes inputs of similar width
    together, so the padding stays small.
    """

    def __init__(self, path: str) -> None:
        import mlx.core as mx
        from mlx_lm import load

        self._mx = mx
        self._model, self._tokenizer = load(path)

    def device_line(self) -> str:
        """The startup line that names the device MLX runs on, in MLX's own words.

        The device is the one ``mx.default_device()`` returns, for example ``Device(gpu, 0)``.
        The name is the one that MLX reports for the Metal device, when it reports one.
        """
        mx = self._mx
        info_of = getattr(mx, "device_info", None) or getattr(
            getattr(mx, "metal", None), "device_info", None
        )
        info = info_of() if callable(info_of) else {}
        name = info.get("device_name") or info.get("architecture")
        return f"{DEVICE_LINE} {mx.default_device()}" + (f" ({name})" if name else "")

    def encode(self, text: str, special: bool) -> list[int]:
        return list(self._tokenizer.encode(text, add_special_tokens=special))

    def decode(self, ids: Sequence[int]) -> str:
        return str(self._tokenizer.decode(list(ids)))

    def token_id(self, token: str) -> int:
        return int(self._tokenizer.convert_tokens_to_ids(token))

    def _last_states(self, batch: Sequence[Sequence[int]]) -> Any:
        mx = self._mx
        width = max(len(ids) for ids in batch)
        padded = mx.array([[*ids, *([0] * (width - len(ids)))] for ids in batch])
        hidden = self._model.model(padded)
        last = mx.array([len(ids) - 1 for ids in batch])
        return hidden[mx.arange(len(batch)), last]

    def last_hidden(self, batch: Sequence[Sequence[int]]) -> np.ndarray:
        states = self._last_states(batch).astype(self._mx.float32)
        return np.array(states)

    def last_logits(self, batch: Sequence[Sequence[int]], picks: Sequence[int]) -> np.ndarray:
        states = self._last_states(batch)
        head = getattr(self._model, "lm_head", None)
        logits = head(states) if head is not None else self._model.model.embed_tokens.as_linear(states)
        chosen = logits[:, self._mx.array(list(picks))].astype(self._mx.float32)
        return np.array(chosen)


MIN_BUCKET_WIDTH = 64
"""Inputs up to this many tokens share one forward pass, however much they differ in width."""
BUCKET_GROWTH = 2
"""A forward pass holds inputs up to this many times as wide as its narrowest one."""


def width_groups(batch: Sequence[Sequence[int]]) -> list[list[int]]:
    """The indexes of *batch* in groups of similar width, each group in input order.

    A forward pass pads its inputs to the widest one, on the right. One input near the window
    would pad every short input beside it to that width, in memory and in time. Sorted by width,
    an input joins the open group while it is at most ``BUCKET_GROWTH`` times as wide as the
    narrowest input of that group, or at most ``MIN_BUCKET_WIDTH`` tokens wide.
    """
    groups: list[list[int]] = []
    narrowest = 0
    for index in sorted(range(len(batch)), key=lambda i: len(batch[i])):
        width = len(batch[index])
        if groups and width <= max(MIN_BUCKET_WIDTH, BUCKET_GROWTH * narrowest):
            groups[-1].append(index)
        else:
            groups.append([index])
            narrowest = width
    return [sorted(group) for group in groups]


def run_in_width_groups(
    batch: Sequence[Sequence[int]], run: Callable[[Sequence[Sequence[int]]], np.ndarray]
) -> np.ndarray:
    """The rows of ``run`` over each width group of *batch*, back in the order of *batch*."""
    groups = width_groups(batch)
    rows = np.concatenate([run([batch[i] for i in group]) for group in groups])
    ordered = np.empty_like(rows)
    ordered[[i for group in groups for i in group]] = rows
    return ordered


class RequestError(Exception):
    """A request the server refuses, with the status of the answer."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status


def _texts(value: Any, field: str) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, list) and value and all(isinstance(v, str) for v in value):
        return list(value)
    raise RequestError(400, f"{field} must be a string or a non-empty list of strings")


class Service:
    """The work of one task over a backend.

    One lock keeps every call of the backend in order, the tokenizer calls as well as the model
    calls. A fast tokenizer is not safe for two threads at once. Tokenizing
    is small next to a model call, so one shared lock costs little and needs no second tokenizer.
    """

    def __init__(self, backend: Backend, task: str, max_length: int) -> None:
        self.backend = backend
        self.task = task
        self.max_length = max_length
        self._lock = threading.Lock()

    def _check(self, ids: list[int]) -> list[int]:
        if len(ids) > self.max_length:
            raise RequestError(400, OVERFLOW.format(count=len(ids), limit=self.max_length))
        return ids

    def _embed_ids(self, text: str) -> list[int]:
        """The ids of *text* as the tokenizer's template makes them; the pooling reads the last."""
        return self._check(self.backend.encode(text, special=True))

    def embed(self, body: dict[str, Any]) -> dict[str, Any]:
        texts = _texts(body.get("input"), "input")
        encoding = body.get("encoding_format", "float")
        if encoding not in ("float", "base64"):
            raise RequestError(400, "encoding_format must be float or base64")
        with self._lock:
            batch = [self._embed_ids(text) for text in texts]
            states = run_in_width_groups(batch, self.backend.last_hidden)
        wanted = body.get("dimensions")
        if wanted is not None and wanted != states.shape[1]:
            raise RequestError(
                400,
                f"dimensions {wanted} is not supported: this model returns vectors of "
                f"{states.shape[1]} values",
            )
        norms = np.linalg.norm(states, axis=1, keepdims=True)
        vectors = (states / np.maximum(norms, 1e-12)).astype("<f4")
        data = [
            {
                "object": "embedding",
                "index": index,
                "embedding": base64.b64encode(vector.tobytes()).decode("ascii")
                if encoding == "base64"
                else vector.tolist(),
            }
            for index, vector in enumerate(vectors)
        ]
        tokens = sum(len(ids) for ids in batch)
        return {
            "object": "list",
            "data": data,
            "model": body.get("model", SERVED_NAME),
            "usage": {"prompt_tokens": tokens, "total_tokens": tokens},
        }

    def _rerank_ids(self, query: str, document: str, instruction: str) -> list[int]:
        """The prompt of Qwen3-Reranker; a long document loses its tail to fit the window."""
        prompt = f"{RERANK_PREFIX}<Instruct>: {instruction}\n<Query>: {query}\n"
        head = self.backend.encode(prompt, special=False)
        tail = self.backend.encode(RERANK_SUFFIX, special=False)
        room = self.max_length - len(head) - len(tail)
        doc = self.backend.encode(f"<Document>: {document}", special=False)
        if room < 1:
            raise RequestError(400, OVERFLOW.format(count=len(head) + len(tail), limit=self.max_length))
        return [*head, *doc[:room], *tail]

    def rerank(self, body: dict[str, Any]) -> dict[str, Any]:
        query = body.get("query")
        if not isinstance(query, str) or not query:
            raise RequestError(400, "query must be a non-empty string")
        documents = _texts(body.get("documents"), "documents")
        top_n = body.get("top_n", len(documents))
        if not isinstance(top_n, int) or isinstance(top_n, bool) or top_n < 1:
            raise RequestError(400, "top_n must be a positive whole number")
        instruction = body.get("instruction", RERANK_INSTRUCTION)
        if not isinstance(instruction, str):
            raise RequestError(400, "instruction must be a string")
        with self._lock:
            batch = [self._rerank_ids(query, doc, instruction) for doc in documents]
            picks = [self.backend.token_id(_NO), self.backend.token_id(_YES)]
            logits = run_in_width_groups(
                batch, lambda part: self.backend.last_logits(part, picks)
            ).astype(np.float64)
        shifted = np.exp(logits - logits.max(axis=1, keepdims=True))
        scores = shifted[:, 1] / shifted.sum(axis=1)
        order = sorted(range(len(documents)), key=lambda i: -scores[i])[:top_n]
        return {
            "model": body.get("model", SERVED_NAME),
            "results": [{"index": i, "relevance_score": float(scores[i])} for i in order],
        }

    def tokenize(self, body: dict[str, Any]) -> dict[str, Any]:
        """The token ids of ``content``, with the template tokens when ``add_special`` is set."""
        content = body.get("content")
        if not isinstance(content, str):
            raise RequestError(400, "content must be a string")
        special = body.get("add_special", False)
        if not isinstance(special, bool):
            raise RequestError(400, "add_special must be true or false")
        with self._lock:
            return {"tokens": self.backend.encode(content, special=special)}

    def detokenize(self, body: dict[str, Any]) -> dict[str, Any]:
        """The text of the token ids in ``tokens``."""
        tokens = body.get("tokens")
        if not isinstance(tokens, list) or not all(
            isinstance(t, int) and not isinstance(t, bool) for t in tokens
        ):
            raise RequestError(400, "tokens must be a list of whole numbers")
        with self._lock:
            return {"content": self.backend.decode(tokens)}

    def answer(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        if path == TOKENIZE:
            return self.tokenize(body)
        if path == DETOKENIZE:
            return self.detokenize(body)
        if path != ROUTES[self.task]:
            raise RequestError(404, f"this server runs the {self.task} task and has no route {path}")
        return self.embed(body) if self.task == TASK_EMBED else self.rerank(body)


def handler_for(service: Service) -> type[BaseHTTPRequestHandler]:
    """The request handler class that answers through *service*."""

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _send(self, status: int, payload: dict[str, Any]) -> None:
            data = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            if self.path == HEALTH:
                self._send(200, {"status": "ok"})
            elif self.path == "/v1/models":
                self._send(200, {"object": "list", "data": [{"id": SERVED_NAME, "object": "model"}]})
            else:
                self._send(404, {"error": {"message": f"no route {self.path}"}})

        def _content_length(self) -> int:
            raw = self.headers.get("Content-Length") or "0"
            if not raw.isascii() or not raw.isdigit():
                # The body cannot be framed, so the connection ends after the answer.
                self.close_connection = True
                raise RequestError(400, "Content-Length must be a whole number")
            return int(raw)

        def do_POST(self) -> None:
            try:
                length = self._content_length()
                body = json.loads(self.rfile.read(length) or b"null")
                if not isinstance(body, dict):
                    raise RequestError(400, "the request body must be a JSON object")
                self._send(200, service.answer(self.path, body))
            except json.JSONDecodeError:
                self._send(400, {"error": {"message": "the request body is not JSON"}})
            except RequestError as exc:
                self._send(exc.status, {"error": {"message": str(exc)}})
            except Exception as exc:
                # A model failure answers the client with its reason instead of a dropped socket.
                self._send(500, {"error": {"message": f"{type(exc).__name__}: {exc}"}})

        def log_message(self, format: str, *args: Any) -> None:
            sys.stderr.write(f"{self.address_string()} {format % args}\n")

    return Handler


def parse_args(argv: Sequence[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="mlx-embed-server")
    parser.add_argument("--model", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--task", choices=sorted(ROUTES), required=True)
    parser.add_argument("--max-length", type=int, required=True)
    return parser.parse_args(argv)


def serve(args: argparse.Namespace, backend: Backend) -> None:
    """Serve *backend* until SIGTERM; the port opens after the model is loaded."""
    server = ThreadingHTTPServer((args.host, args.port), handler_for(Service(backend, args.task, args.max_length)))
    server.daemon_threads = True
    # No request handler can catch the default action; it also replaces an inherited ignore.
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    try:
        server.serve_forever()
    finally:
        server.server_close()


def check_model(path: str, task: str) -> None:
    """Stop with a plain message unless the folder *path* holds the Qwen3 model of *task*.

    The pooling and the prompt of this server are those of Qwen3-Embedding and
    Qwen3-Reranker. Any other model loads and gives wrong vectors or scores, or fails to load.
    """
    family = FAMILIES[task]
    try:
        config = json.loads((Path(path) / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SystemExit(
            f"mlx-embed-server: cannot read config.json in {path} ({exc}). "
            f"The {task} task runs {family} models only."
        ) from None
    model_type = config.get("model_type") if isinstance(config, dict) else None
    if model_type != MODEL_TYPE:
        raise SystemExit(
            f"mlx-embed-server: the model in {path} has model type {model_type!r}. "
            f"The {task} task runs {family} models only, which have model type {MODEL_TYPE!r}."
        )
    name = _model_name(Path(path))
    if family.lower() not in name.lower():
        raise SystemExit(
            f"mlx-embed-server: the model {name!r} in {path} is not a {family} model. "
            f"The {task} task runs {family} models only."
        )


def _model_name(folder: Path) -> str:
    """The repo name of the model in *folder*, the one thing that tells the two families apart.

    The config.json of Qwen3-Embedding, Qwen3-Reranker and a Qwen3 chat model all name the
    architecture Qwen3ForCausalLM, so no config field names the role. A folder in the Hugging
    Face cache is ``models--<org>--<repo>/snapshots/<hash>``, and the repo is read from there.
    """
    if folder.parent.name == "snapshots":
        return folder.parent.parent.name.split("--", 2)[-1]
    return folder.name


LIST_DEVICES = "--list-devices"


def device_answer(mx: Any) -> dict[str, Any]:
    """The GPU that the runtime *mx* uses, as the JSON that ``--list-devices`` prints.

    The CPU device has no working set, and Metal can be available while the default device is
    the CPU. So the answer is Metal exactly when the default device reports a working set.
    """
    info = mx.device_info() if mx.metal.is_available() else {}
    working_set = info.get("max_recommended_working_set_size")
    if working_set is None:
        return {"metal": False}
    return {"metal": True, "name": info["device_name"], "working_set": working_set}


def main(argv: Sequence[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if list(argv) == [LIST_DEVICES]:
        import mlx.core as mx

        print(json.dumps(device_answer(mx)))
        return
    args = parse_args(argv)
    check_model(args.model, args.task)
    backend = MlxBackend(args.model)
    print(backend.device_line(), file=sys.stderr, flush=True)
    serve(args, backend)


if __name__ == "__main__":
    main()

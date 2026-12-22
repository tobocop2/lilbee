"""A scripted chat server for the wiki scenarios: it answers a page prompt with a cited page."""

from __future__ import annotations

import json
import re
import threading
import time
from enum import StrEnum
from pathlib import Path
from typing import Any

from pytest_httpserver import HTTPServer
from werkzeug import Request, Response

MODEL = "scripted-writer"
LOG_NAME = "scripted-chat.jsonl"
LOOPBACK = "127.0.0.1"

SUBJECT_RE = re.compile(r"^(?:Subject|Topic): (?P<label>.+)$", re.MULTILINE)
SOURCES_RE = re.compile(r"^Sources:\n(?P<block>(?:- .+\n?)+)", re.MULTILINE)
CHUNKS_RE = re.compile(r"^Chunks:\n(?P<body>.*?)\n\nWrite the ", re.MULTILINE | re.DOTALL)
CHUNK_HEAD_RE = re.compile(r"\[Chunk \d+\](?: \([^)]*\))?:\n")
SENTENCE_END_RE = re.compile(r"(?<=[.!?])\s+")
CITATION_RULE = "---\n<!-- citations (auto-generated from _citations table -- do not edit) -->"


class ChatMode(StrEnum):
    """How the scripted server answers: with citations, or with none."""

    CITED = "cited"
    UNCITED = "uncited"


def first_sentence(chunk: str) -> str:
    """The first sentence of a chunk, as one line."""
    return SENTENCE_END_RE.split(" ".join(chunk.split()))[0]


def source_holding(sentence: str, names: list[str], root: Path) -> str:
    """The first listed source file under *root* whose text holds *sentence*."""
    for name in names:
        for path in root.rglob(Path(name).name):
            if sentence in " ".join(path.read_text(encoding="utf-8").split()):
                return name
    return ""


def page_for(prompt: str, root: Path, mode: ChatMode) -> tuple[str, dict[str, Any]]:
    """The page that answers *prompt*, and the facts the request log keeps about it."""
    subject = SUBJECT_RE.search(prompt)
    sources = SOURCES_RE.search(prompt)
    chunks = CHUNKS_RE.search(prompt)
    if not (subject and sources and chunks):
        return "scripted chat server: not a wiki page prompt", {"kind": "other"}
    names = [line[2:].strip() for line in sources["block"].splitlines()]
    bodies = [part.strip() for part in CHUNK_HEAD_RE.split(chunks["body"])[1:]]
    label = subject["label"].strip()
    claims: list[tuple[str, str]] = []
    for body in bodies:
        sentence = first_sentence(body)
        name = source_holding(sentence, names, root)
        if name and sentence not in [claimed for claimed, _ in claims]:
            claims.append((sentence, name))
    cited = mode is ChatMode.CITED
    lines = [f"# {label}", "", f"This page covers {label}.", ""]
    for number, (sentence, _) in enumerate(claims, start=1):
        lines += [f"{sentence}{f' [^src{number}]' if cited else ''}", ""]
    if cited and claims:
        lines.append(CITATION_RULE)
        lines += [
            f'[^src{number}]: {name}, excerpt: "{sentence}"'
            for number, (sentence, name) in enumerate(claims, start=1)
        ]
    facts = {
        "kind": "page",
        "label": label,
        "sources": names,
        "chunks": len(bodies),
        "cited": len(claims) if cited else 0,
    }
    return "\n".join(lines) + "\n", facts


def completion(text: str) -> dict[str, Any]:
    """An OpenAI chat completion that holds *text*."""
    return {
        "id": "scripted-1",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": MODEL,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }


def stream_events(text: str) -> str:
    """The server-sent events of a streamed completion: the text in one delta, then the stop."""
    base = {"id": "scripted-1", "object": "chat.completion.chunk", "model": MODEL}
    delta = {**base, "choices": [{"index": 0, "delta": {"role": "assistant", "content": text}}]}
    stop = {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
    return "".join(f"data: {json.dumps(event)}\n\n" for event in (delta, stop)) + "data: [DONE]\n\n"


class ScriptedChat:
    """The scripted server on a free port; every chat request adds one line to the log file."""

    def __init__(self, root: Path, log: Path, mode: ChatMode) -> None:
        self.root = root
        self.log = log
        self.mode = mode
        self._lock = threading.Lock()
        self._server = HTTPServer(host=LOOPBACK, port=0, threaded=True)
        self._server.expect_request(re.compile(r".*/models/?$"), method="GET").respond_with_json(
            {"object": "list", "data": [{"id": MODEL, "object": "model"}]}
        )
        self._server.expect_request(
            re.compile(r".*/chat/completions$"), method="POST"
        ).respond_with_handler(self._answer)
        self._server.expect_request(re.compile(r".*"), method="GET").respond_with_json(
            {"status": "ok"}
        )

    @property
    def config(self) -> dict[str, str]:
        """The settings that point lilbee at this server."""
        return {
            "chat_model": f"lm_studio/{MODEL}",
            "lm_studio_base_url": self._server.url_for("/v1"),
        }

    def start(self) -> None:
        """Open the port."""
        self._server.start()

    def stop(self) -> None:
        """Close the port."""
        self._server.stop()

    def _answer(self, request: Request) -> Response:
        body = request.get_json()
        prompt = "\n".join(
            str(message.get("content", ""))
            for message in body.get("messages", [])
            if message.get("role") == "user"
        )
        text, facts = page_for(prompt, self.root, self.mode)
        with self._lock, self.log.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"path": request.path, **facts}) + "\n")
        if body.get("stream"):
            return Response(stream_events(text), content_type="text/event-stream")
        return Response(json.dumps(completion(text)), content_type="application/json")

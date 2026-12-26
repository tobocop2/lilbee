"""The mitmproxy addon of the recorded Hub: replays the folder, and records what it lacks.

mitmproxy loads this file in its own environment, so nothing else imports it.
"""

from __future__ import annotations

import os
from pathlib import Path

import hub_store
from mitmproxy import http

FOLDER = Path(os.environ[hub_store.DIR_ENV])
FAILURES = Path(os.environ[hub_store.FAILURES_ENV])
RECORD = os.environ.get(hub_store.RECORD_ENV) == "1"
REPLAYED = "replayed"


def _key(flow: http.HTTPFlow) -> str:
    request = flow.request
    return hub_store.request_key(
        request.method, request.pretty_url, request.headers.get("range", "")
    )


def _report(line: str) -> None:
    with FAILURES.open("a", encoding="utf-8") as sink:
        sink.write(f"{line}\n")


def request(flow: http.HTTPFlow) -> None:
    """Answer from the folder; only a recording run sends a request on to the Hub."""
    answer = hub_store.load(FOLDER, _key(flow))
    if answer is None:
        if RECORD:
            return
        _report(f"no recorded answer: {flow.request.method} {flow.request.pretty_url}")
        flow.response = http.Response.make(404, b"", {"x-error-message": "no recorded answer"})
        return
    body = b"" if flow.request.method == "HEAD" else answer.body
    flow.metadata[REPLAYED] = True
    flow.response = http.Response.make(answer.status, body, answer.headers)


def response(flow: http.HTTPFlow) -> None:
    """Keep the answer of the Hub while recording."""
    if not RECORD or flow.response is None or flow.metadata.get(REPLAYED):
        return
    headers = dict(flow.response.headers)
    answer = hub_store.Answer(flow.response.status_code, headers, flow.response.content or b"")
    try:
        hub_store.save(FOLDER, _key(flow), answer)
    except hub_store.Unrecordable as refused:
        _report(f"not recorded: {refused}")

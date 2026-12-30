"""The mitmproxy addon of the recorded Hub: replays the folder, and records what it lacks.

mitmproxy loads this file in its own environment, so nothing else imports it.
"""

from __future__ import annotations

import os
import urllib.error
import urllib.request
from pathlib import Path

import hub_store
from mitmproxy import http

FOLDER = Path(os.environ[hub_store.DIR_ENV])
FAILURES = Path(os.environ[hub_store.FAILURES_ENV])
RECORD = os.environ.get(hub_store.RECORD_ENV) == "1"
BROKEN = os.environ.get(hub_store.BROKEN_ENV, "")
READ_TIMEOUT = 60
REPLAYED = "replayed"


def _key(flow: http.HTTPFlow) -> str:
    return hub_store.request_key(flow.request.method, flow.request.pretty_url)


def _report(line: str) -> None:
    with FAILURES.open("a", encoding="utf-8") as sink:
        sink.write(f"{line}\n")


def _read_head(url: str) -> hub_store.Answer:
    """The start of the model file at `url`, read from the Hub."""
    kept = hub_store.JUDGED_MODELS[hub_store.model_repo(url)]
    headers = {"Range": f"bytes=0-{kept - 1}", "Accept-Encoding": "identity"}
    try:
        asked = urllib.request.Request(url, headers=headers)  # noqa: S310  a URL of the Hub
        with urllib.request.urlopen(asked, timeout=READ_TIMEOUT) as given:  # noqa: S310
            return hub_store.Answer(given.status, dict(given.headers), given.read(kept))
    except urllib.error.HTTPError as refused:
        return hub_store.Answer(refused.code, {}, b"")


def _kept_head(url: str) -> hub_store.Answer | None:
    """The recorded start of the model file at `url`; a recording run reads a missing one."""
    key = hub_store.request_key("GET", url)
    kept = hub_store.load(FOLDER, key)
    if kept is None and RECORD:
        try:
            hub_store.save(FOLDER, key, _read_head(url))
        except hub_store.Unrecordable as refused:
            _report(f"not recorded: {refused}")
        kept = hub_store.load(FOLDER, key)
    return kept


def _answer_file(flow: http.HTTPFlow) -> None:
    """Answer a read of a part of a judged model file from its recorded header."""
    method, url = flow.request.method, flow.request.pretty_url
    broken = hub_store.model_repo(url) == BROKEN
    kept = hub_store.broken_model() if broken else _kept_head(url)
    if kept is None:
        _refuse(flow)
        return
    wanted = flow.request.headers.get("range", "")
    answer = hub_store.file_answer(kept, method, wanted)
    flow.metadata[REPLAYED] = True
    flow.response = http.Response.make(answer.status, answer.body, answer.headers)
    # The proxy sets the length of the empty body; a HEAD answer states the size of the file.
    if "content-length" in answer.headers:
        flow.response.headers["content-length"] = answer.headers["content-length"]


def _is_judged(url: str) -> bool:
    """True for a model that this run names; the Hub of the run has no other one to judge."""
    return hub_store.model_repo(url) in {BROKEN, *hub_store.JUDGED_MODELS}


def _answer_absent(flow: http.HTTPFlow) -> None:
    """Answer as the Hub does for a repository that it does not have."""
    flow.metadata[REPLAYED] = True
    flow.response = http.Response.make(404, b"", {})


def _refuse(flow: http.HTTPFlow) -> None:
    _report(f"{hub_store.NO_ANSWER}: {flow.request.method} {flow.request.pretty_url}")
    flow.response = http.Response.make(404, b"", {"x-error-message": hub_store.NO_ANSWER})


def request(flow: http.HTTPFlow) -> None:
    """Answer from the folder; only a recording run sends a request on to the Hub."""
    url = flow.request.pretty_url
    part = flow.request.method == "HEAD" or "range" in flow.request.headers
    part = part and hub_store.is_model_file(url)
    if (part or hub_store.is_size_listing(url)) and not _is_judged(url):
        _answer_absent(flow)
        return
    if part:
        _answer_file(flow)
        return
    answer = hub_store.load(FOLDER, _key(flow))
    if answer is None:
        if RECORD:
            return
        _refuse(flow)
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

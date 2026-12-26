"""The recorded Hugging Face answers of the scenarios: one gzip JSON file for each request.

The proxy addon runs in the proxy's own environment, so this module uses the standard library only.
"""

from __future__ import annotations

import base64
import gzip
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

# What the run tells the proxy: the folder, where to list failures, and whether to record.
DIR_ENV = "LILBEE_E2E_HUB_DIR"
FAILURES_ENV = "LILBEE_E2E_HUB_FAILURES"
RECORD_ENV = "LILBEE_E2E_HUB_RECORD"
# The hosts whose requests the proxy answers from the folder, as a regular expression.
HUB_HOSTS = r"(^|\.)(huggingface\.co|hf\.co)(:443)?$"
# A file host signs each URL; the signature differs between runs and carries the recorder's address.
FILE_HOST = re.compile(r"(^|\.)hf\.co$")
# An answer larger than this is a model download, which no file in the repository holds.
MAX_BODY = 8 * 1024 * 1024
# Fields of a model that lilbee does not read and that hold most of a listing's bytes.
UNREAD_FIELDS = frozenset({"chat_template", "chat_template_jinja", "tokenizer_config"})
# The one field of a model card that lilbee reads.
CARD_FIELD = "description"
KEPT_HEADERS = (
    "content-type",
    "content-range",
    "link",
    "location",
    "etag",
    "x-repo-commit",
    "x-linked-size",
    "x-linked-etag",
    "x-error-code",
    "x-error-message",
)


class Unrecordable(ValueError):
    """An answer that must not become a file."""


@dataclass(frozen=True)
class Answer:
    """One answer of the Hub."""

    status: int
    headers: dict[str, str]
    body: bytes


def stable_url(url: str) -> str:
    """The URL without the signature that a file host adds."""
    parts = urlsplit(url)
    if not FILE_HOST.search(parts.hostname or ""):
        return url
    return urlunsplit((parts.scheme, parts.netloc, parts.path, "", ""))


def request_key(method: str, url: str, range_header: str = "") -> str:
    """What names a request: its method, its stable URL and the byte range it asks for."""
    return " ".join(part for part in (method, stable_url(url), range_header) if part)


def answer_path(folder: Path, key: str) -> Path:
    """The file of a request: a readable start of its path and a hash of the whole key."""
    url = key.split(" ")[1]
    slug = re.sub(r"[^\w.-]+", "_", urlsplit(url).path).strip("_")[:60]
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:12]
    return folder / f"{slug}-{digest}.json.gz"


def _without_unread(value: object) -> object:
    if isinstance(value, list):
        return [_without_unread(item) for item in value]
    if not isinstance(value, dict):
        return value
    kept = {k: _without_unread(v) for k, v in value.items() if k not in UNREAD_FIELDS}
    card = kept.get("cardData")
    if isinstance(card, dict):
        kept["cardData"] = {k: v for k, v in card.items() if k == CARD_FIELD}
    return kept


def trimmed(body: bytes, content_type: str) -> bytes:
    """A JSON body without the fields that lilbee does not read; any other body unchanged."""
    if "json" not in content_type:
        return body
    try:
        document = json.loads(body)
    except ValueError:
        return body
    return json.dumps(_without_unread(document), separators=(",", ":")).encode("utf-8")


def save(folder: Path, key: str, answer: Answer) -> None:
    """Write one answer; a rate limit, a server error or a download is refused."""
    if answer.status == 429 or answer.status >= 500:
        raise Unrecordable(f"the Hub answered {answer.status} to {key}")
    headers = {k.lower(): v for k, v in answer.headers.items() if k.lower() in KEPT_HEADERS}
    if "location" in headers:
        headers["location"] = stable_url(headers["location"])
    body = trimmed(answer.body, headers.get("content-type", ""))
    if len(body) > MAX_BODY:
        raise Unrecordable(f"{key} is a download of {len(body)} bytes")
    document = {
        "key": key,
        "status": answer.status,
        "headers": headers,
        "body": base64.b64encode(body).decode("ascii"),
    }
    folder.mkdir(parents=True, exist_ok=True)
    text = json.dumps(document, sort_keys=True).encode("utf-8")
    answer_path(folder, key).write_bytes(gzip.compress(text, mtime=0))


def load(folder: Path, key: str) -> Answer | None:
    """The recorded answer of a request, or None when there is none."""
    path = answer_path(folder, key)
    if not path.is_file():
        return None
    document = json.loads(gzip.decompress(path.read_bytes()))
    return Answer(document["status"], document["headers"], base64.b64decode(document["body"]))

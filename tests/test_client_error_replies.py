"""The answer about a stopped sync gives a client its own words on each reply path."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable, Iterator

import pytest

from lilbee import mcp_server
from lilbee.app.services import get_services, set_services
from lilbee.catalog import download
from lilbee.catalog.download import retry_reporter
from lilbee.core.client_text import UNEXPECTED_FAILURE_MESSAGE, full_text
from lilbee.core.config import cfg
from lilbee.data.store import HeldOut, HeldRecord
from lilbee.providers.base import BACKEND_FAILURE_MESSAGE
from lilbee.retrieval.query.searcher import AskResult
from lilbee.server import handlers
from tests.conftest import make_mock_services

_CAUSE = "The engine stopped: /home/someone/models/m.gguf: ggml_abort."
_SHOWN = "The model server failed."
_FULL = (
    "Nothing is indexed: 1 document failed to ingest. The error was: "
    "The engine stopped: /home/someone/models/m.gguf: ggml_abort. "
    "Run `lilbee sync` to try again."
)


_HEAD = "Nothing is indexed: 1 document failed to ingest."
_STEP = "Run `lilbee sync` to try again."


def _answer(cause: str) -> str:
    return f"{_HEAD} The error was: {cause} {_STEP}"


@pytest.fixture(autouse=True)
def stopped_sync(monkeypatch) -> Iterator[HeldRecord]:
    """An empty library whose one file an engine failure held out."""
    services = make_mock_services()
    record = HeldRecord(HeldOut.RETRY, "h", _CAUSE, client_reason=_SHOWN)
    services.store.has_chunks.return_value = False
    services.store.held_records.return_value = {"a.txt": record}
    services.provider.role_ready.return_value = True
    services.provider.warm_progress.return_value = None
    services.provider.max_concurrent_chats.return_value = 1
    set_services(services)
    monkeypatch.setattr(cfg, "chat_model", "org/repo/m.gguf")
    monkeypatch.setattr(cfg, "embedding_model", "org/repo/e.gguf")
    yield record
    set_services(None)


async def _token(frames) -> str:
    text = "".join([frame async for frame in frames])
    [data] = [
        block.split("data: ", 1)[1] for block in text.split("\n\n") if "event: token" in block
    ]
    return str(json.loads(data)["token"])


async def _ask() -> str:
    return (await handlers.ask("q")).answer


async def _ask_stream() -> str:
    return await _token(handlers.ask_stream("q"))


async def _chat() -> str:
    return (await handlers.chat("q", [])).answer


async def _chat_stream() -> str:
    return await _token(handlers.chat_stream("q", []))


async def _mcp_ask() -> str:
    return str((await mcp_server.ask("q"))["answer"])


@pytest.mark.parametrize("reply", [_ask, _ask_stream, _chat, _chat_stream, _mcp_ask])
async def test_each_reply_gives_the_client_words_of_the_cause(
    reply: Callable[[], Awaitable[str]],
) -> None:
    assert await reply() == _answer(_SHOWN)


@pytest.mark.parametrize(
    ("stored", "answer"),
    [
        (None, _answer("An earlier sync held this file out.")),
        (BACKEND_FAILURE_MESSAGE, _answer("The model backend is unavailable.")),
        (UNEXPECTED_FAILURE_MESSAGE.rstrip("."), f"{_HEAD} {_STEP}"),
    ],
    ids=["older-sync", "backend", "no-words"],
)
def test_the_answer_to_a_client_has_one_next_step(stored: str | None, answer: str) -> None:
    record = HeldRecord(HeldOut.RETRY, "h", _CAUSE)
    if stored is not None:
        record = HeldRecord(HeldOut.RETRY, "h", _CAUSE, client_reason=stored)
    get_services().store.held_records.return_value = {"a.txt": record}

    assert asyncio.run(_ask()) == answer


def test_the_terminal_keeps_the_full_cause() -> None:
    result = get_services().searcher.ask_raw("q")

    assert full_text(result.answer) == _FULL
    assert result.model_dump()["answer"] == _answer(_SHOWN)


def test_an_answer_with_no_words_of_its_own_is_sent_as_it_is() -> None:
    assert AskResult(answer="yes", sources=[]).model_dump()["answer"] == "yes"


def test_a_retry_notice_keeps_the_transfer_error_from_a_client(monkeypatch) -> None:
    notices: list[str] = []
    monkeypatch.setattr(download, "_backoff", lambda *_a: None)

    def fail() -> None:
        raise download._TransientDownloadError("Transfer failed: https://x.example/m?sig=1")

    with pytest.raises(RuntimeError):
        download._retry_transient(fail, retry_reporter(notices.append))

    again = f"Attempt 1 of {download._TRANSFER_RETRIES + 1} failed; trying again."
    assert full_text(notices[0]) == f"Transfer failed: https://x.example/m?sig=1. {again}"
    assert notices[0] == f"The transfer failed. {again}"

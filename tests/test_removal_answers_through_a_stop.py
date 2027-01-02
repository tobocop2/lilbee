"""A removal request that a stop cancels ends its removal and still answers."""

from __future__ import annotations

import asyncio
import contextvars
import threading

import pytest

from lilbee.data.store.types import RemoveResult
from lilbee.server.handlers import documents
from lilbee.server.handlers.threads import to_thread_unbroken


async def test_a_cancelled_removal_still_answers(monkeypatch: pytest.MonkeyPatch) -> None:
    started = threading.Event()
    release = threading.Event()

    def slow_removal(names: list[str]) -> RemoveResult:
        started.set()
        release.wait(10)
        return RemoveResult(removed=names, not_found=[])

    monkeypatch.setattr("lilbee.app.ingest.remove_documents_durably", slow_removal)
    request = asyncio.ensure_future(documents.delete_documents(["kiln.txt"]))
    await asyncio.to_thread(started.wait, 10)
    for _ in range(2):
        # The teardown of a loop cancels every task, not only the request.
        for task in asyncio.all_tasks() - {asyncio.current_task()}:
            task.cancel()
        await asyncio.sleep(0.05)
    assert not request.done()
    release.set()
    answer = await request
    assert answer.removed == ["kiln.txt"]
    assert request.cancelling() == 0


async def test_the_work_reads_the_context_of_its_caller() -> None:
    caller = contextvars.ContextVar("caller", default="none")
    caller.set("the request")
    assert await to_thread_unbroken(caller.get) == "the request"


async def test_an_earlier_cancel_of_the_caller_is_kept() -> None:
    release = threading.Event()
    counted: list[int] = []

    async def caller() -> None:
        task = asyncio.current_task()
        assert task is not None
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.sleep(1)
        await to_thread_unbroken(lambda: release.wait(10), keep_cancel=False)
        counted.append(task.cancelling())

    request = asyncio.ensure_future(caller())
    await asyncio.sleep(0.05)
    request.cancel()
    await asyncio.sleep(0.05)
    release.set()
    await request
    assert counted == [1]


async def test_by_default_the_cancel_lands_after_the_work() -> None:
    release = threading.Event()
    done: list[str] = []

    def work() -> None:
        release.wait(10)
        done.append("work")

    async def caller() -> None:
        await to_thread_unbroken(work)
        await asyncio.sleep(0)
        done.append("after")

    task = asyncio.ensure_future(caller())
    await asyncio.sleep(0.05)
    task.cancel()
    await asyncio.sleep(0.05)
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert done == ["work"]

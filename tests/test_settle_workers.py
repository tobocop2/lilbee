"""The shared wait for the app's workers passes over a replaced worker and nothing else."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from types import SimpleNamespace

import pytest
from textual.worker import WorkerCancelled, WorkerFailed

from tests._lilbee_app_test_host import LilbeeAppHost, settle_workers

_GROUP = "settle-test"


async def _fail() -> None:
    raise ValueError("the worker broke")


async def _fail_after(signal: asyncio.Event) -> None:
    await signal.wait()
    await _fail()


async def _settle_while(app: LilbeeAppHost, pilot, act: Callable[[], object]) -> None:
    """Run *act* once the wait has begun to await the workers."""
    pending = [act]

    async def pause() -> None:
        await pilot.pause()
        if pending:
            asyncio.get_running_loop().call_soon(pending.pop())

    await settle_workers(SimpleNamespace(app=app, pause=pause))


def _start(app: LilbeeAppHost, work, *, group: str = _GROUP, exclusive: bool = False):
    return app.run_worker(work, group=group, exclusive=exclusive, exit_on_error=False)


async def test_a_replaced_worker_does_not_end_the_wait():
    app = LilbeeAppHost()
    async with app.run_test() as pilot:
        gate = asyncio.Event()
        done = []

        async def finish() -> None:
            await gate.wait()
            done.append(True)

        def replace() -> None:
            _start(app, finish(), exclusive=True)
            asyncio.get_running_loop().call_later(0.2, gate.set)

        _start(app, asyncio.Event().wait())
        await _settle_while(app, pilot, replace)
        assert done == [True]


async def test_a_cancel_without_a_replacement_is_raised():
    app = LilbeeAppHost()
    async with app.run_test() as pilot:
        worker = _start(app, asyncio.Event().wait())
        with pytest.raises(WorkerCancelled):
            await _settle_while(app, pilot, worker.cancel)


async def test_a_newer_worker_that_replaces_nothing_does_not_excuse_a_cancel():
    app = LilbeeAppHost()
    async with app.run_test() as pilot:
        worker = _start(app, asyncio.Event().wait())

        def cancel_and_start() -> None:
            worker.cancel()
            _start(app, asyncio.sleep(0))

        with pytest.raises(WorkerCancelled):
            await _settle_while(app, pilot, cancel_and_start)


async def test_a_failure_beside_a_replaced_worker_is_raised():
    app = LilbeeAppHost()
    async with app.run_test() as pilot:
        broken = asyncio.Event()

        def replace_and_break() -> None:
            _start(app, asyncio.sleep(0), exclusive=True)
            broken.set()

        _start(app, asyncio.Event().wait())
        _start(app, _fail_after(broken), group="other")
        with pytest.raises(WorkerFailed, match="the worker broke"):
            await _settle_while(app, pilot, replace_and_break)


async def test_the_failure_of_the_replacement_is_raised():
    app = LilbeeAppHost()
    async with app.run_test() as pilot:
        _start(app, asyncio.Event().wait())
        with pytest.raises(WorkerFailed, match="the worker broke"):
            await _settle_while(app, pilot, lambda: _start(app, _fail(), exclusive=True))


async def test_two_failures_are_both_raised():
    app = LilbeeAppHost()
    async with app.run_test() as pilot:
        broken = asyncio.Event()
        _start(app, _fail_after(broken))
        _start(app, _fail_after(broken))
        with pytest.raises(ExceptionGroup) as raised:
            await _settle_while(app, pilot, broken.set)
        assert [type(error) for error in raised.value.exceptions] == [WorkerFailed, WorkerFailed]

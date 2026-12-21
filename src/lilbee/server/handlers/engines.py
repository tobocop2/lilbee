"""The engine install and update streams: SSE progress for one run, and the stop of a run."""

from __future__ import annotations

import asyncio
import logging
import weakref
from collections.abc import AsyncGenerator, Callable
from dataclasses import replace

import lilbee.app.engine_service as service
from lilbee.app.services import get_services
from lilbee.catalog.models import DownloadProgress
from lilbee.runtime.add_registry import AddIdRunningError, AddRegistry
from lilbee.runtime.cancellation import TaskCancelledError
from lilbee.runtime.progress import SseErrorCode, SseEvent
from lilbee.server.handlers.sse import SseStream, sse_done, sse_error, sse_event
from lilbee.server.models import EngineInstalledResponse, EngineUpdatedResponse

log = logging.getLogger(__name__)

#: The key in the update registry of an update of every engine.
_EVERY_ENGINE = ""


class EngineInstallRunningError(ValueError):
    """Another install of the same engine runs."""

    def __init__(self, engine: str) -> None:
        super().__init__(f"An install of the engine '{engine}' is already running")


class EngineUpdateRunningError(ValueError):
    """An update that covers the same engine runs."""

    def __init__(self, held: str) -> None:
        what = f"the engine '{held}'" if held else "every engine"
        super().__init__(f"An update of {what} is already running")


def installed_response(built: service.InstalledBuild) -> EngineInstalledResponse:
    """The answer for a finished install, the same on the blocking route and the stream."""
    return EngineInstalledResponse(
        engine=built.engine,
        version=built.version,
        backend=built.backend,
        note=built.note,
        not_run_on=list(built.not_run_on),
        engines_folder=str(service.engines_folder()),
    )


def updated_response(changed: list[service.EngineUpdate]) -> EngineUpdatedResponse:
    """The answer for a finished update, the same on the blocking route and the stream."""
    return EngineUpdatedResponse(
        updated=[change.label for change in changed],
        engines_folder=str(service.engines_folder()),
    )


def engine_install_stream(name: str) -> AsyncGenerator[str, None]:
    """Reserve *name* and start its install now; return the stream of its frames.

    Raises :class:`EngineInstallRunningError` when an install of *name* runs.
    """
    sse = SseStream()
    try:
        return _reserved_stream(
            get_services().engine_install_registry,
            name,
            sse,
            lambda: _install_blocking(name, sse),
            "Engine install stream",
        )
    except AddIdRunningError as exc:
        raise EngineInstallRunningError(name) from exc


def engine_update_stream(name: str | None, confirmed: bool) -> AsyncGenerator[str, None]:
    """Reserve *name*, or every engine, and start the update now; return its frames.

    An update of every engine and an update of one engine exclude each other. Raises
    :class:`EngineUpdateRunningError` when an update that covers the engine runs.
    """
    registry = get_services().engine_update_registry
    key = _EVERY_ENGINE if name is None else name
    held = registry.running()
    blocking = held if name is None else held & {key, _EVERY_ENGINE}
    if blocking:
        raise EngineUpdateRunningError(min(blocking))
    sse = SseStream()
    return _reserved_stream(
        registry, key, sse, lambda: _update_blocking(name, confirmed, sse), "Engine update stream"
    )


def cancel_engine_install(name: str) -> bool:
    """Stop the install of *name* as the user's cancel; False when none runs.

    The stream of the install ends with a ``done`` event that carries ``cancelled``.
    """
    return get_services().engine_install_registry.cancel(name)


def cancel_engine_update(name: str | None) -> bool:
    """Stop the update of *name*, or of every engine, as the user's cancel; False when none runs."""
    key = _EVERY_ENGINE if name is None else name
    return get_services().engine_update_registry.cancel(key)


def _reserved_stream(
    registry: AddRegistry,
    key: str,
    sse: SseStream,
    work: Callable[[], None],
    label: str,
) -> AsyncGenerator[str, None]:
    """Hold *key* and start *work* on a thread; return the stream of its frames.

    The key is held from this call, before the route answers, so a cancel that arrives
    before the first frame still reaches the run. The key is freed when the run ends on
    its worker thread, not when the client leaves.
    """
    release = registry.reserve(key, sse.stop_by_user)
    worker = asyncio.ensure_future(asyncio.to_thread(work))
    # A done callback runs on the loop thread, so the registry sees one thread. The stream
    # waits on a shield: a client that leaves cancels the shield, never the worker.
    worker.add_done_callback(lambda _done: release())
    stream = _frames(sse, asyncio.shield(worker), label)
    # A body that is never iterated never runs its finally; the stop goes with the stream.
    weakref.finalize(stream, sse.cancel.set)
    return stream


async def _frames(
    sse: SseStream, task: asyncio.Future[None], label: str
) -> AsyncGenerator[str, None]:
    """Yield the SSE frames of the run in *task*.

    A client that leaves sets the cancel in the ``finally``, which ends the download, also
    during the wait between two attempts. A stop by the user ends with ``done`` and ``cancelled``.
    """
    try:
        async for frame in sse.drain(task, label):
            yield frame
    finally:
        sse.cancel.set()


def _hooks(sse: SseStream) -> tuple[Callable[[DownloadProgress], None], Callable[[str], None]]:
    """The progress and retry callbacks that queue frames from the worker thread."""

    def on_update(progress: DownloadProgress) -> None:
        # Raise, not return: the download runs in a thread asyncio cannot interrupt, and
        # reads the cancel only between attempts, so a byte callback is the way to stop it.
        if sse.cancel.is_set():
            raise TaskCancelledError
        body = {"percent": progress.percent, "detail": progress.detail}
        sse.loop.call_soon_threadsafe(
            sse.queue.put_event_nowait, sse_event(SseEvent.PROGRESS, body), SseEvent.PROGRESS
        )

    def on_retry(message: str) -> None:
        sse.put_threadsafe(sse_event(SseEvent.RETRY, {"message": message}))

    return on_update, on_retry


def _report_cancel(sse: SseStream, what: str) -> None:
    """End a cancelled run: ``done`` for a user's stop, a log line for a client that left."""
    if sse.stopped_by_user:
        sse.put_threadsafe(sse_done({"cancelled": True}))
    else:
        log.info("%s aborted: client disconnected", what)


def _install_blocking(name: str, sse: SseStream) -> None:
    """Install *name*, queue its frames from this thread, and end the queue."""
    on_update, on_retry = _hooks(sse)
    try:
        built = service.install(name, on_update=on_update, on_retry=on_retry, cancel=sse.cancel)
        sse.put_threadsafe(sse_done(installed_response(built).model_dump()))
    except service.RouterCancelledError as exc:
        if sse.stopped_by_user:
            note = "The engine is installed. The router that starts it is not. Install again."
            built = replace(exc.built, note=note)
            sse.put_threadsafe(sse_done(installed_response(built).model_dump()))
        else:
            log.info("Engine install of %s aborted: client disconnected", name)
    except TaskCancelledError:
        _report_cancel(sse, f"Engine install of {name}")
    except service.EngineInstallRefusedError as exc:
        sse.put_threadsafe(sse_error(str(exc), code=SseErrorCode.ENGINE_INSTALL_REFUSED))
    except Exception as exc:
        sse.put_threadsafe(sse_error(str(exc)))
    finally:
        sse.put_threadsafe(None)


def _update_blocking(name: str | None, confirmed: bool, sse: SseStream) -> None:
    """Update *name*, or every engine, queue its frames from this thread, and end the queue."""
    on_update, on_retry = _hooks(sse)
    try:
        changed = service.update(name, on_update, on_retry, sse.cancel, confirmed)
        sse.put_threadsafe(sse_done(updated_response(changed).model_dump()))
    except TaskCancelledError:
        _report_cancel(sse, "Engine update")
    except Exception as exc:
        sse.put_threadsafe(sse_error(str(exc)))
    finally:
        sse.put_threadsafe(None)

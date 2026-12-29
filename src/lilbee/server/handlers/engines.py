"""The engine install stream: SSE progress for one install, and the stop of a run."""

from __future__ import annotations

import asyncio
import logging
import weakref
from collections.abc import AsyncGenerator
from dataclasses import replace

import lilbee.app.engine_service as service
from lilbee.app.services import get_services
from lilbee.catalog.models import DownloadProgress
from lilbee.core.client_text import ClientFacing, client_text, text_for_client
from lilbee.runtime.add_registry import AddIdRunningError
from lilbee.runtime.cancellation import TaskCancelledError
from lilbee.runtime.progress import SseErrorCode, SseEvent
from lilbee.server.handlers.sse import SseStream, sse_done, sse_error, sse_event
from lilbee.server.models import EngineInstalledResponse

log = logging.getLogger(__name__)


class EngineInstallRunningError(ClientFacing, ValueError):
    """Another install of the same engine runs."""

    def __init__(self, engine: str) -> None:
        super().__init__(f"An install of the engine '{engine}' is already running")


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


def engine_install_stream(name: str) -> AsyncGenerator[str, None]:
    """Reserve *name* and start its install now; return the stream of its frames.

    The engine is held from this call, before the route answers, so a cancel that
    arrives before the first frame still reaches the install. The name is freed when
    the install ends on its worker thread, not when the client leaves. Raises
    :class:`EngineInstallRunningError` when an install of *name* runs.
    """
    sse = SseStream()
    try:
        release = get_services().engine_install_registry.reserve(name, sse.stop_by_user)
    except AddIdRunningError as exc:
        raise EngineInstallRunningError(name) from exc
    worker = asyncio.ensure_future(asyncio.to_thread(_install_blocking, name, sse))
    # A done callback runs on the loop thread, so the registry sees one thread. The stream
    # waits on a shield: a client that leaves cancels the shield, never the worker.
    worker.add_done_callback(lambda _done: release())
    stream = _install_frames(sse, asyncio.shield(worker))
    # A body that is never iterated never runs its finally; the stop goes with the stream.
    weakref.finalize(stream, sse.cancel.set)
    return stream


def cancel_engine_install(name: str) -> bool:
    """Stop the install of *name* as the user's cancel; False when none runs.

    The stream of the install ends with a ``done`` event that carries ``cancelled``.
    """
    return get_services().engine_install_registry.cancel(name)


async def _install_frames(sse: SseStream, task: asyncio.Future[None]) -> AsyncGenerator[str, None]:
    """Yield the SSE frames of the install that runs in *task*.

    A client that leaves sets the cancel in the ``finally``, which ends the download, also
    during the wait between two attempts. A stop by the user ends with ``done`` and ``cancelled``.
    """
    try:
        async for frame in sse.drain(task, "Engine install stream"):
            yield frame
    finally:
        sse.cancel.set()


def _install_blocking(name: str, sse: SseStream) -> None:
    """Install *name*, queue its frames from this thread, and end the queue."""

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
        sse.put_threadsafe(sse_event(SseEvent.RETRY, {"message": text_for_client(message)}))

    try:
        built = service.install(name, on_update=on_update, on_retry=on_retry, cancel=sse.cancel)
        sse.put_threadsafe(sse_done(installed_response(built).model_dump()))
    except service.ToolCancelledError as exc:
        if sse.stopped_by_user:
            note = "The engine is installed. A tool that it needs is not. Install again."
            built = replace(exc.built, note=" ".join(filter(None, (exc.built.note, note))))
            sse.put_threadsafe(sse_done(installed_response(built).model_dump()))
        else:
            log.info("Engine install of %s aborted: client disconnected", name)
    except TaskCancelledError:
        if sse.stopped_by_user:
            sse.put_threadsafe(sse_done({"cancelled": True}))
        else:
            log.info("Engine install of %s aborted: client disconnected", name)
    except service.EngineInstallRefusedError as exc:
        sse.put_threadsafe(sse_error(client_text(exc), code=SseErrorCode.ENGINE_INSTALL_REFUSED))
    except Exception as exc:
        sse.put_threadsafe(sse_error(client_text(exc)))
    finally:
        sse.put_threadsafe(None)

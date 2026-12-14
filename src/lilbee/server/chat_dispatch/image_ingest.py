"""Add the images a chat request carries to the library, off the request path."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import logging

from lilbee.app.services import get_services
from lilbee.core.config import cfg
from lilbee.runtime.progress.types import SseEvent
from lilbee.server.chat_dispatch.canonical import (
    CanonicalChatRequest,
    ImageMediaType,
    iter_images,
)
from lilbee.server.handlers.ingest import add_uploads_stream

log = logging.getLogger(__name__)

IMAGE_FOLDER = "agent-images"

_EXTENSIONS = {
    ImageMediaType.PNG: "png",
    ImageMediaType.JPEG: "jpg",
    ImageMediaType.GIF: "gif",
    ImageMediaType.WEBP: "webp",
}
_DIGEST_HEX_CHARS = 32
_ERROR_FRAME = f"event: {SseEvent.ERROR}\n"


def _distinct_images(req: CanonicalChatRequest) -> dict[str, tuple[str, bytes]]:
    """The distinct images of *req* by full sha256, each as its file name and its bytes."""
    found: dict[str, tuple[str, bytes]] = {}
    for message in req.messages:
        for image in iter_images(message.content):
            raw = base64.b64decode(image.data)
            digest = hashlib.sha256(raw).hexdigest()
            name = f"{IMAGE_FOLDER}/{digest[:_DIGEST_HEX_CHARS]}.{_EXTENSIONS[image.media_type]}"
            found.setdefault(digest, (name, raw))
    return found


def _new_files(req: CanonicalChatRequest) -> list[tuple[str, bytes]]:
    """The images of *req* with no agent-images file and no indexed source of the same bytes."""
    folder = cfg.documents_dir / IMAGE_FOLDER
    indexed = {source["file_hash"] for source in get_services().store.get_sources()}
    return [
        (name, raw)
        for digest, (name, raw) in _distinct_images(req).items()
        if digest not in indexed and not any(folder.glob(f"{digest[:_DIGEST_HEX_CHARS]}.*"))
    ]


def _forget(names: list[str]) -> None:
    """Delete the files a failed ingest wrote, so the next request adds the images again."""
    for name in names:
        (cfg.documents_dir / name).unlink(missing_ok=True)


async def _ingest(req: CanonicalChatRequest) -> None:
    """Add the new images of *req* in one upload batch; a failure is logged, never raised.

    A failed or cancelled ingest deletes the files it wrote.
    """
    written: list[str] = []
    try:
        files = await asyncio.to_thread(_new_files, req)
        if not files:
            return
        written = [name for name, _raw in files]
        async for event in add_uploads_stream(files):
            if event.startswith(_ERROR_FRAME):
                raise RuntimeError(event.strip())
    except Exception:
        log.warning("Adding the images of a chat request to the library failed", exc_info=True)
        await asyncio.to_thread(_forget, written)
    except asyncio.CancelledError:
        # A stop of the services cancels this task, then closes the loop: delete in place.
        _forget(written)
        raise


def schedule_image_ingest(req: CanonicalChatRequest) -> None:
    """Start adding the images of *req* to the library when ``ingest_chat_images`` is on.

    Call it with the request as the client sent it, after the chat slot is held.
    Needs a running event loop.
    """
    if not cfg.ingest_chat_images:
        return
    tasks = get_services().background_tasks
    task = asyncio.create_task(_ingest(req))
    tasks.add(task)
    task.add_done_callback(tasks.discard)

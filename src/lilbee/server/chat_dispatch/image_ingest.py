"""Add the images a chat request carries to the library, off the request path."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import logging
from typing import TYPE_CHECKING

from lilbee.app.services import get_services
from lilbee.core.config import cfg
from lilbee.server.chat_dispatch.canonical import (
    CanonicalChatRequest,
    ImageMediaType,
    iter_images,
)
from lilbee.server.handlers.ingest import add_uploads_stream

if TYPE_CHECKING:
    from lilbee.data.store import Store

log = logging.getLogger(__name__)

IMAGE_FOLDER = "agent-images"

_EXTENSIONS = {
    ImageMediaType.PNG: "png",
    ImageMediaType.JPEG: "jpg",
    ImageMediaType.GIF: "gif",
    ImageMediaType.WEBP: "webp",
}
_DIGEST_HEX_CHARS = 32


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


def _new_files(req: CanonicalChatRequest, store: Store) -> list[tuple[str, bytes]]:
    """The images of *req* with no agent-images file and no indexed source of the same bytes."""
    folder = cfg.documents_dir / IMAGE_FOLDER
    indexed = {source["file_hash"] for source in store.get_sources()}
    return [
        (name, raw)
        for digest, (name, raw) in _distinct_images(req).items()
        if digest not in indexed and not any(folder.glob(f"{digest[:_DIGEST_HEX_CHARS]}.*"))
    ]


def _forget_unindexed(store: Store, files: list[tuple[str, bytes]]) -> None:
    """Delete each written file whose bytes no source of *store* holds.

    A closed store means the services shut down: a read would open the library again, so
    nothing is read and every written file goes.
    """
    indexed = {source["file_hash"] for source in store.get_sources()} if store.is_open else set()
    for name, raw in files:
        if hashlib.sha256(raw).hexdigest() not in indexed:
            (cfg.documents_dir / name).unlink(missing_ok=True)


async def _ingest(req: CanonicalChatRequest) -> None:
    """Add the new images of *req* in one upload batch; a failure is logged, never raised.

    When the batch ends, however it ended, a written file that the store does not index is deleted.
    """
    services = get_services()
    async with services.image_ingest_lock:
        files: list[tuple[str, bytes]] = []
        try:
            files = await asyncio.to_thread(_new_files, req, services.store)
            if files:
                async for _event in add_uploads_stream(files):
                    pass
        except Exception:
            log.warning("Adding the images of a chat request to the library failed", exc_info=True)
        finally:
            if files:
                await asyncio.to_thread(_forget_unindexed, services.store, files)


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

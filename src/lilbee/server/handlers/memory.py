"""Memory CRUD handlers shared by the HTTP memory routes.

Each handler delegates to :mod:`lilbee.app.memory` so the embedding, owner
scoping, and store access live in one place. All act for the person: their own
memories and the ones agents share with them.
"""

from __future__ import annotations

import asyncio

from litestar.exceptions import ClientException, NotFoundException
from litestar.status_codes import HTTP_409_CONFLICT

from lilbee.app.memory import (
    MEMORY_DISABLED_HINT,
    forget,
    list_memories,
    listed_memory,
    memory_enabled,
    remember,
    set_memory_shared,
)
from lilbee.data.store import LOCAL_OWNER, MemoryKind
from lilbee.server.models import (
    MemoryFlagsResponse,
    MemoryItem,
    MemoryListResponse,
    MemoryRemoveResponse,
    RememberResponse,
)

_AGENT_SHARE_REFUSED = (
    "An agent stored this memory, so you cannot change whether it is shared. You can delete it."
)


def _require_memory() -> None:
    """Raise 404 if the memory subsystem is disabled (off by default)."""
    if not memory_enabled():
        raise NotFoundException(detail=MEMORY_DISABLED_HINT)


async def remember_memory(text: str, kind: MemoryKind, shared: bool) -> RememberResponse:
    """Store a memory and return its id and kind."""
    _require_memory()
    memory_id = await asyncio.to_thread(remember, text, kind=kind, shared=shared)
    return RememberResponse(id=memory_id, kind=kind)


async def list_local_memories() -> MemoryListResponse:
    """Return the memories the person's answers use, newest first."""
    _require_memory()
    rows = await asyncio.to_thread(list_memories)
    return MemoryListResponse(
        memories=[
            MemoryItem(id=m.id, owner=m.owner, kind=m.kind, shared=m.shared, text=m.text)
            for m in rows
        ]
    )


def _stored_by_an_agent(memory_id: str) -> bool:
    """True when the person's list holds *memory_id* as a memory of an agent."""
    row = listed_memory(memory_id)
    return row is not None and row.owner != LOCAL_OWNER


async def update_memory_shared(memory_id: str, shared: bool) -> MemoryFlagsResponse:
    """Set a memory's shared-with-agents flag; refused for a listed memory of an agent."""
    _require_memory()
    updated = await asyncio.to_thread(set_memory_shared, memory_id, shared=shared)
    if not updated and await asyncio.to_thread(_stored_by_an_agent, memory_id):
        raise ClientException(detail=_AGENT_SHARE_REFUSED, status_code=HTTP_409_CONFLICT)
    return MemoryFlagsResponse(id=memory_id, updated=updated)


async def remove_memory(memory_id: str) -> MemoryRemoveResponse:
    """Delete a memory by id; ``deleted`` is False when the id was unknown."""
    _require_memory()
    deleted = await asyncio.to_thread(forget, memory_id)
    return MemoryRemoveResponse(id=memory_id, deleted=deleted)

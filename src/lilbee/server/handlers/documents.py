"""Document listing, deletion, and source-content handlers."""

from __future__ import annotations

import asyncio
import mimetypes
from dataclasses import asdict
from functools import partial

from litestar.exceptions import ClientException
from litestar.status_codes import HTTP_409_CONFLICT

from lilbee.app.cited_source import cited_source_path_checked
from lilbee.app.services import get_services
from lilbee.app.titles import stored_web_titles
from lilbee.core.client_text import client_text, for_client
from lilbee.data.store import DOCUMENTS_PAGE_DEFAULT, failed_pages
from lilbee.server.models import (
    DocumentInfo,
    DocumentListResponse,
    DocumentRemoveResponse,
    FailedPageInfo,
    SourceContentResponse,
)

# Windows mimetypes reads from the registry, which may not define ``.md``
# as ``text/markdown``. Pin the mapping at import time; ``add_type`` is
# idempotent so repeated imports are safe.
mimetypes.add_type("text/markdown", ".md")


# Types that can carry script even within an "inline-rendered" category.
# Keep the deny narrow and explicit. Broadening this set is a security-relevant
# change: file an issue with the ``security`` label before adding entries.
_RAW_INLINE_RENDER_DENY: frozenset[str] = frozenset(
    {
        "text/html",
        "text/javascript",
        "application/javascript",
        "application/xhtml+xml",
        "text/css",
        "image/svg+xml",
        # An xml-stylesheet PI can pull in XSLT that emits script. Both
        # spellings, because which one a ``.xml`` file resolves to depends on
        # the host mimetypes database.
        "text/xml",
        "application/xml",
    }
)


def _is_safe_for_inline_render(content_type: str) -> bool:
    """Whether ``raw=1`` may serve this Content-Type as-is.

    Trusted categories (``text/*``, ``image/*``, ``application/pdf``) pass
    through, with named exceptions for types that embed executable script.
    Everything else degrades to ``application/octet-stream`` so an attacker-
    renamed file (e.g. ``evil.html``) cannot trick a browser into rendering
    it inline within the plugin origin.
    """
    if content_type in _RAW_INLINE_RENDER_DENY:
        return False
    if content_type == "application/pdf":
        return True
    return content_type.startswith("text/") or content_type.startswith("image/")


def _imported_source_markdown(source: str) -> str | None:
    """Page texts joined in page order; ``None`` when the source has none."""
    rows = get_services().store.get_page_texts(source)
    if not rows:
        return None
    ordered = sorted(rows, key=lambda row: row["page"])
    return "\n\n".join(row["text"] for row in ordered)


async def delete_documents(names: list[str]) -> DocumentRemoveResponse:
    """Remove documents by source name, folder, or glob (source files are kept)."""
    from lilbee.app.ingest import LIBRARY_REFUSALS, remove_documents_durably

    # Deletes store rows and takes the wiki build mutex to drop the removed
    # documents from the browse index, so it cannot run on the event loop: a
    # build in flight holds that mutex for the length of the whole run.
    try:
        result = await asyncio.to_thread(remove_documents_durably, names)
    except LIBRARY_REFUSALS as exc:
        raise ClientException(detail=client_text(exc), status_code=HTTP_409_CONFLICT) from exc
    return DocumentRemoveResponse(removed=result.removed, not_found=result.not_found)


async def list_documents(
    search: str = "",
    limit: int = DOCUMENTS_PAGE_DEFAULT,
    offset: int = 0,
) -> DocumentListResponse:
    """Return indexed documents with metadata, paginated and filterable.

    Pagination and the filename filter are pushed into LanceDB via
    ``Store.get_sources(search=..., limit=..., offset=...)`` and the
    total comes from ``Store.count_sources(search=...)`` so neither
    call materializes the full SOURCES table per request.
    """
    store = get_services().store
    search_term = search or None
    page = await asyncio.to_thread(
        partial(store.get_sources, search=search_term, limit=limit, offset=offset)
    )
    total = await asyncio.to_thread(partial(store.count_sources, search=search_term))
    return DocumentListResponse(
        documents=[
            DocumentInfo(
                filename=s["filename"],
                chunk_count=s.get("chunk_count", 0),
                ingested_at=s.get("ingested_at", ""),
                ocr_page_failures=[FailedPageInfo(**asdict(page)) for page in failed_pages(s)],
            )
            for s in page
        ],
        total=total,
        limit=limit,
        offset=offset,
        # Gated on a non-empty page: a concurrent writer shrinking SOURCES
        # between count and fetch leaves a stale total, and a client reading
        # has_more would spin past the end.
        has_more=len(page) > 0 and (offset + len(page)) < total,
    )


async def get_source_content(
    source: str, raw: bool = False
) -> SourceContentResponse | tuple[bytes, str]:
    """Return a stored source file: JSON with markdown text for text types, or
    ``(bytes, content_type)`` when *raw* is True. Binary types return empty
    markdown so clients know to re-request with ``raw=1``.

    Reads the file off the event loop so a large source doesn't stall it.
    """
    return await asyncio.to_thread(_get_source_content_sync, source, raw)


def _get_source_content_sync(source: str, raw: bool) -> SourceContentResponse | tuple[bytes, str]:
    """Blocking body of :func:`get_source_content`: path validation + file read."""
    if not source or not source.strip():
        raise for_client(ValueError("source must not be empty"))
    resolved = cited_source_path_checked(source)
    if resolved is None:
        raise for_client(ValueError(f"source path escapes its root: {source}"))
    if not resolved.is_file():
        # Imported sources have no file on disk; their text lives in the page-text store.
        markdown = _imported_source_markdown(source)
        if markdown is None:
            raise for_client(FileNotFoundError(source))
        if raw:
            return markdown.encode("utf-8"), "text/markdown"
        return SourceContentResponse(
            markdown=markdown, content_type="text/markdown", title=_source_title(source, markdown)
        )

    content_type, _ = mimetypes.guess_type(resolved.name)
    if content_type is None:
        content_type = "application/octet-stream"

    if raw:
        # Cap raw responses to inline-render-safe categories; anything else
        # degrades to a binary download so attacker-renamed files (e.g.
        # evil.html) can't trick the embedding browser into running script
        # under our origin.
        served_type = (
            content_type if _is_safe_for_inline_render(content_type) else "application/octet-stream"
        )
        return resolved.read_bytes(), served_type

    if not content_type.startswith("text/"):
        return SourceContentResponse(markdown="", content_type=content_type, title=None)

    text = resolved.read_text(encoding="utf-8", errors="replace")
    return SourceContentResponse(
        markdown=text, content_type=content_type, title=_source_title(source, text)
    )


def _source_title(source: str, text: str) -> str | None:
    """A crawled page's stored title, else the title the text gives itself, else None."""
    from lilbee.wiki.index import parse_title

    return stored_web_titles([source]).get(source) or parse_title(text) or None

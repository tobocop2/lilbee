"""Crawl route handler."""

from __future__ import annotations

import anyio
from litestar import post
from litestar.exceptions import ValidationException
from litestar.response import Stream

from lilbee.core.client_text import client_text
from lilbee.server import handlers
from lilbee.server.handlers.sse import SSE_MEDIA_TYPE
from lilbee.server.models import CrawlLoginBody, CrawlRequest


@post("/api/crawl", status_code=200, media_type=SSE_MEDIA_TYPE)
async def crawl_route(data: CrawlRequest) -> Stream:
    """Crawl a URL with streaming SSE progress events."""
    from lilbee.crawler import CrawlLogin, require_valid_crawl_url
    from lilbee.crawler.stored_login import crawl_login

    body = data.login if data.login is not None else CrawlLoginBody()
    try:
        login = crawl_login([data.url], CrawlLogin(**body.model_dump()))
    except ValueError as exc:
        raise ValidationException(client_text(exc)) from exc
    try:
        # URL validation resolves the host (blocking DNS), so it runs off the loop,
        # mirroring the MCP crawl tool so neither async transport stalls the loop.
        await anyio.to_thread.run_sync(require_valid_crawl_url, data.url)
    except ValueError as exc:
        raise ValidationException(client_text(exc)) from exc
    gen = handlers.crawl_stream(
        url=data.url,
        depth=data.depth,
        max_pages=data.max_pages,
        render_mode=data.render_mode,
        include_subdomains=data.include_subdomains,
        login=login,
    )
    return Stream(gen, media_type=SSE_MEDIA_TYPE)

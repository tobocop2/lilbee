"""A stand-in Hub that accepts a request and never answers, for a test of a read's timeout."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import httpx2
from huggingface_hub.utils import _http as hub_http


@contextmanager
def stalled_hub() -> Iterator[list[float | None]]:
    """Route every Hub request to a transport that never answers; yields the read timeouts seen.

    A request sent with no read timeout would wait for ever, so it fails the test at once
    instead of hanging it. A request with a timeout gets the timeout error a stalled Hub gives.
    """
    seen: list[float | None] = []

    def never_answers(request: httpx2.Request) -> httpx2.Response:
        read = request.extensions["timeout"]["read"]
        seen.append(read)
        if read is None:
            raise AssertionError("the Hub read has no timeout and would wait for ever")
        raise httpx2.ReadTimeout("the Hub never answered", request=request)

    def factory() -> httpx2.Client:
        return httpx2.Client(transport=httpx2.MockTransport(never_answers))

    hub_http.set_client_factory(factory)
    try:
        yield seen
    finally:
        hub_http.set_client_factory(hub_http.default_client_factory)

"""An embedding engine that never finishes starting, behind the real client."""

from __future__ import annotations

import threading
import time

import httpx

from lilbee.providers.fleet.client import LlamaServerClient
from lilbee.providers.fleet.engines.tei import TEI
from lilbee.providers.roles import WorkerRole


class StartingEngine:
    """Lists its model as ``starting`` and lets every request time out."""

    def __init__(self) -> None:
        self.sent = 0
        self.resent = threading.Event()
        # A wait that ignores its cancel still ends, so a red test does not hang the run.
        self._ready_at = time.monotonic() + 30
        http = httpx.Client(transport=httpx.MockTransport(self._answer), base_url="http://cpu0")
        self._client = LlamaServerClient(
            "http://cpu0",
            "m",
            http=http,
            timeout=1.0,
            profile=TEI.request_profile(WorkerRole.EMBED),
        )

    def _answer(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/running":
            state = "starting" if time.monotonic() < self._ready_at else "ready"
            return httpx.Response(200, json={"running": [{"model": "m", "state": state}]})
        self.sent += 1
        if self.sent > 2:
            self.resent.set()
        time.sleep(0.02)
        raise httpx.ReadTimeout("timed out", request=request)

    def check(self) -> None:
        """Count one token, as the embedding check of a sync does."""
        self._client.count_tokens("\n")

    def sends_no_more(self) -> bool:
        """Whether the requests stop: none in a window that would hold about fifteen."""
        time.sleep(0.3)
        before = self.sent
        time.sleep(0.3)
        return self.sent == before

"""Spawn the stub llama-server in its own process."""

from __future__ import annotations

import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import httpx

from tests._reserved_port import reserved_port
from tests.conformance.stop_procs import stop_all

_STUB = Path(__file__).parent / "integration" / "_llama_server_stub.py"


@contextmanager
def spawned_stub(*args: str) -> Iterator[str]:
    """The base URL of a freshly spawned stub llama-server."""
    with reserved_port() as port:
        proc = subprocess.Popen([sys.executable, str(_STUB), "--port", str(port), *args])
        base = f"http://127.0.0.1:{port}"
        try:
            deadline = time.monotonic() + 15.0
            while time.monotonic() < deadline:
                try:
                    if httpx.get(f"{base}/health", timeout=1.0).status_code == httpx.codes.OK:
                        break
                except httpx.HTTPError:
                    time.sleep(0.05)
            else:
                raise RuntimeError("stub server did not become ready")
            yield base
        finally:
            stop_all([proc], 10.0)

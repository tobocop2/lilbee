"""A loopback pack server with Range support that counts every body byte it sends.

It is an oracle apart from the code under test: it knows the pack bytes, so what it sent in one
attempt is the number of bytes the attempt fetched. ``budget`` is the total number of body bytes
the server still sends; after that every connection is reset in the middle of its body.
"""

from __future__ import annotations

import http.server
import socket
import struct
import threading
from collections.abc import Iterator
from contextlib import contextmanager

PIECE = 64 * 1024


class PackServer:
    """Serves ``files`` by path. ``sent`` counts body bytes written to the socket."""

    def __init__(self) -> None:
        self.files: dict[str, bytes] = {}
        self.budget: int | None = None
        self.ignore_range = False
        self.range_416 = False
        self.pace = 0.0
        self.sent = 0
        self.requests: list[tuple[str, int]] = []
        self.url = ""
        self._lock = threading.Lock()
        self.stop = threading.Event()

    def mark(self) -> int:
        """The bytes sent so far; ``sent - mark`` later is what one attempt fetched."""
        return self.sent

    def _take(self, want: int) -> int:
        """Reserve up to *want* bytes of the budget; the amount granted."""
        with self._lock:
            grant = want if self.budget is None else min(want, self.budget)
            if self.budget is not None:
                self.budget -= grant
            self.sent += grant
            return grant

    def handler(self) -> type[http.server.BaseHTTPRequestHandler]:
        owner = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args: object) -> None:
                pass

            def do_GET(self) -> None:
                body = owner.files.get(self.path)
                if body is None:
                    self.send_response(404)
                    self.end_headers()
                    return
                header = self.headers.get("Range")
                start = int(header[6:].split("-")[0]) if header else 0
                owner.requests.append((self.path, start))
                if header and owner.range_416:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{len(body)}")
                    self.end_headers()
                    return
                if owner.ignore_range:
                    start = 0
                self.send_response(206 if start else 200)
                self.send_header("Content-Length", str(len(body) - start))
                if start:
                    self.send_header("Content-Range", f"bytes {start}-{len(body) - 1}/{len(body)}")
                self.end_headers()
                at = start
                while at < len(body):
                    piece = body[at : at + PIECE]
                    grant = owner._take(len(piece))
                    self.wfile.write(piece[:grant])
                    self.wfile.flush()
                    at += grant
                    if grant < len(piece):
                        self.connection.setsockopt(
                            socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0)
                        )
                        self.close_connection = True
                        self.connection.close()
                        return
                    if owner.pace and owner.stop.wait(owner.pace):
                        return

        return Handler


@contextmanager
def pack_server() -> Iterator[PackServer]:
    owner = PackServer()
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), owner.handler())
    owner.url = f"http://127.0.0.1:{server.server_address[1]}"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield owner
    finally:
        owner.stop.set()
        server.shutdown()
        server.server_close()
        thread.join()

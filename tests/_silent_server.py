"""A loopback server that takes requests and never answers them."""

from __future__ import annotations

import contextlib
import socket
import threading


class SilentServer:
    """Reads each request, sends no reply, and notes when a client drops its connection.

    ``received`` counts the requests read. ``client_gone`` is set once a client has
    closed a connection that held an unanswered request.
    """

    def __init__(self) -> None:
        self.received = 0
        self.received_one = threading.Event()
        self.client_gone = threading.Event()
        self._sock = socket.socket()
        self._sock.bind(("127.0.0.1", 0))
        self._sock.listen(8)
        self.url = f"http://127.0.0.1:{self._sock.getsockname()[1]}"
        self._thread = threading.Thread(target=self._accept, daemon=True)
        self._thread.start()

    def _accept(self) -> None:
        while True:
            try:
                conn, _ = self._sock.accept()
            except OSError:
                return
            threading.Thread(target=self._hold, args=(conn,), daemon=True).start()

    def _hold(self, conn: socket.socket) -> None:
        with conn, contextlib.suppress(OSError):
            conn.settimeout(60)
            conn.recv(65536)
            self.received += 1
            self.received_one.set()
            while conn.recv(65536):
                pass
            self.client_gone.set()

    def close(self) -> None:
        self._sock.close()

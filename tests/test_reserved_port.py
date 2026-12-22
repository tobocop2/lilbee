"""The reserved port stays taken until the server of the test binds it."""

from __future__ import annotations

import socket
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from tests._reserved_port import reserved_port


class _Ok(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        self.send_response(200)
        self.end_headers()

    def log_message(self, *_args: object) -> None:
        pass


class _SharedPortServer(HTTPServer):
    allow_reuse_port = True


def test_another_bind_of_a_reserved_port_fails() -> None:
    refused = pytest.raises(OSError, match=r"Address already in use|WinError 10048")
    with reserved_port() as port, socket.socket() as other, refused:
        other.bind(("127.0.0.1", port))


def test_a_server_that_shares_the_port_serves_on_the_reserved_number() -> None:
    with reserved_port() as port:
        server = _SharedPortServer(("127.0.0.1", port), _Ok)
        thread = threading.Thread(target=server.handle_request)
        thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=10) as reply:
                assert reply.status == 200
        finally:
            thread.join(timeout=10)
            server.server_close()

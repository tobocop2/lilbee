"""A loopback port held from the pick until the test releases it."""

from __future__ import annotations

import socket
import sys
from collections.abc import Iterator
from contextlib import contextmanager


@contextmanager
def reserved_port() -> Iterator[int]:
    """A free loopback port that stays bound, without listening, while the block runs.

    The stand-in server that takes it sets ``allow_reuse_port``. Another bind without that option
    fails, and the system gives the number to no other ``bind`` to port 0 or ``connect``.
    Windows shares the port through ``SO_REUSEADDR``, which both this socket and ``HTTPServer`` set.
    """
    with socket.socket() as holder:
        shared = socket.SO_REUSEADDR if sys.platform == "win32" else socket.SO_REUSEPORT
        holder.setsockopt(socket.SOL_SOCKET, shared, 1)
        holder.bind(("127.0.0.1", 0))
        yield int(holder.getsockname()[1])

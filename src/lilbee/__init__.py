"""lilbee: local knowledge base."""

from __future__ import annotations

import os
import sys
import threading

# Suppress HF-default tqdm bars (metadata probes, snapshot summaries) that
# leak cursor escapes into the TUI. Our custom tqdm_class is NOT a subclass
# of huggingface_hub.utils.tqdm, so huggingface_hub's `_create_progress_bar`
# instantiates it directly without honoring this flag. Download callbacks
# continue to fire. See lilbee/catalog/download_progress.py::_CallbackProgressBar.
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")


def _disable_xet_where_it_stalls() -> None:
    """Fall back to the plain HTTP download path on Windows.

    hf_xet transfers stall or deadlock on Windows (xet-core issues #446, #789,
    #850), while the plain path downloads at line speed. Everywhere else xet
    stays on: it is the fast path. huggingface_hub parses the variable once at
    its import, so it is set here at import, before anything imports the hub,
    and a variable the user exported wins.
    """
    if sys.platform == "win32":
        os.environ.setdefault("HF_HUB_DISABLE_XET", "1")


_disable_xet_where_it_stalls()


def _install_thread_only_tqdm_lock() -> None:
    """Pin ``tqdm.std.tqdm._lock`` to a threading RLock.

    Bypasses tqdm's lazy multiprocessing-lock init, which tries to
    fork_exec the MP resource tracker with ``sys.stderr.fileno() == -1``
    under Textual and crashes with ``bad value(s) in fds_to_keep``.
    Matches huggingface_hub PR #4065 but applied at the base class so
    every tqdm instance in the process inherits the lock via MRO.
    """
    try:
        from tqdm.std import tqdm as _tqdm_base
    except ImportError:
        return
    if getattr(_tqdm_base, "_lock", None) is None:
        _tqdm_base._lock = threading.RLock()


_install_thread_only_tqdm_lock()


# Before the first import of the library below, so a refused setting never stops the start.
from lilbee._hub_load import hub_load  # noqa: E402

hub_load.load()


def _shrink_hf_download_chunk_size() -> None:
    """Shrink huggingface_hub's 10MB download chunk to 200KB.

    The HTTP path fires the progress callback once per chunk, so the default
    leaves multi-second gaps. Patched rather than configured: there is no env
    override.
    """
    try:
        from huggingface_hub import constants as _hf_constants

        _hf_constants.DOWNLOAD_CHUNK_SIZE = 200 * 1024
    except ImportError:
        pass  # huggingface_hub may be absent in stripped-down environments


_shrink_hf_download_chunk_size()


# The HF log filter lives next to its implementation (catalog/hf_client.py).
# It installs itself on module import; this package's __init__.py stays free of
# HF implementation detail.


# Must follow HF environment / constants setup above.
from typing import TYPE_CHECKING  # noqa: E402

# Core sits below the providers, so the root hands core the provider rules its
# config validators call. Every lilbee.core.config import runs this first.
from lilbee import _provider_rules  # noqa: E402, F401

if TYPE_CHECKING:
    from lilbee.api import InstanceClosedError, Lilbee

__all__ = ["InstanceClosedError", "Lilbee"]


def __getattr__(name: str) -> object:
    """Lazy-load the public API and fall back to normal submodule import."""
    if name in __all__:
        from lilbee.api import InstanceClosedError, Lilbee

        return {"InstanceClosedError": InstanceClosedError, "Lilbee": Lilbee}[name]
    if name.startswith("__") and name.endswith("__"):
        # Introspection probes (__wrapped__, __all__ fallbacks, copy/pickle
        # dunders) are frequent and never name a submodule; skip the import.
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    # PEP 562: `lilbee.<submodule>` must behave like a plain package attribute
    # even when the submodule has not been imported yet (dotted-path resolvers
    # such as monkeypatch.setattr and mock.patch rely on getattr succeeding).
    import importlib

    try:
        return importlib.import_module(f".{name}", __name__)
    except ModuleNotFoundError as exc:
        if exc.name == f"{__name__}.{name}":
            raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
        raise

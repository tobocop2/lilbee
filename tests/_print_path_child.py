"""A child process that turns exceptions holding a credential into text on one print path.

    python _print_path_child.py <ours|default> <main|thread|unraisable|log> <token> <shape>...

Each shape's credential text is ``credential_text(token, shape)``. In ``ours`` mode the process
installs lilbee's redacting hooks and record factory first; ``default`` installs nothing.
"""

from __future__ import annotations

import logging
import sys
import threading
from collections.abc import Callable

from lilbee.cli.log_redaction import install_redacting_excepthook, install_redacting_record_factory
from lilbee.providers.base import ProviderError, ProviderErrorKind

SHAPES = (
    "plain",
    "provider-msg",
    "plain-cause",
    "plain-context",
    "provider-cause",
    "provider-context",
    "provider-deep",
    "provider-oserror",
    "group",
    "provider-group-cause",
    "note",
    "cause-note",
)


def marker(shape: str) -> str:
    """The word that shows a shape's credential text was printed."""
    return f"MARK-{shape}-END"


def shape_token(token: str, shape: str) -> str:
    """The credential of one shape: *token* and the shape's index, equal in length for each."""
    return f"{token}{SHAPES.index(shape):02d}"


def credential_text(token: str, shape: str) -> str:
    """Upstream text with the shape's credential as a query key, and the shape's marker."""
    credential = shape_token(token, shape)
    return f"GET https://api.example.test/v1/models?api_key={credential} failed {marker(shape)}"


def _provider(message: str) -> ProviderError:
    return ProviderError(message, kind=ProviderErrorKind.BAD_REQUEST)


def _thrown(exc: BaseException) -> BaseException:
    """*exc* after it was raised and caught, so it carries a traceback."""
    try:
        raise exc
    except BaseException as caught:
        return caught


def _chained(inner: BaseException, outer: BaseException, *, cause: bool) -> BaseException:
    """*outer* raised while *inner* is handled, from *inner* when *cause* is set."""
    try:
        try:
            raise inner
        except BaseException as raw:
            if cause:
                raise outer from raw
            raise outer  # noqa: B904 - the implicit chain is the shape under test
    except BaseException as caught:
        return caught


def _noted(base: BaseException, note: str) -> BaseException:
    base.add_note(note)
    return _thrown(base)


def build(shape: str, text: str) -> BaseException:
    """The exception of *shape*, with *text* in the place the shape names."""
    builders: dict[str, Callable[[], BaseException]] = {
        "plain": lambda: _thrown(RuntimeError(text)),
        "provider-msg": lambda: _thrown(_provider(text)),
        "plain-cause": lambda: _chained(RuntimeError(text), ValueError("outer"), cause=True),
        "plain-context": lambda: _chained(RuntimeError(text), ValueError("outer"), cause=False),
        "provider-cause": lambda: _chained(RuntimeError(text), _provider("outer"), cause=True),
        "provider-context": lambda: _chained(RuntimeError(text), _provider("outer"), cause=False),
        "provider-deep": lambda: _chained(
            _chained(RuntimeError(text), LookupError("middle"), cause=True),
            _provider("outer"),
            cause=True,
        ),
        "provider-oserror": lambda: _chained(OSError(5, text), _provider("outer"), cause=True),
        "group": lambda: _thrown(
            ExceptionGroup("outer", [RuntimeError(text), ValueError("middle")])
        ),
        "provider-group-cause": lambda: _chained(
            ExceptionGroup("middle", [RuntimeError(text)]), _provider("outer"), cause=True
        ),
        "note": lambda: _noted(RuntimeError("outer"), text),
        "cause-note": lambda: _chained(
            _noted(RuntimeError("middle"), text), _provider("outer"), cause=True
        ),
    }
    return builders[shape]()


def _in_thread(exc: BaseException) -> None:
    def body() -> None:
        raise exc

    worker = threading.Thread(target=body, name="redaction-worker")
    worker.start()
    worker.join()


def _unraisable(exc: BaseException) -> None:
    class Holder:
        def __del__(self) -> None:
            raise exc

    holder = Holder()
    del holder


def _logged(exc: BaseException) -> None:
    logging.getLogger("redaction.child").error("call failed", exc_info=exc)


_PATHS: dict[str, Callable[[BaseException], None]] = {
    "thread": _in_thread,
    "unraisable": _unraisable,
    "log": _logged,
}


def main() -> None:
    mode, path, token, *shapes = sys.argv[1:]
    if mode == "ours":
        install_redacting_record_factory()
        install_redacting_excepthook()
    logging.basicConfig(stream=sys.stderr, format="%(levelname)s %(message)s")
    errors = [build(shape, credential_text(token, shape)) for shape in shapes]
    if path == "main":
        [error] = errors
        raise error
    for error in errors:
        _PATHS[path](error)


if __name__ == "__main__":
    main()

"""The text-only copy walks a long raise-from chain once per link, and keeps what it copies."""

from __future__ import annotations

import copy
import logging
import pickle
import subprocess
import sys
import textwrap
import threading
import traceback
from collections.abc import Callable, Iterator

import pytest

from lilbee.cli import log_redaction
from lilbee.cli.log_redaction import install_redacting_excepthook, install_redacting_record_factory
from lilbee.data.store import install_lancedb_thread_error_suppressor
from lilbee.providers.base import ProviderError, ProviderErrorKind
from lilbee.providers.fleet.redact import (
    _MAX_CHAIN_DEPTH,
    REDACTED,
    UpstreamError,
    redact_output,
    text_only,
)

_SECRET = "9jYg7SjjPvttfbfMLZuPjI9R"
_TEXT = f"GET http://admin:{_SECRET}@models.example.com:8080/v1/models failed"
_LINKS = 200
# The walk reads each link's text a few times at most; a walk that repeats a link for each
# path to it reads it far more often.
_BUDGET = 4 * _LINKS
_FIRST_CUT_LINK = 135


class _OverBudget(BaseException):
    """Raised by a link that has been read too often; no ``except Exception`` can swallow it."""


class _Link(Exception):
    reads = 0

    def __str__(self) -> str:
        type(self).reads += 1
        if type(self).reads > _BUDGET:
            raise _OverBudget
        return super().__str__()


def _chain(secret_at: frozenset[int]) -> BaseException:
    """A chain of ``_LINKS`` links built as ``raise link from previous`` builds it."""
    _Link.reads = 0
    previous: BaseException | None = None
    for index in range(_LINKS):
        link = _Link(f"link {index} {_TEXT}" if index in secret_at else f"link {index}")
        link.__cause__ = previous
        link.__context__ = previous
        previous = link
    assert previous is not None
    return previous


_SECRET_LINKS = frozenset({0, 100, _FIRST_CUT_LINK, 150, _LINKS - 1})


def _shown_within_budget(top: BaseException) -> str:
    """The traceback text of the copy of *top*; a walk past the budget fails the test."""
    try:
        return "".join(traceback.format_exception(text_only(top)))
    except _OverBudget:
        pytest.fail(f"the walk read a link more than {_BUDGET} times")


def test_a_chain_of_two_hundred_links_is_copied_in_a_linear_number_of_reads() -> None:
    shown = _shown_within_budget(_chain(_SECRET_LINKS))
    assert _SECRET not in shown
    assert 0 < _Link.reads <= _BUDGET


def test_a_chain_cut_at_the_depth_limit_keeps_the_hidden_text_of_the_cut_link() -> None:
    shown = _shown_within_budget(_chain(_SECRET_LINKS))
    assert f"link {_FIRST_CUT_LINK + 1}" in shown
    assert f"link {_FIRST_CUT_LINK}" in shown
    assert f"link {_FIRST_CUT_LINK - 1}" not in shown
    assert REDACTED in shown


def test_a_note_on_the_cut_link_is_kept_with_its_credential_hidden() -> None:
    top = _chain(frozenset())
    link = top
    for _ in range(_LINKS - 1 - _FIRST_CUT_LINK):
        assert link.__cause__ is not None
        link = link.__cause__
    link.add_note(f"note {_TEXT}")
    shown = _shown_within_budget(top)
    assert "note GET" in shown
    assert _SECRET not in shown


def test_a_log_call_for_a_chain_of_two_hundred_links_reads_each_link_a_few_times() -> None:
    top = _chain(_SECRET_LINKS)
    shown: list[str] = []

    class _Collect(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            shown.append(self.format(record))

    logger = logging.getLogger("redaction-chain")
    handler = _Collect()
    logger.addHandler(handler)
    logger.propagate = False
    previous_factory = logging.getLogRecordFactory()
    install_redacting_record_factory()
    try:
        logger.error("long chain", exc_info=top)
    except _OverBudget:
        pytest.fail(f"the log call read a link more than {_BUDGET} times")
    finally:
        logging.setLogRecordFactory(previous_factory)
        logger.removeHandler(handler)
    [text] = shown
    assert _SECRET not in text
    assert "long chain" in text


def test_an_error_raised_from_a_long_chain_shows_no_secret() -> None:
    try:
        raise ProviderError("failed") from _chain(_SECRET_LINKS)
    except ProviderError as err:
        raised = err
    try:
        shown = "".join(traceback.format_exception(raised))
    except _OverBudget:
        pytest.fail(f"the error read a link more than {_BUDGET} times")
    assert _SECRET not in shown
    assert "failed" in shown


def test_a_looping_chain_keeps_the_hidden_text_of_the_link_that_loops_back() -> None:
    first = ValueError(f"first {_TEXT}")
    second = ValueError(f"second {_TEXT}")
    first.__context__ = second
    second.__context__ = first
    shown = "".join(traceback.format_exception(text_only(first)))
    assert _SECRET not in shown
    assert shown.count("first") >= 2
    assert "second" in shown


def test_a_group_cut_by_the_depth_limit_keeps_its_class_name_and_hidden_text() -> None:
    inner: BaseException = RuntimeError(_TEXT)
    for _ in range(100):
        inner = ExceptionGroup(f"level {_TEXT}", [inner])
    clean = text_only(inner)
    while isinstance(clean, BaseExceptionGroup):
        clean = clean.exceptions[0]
    assert type(clean) is UpstreamError
    assert str(clean).startswith("ExceptionGroup: level ")
    assert _SECRET not in str(clean)


def test_the_cut_link_keeps_its_traceback_frames() -> None:
    try:
        raise ValueError("frames")
    except ValueError as caught:
        frames = caught.__traceback__
    top = _chain(frozenset({_FIRST_CUT_LINK}))
    link: BaseException | None = top
    while link is not None:
        link.with_traceback(frames)
        link = link.__cause__
    copy_link = text_only(top)
    for _ in range(_LINKS - 1 - _FIRST_CUT_LINK):
        assert copy_link is not None
        copy_link = copy_link.__cause__
    assert copy_link is not None
    assert str(copy_link) == f"link {_FIRST_CUT_LINK} {redact_output(_TEXT)}"
    assert copy_link.__cause__ is None
    assert copy_link.__traceback__ is frames


def test_one_exception_under_two_parents_becomes_one_copy() -> None:
    shared = RuntimeError(_TEXT)
    by_cause = ValueError("by cause")
    by_cause.__cause__ = shared
    by_context = KeyError("by context")
    by_context.__context__ = shared
    clean = text_only(ExceptionGroup("top", [by_cause, by_context, shared, shared]))
    assert isinstance(clean, BaseExceptionGroup)
    cause_parent, context_parent, first, second = clean.exceptions
    assert first is not shared
    assert cause_parent.__cause__ is first
    assert context_parent.__context__ is first
    assert second is first
    assert str(first) == redact_output(_TEXT)
    assert _SECRET not in "".join(traceback.format_exception(clean))


def test_a_wide_group_under_the_depth_limit_keeps_every_member_whole() -> None:
    members: list[Exception] = []
    for index in range(_MAX_CHAIN_DEPTH + 6):
        member = ValueError(f"member {index} {_TEXT}" if index == 0 else f"member {index}")
        member.__cause__ = KeyError(f"cause {index}")
        members.append(member)
    clean = text_only(ExceptionGroup("wide", members))
    assert isinstance(clean, BaseExceptionGroup)
    causes = [str(member.__cause__) for member in clean.exceptions]
    assert causes == [str(KeyError(f"cause {index}")) for index in range(len(members))]
    assert _SECRET not in "".join(traceback.format_exception(clean))


def test_a_clean_exception_with_a_clean_note_stays_itself() -> None:
    plain = ValueError("plain")
    plain.add_note("a plain note")
    assert text_only(plain) is plain


# -- what the copy keeps ------------------------------------------------------------------------


def _raise_after() -> None:
    raise ValueError(f"after {_TEXT}")


def test_the_copy_keeps_the_implicit_context_of_an_error() -> None:
    try:
        try:
            raise KeyError(_TEXT)
        except KeyError:
            raise ValueError(f"after {_TEXT}") from None
    except ValueError as err:
        suppressed = err
    try:
        try:
            raise KeyError(_TEXT)
        except KeyError:
            _raise_after()
    except ValueError as err:
        implicit = err
    kept = text_only(implicit)
    assert kept is not implicit
    assert kept is not None
    assert isinstance(kept.__context__, KeyError)
    assert _SECRET not in str(kept.__context__)
    assert kept.__suppress_context__ is False
    hidden = text_only(suppressed)
    assert hidden is not None
    assert hidden.__suppress_context__ is True


def test_a_plain_copy_of_a_class_outside_builtins_names_its_module() -> None:
    class _NoSubclass(Exception):
        def __init_subclass__(cls, **kwargs: object) -> None:
            raise TypeError("no subclass")

    raw = _NoSubclass(_TEXT)
    clean = text_only(raw)
    assert type(clean) is UpstreamError
    assert str(clean).startswith(f"{_NoSubclass.__module__}.{_NoSubclass.__qualname__}: ")


@pytest.mark.parametrize(
    "roundtrip",
    [lambda err: pickle.loads(pickle.dumps(err)), copy.deepcopy],  # noqa: S301  # our own error
    ids=["pickle", "deepcopy"],
)
def test_an_error_keeps_its_kind_through_pickle_and_deepcopy(
    roundtrip: Callable[[ProviderError], ProviderError],
) -> None:
    try:
        raise ProviderError("failed", kind=ProviderErrorKind.BAD_REQUEST) from RuntimeError(_TEXT)
    except ProviderError as err:
        raised = err
    assert raised.__cause__ is not None
    again = roundtrip(raised)
    assert again.kind is ProviderErrorKind.BAD_REQUEST
    assert str(again) == "failed"


def test_a_hidden_hash_keeps_the_text_around_it() -> None:
    first, second = "0123456789abcdef" * 2 + "01234567", "fedcba9876543210" * 2 + "fedcba98"
    assert redact_output(f"seen {first} here") == f"seen {REDACTED} here"
    assert redact_output(f"a {first} b {second} c") == f"a {REDACTED} b {REDACTED} c"


# -- an uncaught exception in a thread ----------------------------------------------------------

_THREAD_SCRIPT = textwrap.dedent(
    """
    import sys
    import threading
    from lilbee.cli.log_redaction import install_redacting_excepthook
    from lilbee.providers.base import ProviderError

    SECRET = "9jYg7SjjPvttfbfMLZuPjI9R"
    TEXT = "GET http://admin:" + SECRET + "@models.example.com:8080/v1/models failed"
    if sys.argv[1] == "ours":
        install_redacting_excepthook()

    def work():
        try:
            raise RuntimeError(TEXT)
        except BaseException as exc:
            raise ProviderError("failed") from exc

    thread = threading.Thread(target=work, name="worker-7")
    thread.start()
    thread.join()
    """
)


def _thread_stderr(mode: str) -> str:
    done = subprocess.run(
        [sys.executable, "-c", _THREAD_SCRIPT, mode],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=120,
        check=False,
    )
    assert done.returncode == 0
    return done.stderr


def test_the_default_thread_hook_prints_the_raw_cause_so_the_check_below_has_power() -> None:
    assert _SECRET in _thread_stderr("default")


def test_an_uncaught_provider_error_in_a_thread_prints_no_secret() -> None:
    shown = _thread_stderr("ours")
    assert _SECRET not in shown
    assert "Exception in thread worker-7:" in shown
    assert "ProviderError" in shown
    assert "RuntimeError" in shown


@pytest.fixture
def default_hooks(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setattr(sys, "excepthook", sys.__excepthook__)
    monkeypatch.setattr(threading, "excepthook", threading.__excepthook__)
    yield


def _raised(exc: BaseException) -> BaseException:
    """*exc* after it was raised and caught, so it carries a traceback with one frame."""
    try:
        raise exc
    except BaseException as caught:
        return caught


def _args(exc: BaseException | None, thread: threading.Thread | None) -> threading.ExceptHookArgs:
    kind = RuntimeError if exc is None else type(exc)
    trace = None if exc is None else exc.__traceback__
    return threading.ExceptHookArgs((kind, exc, trace, thread))


def _assert_a_hidden_traceback(lines: list[str]) -> None:
    """*lines* are a whole traceback of ``RuntimeError(_TEXT)`` with the credential hidden."""
    assert lines[0] == "Traceback (most recent call last):"
    assert lines[1].startswith(f'  File "{__file__}", line ')
    assert lines[-1] == f"RuntimeError: {redact_output(_TEXT)}"
    assert _SECRET not in "\n".join(lines)


def test_the_install_wraps_each_hook_once(default_hooks: None) -> None:
    install_redacting_excepthook()
    main_hook, thread_hook = sys.excepthook, threading.excepthook
    assert isinstance(main_hook, log_redaction.RedactingExceptHook)
    assert isinstance(thread_hook, log_redaction.RedactingThreadHook)
    install_redacting_excepthook()
    assert sys.excepthook is main_hook
    assert threading.excepthook is thread_hook


def test_the_main_hook_prints_the_whole_traceback_with_the_credential_hidden(
    default_hooks: None, capsys: pytest.CaptureFixture[str]
) -> None:
    install_redacting_excepthook()
    exc = _raised(RuntimeError(_TEXT))
    sys.excepthook(RuntimeError, exc, exc.__traceback__)
    _assert_a_hidden_traceback(capsys.readouterr().err.splitlines())


def _provider_error_over_a_secret(link: str) -> ProviderError:
    """A provider error whose cause, or whose context, is ``RuntimeError(_TEXT)``."""
    try:
        try:
            raise RuntimeError(_TEXT)
        except RuntimeError as raw:
            if link == "cause":
                raise ProviderError("failed") from raw
            raise ProviderError("failed")  # noqa: B904 - the implicit chain is the case under test
    except ProviderError as err:
        return err


@pytest.mark.parametrize("link", ["cause", "context"])
@pytest.mark.parametrize("hook", ["main", "thread"])
def test_the_interpreter_hooks_print_a_provider_error_over_a_secret_with_the_secret_hidden(
    default_hooks: None, capsys: pytest.CaptureFixture[str], hook: str, link: str
) -> None:
    install_redacting_excepthook()
    err = _provider_error_over_a_secret(link)
    if hook == "main":
        sys.excepthook(ProviderError, err, err.__traceback__)
    else:
        threading.excepthook(_args(err, threading.Thread(name="loader-3")))
    shown = capsys.readouterr().err
    lines = shown.splitlines()
    assert _SECRET not in shown
    assert f"RuntimeError: {redact_output(_TEXT)}" in lines
    assert lines[-1] == "lilbee.providers.base.ProviderError: failed"


def test_the_thread_hook_prints_the_thread_and_the_whole_traceback_with_the_credential_hidden(
    default_hooks: None, capsys: pytest.CaptureFixture[str]
) -> None:
    install_redacting_excepthook()
    threading.excepthook(_args(_raised(RuntimeError(_TEXT)), threading.Thread(name="loader-3")))
    lines = capsys.readouterr().err.splitlines()
    assert lines[0] == "Exception in thread loader-3:"
    _assert_a_hidden_traceback(lines[1:])


@pytest.mark.parametrize("store_first", [True, False], ids=["store-first", "ours-first"])
def test_the_thread_hook_redacts_in_either_install_order_with_the_store_hook(
    default_hooks: None, capsys: pytest.CaptureFixture[str], store_first: bool
) -> None:
    installs = [install_lancedb_thread_error_suppressor, install_redacting_excepthook]
    for install in installs if store_first else installs[::-1]:
        install()
    threading.excepthook(_args(_raised(RuntimeError(_TEXT)), threading.Thread(name="worker-7")))
    threading.excepthook(_args(_raised(RuntimeError(_TEXT)), threading.Thread(name="LanceDB-1")))
    shown = capsys.readouterr().err
    assert "LanceDB-1" not in shown
    lines = shown.splitlines()
    assert lines[0] == "Exception in thread worker-7:"
    _assert_a_hidden_traceback(lines[1:])


def test_the_thread_hook_names_the_thread_id_when_the_thread_is_gone(
    default_hooks: None, capsys: pytest.CaptureFixture[str]
) -> None:
    install_redacting_excepthook()
    threading.excepthook(_args(_raised(RuntimeError(_TEXT)), None))
    lines = capsys.readouterr().err.splitlines()
    assert lines[0] == f"Exception in thread {threading.get_ident()}:"
    _assert_a_hidden_traceback(lines[1:])


def test_the_thread_hook_passes_an_empty_exception_on(
    default_hooks: None, capsys: pytest.CaptureFixture[str]
) -> None:
    install_redacting_excepthook()
    threading.excepthook(_args(None, threading.Thread(name="loader-3")))
    assert capsys.readouterr().err.startswith("Exception in thread loader-3:\n")


class _Unprintable(Exception):
    def __str__(self) -> str:
        raise ValueError(_TEXT)


def test_the_thread_hook_prints_the_class_of_an_exception_whose_text_cannot_be_read(
    default_hooks: None, capsys: pytest.CaptureFixture[str]
) -> None:
    install_redacting_excepthook()
    threading.excepthook(_args(_raised(_Unprintable()), threading.Thread(name="loader-3")))
    shown = capsys.readouterr().err
    last = shown.splitlines()[-1]
    assert last == f"{__name__}._Unprintable: <exception str() failed>"
    assert _SECRET not in shown


def test_the_thread_hook_stays_silent_for_a_system_exit_that_holds_a_credential(
    default_hooks: None, capsys: pytest.CaptureFixture[str]
) -> None:
    install_redacting_excepthook()
    threading.excepthook(_args(_raised(SystemExit(_TEXT)), threading.Thread(name="loader-3")))
    assert capsys.readouterr().err == ""


def test_the_hooks_write_nothing_and_do_not_raise_when_there_is_no_stderr(
    default_hooks: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    install_redacting_excepthook()
    monkeypatch.setattr(sys, "stderr", None)
    exc = _raised(RuntimeError(_TEXT))
    threading.excepthook(_args(exc, None))
    sys.excepthook(RuntimeError, exc, exc.__traceback__)
    assert sys.stderr is None

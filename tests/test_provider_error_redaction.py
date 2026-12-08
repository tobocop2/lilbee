"""A provider error hides credentials in its message, and its printed chain hides them too."""

from __future__ import annotations

import ast
import importlib
import inspect
import json
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import httpx
import pytest
import typer

import lilbee.cli.engine as engine_cli
import lilbee.cli.sessions as sessions_cli
import lilbee.mcp_server as mcp_server
from lilbee.cli import theme
from lilbee.cli.helpers import json_output, print_error_text, print_prefixed
from lilbee.cli.log_redaction import redacted_trace
from lilbee.providers import base as provider_base
from lilbee.providers.backends.liter_llm import backend as liter_backend
from lilbee.providers.backends.liter_llm import errors as liter_errors
from lilbee.providers.base import ProviderError, ProviderErrorKind
from lilbee.providers.fleet.redact import redact_output
from lilbee.providers.model_ref import ProviderModelRef
from lilbee.providers.sdk_llm_provider import SdkLLMProvider
from lilbee.runtime.console import PlainConsole

_SECRET = "9jYg7SjjPvttfbfMLZuPjI9R"
_TEXT = f"GET http://admin:{_SECRET}@models.example.com:8080/v1/models failed"
_REF = ProviderModelRef(raw="openai/gpt-4o", provider="openai", name="gpt-4o")


def _raised_from(raw: Exception, build: Callable[[], ProviderError]) -> ProviderError:
    """The provider error that *build* makes, raised from *raw* as the backends do."""
    try:
        try:
            raise raw
        except Exception as exc:
            raise build() from exc
    except ProviderError as err:
        return err
    raise AssertionError("no ProviderError")


def _shown(err: BaseException) -> str:
    """The text that the process prints for *err*."""
    return redacted_trace(type(err), err, err.__traceback__)


def test_the_message_is_redacted_when_the_error_is_built() -> None:
    err = ProviderError(f"Chat failed: {_TEXT}", kind=ProviderErrorKind.BAD_REQUEST)
    assert _SECRET not in str(err)
    assert _SECRET not in str(err.args)
    assert "Chat failed" in str(err)
    assert err.kind is ProviderErrorKind.BAD_REQUEST


@pytest.mark.parametrize("link", ["cause", "context"])
def test_the_chain_stays_the_raised_exception_and_prints_without_the_credential(
    link: str,
) -> None:
    raw = httpx.ConnectError(_TEXT)
    try:
        try:
            raise raw
        except httpx.ConnectError as exc:
            if link == "cause":
                raise ProviderError("failed") from exc
            raise ProviderError("failed")  # noqa: B904 - the implicit chain is the case under test
    except ProviderError as err:
        chained = err.__cause__ if link == "cause" else err.__context__
        shown = _shown(err)
    assert chained is raw
    assert _SECRET in str(chained)
    assert _SECRET not in shown
    assert f"httpx.ConnectError: {redact_output(_TEXT)}" in shown


def test_from_none_keeps_the_chain_empty() -> None:
    try:
        try:
            raise RuntimeError(_TEXT)
        except RuntimeError:
            raise ProviderError("failed") from None
    except ProviderError as err:
        assert err.__cause__ is None
        assert err.__suppress_context__
        assert _SECRET not in _shown(err)


def _error_subclasses(base: type[ProviderError]) -> set[type[ProviderError]]:
    found: set[type[ProviderError]] = set()
    for sub in base.__subclasses__():
        found.add(sub)
        found |= _error_subclasses(sub)
    return found


def _message_only(cls: type[ProviderError]) -> bool:
    """Whether *cls* is a provider error that is built from a message alone."""
    if not cls.__module__.startswith("lilbee.providers"):
        return False
    params = list(inspect.signature(cls).parameters.values())
    return (
        bool(params)
        and params[0].name == "message"
        and all(p.default is not p.empty for p in params[1:])
    )


def test_every_provider_error_class_hides_its_message_and_its_cause() -> None:
    importlib.import_module("lilbee.providers.fleet.client")
    importlib.import_module("lilbee.providers.fleet.provider")
    classes = {provider_base.ProviderError} | {
        cls for cls in _error_subclasses(ProviderError) if _message_only(cls)
    }
    assert len(classes) >= 5
    for cls in classes:
        err = _raised_from(RuntimeError(_TEXT), lambda cls=cls: cls(f"failed: {_TEXT}"))  # type: ignore[misc]
        assert _SECRET not in str(err), cls
        assert _SECRET not in _shown(err), cls


class _UnknownTypeError(Exception):
    """A class name that the error table does not know."""


def test_the_fallback_message_of_the_liter_backend_is_redacted() -> None:
    err = liter_errors._provider_error("Chat failed", _UnknownTypeError(_TEXT), "gpt-4o")
    assert _SECRET not in str(err)
    assert str(err).startswith("Chat failed: ")


def test_the_reason_of_a_422_is_redacted_before_the_cap_cuts_it() -> None:
    body = json.dumps({"detail": "word " * 38 + _TEXT})
    reason = liter_errors._reason(body)
    assert reason is not None
    assert _SECRET not in reason


def _provider_with_failing_backend() -> SdkLLMProvider:
    backend = mock.MagicMock()
    backend.list_chat_models.side_effect = RuntimeError(_TEXT)
    backend.pull_model.side_effect = RuntimeError(_TEXT)
    backend.configure_logging.return_value = None
    return SdkLLMProvider(backend)


def _sdk_list() -> None:
    _provider_with_failing_backend().list_chat_models("openai")


def _sdk_pull() -> None:
    with mock.patch("lilbee.providers.sdk_llm_provider._api_base_for", return_value=""):
        _provider_with_failing_backend().pull_model("ollama/llama3")


def _ollama_list() -> None:
    with mock.patch.object(liter_backend.httpx, "get", side_effect=httpx.ConnectError(_TEXT)):
        liter_backend.LiterLlmBackend._list_ollama_models("http://localhost:11434")


class _SdkError(Exception):
    """Stands in for the SDK error class."""


def _count_tokens() -> None:
    def boom(_name: str, _text: str) -> int:
        raise _SdkError(_TEXT)

    fake_sdk = SimpleNamespace(LiterLlmError=_SdkError, count_tokens=boom)
    with mock.patch.object(liter_backend, "_require_sdk", return_value=fake_sdk):
        liter_backend.LiterLlmBackend().count_chat_tokens(_REF, "hello")


_RAISING_SITES = [_sdk_list, _sdk_pull, _ollama_list, _count_tokens]


@pytest.mark.parametrize("site", [pytest.param(site, id=site.__name__) for site in _RAISING_SITES])
def test_a_raising_site_shows_no_secret_in_its_message_or_its_traceback(
    site: Callable[[], None],
) -> None:
    with pytest.raises(ProviderError) as caught:
        site()
    assert caught.value.__cause__ is not None
    assert str(caught.value)
    assert _SECRET not in str(caught.value)
    assert _SECRET not in _shown(caught.value)


def test_json_output_redacts_the_error_field_only() -> None:
    with mock.patch("builtins.print") as printed:
        json_output({"error": _TEXT, "note": "Authorization: required", "n": 3})
    shown = json.loads(printed.call_args.args[0])
    assert _SECRET not in shown["error"]
    assert shown["note"] == "Authorization: required"
    assert shown["n"] == 3


def test_json_output_leaves_a_payload_without_an_error_alone() -> None:
    with mock.patch("builtins.print") as printed:
        json_output({"ok": True})
    assert json.loads(printed.call_args.args[0]) == {"ok": True}


def test_the_error_line_of_the_cli_redacts_the_detail(capsys: pytest.CaptureFixture[str]) -> None:
    print_prefixed(PlainConsole(stderr=True), "Error: ", RuntimeError(_TEXT), style=theme.ERROR)
    shown = capsys.readouterr().err
    assert shown.startswith("Error: ")
    assert _SECRET not in shown


def test_the_mcp_error_redacts_the_message() -> None:
    assert _SECRET not in mcp_server._error(_TEXT)["error"]


def test_print_error_text_redacts_and_keeps_markup_literal(
    capsys: pytest.CaptureFixture[str],
) -> None:
    print_error_text(PlainConsole(stderr=True), RuntimeError(f"[bold]{_TEXT}[/bold]"))
    shown = capsys.readouterr().err
    assert _SECRET not in shown
    assert "[bold]" in shown


@pytest.mark.parametrize("json_mode", [False, True])
def test_an_engine_refusal_shows_no_secret(
    json_mode: bool, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(engine_cli.cfg, "json_mode", json_mode)
    exit_ = engine_cli._refuse("install", RuntimeError(_TEXT))
    seen = capsys.readouterr()
    assert exit_.exit_code == 1
    assert _SECRET not in seen.out + seen.err
    assert "[redacted]" in seen.out + seen.err
    # A plain refusal goes to stderr; a JSON one is the machine output on stdout.
    assert (seen.out == "") is (not json_mode)
    assert (seen.err == "") is json_mode


@pytest.mark.parametrize("json_mode", [False, True])
def test_a_session_failure_shows_no_secret(
    json_mode: bool, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sessions_cli.cfg, "json_mode", json_mode)
    with pytest.raises(typer.Exit):
        sessions_cli._fail(_TEXT)
    seen = capsys.readouterr()
    assert _SECRET not in seen.out + seen.err
    assert "[redacted]" in seen.out + seen.err


_PRINTERS = frozenset({"print", "echo", "secho", "write", "print_exception"})
# Calls whose result carries no text of the exception: redactors, and the name of its class.
_REDACTORS = frozenset({"redact_output", "print_error_text", "print_prefixed", "type"})


def _call_name(call: ast.Call) -> str:
    func = call.func
    return func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")


def _raw_names(node: ast.AST, watched: set[str]) -> set[str]:
    """The watched names that *node* reads outside a call to a redacting function."""
    if isinstance(node, ast.Call) and _call_name(node) in _REDACTORS:
        return set()
    found = {node.id} & watched if isinstance(node, ast.Name) else set()
    for child in ast.iter_child_nodes(node):
        found |= _raw_names(child, watched)
    return found


def _raw_prints(source: str) -> list[int]:
    """Lines where an except handler prints its exception, or text from it, without redacting.

    A name that the handler assigns from the exception counts as the exception.
    """
    lines: list[int] = []
    for handler in ast.walk(ast.parse(source)):
        if not isinstance(handler, ast.ExceptHandler) or not handler.name:
            continue
        body = ast.Module(body=handler.body, type_ignores=[])
        watched = {handler.name}
        for _ in range(len(handler.body) + 1):
            for node in ast.walk(body):
                if isinstance(node, ast.Assign) and _raw_names(node.value, watched):
                    watched |= {t.id for t in node.targets if isinstance(t, ast.Name)}
        for node in ast.walk(body):
            if isinstance(node, ast.Call) and _call_name(node) in _PRINTERS:
                args = [*node.args, *(keyword.value for keyword in node.keywords)]
                if any(_raw_names(arg, watched) for arg in args):
                    lines.append(node.lineno)
    return sorted(lines)


def test_no_cli_site_prints_an_exception_text_without_the_redacting_helper() -> None:
    cli_root = Path(inspect.getfile(print_error_text)).parent
    offenders = [
        f"{path.relative_to(cli_root)}:{line}"
        for path in cli_root.rglob("*.py")
        if "tui" not in path.relative_to(cli_root).parts
        for line in _raw_prints(path.read_text(encoding="utf-8"))
    ]
    assert offenders == []


_PLANTED = {
    "text-of-the-exception": "console.print(Text(str(exc), style=theme.ERROR))",
    "f-string": 'console.print(f"failed: {exc}")',
    "args-index": "console.print(exc.args[0])",
    "typer-echo": "typer.echo(str(exc), err=True)",
    "stderr-write": "sys.stderr.write(repr(exc))",
    "assigned-name": "text = str(exc)\n        print(text)",
    "assigned-twice": "first = str(exc)\n        second = first\n        print(second)",
}


@pytest.mark.parametrize("planted", _PLANTED.values(), ids=_PLANTED.keys())
def test_the_cli_census_catches_a_planted_raw_print(planted: str) -> None:
    source = (
        f"def run():\n    try:\n        work()\n    except Exception as exc:\n        {planted}\n"
    )
    assert _raw_prints(source) != []


@pytest.mark.parametrize(
    "clean",
    [
        "print_error_text(console, exc)",
        "typer.echo(redact_output(str(exc)))",
        'console.print(f"failed: {redact_output(str(exc))}")',
        "text = redact_output(str(exc))\n        print(text)",
        "fail(str(exc))",
    ],
)
def test_the_cli_census_leaves_a_redacted_print_alone(clean: str) -> None:
    source = (
        f"def run():\n    try:\n        work()\n    except Exception as exc:\n        {clean}\n"
    )
    assert _raw_prints(source) == []

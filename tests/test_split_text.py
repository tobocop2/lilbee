"""A text with two sides gives a client the short one, and the terminal the full one."""

from __future__ import annotations

import copy
import io
import json
import logging
from collections.abc import Callable

import pytest
from litestar import get
from pydantic import BaseModel
from rich.text import Text

from lilbee.cli import helpers
from lilbee.core.client_text import (
    FULL_SIDE,
    ClientFacing,
    SplitText,
    TwoSided,
    client_words,
    full_text,
    full_texts,
    joined,
    rewritten,
    sentence,
    split_text,
    without_period,
)
from lilbee.runtime.console import PlainConsole
from tests._litestar_test_client import create_test_client

_FULL = "ggml_abort: /home/someone/models/kernel.cu:12 failed"
_SHOWN = "The model server failed."
_REASON = split_text(_FULL, _SHOWN)


class _Reply(BaseModel):
    kept: TwoSided
    plain: str
    rows: list[TwoSided]


class _RefusedError(ClientFacing, ValueError):
    """An error whose text goes to a client."""


def _reply() -> _Reply:
    return _Reply(kept=_REASON, plain=_REASON, rows=[_REASON])


@pytest.mark.parametrize(
    "use",
    [
        pytest.param(lambda text: " ".join(["Skipped.", text]), id="join"),
        pytest.param(lambda text: f"Skipped. {text}", id="f-string"),
        pytest.param(lambda text: "Skipped. {}".format(text), id="format"),  # noqa: UP032
        pytest.param(lambda text: "Skipped. %s" % text, id="percent"),  # noqa: UP031
        pytest.param(lambda text: "Skipped. " + text, id="add"),
        pytest.param(str, id="str"),
        pytest.param(repr, id="repr"),
        pytest.param(lambda text: text.strip(), id="strip"),
        pytest.param(lambda text: json.dumps({"reason": text}), id="json"),
        pytest.param(lambda _text: _reply().model_dump_json(), id="model-json"),
        pytest.param(lambda _text: str(_reply().model_dump()), id="model-dump"),
        pytest.param(lambda text: Text(text).plain, id="rich"),
        pytest.param(lambda text: text.encode().decode(), id="bytes"),
    ],
)
def test_a_use_with_no_conversion_gives_the_client_side(use: Callable[[str], str]) -> None:
    shown = use(_REASON)

    assert _SHOWN in shown
    assert "ggml_abort" not in shown
    assert "/home/someone" not in shown


def test_print_gives_the_client_side(capsys: pytest.CaptureFixture[str]) -> None:
    print(_REASON)

    assert capsys.readouterr().out == f"{_SHOWN}\n"


def test_an_http_reply_gives_the_client_side() -> None:
    @get("/dict", sync_to_thread=False)
    def as_dict() -> dict[str, str]:
        return {"reason": _REASON}

    @get("/model", sync_to_thread=False)
    def as_model() -> _Reply:
        return _reply()

    @get("/text", sync_to_thread=False)
    def as_text() -> str:
        return _REASON

    with create_test_client([as_dict, as_model, as_text]) as client:
        assert client.get("/dict").json() == {"reason": _SHOWN}
        assert client.get("/model").json() == {
            "kept": _SHOWN,
            "plain": _SHOWN,
            "rows": [_SHOWN],
        }
        assert client.get("/text").text == _SHOWN


def test_a_dump_for_the_terminal_gives_the_full_side() -> None:
    dumped = _reply().model_dump(mode="json", context=FULL_SIDE)

    assert (dumped["kept"], dumped["rows"]) == (_FULL, [_FULL])


def test_a_copy_and_a_text_sent_to_another_process_keep_both_sides() -> None:
    copied = _reply().model_copy(update={"plain": "x"}).kept
    sent = copy.deepcopy(_REASON)

    for text in (copied, sent):
        assert (text, full_text(text)) == (_SHOWN, _FULL)


def test_a_builder_keeps_both_sides() -> None:
    line = joined("Not indexed", without_period(_REASON), separator=": ")

    assert (line, full_text(line)) == (
        "Not indexed: The model server failed",
        f"Not indexed: {_FULL}",
    )
    upper = rewritten(_REASON, str.upper)
    assert (upper, full_text(upper)) == (_SHOWN.upper(), _FULL.upper())


def test_a_sentence_gives_a_client_one_period() -> None:
    line = sentence(split_text("cannot read /srv/a", "It failed. Check the server logs."))

    assert line == "It failed. Check the server logs."
    assert full_text(line) == "cannot read /srv/a."
    assert sentence("No space left") == "No space left."


def test_two_equal_sides_make_a_plain_text() -> None:
    text = split_text(_SHOWN, _SHOWN)

    assert not isinstance(text, SplitText)
    assert full_text(text) == _SHOWN


def test_the_full_side_of_every_text_in_a_json_object() -> None:
    value = {"reason": _REASON, "rows": [{"why": _REASON}, 3, None]}

    assert full_texts(value) == {"reason": _FULL, "rows": [{"why": _FULL}, 3, None]}


def test_an_error_prints_the_full_side_and_gives_a_client_the_other() -> None:
    error = _RefusedError(_REASON)

    assert (str(error), client_words(error)) == (_FULL, _SHOWN)


def test_the_console_and_the_json_output_print_the_full_side(
    capsys: pytest.CaptureFixture[str],
) -> None:
    out = io.StringIO()
    PlainConsole(file=out, width=200).print(_REASON)
    helpers.json_output({"error": _REASON, "rows": [_REASON]})

    assert out.getvalue().strip() == _FULL
    assert json.loads(capsys.readouterr().out) == {"error": _FULL, "rows": [_FULL]}


def test_the_log_gets_the_full_side_from_its_reader(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING):
        logging.getLogger("lilbee.test").warning("%s", full_text(_REASON))

    assert caplog.messages == [_FULL]

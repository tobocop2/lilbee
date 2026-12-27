"""A chat model of an added server answers from every surface, or names why it cannot."""

from __future__ import annotations

import contextlib
import json
from collections.abc import Iterator

import pytest
from typer.testing import CliRunner

from lilbee.app.services import build_services, set_services
from lilbee.app.settings import use_installed_models_for_this_run
from lilbee.app.setup_state import chat_ready, embedding_ready
from lilbee.cli import app
from lilbee.core import settings
from lilbee.core.config import cfg
from lilbee.modelhub.model_manager.validation import (
    REASON_NOT_INSTALLED,
    _classify_uninstalled_ref,
    canonicalize_chat_model,
    canonicalize_embedding_model,
)
from lilbee.modelhub.models import ensure_chat_model
from lilbee.providers.added_servers import unadded_server_hint
from lilbee.providers.model_ref import parse_model_ref
from lilbee.providers.roles import WorkerRole
from lilbee.server.chat_dispatch.dispatch import ModelNotFoundError
from tests._chat_turn_rig import SURFACES, HttpTurn, engine

_REF = "box/garden"
_ANSWER = "Raised"


def _frame(delta: dict[str, str], finish: str | None = None) -> str:
    """One stream chunk with the fields a provider library requires."""
    choice = {"index": 0, "delta": delta, "finish_reason": finish}
    chunk = {"id": "a", "object": "chat.completion.chunk", "created": 1, "model": "m"}
    return f"data: {json.dumps({**chunk, 'choices': [choice]})}\n\n"


_FRAMES = (_frame({"content": _ANSWER}), _frame({}, "stop"), "data: [DONE]\n\n")
_QUESTION = "Where are the seedlings?"
# A port no server listens on: the added server is off.
_OFF = "http://127.0.0.1:9"


def _add_server(url: str, roles: tuple[str, ...] = ("chat",)) -> None:
    row = {"name": "box", "url": url, "roles": list(roles)}
    settings.update_values(cfg.data_root, {"server_presets": json.dumps([row])})


@contextlib.contextmanager
def _serving(*listed: str) -> Iterator[None]:
    """An added server that lists *listed* and answers every chat."""
    with engine(*_FRAMES, listed=listed, whole=_ANSWER) as url:
        _add_server(url)
        set_services(build_services(cfg))
        yield


async def _turn(surface: str) -> str:
    turn = SURFACES[surface]()
    async with turn.ready():
        await turn.start(_QUESTION)
        return await turn.answer()


@pytest.mark.parametrize("surface", SURFACES)
async def test_every_surface_answers_with_the_model_of_an_added_server(
    server_env, surface: str
) -> None:
    with _serving("garden"):
        shown = await _turn(surface)

    assert _ANSWER in shown, shown


def test_ask_answers_with_the_model_of_an_added_server(server_env, monkeypatch) -> None:
    # A chat-only library, which the one-shot command refuses before it asks.
    searcher = "lilbee.retrieval.query.searcher.Searcher.search_unavailable"
    monkeypatch.setattr(searcher, lambda _self: False)
    with _serving("garden"):
        result = CliRunner().invoke(app, ["ask", _QUESTION])

    assert result.exit_code == 0, result.output
    assert _ANSWER in result.output


def test_a_run_keeps_the_model_of_an_added_server(server_env) -> None:
    with _serving("garden"):
        notices = use_installed_models_for_this_run(chat_overridden=False)
        ready = chat_ready()

    assert (cfg.chat_model, notices, ready) == (_REF, [], True)


_REFUSALS = {
    "off": (("chat",), _OFF, "the server 'box' is not reachable"),
    "no chat role": (("embed",), None, "the server 'box' does not serve the chat role"),
    "model not listed": (("chat",), None, "the server 'box' does not list the model 'garden'"),
    "removed": (None, None, "no added server is named 'box'"),
}


@contextlib.contextmanager
def _refusing(case: str) -> Iterator[tuple[str, str]]:
    """The added server of *case*; yields its address and the reason it gives."""
    roles, url, reason = _REFUSALS[case]
    listed = ("shed",) if case == "model not listed" else ("garden",)
    with engine(*_FRAMES, listed=listed, whole=_ANSWER) as served:
        address = url or served
        if roles is not None:
            _add_server(address, roles)
        set_services(build_services(cfg))
        yield address, reason


@pytest.mark.parametrize("case", _REFUSALS)
async def test_a_route_names_why_the_model_cannot_answer(server_env, case: str) -> None:
    with _refusing(case) as (address, reason):
        turn = HttpTurn("/v1/chat/completions", False)
        async with turn.ready():
            await turn.start(_QUESTION)
            shown = await turn.answer()

    assert reason in shown, shown
    assert address.removeprefix("http://") not in shown.split("\r\n\r\n", 1)[1]


@pytest.mark.parametrize("case", _REFUSALS)
def test_ask_names_why_the_model_cannot_answer(server_env, case: str) -> None:
    with _refusing(case) as (_address, reason):
        result = CliRunner().invoke(app, ["ask", _QUESTION])

    assert result.exit_code == 1, result.output
    assert reason in " ".join(result.output.split())


async def test_the_chat_model_can_be_set_to_one_of_an_added_server(server_env) -> None:
    from lilbee.server.handlers.models import set_chat_model

    cfg.chat_model = ""
    with _serving("garden"):
        reply = await set_chat_model(_REF)

    assert (reply.model, cfg.chat_model) == (_REF, _REF)


async def test_a_resumed_session_takes_the_model_of_an_added_server(server_env) -> None:
    from tests.test_tui_screens import ChatTestApp

    cfg.chat_model = "other/model"
    with _serving("garden"):
        chat_app = ChatTestApp()
        async with chat_app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            chat_app.screen._restore_session_model(_REF)
            await pilot.pause()

    assert cfg.chat_model == _REF


async def test_an_interactive_ask_offers_a_model_when_the_server_was_removed(
    server_env, monkeypatch, capsys
) -> None:
    offered = []
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr(
        "lilbee.modelhub.models.prompt_model_choice", lambda *_a, **_k: offered.append(True)
    )
    monkeypatch.setattr("lilbee.modelhub.models.validate_disk_and_pull", lambda *_a, **_k: "new")

    pulled = ensure_chat_model(hf_client=None, describe=str)

    assert (pulled, offered) == ("new", [True])
    assert "no added server is named 'box'" in " ".join(capsys.readouterr().err.split())


async def test_an_added_server_answers_for_the_embedding_role(server_env) -> None:
    from lilbee.server.handlers.models import set_embedding_model

    with engine(listed=("garden",)) as url:
        _add_server(url, roles=("embed",))
        set_services(build_services(cfg))
        cfg.embedding_model = _REF
        ready, kept = embedding_ready(), canonicalize_embedding_model().reason
        reply = await set_embedding_model(_REF)

    assert (ready, kept, reply.model) == (True, None, _REF)


def test_the_reason_for_a_removed_server_names_it(server_env) -> None:
    set_services(build_services(cfg))

    assert "no added server is named 'box'" in (canonicalize_chat_model().reason or "")
    assert "no added server is named 'box'" in str(ModelNotFoundError(_REF))


def test_the_reason_without_the_providers_extra_says_so(server_env, monkeypatch) -> None:
    _add_server(_OFF)
    set_services(build_services(cfg))
    monkeypatch.setattr("lilbee.providers.availability.provider_sdk_available", lambda: False)

    assert "providers extra" in (canonicalize_chat_model().reason or "")


async def test_a_model_of_a_server_that_is_off_is_not_set(server_env) -> None:
    from lilbee.server.handlers.models import set_chat_model

    _add_server(_OFF)
    set_services(build_services(cfg))

    with pytest.raises(ValueError, match="the server 'box' is not reachable"):
        await set_chat_model(_REF)


@pytest.mark.parametrize("ref", ["acme/garden-GGUF/garden.gguf", "box/a#b", "garden"])
def test_a_ref_of_a_model_file_names_no_server(server_env, ref: str) -> None:
    assert unadded_server_hint(ref) is None


def test_the_server_of_a_nested_ref_is_its_first_part(server_env) -> None:
    hint = unadded_server_hint("box/a/b")

    assert hint is not None and "'box'" in hint, hint


def test_a_missing_model_file_gives_no_server_reason(server_env) -> None:
    ref = parse_model_ref("acme/garden-GGUF/garden.gguf")

    _result, reason = _classify_uninstalled_ref(ref, WorkerRole.CHAT)

    assert reason == REASON_NOT_INSTALLED

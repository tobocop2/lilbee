"""A chat model set during a switch that cannot load stays in the config; the model before runs.

Each test runs the real reload pass and the real planner on fake engines. The settings
write is the real update on its own thread; it ends after the switch, as on the server.
"""

from __future__ import annotations

import threading
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from litestar.testing import AsyncTestClient

from lilbee.app.services import set_services
from lilbee.app.settings import (
    SettingsUpdateResult,
    adopt_chat_model,
    apply_settings_update,
    reset_settings,
)
from lilbee.core import settings as persistent_settings
from lilbee.core.config import cfg
from lilbee.core.config.context import request_config_scope
from lilbee.core.config.enums import LlmProvider, SettingCaller
from lilbee.providers.base import LLMProvider, ProviderError, ProviderErrorKind
from lilbee.providers.factory import create_provider
from lilbee.providers.fleet import provider as prov_mod
from lilbee.providers.fleet.provider import FleetProvider, _KeptChat
from lilbee.providers.roles import WorkerRole, chat_model_kept_message
from lilbee.providers.routing_provider import RoutingProvider
from lilbee.retrieval.query.searcher import RagContext
from lilbee.server import auth as auth_mod
from tests import test_fleet_chat_trial as trial_tests
from tests.conftest import make_mock_services
from tests.test_fleet_chat_trial import (
    _LOAD_ERROR,
    _REPLACED,
    _TOO_BIG_REF,
    _WRITTEN_REF,
    _fail_the_load_of,
    _Fleet,
    _install,
    _install_too_big,
    _plans,
    _served,
    _settled,
)
from tests.test_fleet_reload_plan import _CHAT_REF, _JOIN_S, _OTHER_CHAT_REF, _QUESTION

# The fixtures are shared by assignment: pytest finds them by module attribute.
engine_fleet = trial_tests.engine_fleet
real_planner = trial_tests.real_planner

_NOTICE = "the notice of the engine"
# How long the plan of the kept model is held while the asker could come back early.
_KEPT_PLAN_HOLD_S = 0.3


class _Server:
    """The settings writes of a server whose engine is *provider*, each on its own thread."""

    def __init__(
        self, provider: FleetProvider, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.setattr(cfg, "data_root", tmp_path)
        self._landed = threading.Event()
        self._provider = provider
        services = MagicMock()
        services.reload_role.side_effect = self._reload
        services.provider = provider
        monkeypatch.setattr("lilbee.app.services.peek_services", lambda: services)
        monkeypatch.setattr(provider, "_adopt_chat_model", adopt_chat_model)
        self.results: list[SettingsUpdateResult] = []
        self.errors: list[BaseException] = []
        self._writers: list[threading.Thread] = []

    def _reload(self, role: WorkerRole, *, wait: bool = False) -> None:
        self._provider.reload_role(role, wait=wait)
        self._landed.set()

    def write(self, model: str) -> None:
        """Start a write of *model* and return once the engine heard it."""

        def run() -> None:
            try:
                with request_config_scope():
                    self.results.append(
                        apply_settings_update({"chat_model": model}, caller=SettingCaller.HOST)
                    )
            except Exception as exc:
                self.errors.append(exc)

        self._landed.clear()
        writer = threading.Thread(target=run)
        self._writers.append(writer)
        writer.start()
        assert self._landed.wait(_JOIN_S)

    def warnings(self) -> list[tuple[str, ...]]:
        """The warnings of each write, once every write has returned."""
        for writer in self._writers:
            writer.join(_JOIN_S)
            assert not writer.is_alive()
        assert self.errors == []
        return [result.warnings for result in self.results]


def _switch_with_a_write_of(
    provider: FleetProvider, server: _Server, monkeypatch: pytest.MonkeyPatch, written: str
) -> None:
    """Ask for another chat model; the write of *written* lands while that model is planned."""
    _plans(monkeypatch, {_OTHER_CHAT_REF: lambda: server.write(written)})
    with pytest.raises(ProviderError, match=_REPLACED) as excinfo:
        provider.chat(_QUESTION, model=_OTHER_CHAT_REF)
    assert excinfo.value.kind is ProviderErrorKind.STARTING


def test_a_written_model_that_the_plan_refuses_leaves_the_model_before_served(
    engine_fleet: _Fleet, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    provider, _swaps = engine_fleet
    _install_too_big(monkeypatch, tmp_path)
    server = _Server(provider, monkeypatch, tmp_path)

    _switch_with_a_write_of(provider, server, monkeypatch, _TOO_BIG_REF)

    (warnings,) = server.warnings()
    (notice,) = warnings
    assert f"'{_TOO_BIG_REF}' is saved in the settings and could not start" in notice
    assert "does not fit" in notice
    assert f"The chat model '{_CHAT_REF}' keeps running" in notice
    assert _settled(provider) == ([_CHAT_REF], _TOO_BIG_REF)
    assert persistent_settings.load(tmp_path)["chat_model"] == _TOO_BIG_REF
    assert provider.reload_notice() == notice
    assert provider.chat(_QUESTION).text == "the answer"


def test_a_written_model_that_fails_to_load_leaves_the_model_before_served(
    engine_fleet: _Fleet, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    provider, _swaps = engine_fleet
    _install(monkeypatch, tmp_path, _WRITTEN_REF)
    server = _Server(provider, monkeypatch, tmp_path)
    _fail_the_load_of(monkeypatch, provider, _WRITTEN_REF)

    _switch_with_a_write_of(provider, server, monkeypatch, _WRITTEN_REF)

    (warnings,) = server.warnings()
    (notice,) = warnings
    assert _LOAD_ERROR in notice
    assert _settled(provider) == ([_CHAT_REF], _WRITTEN_REF)
    assert provider.chat(_QUESTION).text == "the answer"


def test_the_notice_to_a_client_leaves_the_engine_output_out(
    engine_fleet: _Fleet, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    provider, _swaps = engine_fleet
    _install(monkeypatch, tmp_path, _WRITTEN_REF)
    server = _Server(provider, monkeypatch, tmp_path)
    _fail_the_load_of(monkeypatch, provider, _WRITTEN_REF)
    failing = provider._preload_roles

    def preload(roles: frozenset[WorkerRole] | None = None) -> None:
        failing(roles)
        if WorkerRole.CHAT in provider._warm_errors:
            provider._warm_errors[WorkerRole.CHAT] = ProviderError(
                "Log: /opt/planted.log", public_message="The engine stopped."
            )

    monkeypatch.setattr(provider, "_preload_roles", preload)

    _switch_with_a_write_of(provider, server, monkeypatch, _WRITTEN_REF)

    (warnings,) = server.warnings()
    (notice,) = warnings
    assert "The engine stopped" in notice and "planted.log" not in notice


def test_a_written_model_that_loads_gets_no_notice(
    engine_fleet: _Fleet, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    provider, _swaps = engine_fleet
    _install(monkeypatch, tmp_path, _WRITTEN_REF)
    server = _Server(provider, monkeypatch, tmp_path)

    _switch_with_a_write_of(provider, server, monkeypatch, _WRITTEN_REF)

    assert server.warnings() == [()]
    assert _settled(provider) == ([_WRITTEN_REF], _WRITTEN_REF)
    assert provider.reload_notice() is None


def test_a_write_of_the_model_a_request_loads_is_served_and_the_request_retries(
    engine_fleet: _Fleet, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    provider, _swaps = engine_fleet
    server = _Server(provider, monkeypatch, tmp_path)

    _switch_with_a_write_of(provider, server, monkeypatch, _OTHER_CHAT_REF)

    assert server.warnings() == [()]
    assert _settled(provider) == ([_OTHER_CHAT_REF], _OTHER_CHAT_REF)
    assert persistent_settings.load(tmp_path)["chat_model"] == _OTHER_CHAT_REF
    assert provider.reload_notice() is None


def test_the_next_chat_model_write_ends_the_kept_model(
    engine_fleet: _Fleet, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    provider, _swaps = engine_fleet
    _install(monkeypatch, tmp_path, _WRITTEN_REF)
    _install_too_big(monkeypatch, tmp_path)
    server = _Server(provider, monkeypatch, tmp_path)
    _switch_with_a_write_of(provider, server, monkeypatch, _TOO_BIG_REF)
    assert _settled(provider) == ([_CHAT_REF], _TOO_BIG_REF)

    server.write(_WRITTEN_REF)

    assert server.warnings()[-1] == ()
    assert _settled(provider) == ([_WRITTEN_REF], _WRITTEN_REF)
    assert provider.reload_notice() is None


def test_a_request_for_the_kept_model_names_it_on_the_config(
    engine_fleet: _Fleet, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    provider, _swaps = engine_fleet
    _install_too_big(monkeypatch, tmp_path)
    server = _Server(provider, monkeypatch, tmp_path)
    _switch_with_a_write_of(provider, server, monkeypatch, _TOO_BIG_REF)
    server.warnings()

    assert provider.chat(_QUESTION, model=_CHAT_REF).text == "the answer"

    assert _settled(provider) == ([_CHAT_REF], _CHAT_REF)
    assert provider.reload_notice() is None
    assert persistent_settings.load(tmp_path)["chat_model"] == _TOO_BIG_REF


def test_a_refused_request_after_a_kept_model_leaves_the_kept_model_served(
    engine_fleet: _Fleet, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    provider, _swaps = engine_fleet
    _install_too_big(monkeypatch, tmp_path)
    server = _Server(provider, monkeypatch, tmp_path)
    _switch_with_a_write_of(provider, server, monkeypatch, _TOO_BIG_REF)
    (warnings,) = server.warnings()

    with pytest.raises(ProviderError, match="does not fit"):
        provider.chat(_QUESTION, model=_TOO_BIG_REF)

    assert _settled(provider) == ([_CHAT_REF], _TOO_BIG_REF)
    assert provider.reload_notice() == warnings[0]


def test_a_switch_from_no_answering_model_keeps_none(
    engine_fleet: _Fleet, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    provider, _swaps = engine_fleet
    _install_too_big(monkeypatch, tmp_path)
    server = _Server(provider, monkeypatch, tmp_path)
    for client in provider._clients[WorkerRole.CHAT]:
        client.mark_unhealthy()

    _switch_with_a_write_of(provider, server, monkeypatch, _TOO_BIG_REF)

    assert server.warnings() == [()]
    assert _settled(provider) == ([], _TOO_BIG_REF)


def test_a_write_of_the_model_before_that_no_longer_loads_keeps_none(
    engine_fleet: _Fleet, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    provider, _swaps = engine_fleet
    server = _Server(provider, monkeypatch, tmp_path)
    _fail_the_load_of(monkeypatch, provider, _CHAT_REF)

    _switch_with_a_write_of(provider, server, monkeypatch, _CHAT_REF)

    assert server.warnings() == [()]
    assert _settled(provider) == ([_CHAT_REF], _CHAT_REF)
    assert provider._after_write.kept is None


def test_a_written_model_whose_engines_still_start_is_not_judged(
    engine_fleet: _Fleet, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    provider, _swaps = engine_fleet
    _install_too_big(monkeypatch, tmp_path)
    server = _Server(provider, monkeypatch, tmp_path)
    await_load = provider._await_chat_load
    calls: list[object] = []

    def still_starting_at_the_end(work: object) -> None:
        calls.append(work)
        if len(calls) > 1:
            raise ProviderError("The engines still start.", kind=ProviderErrorKind.STARTING)
        await_load(work)  # type: ignore[arg-type]

    monkeypatch.setattr(provider, "_await_chat_load", still_starting_at_the_end)

    _switch_with_a_write_of(provider, server, monkeypatch, _TOO_BIG_REF)

    assert len(calls) == 2
    assert server.warnings() == [()]
    assert provider._after_write.kept is None
    assert _settled(provider) == ([], _TOO_BIG_REF)


def test_a_second_write_after_the_verdict_is_the_one_planned(
    engine_fleet: _Fleet, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    provider, _swaps = engine_fleet
    _install(monkeypatch, tmp_path, _WRITTEN_REF)
    _install_too_big(monkeypatch, tmp_path)
    server = _Server(provider, monkeypatch, tmp_path)
    not_loaded = provider._chat_not_loaded

    def a_write_lands_after(work: object) -> str | None:
        reason = not_loaded(work)  # type: ignore[arg-type]
        cfg.chat_model = _WRITTEN_REF
        provider.reload_role(WorkerRole.CHAT)
        return reason

    monkeypatch.setattr(provider, "_chat_not_loaded", a_write_lands_after)

    _switch_with_a_write_of(provider, server, monkeypatch, _TOO_BIG_REF)

    server.warnings()
    assert provider._after_write.kept is None
    assert _settled(provider) == ([_WRITTEN_REF], _WRITTEN_REF)


def test_a_refused_switch_with_no_write_does_not_wait_for_a_load_at_its_end(
    engine_fleet: _Fleet, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    provider, _swaps = engine_fleet
    _install_too_big(monkeypatch, tmp_path)
    _Server(provider, monkeypatch, tmp_path)
    judged: list[object] = []
    monkeypatch.setattr(provider, "_chat_not_loaded", judged.append)

    with pytest.raises(ProviderError, match="does not fit"):
        provider.chat(_QUESTION, model=_TOO_BIG_REF)

    assert judged == []
    assert _settled(provider) == ([_CHAT_REF], _CHAT_REF)


def test_a_chat_model_write_ends_a_kept_model_and_another_role_write_keeps_it() -> None:
    provider = FleetProvider()
    kept = _KeptChat(_CHAT_REF, _NOTICE)
    provider._after_write.kept = kept
    provider.reload_role(WorkerRole.EMBED)
    provider.replan_fleet()
    assert provider._after_write.kept is kept
    assert provider.chat_write_refusal() == _NOTICE
    assert provider.reload_notice() == _NOTICE
    provider.reload_role(WorkerRole.CHAT)
    assert provider._after_write.kept is None
    assert provider.chat_write_refusal() is None


def test_the_answer_to_a_write_waits_for_the_running_switch_to_end() -> None:
    provider = FleetProvider()
    ended = threading.Event()
    provider._after_write.ended = ended
    answers: list[str | None] = []
    writer = threading.Thread(target=lambda: answers.append(provider.chat_write_refusal()))
    writer.start()
    writer.join(0.2)
    assert writer.is_alive()
    provider._after_write.kept = _KeptChat(_CHAT_REF, _NOTICE)
    ended.set()
    writer.join(_JOIN_S)
    assert answers == [_NOTICE]


def test_the_kept_notice_names_both_models_and_the_reason() -> None:
    assert chat_model_kept_message("b", "a", "It does not fit.") == (
        "The chat model 'b' is saved in the settings and could not start (It does not fit). "
        "The chat model 'a' keeps running. Set a chat model that can start."
    )


def test_a_provider_with_no_local_engine_has_no_answer_to_a_write() -> None:
    class _Bare(LLMProvider): ...

    assert LLMProvider.chat_write_refusal(MagicMock(spec=_Bare)) is None
    config = cfg.model_copy(update={"llm_provider": LlmProvider.AUTO})
    routing = create_provider(config)
    assert isinstance(routing, RoutingProvider)
    assert routing.chat_write_refusal() is None
    local = routing._get_local()
    assert isinstance(local, FleetProvider)
    local._after_write.kept = _KeptChat(_CHAT_REF, _NOTICE)
    assert routing.chat_write_refusal() == _NOTICE


@pytest.mark.parametrize(
    ("update", "expected"),
    [({"chat_model": _OTHER_CHAT_REF}, (_NOTICE,)), ({"chunk_overlap": 10}, ())],
)
def test_a_settings_update_carries_the_notice_only_for_a_chat_model(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    update: dict[str, object],
    expected: tuple[str, ...],
) -> None:
    monkeypatch.setattr(cfg, "data_root", tmp_path)
    services = MagicMock()
    services.provider.chat_write_refusal.return_value = _NOTICE
    monkeypatch.setattr("lilbee.app.services.peek_services", lambda: services)
    result = apply_settings_update(update, caller=SettingCaller.HOST)
    assert tuple(w for w in result.warnings if w == _NOTICE) == expected


def test_a_reset_of_the_chat_model_carries_the_notice(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(cfg, "data_root", tmp_path)
    services = MagicMock()
    services.provider.chat_write_refusal.return_value = _NOTICE
    monkeypatch.setattr("lilbee.app.services.peek_services", lambda: services)
    assert _NOTICE in reset_settings(["chat_model"], caller=SettingCaller.HOST).warnings


def test_a_settings_update_with_no_services_carries_no_notice(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(cfg, "data_root", tmp_path)
    monkeypatch.setattr("lilbee.app.services.peek_services", lambda: None)
    assert (
        apply_settings_update({"chat_model": _OTHER_CHAT_REF}, caller=SettingCaller.HOST).warnings
        == ()
    )


@pytest.mark.parametrize(
    ("path", "body", "answer"),
    [
        ("/api/chat", {"question": "q", "history": []}, '"answer":"the answer"'),
        ("/api/chat/stream", {"question": "q", "history": []}, '{"token": "first"}'),
        ("/api/ask/stream", {"question": "q"}, '{"token": "first"}'),
    ],
)
async def test_a_native_request_is_answered_by_the_kept_model_with_no_new_plan(
    engine_fleet: _Fleet,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    path: str,
    body: dict[str, object],
    answer: str,
) -> None:
    from lilbee.server import app as app_module

    provider, _swaps = engine_fleet
    _install_too_big(monkeypatch, tmp_path)
    server = _Server(provider, monkeypatch, tmp_path)
    _switch_with_a_write_of(provider, server, monkeypatch, _TOO_BIG_REF)
    (warnings,) = server.warnings()
    assert _settled(provider) == ([_CHAT_REF], _TOO_BIG_REF)
    services = make_mock_services(provider=provider)
    services.known_models.resolve.side_effect = lambda model: model
    services.searcher.build_rag_context = MagicMock(
        return_value=RagContext([], [{"role": "user", "content": "q"}])
    )
    set_services(services)
    planned = _plans(monkeypatch, {})

    try:
        async with AsyncTestClient(app_module.create_app()) as client:
            resp = await client.post(
                path,
                json=body,
                headers={"Authorization": f"Bearer {auth_mod.session_manager.token}"},
            )
            served = _settled(provider)
            notice = provider.reload_notice()
    finally:
        set_services(None)

    assert resp.status_code == 200, resp.text
    assert answer in resp.text
    assert "event: error" not in resp.text
    assert planned.models == []
    assert served == ([_CHAT_REF], _TOO_BIG_REF)
    assert notice == warnings[0]


def test_the_switch_ends_once_the_model_from_before_is_planned_again(
    engine_fleet: _Fleet, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The asker hears its error only after the plan that puts the kept model back."""
    provider, _swaps = engine_fleet
    _install_too_big(monkeypatch, tmp_path)
    server = _Server(provider, monkeypatch, tmp_path)
    asker_is_back = threading.Event()
    _plans(
        monkeypatch,
        {
            _OTHER_CHAT_REF: lambda: server.write(_TOO_BIG_REF),
            _CHAT_REF: lambda: asker_is_back.wait(_KEPT_PLAN_HOLD_S),
        },
    )

    with pytest.raises(ProviderError, match=_REPLACED):
        provider.chat(_QUESTION, model=_OTHER_CHAT_REF)
    served_at_the_error = _served(provider)
    asker_is_back.set()

    assert served_at_the_error == [_CHAT_REF]
    assert _settled(provider) == ([_CHAT_REF], _TOO_BIG_REF)


def test_the_answer_to_a_write_stops_waiting_for_a_switch_at_the_fleet_wait(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A switch that never ends holds the answer to a write for ``_FLEET_WAIT_S`` at most."""
    provider = FleetProvider()
    monkeypatch.setattr(prov_mod, "_FLEET_WAIT_S", 0.05)
    never_ends = threading.Event()
    provider._after_write.ended = never_ends
    answers: list[str | None] = []
    writer = threading.Thread(
        target=lambda: answers.append(provider.chat_write_refusal()), daemon=True
    )
    writer.start()
    writer.join(_JOIN_S)
    try:
        assert not never_ends.is_set()
        assert answers == [None]
    finally:
        never_ends.set()

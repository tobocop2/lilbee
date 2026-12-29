"""A chat model that a request asks for is a trial until it loaded; a settings write ends the trial.

Each test runs the real reload pass and the real planner on fake engines, and reads the
chat launch and the published Config.
"""

from __future__ import annotations

import dataclasses
import logging
import threading
from collections.abc import Callable
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from lilbee.app import settings as settings_mod
from lilbee.app.settings import _reload_changed_roles, adopt_chat_model, apply_settings_update
from lilbee.core import settings as persistent_settings
from lilbee.core.client_text import for_client
from lilbee.core.config import cfg
from lilbee.core.config.context import request_config_scope
from lilbee.core.config.enums import LlmProvider, SettingCaller
from lilbee.core.config.model import published_config
from lilbee.providers import engine_params
from lilbee.providers.base import ProviderError, ProviderErrorKind
from lilbee.providers.factory import create_provider
from lilbee.providers.fleet import planning as planning_mod
from lilbee.providers.fleet import provider as prov_mod
from lilbee.providers.fleet.devices import DeviceProbe, FleetDevice
from lilbee.providers.fleet.engines import LLAMA
from lilbee.providers.fleet.engines import llama as llama_mod
from lilbee.providers.fleet.provider import FleetProvider, _ChatTrial
from lilbee.providers.roles import WorkerRole
from lilbee.providers.routing_provider import RoutingProvider
from tests import test_fleet_reload_plan as plan_tests
from tests.test_fleet_reload_plan import (
    _CHAT_REF,
    _GB,
    _JOIN_S,
    _OTHER_CHAT_REF,
    _QUESTION,
    _EngineSwap,
    _join_fleet_threads,
    _reporting_size,
    real_planner,
)
from tests.test_held_config_write import _one_off_provider_kwargs

# The fixtures are shared by assignment: pytest finds them by module attribute.
engine_fleet = plan_tests.engine_fleet
__all__ = ["real_planner"]

_WRITTEN_REF = "Qwen/Qwen3-4B-GGUF/Qwen3-4B-Q4_K_M.gguf"
_TOO_BIG_REF = "Qwen/Qwen3-235B-GGUF/Qwen3-235B-Q8_0.gguf"
_REPLACED = "another chat model started in its place"
_LOAD_ERROR = "unknown model architecture: 'nope'"
_Fleet = tuple[FleetProvider, list[_EngineSwap]]


def _install(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, ref: str, size: int | None = None
) -> None:
    """Make *ref* a chat model the real planner can read; *size* is the size it reports."""
    path = tmp_path / f"{ref.rsplit('/', 1)[-1]}"
    path.write_bytes(b"weights")
    model = path if size is None else _reporting_size(path, size)
    resolve = engine_params.resolve_model_path
    monkeypatch.setattr(
        engine_params, "resolve_model_path", lambda r: model if r == ref else resolve(r)
    )
    read = llama_mod.read_gguf_metadata
    meta = {"general.architecture": "qwen3", "qwen3.context_length": "32768"}
    monkeypatch.setattr(
        llama_mod, "read_gguf_metadata", lambda p: meta if Path(p) == path else read(p)
    )


def _install_too_big(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Install a chat model of 6 GB and leave 1 GB free on the card, so the plan refuses it."""
    _install(monkeypatch, tmp_path, _TOO_BIG_REF, 6 * _GB)
    card = FleetDevice("CUDA", 0, "gpu", 8 * _GB, 1 * _GB)
    monkeypatch.setattr(
        llama_mod,
        "probe_devices",
        lambda _binary: DeviceProbe([card], "Available devices:\n", spoke_protocol=True),
    )
    planning_mod.clear_plan_probe()
    planning_mod.clear_read_device_cache()
    planning_mod.capture_plan_probe({WorkerRole.CHAT: LLAMA})


@dataclasses.dataclass
class _Planned:
    """The chat model of each plan, and the models whose plan refused the chat role."""

    models: list[str] = dataclasses.field(default_factory=list)
    refused: list[str] = dataclasses.field(default_factory=list)


class _Settings:
    """The settings writes of the server: each on its own thread, under a request pin."""

    def __init__(
        self, provider: FleetProvider, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.setattr(cfg, "data_root", tmp_path)
        services = MagicMock()
        services.reload_role.side_effect = provider.reload_role
        # The write is joined inside a fleet step here, so it does not wait for the switch.
        services.provider.chat_write_refusal.return_value = None
        monkeypatch.setattr("lilbee.app.services.peek_services", lambda: services)
        # The provider of the server names a loaded model through the settings layer.
        monkeypatch.setattr(provider, "_adopt_chat_model", adopt_chat_model)
        self.root = tmp_path
        self.errors: list[BaseException] = []

    def write(self, model: str) -> None:
        def run() -> None:
            try:
                with request_config_scope():
                    apply_settings_update({"chat_model": model}, caller=SettingCaller.HOST)
            except Exception as exc:
                self.errors.append(exc)

        writer = threading.Thread(target=run)
        writer.start()
        writer.join(_JOIN_S)
        assert not writer.is_alive()


def _plans(monkeypatch: pytest.MonkeyPatch, during: dict[str, Callable[[], None]]) -> _Planned:
    """Record each plan; run ``during[model]`` once, after the plan of that chat model."""
    planned = _Planned()
    real = planning_mod.plan_all_launches

    def plan(**kwargs: object) -> object:
        result = real(**kwargs)
        model = str(planning_mod._local_model_ref(WorkerRole.CHAT))
        planned.models.append(model)
        if WorkerRole.CHAT in result.refused_roles:
            planned.refused.append(model)
        action = during.pop(model, None)
        if action is not None:
            action()
        return result

    monkeypatch.setattr(planning_mod, "plan_all_launches", plan)
    return planned


def _fail_the_load_of(
    monkeypatch: pytest.MonkeyPatch,
    provider: FleetProvider,
    model: str,
    then: Callable[[], None] = lambda: None,
) -> None:
    """Make the engine fail to load *model*, as a damaged file does; run *then* after it."""

    def preload(roles: frozenset[WorkerRole] | None = None) -> None:
        with provider._lock:
            if _served(provider) != [model]:
                return
            provider._warm_errors[WorkerRole.CHAT] = for_client(ProviderError(_LOAD_ERROR))
            for client in provider._clients.get(WorkerRole.CHAT, ()):
                client.mark_unhealthy()
        then()

    monkeypatch.setattr(provider, "_preload_roles", preload)


def _served(provider: FleetProvider) -> list[str]:
    return [launch.model for launch in provider._role_launches(WorkerRole.CHAT)]


def _settled(provider: FleetProvider) -> tuple[list[str], str]:
    """The chat launch and the published chat model, once the fleet work has ended."""
    _join_fleet_threads()
    assert provider._chat_trial is None
    assert not provider._chat_switching
    return _served(provider), str(published_config().chat_model)


def test_a_loaded_model_is_named_on_the_config_only_after_its_load(
    engine_fleet: _Fleet, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    provider, _swaps = engine_fleet
    _Settings(provider, monkeypatch, tmp_path)
    at_the_plan: list[str] = []
    planned = _plans(
        monkeypatch,
        {_OTHER_CHAT_REF: lambda: at_the_plan.append(str(published_config().chat_model))},
    )

    assert provider.chat(_QUESTION, model=_OTHER_CHAT_REF).text == "the answer"

    assert at_the_plan == [_CHAT_REF]
    assert _settled(provider) == ([_OTHER_CHAT_REF], _OTHER_CHAT_REF)
    # The adopt starts no reload: the plan of the trial is the plan of the new config.
    assert planned.models == [_OTHER_CHAT_REF]
    assert "chat_model" not in persistent_settings.load(tmp_path)


def test_a_settings_write_during_a_load_that_succeeds_is_the_model_served(
    engine_fleet: _Fleet, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    provider, _swaps = engine_fleet
    _install(monkeypatch, tmp_path, _WRITTEN_REF)
    settings = _Settings(provider, monkeypatch, tmp_path)
    _plans(monkeypatch, {_OTHER_CHAT_REF: lambda: settings.write(_WRITTEN_REF)})

    with pytest.raises(ProviderError, match=_REPLACED) as excinfo:
        provider.chat(_QUESTION, model=_OTHER_CHAT_REF)

    assert excinfo.value.kind is ProviderErrorKind.STARTING
    assert f"The chat model stays '{_WRITTEN_REF}'" in str(excinfo.value)
    assert settings.errors == []
    assert _settled(provider) == ([_WRITTEN_REF], _WRITTEN_REF)


def test_a_settings_write_during_a_plan_refusal_is_the_model_served(
    engine_fleet: _Fleet, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    provider, _swaps = engine_fleet
    _install(monkeypatch, tmp_path, _WRITTEN_REF)
    _install_too_big(monkeypatch, tmp_path)
    settings = _Settings(provider, monkeypatch, tmp_path)
    planned = _plans(monkeypatch, {_TOO_BIG_REF: lambda: settings.write(_WRITTEN_REF)})

    with pytest.raises(ProviderError, match=_REPLACED):
        provider.chat(_QUESTION, model=_TOO_BIG_REF)

    assert planned.refused == [_TOO_BIG_REF]
    assert settings.errors == []
    assert _settled(provider) == ([_WRITTEN_REF], _WRITTEN_REF)


def test_a_settings_write_during_a_load_failure_is_the_model_served(
    engine_fleet: _Fleet, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    provider, _swaps = engine_fleet
    _install(monkeypatch, tmp_path, _WRITTEN_REF)
    settings = _Settings(provider, monkeypatch, tmp_path)
    _fail_the_load_of(
        monkeypatch, provider, _OTHER_CHAT_REF, then=lambda: settings.write(_WRITTEN_REF)
    )

    with pytest.raises(ProviderError, match=_REPLACED):
        provider.chat(_QUESTION, model=_OTHER_CHAT_REF)

    assert settings.errors == []
    assert _settled(provider) == ([_WRITTEN_REF], _WRITTEN_REF)
    assert provider.chat(_QUESTION).text == "the answer"


def test_a_settings_write_before_the_trial_starts_refuses_the_switch(
    engine_fleet: _Fleet, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The write lands after the switch took its lock and before it names its trial."""
    provider, _swaps = engine_fleet
    _install(monkeypatch, tmp_path, _WRITTEN_REF)
    settings = _Settings(provider, monkeypatch, tmp_path)
    planned = _plans(monkeypatch, {})
    wait_idle = provider._wait_chat_idle

    def _write_lands_first(wanted: str, deadline: float, cancel: object) -> None:
        settings.write(_WRITTEN_REF)
        wait_idle(wanted, deadline, cancel)

    monkeypatch.setattr(provider, "_wait_chat_idle", _write_lands_first)

    with pytest.raises(ProviderError, match=_REPLACED) as excinfo:
        provider.chat(_QUESTION, model=_OTHER_CHAT_REF)

    assert excinfo.value.kind is ProviderErrorKind.STARTING
    assert _settled(provider) == ([_WRITTEN_REF], _WRITTEN_REF)
    assert _OTHER_CHAT_REF not in planned.models


def test_a_settings_write_between_the_load_and_the_adopt_refuses_the_switch(
    engine_fleet: _Fleet, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    provider, _swaps = engine_fleet
    _install(monkeypatch, tmp_path, _WRITTEN_REF)
    settings = _Settings(provider, monkeypatch, tmp_path)

    def _write_lands_first(ref: str, still_wanted: Callable[[], bool]) -> bool:
        settings.write(_WRITTEN_REF)
        return adopt_chat_model(ref, still_wanted)

    monkeypatch.setattr(provider, "_adopt_chat_model", _write_lands_first)

    with pytest.raises(ProviderError, match=_REPLACED) as excinfo:
        provider.chat(_QUESTION, model=_OTHER_CHAT_REF)

    assert excinfo.value.kind is ProviderErrorKind.STARTING
    assert settings.errors == []
    assert _settled(provider) == ([_WRITTEN_REF], _WRITTEN_REF)
    assert persistent_settings.load(tmp_path)["chat_model"] == _WRITTEN_REF


def test_an_adopt_leaves_a_trial_that_started_after_its_own(
    engine_fleet: _Fleet, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    provider, _swaps = engine_fleet
    _Settings(provider, monkeypatch, tmp_path)
    later = _ChatTrial(_OTHER_CHAT_REF)

    def _another_trial_follows(ref: str, still_wanted: Callable[[], bool]) -> bool:
        adopted = adopt_chat_model(ref, still_wanted)
        with provider._lock:
            provider._chat_trial = later
        return adopted

    monkeypatch.setattr(provider, "_adopt_chat_model", _another_trial_follows)

    assert provider.chat(_QUESTION, model=_OTHER_CHAT_REF).text == "the answer"

    with provider._lock:
        assert provider._chat_trial is later
        provider._chat_trial = None
    assert _settled(provider) == ([_OTHER_CHAT_REF], _OTHER_CHAT_REF)


def test_a_refused_model_leaves_the_configured_model_served(
    engine_fleet: _Fleet, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    provider, _swaps = engine_fleet
    _install_too_big(monkeypatch, tmp_path)
    _Settings(provider, monkeypatch, tmp_path)
    during: list[str] = []
    planned = _plans(
        monkeypatch, {_TOO_BIG_REF: lambda: during.append(str(published_config().chat_model))}
    )

    with pytest.raises(ProviderError, match="does not fit") as excinfo:
        provider.chat(_QUESTION, model=_TOO_BIG_REF)

    assert excinfo.value.kind is ProviderErrorKind.BAD_REQUEST
    assert f"The chat model stays '{_CHAT_REF}'" in str(excinfo.value)
    assert during == [_CHAT_REF]
    assert planned.refused == [_TOO_BIG_REF]
    assert _settled(provider) == ([_CHAT_REF], _CHAT_REF)
    assert provider.chat(_QUESTION).text == "the answer"


def test_a_model_that_fails_to_load_leaves_the_configured_model_served(
    engine_fleet: _Fleet, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    provider, _swaps = engine_fleet
    _Settings(provider, monkeypatch, tmp_path)
    _fail_the_load_of(monkeypatch, provider, _OTHER_CHAT_REF)

    with pytest.raises(ProviderError, match="unknown model architecture") as excinfo:
        provider.chat(_QUESTION, model=_OTHER_CHAT_REF)

    assert excinfo.value.kind is ProviderErrorKind.BAD_REQUEST
    assert _settled(provider) == ([_CHAT_REF], _CHAT_REF)
    assert provider.chat(_QUESTION).text == "the answer"


def test_a_switch_whose_wait_ends_before_the_load_leaves_the_configured_model(
    engine_fleet: _Fleet, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The asker stops waiting while the fleet work still starts the trial's server."""
    provider, _swaps = engine_fleet
    _Settings(provider, monkeypatch, tmp_path)
    go_on = threading.Event()
    _plans(monkeypatch, {_OTHER_CHAT_REF: lambda: go_on.wait(_JOIN_S)})
    monkeypatch.setattr(prov_mod, "_FLEET_WAIT_S", 0.2)

    try:
        with pytest.raises(ProviderError, match="could not start") as excinfo:
            provider.chat(_QUESTION, model=_OTHER_CHAT_REF)
        assert _REPLACED not in str(excinfo.value)
        assert str(published_config().chat_model) == _CHAT_REF
    finally:
        go_on.set()

    assert _settled(provider) == ([_CHAT_REF], _CHAT_REF)
    assert provider.chat(_QUESTION).text == "the answer"


def test_a_chat_model_write_ends_a_running_trial() -> None:
    provider = FleetProvider()
    provider._chat_trial = _ChatTrial(_OTHER_CHAT_REF)
    provider.reload_role(WorkerRole.CHAT)
    assert provider._chat_trial is None
    assert provider._chat_writes == 1


def test_a_write_for_another_role_keeps_a_running_trial() -> None:
    provider = FleetProvider()
    trial = _ChatTrial(_OTHER_CHAT_REF)
    provider._chat_trial = trial
    provider.reload_role(WorkerRole.EMBED)
    provider.replan_fleet()
    assert provider._chat_trial is trial
    assert provider._chat_writes == 0


def test_a_later_trial_of_the_same_model_is_another_trial() -> None:
    assert _ChatTrial(_OTHER_CHAT_REF) != _ChatTrial(_OTHER_CHAT_REF)


@pytest.mark.parametrize("keys", [{"chat_model"}, {"chat_model", "chunk_size"}])
def test_every_settings_surface_that_changes_the_chat_model_ends_a_trial(
    monkeypatch: pytest.MonkeyPatch, keys: set[str]
) -> None:
    """A settings update, a restore and the config.toml follow share this reload path."""
    provider = FleetProvider()
    provider._chat_trial = _ChatTrial(_OTHER_CHAT_REF)
    services = MagicMock()
    services.reload_role.side_effect = provider.reload_role
    monkeypatch.setattr("lilbee.app.services.peek_services", lambda: services)
    _reload_changed_roles(keys)
    assert provider._chat_trial is None
    assert provider._chat_writes == 1


def test_an_adopt_that_is_no_longer_wanted_publishes_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(cfg, "chat_model", _CHAT_REF)
    before = published_config()
    assert adopt_chat_model(_OTHER_CHAT_REF, lambda: False) is False
    assert published_config() is before


def test_an_adopt_names_the_model_for_this_run_and_not_in_the_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(cfg, "data_root", tmp_path)
    monkeypatch.setattr(cfg, "chat_model", _CHAT_REF)
    assert adopt_chat_model(_OTHER_CHAT_REF, lambda: True) is True
    assert str(published_config().chat_model) == _OTHER_CHAT_REF
    assert "chat_model" not in persistent_settings.load(tmp_path)


def test_an_adopt_asks_and_writes_inside_one_hold_of_the_settings_lock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(cfg, "chat_model", _CHAT_REF)
    held: list[bool] = []

    def still_wanted() -> bool:
        held.append(settings_mod._settings_write_lock.locked())
        return True

    adopt_chat_model(_OTHER_CHAT_REF, still_wanted)
    assert held == [True]
    assert not settings_mod._settings_write_lock.locked()


def test_a_provider_with_no_settings_layer_names_the_model_on_its_own_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(cfg, "chat_model", _CHAT_REF)
    adopt = FleetProvider()._adopt_chat_model
    assert adopt(_OTHER_CHAT_REF, lambda: False) is False
    assert str(cfg.chat_model) == _CHAT_REF
    assert adopt(_OTHER_CHAT_REF, lambda: True) is True
    assert str(cfg.chat_model) == _OTHER_CHAT_REF


def test_the_factory_hands_the_adopt_to_the_local_engine() -> None:
    def adopt(_ref: str, _still_wanted: Callable[[], bool]) -> bool:
        return True

    config = cfg.model_copy(update={"llm_provider": LlmProvider.AUTO})
    provider = create_provider(config, adopt_chat_model=adopt)
    assert isinstance(provider, RoutingProvider)
    local = provider._get_local()
    assert isinstance(local, FleetProvider)
    assert local._adopt_chat_model is adopt


def test_the_services_of_the_process_hand_the_settings_adopt_to_the_engine(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert _one_off_provider_kwargs(monkeypatch)["adopt_chat_model"] is adopt_chat_model


def test_a_switch_that_a_write_replaced_reports_no_failed_start(
    engine_fleet: _Fleet,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A replaced trial has no plan of its own to wait for, so its end fails on nothing."""
    provider, _swaps = engine_fleet
    _install(monkeypatch, tmp_path, _WRITTEN_REF)
    settings = _Settings(provider, monkeypatch, tmp_path)
    _plans(monkeypatch, {_OTHER_CHAT_REF: lambda: settings.write(_WRITTEN_REF)})

    with caplog.at_level(logging.WARNING, logger=prov_mod.log.name):
        with pytest.raises(ProviderError, match=_REPLACED):
            provider.chat(_QUESTION, model=_OTHER_CHAT_REF)
        served = _settled(provider)

    assert settings.errors == []
    assert served == ([_WRITTEN_REF], _WRITTEN_REF)
    warned = [r.getMessage() for r in caplog.records if r.name == prov_mod.log.name]
    assert warned == []

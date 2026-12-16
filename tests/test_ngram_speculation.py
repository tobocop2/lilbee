"""The n-gram speculation setting reaches the chat launch of llama.cpp-family engines only."""

from __future__ import annotations

import itertools
from pathlib import Path

import pytest

from lilbee.app.settings_map import SETTINGS_MAP
from lilbee.app.status import StatusConfig
from lilbee.core.config import Config, cfg
from lilbee.core.config.keys import LOAD_AFFECTING_KEYS
from lilbee.providers.fleet import planning as planning_mod
from lilbee.providers.fleet.adapters import NO_SPEC_VALUES, SpecType
from lilbee.providers.fleet.devices import FleetDevice
from lilbee.providers.fleet.engines import LLAMA, LaunchRequest
from lilbee.providers.fleet.engines.base import RoleTarget
from lilbee.providers.fleet.engines.ik_llama import IK_LLAMA
from lilbee.providers.fleet.engines.lemonade import LEMONADE
from lilbee.providers.fleet.engines.mistral import MISTRAL
from lilbee.providers.fleet.engines.mlx import MLX
from lilbee.providers.fleet.engines.openvino import OPENVINO
from lilbee.providers.fleet.engines.ovms import OVMS
from lilbee.providers.fleet.engines.tei import TEI
from lilbee.providers.fleet.placement import InstancePlan
from lilbee.providers.reload_keys import ENGINE_TUNING_KEYS, FLEET_RELOAD_KEYS
from lilbee.providers.roles import WorkerRole
from lilbee.server.models import StatusConfigInfo
from tests._engine_launch_argv import list_intel_graphics
from tests._fleet_engines import CardEngine, Role

SETTING = "ngram_speculation"
FLAG = "--spec-type"
VALUE = "ngram-simple"
_GB = 1024**3
_ROLES = [WorkerRole.CHAT, WorkerRole.EMBED, WorkerRole.RERANK, WorkerRole.VISION]
_LLAMA_FAMILY = [LLAMA, IK_LLAMA, OPENVINO]
_OTHER_ENGINES = [MLX, MISTRAL, TEI, OVMS, LEMONADE]


def _without_pair(argv: list[str]) -> list[str]:
    """*argv* without ``--spec-type <value>``."""
    at = argv.index(FLAG)
    return argv[:at] + argv[at + 2 :]


def _planned_argv(
    tmp_path: Path, monkeypatch, role: WorkerRole, backend: str, engine=LLAMA
) -> list[str]:
    model = tmp_path / "m.gguf"
    model.write_bytes(b"x" * 2048)
    monkeypatch.setattr("lilbee.providers.engine_params.resolve_model_path", lambda _r: model)
    monkeypatch.setattr("lilbee.providers.fleet.engines.llama.read_gguf_metadata", lambda _p: {})
    monkeypatch.setattr(planning_mod, "vision_mmproj", lambda _r: Path("/m/mmproj.gguf"))
    monkeypatch.setattr(planning_mod, "_role_ctx", lambda _r, _p, _m, *_a, engine: 4096)
    monkeypatch.setattr(planning_mod, "_aux_role_ctx", lambda _r, _p, _m: 4096)
    monkeypatch.setattr(
        "lilbee.providers.fleet.engines.llama.resolve_llama_server",
        lambda: Path("/bin/llama-server"),
    )
    device = FleetDevice(backend, 0, "gpu", 24 * _GB, 23 * _GB)
    plan = InstancePlan(role=role, devices=(0,))
    return planning_mod._launch_for(plan, "ref", {0: device}, engine=engine).argv


def _request(**extra) -> LaunchRequest:
    return LaunchRequest(
        binary=Path("/bin/llama-server"),
        model_path=Path("/m/x.gguf"),
        devices=(0,),
        n_gpu_layers=99,
        slots=1,
        ctx_per_slot=4096,
        flash_attn="on",
        cache_type="q8_0",
        target=RoleTarget.CPU,
        **extra,
    )


@pytest.mark.parametrize(
    ("role", "backend", "flash"),
    list(itertools.product(_ROLES, ["CUDA", "Vulkan", "Metal"], [None, False])),
    ids=str,
)
def test_the_planned_launch_drafts_for_chat_only(tmp_path, monkeypatch, role, backend, flash):
    monkeypatch.setattr(cfg, "flash_attention", flash)
    off = _planned_argv(tmp_path, monkeypatch, role, backend)
    assert FLAG not in off
    monkeypatch.setattr(cfg, SETTING, True)
    on = _planned_argv(tmp_path, monkeypatch, role, backend)
    if role is WorkerRole.CHAT:
        assert on.count(FLAG) == 1
        assert on[on.index(FLAG) + 1] == VALUE
        assert _without_pair(on) == off
    else:
        assert on == off


def test_the_planner_gives_a_chat_engine_without_drafting_no_flag(tmp_path, monkeypatch):
    monkeypatch.setattr(type(LLAMA), "spec_values", NO_SPEC_VALUES)
    monkeypatch.setattr(cfg, SETTING, True)
    argv = _planned_argv(tmp_path, monkeypatch, WorkerRole.CHAT, "CUDA")
    assert FLAG not in argv
    assert VALUE not in argv


@pytest.mark.parametrize("engine", _LLAMA_FAMILY, ids=lambda e: e.name.value)
def test_a_llama_family_engine_adds_the_pair_and_nothing_else(engine, monkeypatch):
    list_intel_graphics(monkeypatch)
    spec = engine.role_spec(WorkerRole.CHAT, None, None)
    off = engine.launch_argv(spec, _request())
    on = engine.launch_argv(spec, _request(speculation=SpecType.NGRAM_SIMPLE))
    assert FLAG not in off
    assert engine.spec_values[SpecType.NGRAM_SIMPLE] == VALUE
    assert on.count(FLAG) == 1
    assert on[on.index(FLAG) + 1] == VALUE
    assert _without_pair(on) == off


@pytest.mark.parametrize("engine", _OTHER_ENGINES, ids=lambda e: e.name.value)
def test_an_engine_without_drafting_keeps_the_capability_off(engine):
    assert not engine.spec_values


@pytest.mark.parametrize("listed", [True, False], ids=["help-lists-flag", "help-lacks-flag"])
def test_a_build_whose_help_lacks_the_flag_drops_it_with_its_value(monkeypatch, listed):
    help_text = "options:\n  --flash-attn, -fa FLAG   flash attention\n"
    if listed:
        help_text += f"  {FLAG} none,{VALUE}   speculative decoding type\n"
    monkeypatch.setattr("lilbee.providers.fleet.adapters.engine_help", lambda _b: help_text)
    spec = LLAMA.role_spec(WorkerRole.CHAT, None, None)
    on = LLAMA.launch_argv(spec, _request(speculation=SpecType.NGRAM_SIMPLE))
    assert (FLAG in on) is listed
    assert (VALUE in on) is listed


def _plain_engine(tmp_path: Path) -> CardEngine:
    """A chat engine whose adapter has no n-gram drafting."""
    return CardEngine("plain", tmp_path / "plain-server", (Role(WorkerRole.CHAT, 1),), [])


def _chat_choice(role: WorkerRole, engine) -> SpecType | None:
    return planning_mod._chat_speculation(role, Path("/m/x.gguf"), engine, slots=1)


def _settings(role: WorkerRole, engine=LLAMA) -> str:
    return planning_mod.launch_settings(role, None, None, Path("/m/x.gguf"), engine=engine)


def test_the_launch_settings_of_chat_carry_the_setting_when_on(monkeypatch):
    off = {role: _settings(role) for role in _ROLES}
    assert all("speculation" not in text for text in off.values())
    monkeypatch.setattr(cfg, SETTING, True)
    assert f"speculation={VALUE}" in _settings(WorkerRole.CHAT)
    for role in _ROLES[1:]:
        assert _settings(role) == off[role]


def test_the_launch_settings_ignore_the_setting_on_an_engine_without_drafting(
    monkeypatch, tmp_path
):
    engine = _plain_engine(tmp_path)
    before = _settings(WorkerRole.CHAT, engine)
    monkeypatch.setattr(cfg, SETTING, True)
    assert _settings(WorkerRole.CHAT, engine) == before


def test_a_chat_engine_without_drafting_logs_one_line_per_plan(monkeypatch, caplog, tmp_path):
    engine = _plain_engine(tmp_path)
    monkeypatch.setattr(cfg, SETTING, True)
    with caplog.at_level("WARNING"), planning_mod._one_warning_per_plan():
        assert _chat_choice(WorkerRole.CHAT, engine) is None
        assert _chat_choice(WorkerRole.CHAT, engine) is None
    lines = [r.getMessage() for r in caplog.records if "no n-gram speculation" in r.getMessage()]
    assert lines == [
        "ngram_speculation is on, and engine plain has no n-gram speculation, so it is not used."
    ]


def test_the_off_setting_logs_nothing_and_a_role_other_than_chat_is_left_alone(
    monkeypatch, caplog, tmp_path
):
    engine = _plain_engine(tmp_path)
    with caplog.at_level("WARNING"):
        assert _chat_choice(WorkerRole.CHAT, engine) is None
        monkeypatch.setattr(cfg, SETTING, True)
        assert _chat_choice(WorkerRole.EMBED, engine) is None
    assert not [r for r in caplog.records if "n-gram" in r.getMessage()]


def test_the_setting_is_a_global_bool_off_by_default():
    field = Config.model_fields[SETTING]
    assert field.annotation is bool
    assert field.get_default() is False
    assert Config(ngram_speculation=True).ngram_speculation is True
    definition = SETTINGS_MAP[SETTING]
    assert definition.type is bool
    assert definition.nullable is False


@pytest.mark.parametrize("value", [True, False])
def test_the_status_carries_the_value_of_the_setting(monkeypatch, value):
    from unittest.mock import patch

    from lilbee.app.services import set_services
    from lilbee.app.status import gather_status
    from tests.conftest import make_mock_services

    services = make_mock_services()
    services.store.get_meta.return_value = None
    monkeypatch.setattr(cfg, SETTING, value)
    set_services(services)
    try:
        with patch("lilbee.app.status.held_out_sources", return_value=([], 0)):
            status = gather_status()
    finally:
        set_services(None)
    assert status.config.ngram_speculation is value


def test_every_entry_point_lists_the_setting():
    assert SETTING in LOAD_AFFECTING_KEYS
    assert SETTING in FLEET_RELOAD_KEYS
    assert SETTING in ENGINE_TUNING_KEYS
    assert SETTING in StatusConfig.model_fields
    assert SETTING in StatusConfigInfo.model_fields

"""MTP drafting turns on for a chat file that carries MTP layers, and for no other launch."""

from __future__ import annotations

import itertools
from pathlib import Path

import pytest

from lilbee.app.settings_map import SETTINGS_MAP
from lilbee.app.status import StatusConfig
from lilbee.core.config import Config, cfg
from lilbee.core.config.keys import LOAD_AFFECTING_KEYS
from lilbee.providers import gguf_meta
from lilbee.providers.fleet import model_memory as model_memory_mod
from lilbee.providers.fleet import planning as planning_mod
from lilbee.providers.fleet.adapters import NO_SPEC_VALUES, SpecType
from lilbee.providers.fleet.contract import contract_matches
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
from lilbee.providers.fleet.launch import InstanceLaunch
from lilbee.providers.fleet.memory_types import MemoryEstimate, MemoryKind, MemoryRequest
from lilbee.providers.fleet.placement import InstancePlan
from lilbee.providers.fleet.swap_manager import SwapState
from lilbee.providers.fleet.vram import GgufVramEstimate
from lilbee.providers.reload_keys import ENGINE_TUNING_KEYS, FLEET_RELOAD_KEYS
from lilbee.providers.roles import WorkerRole
from lilbee.server.models import StatusConfigInfo
from tests._engine_launch_argv import list_intel_graphics
from tests._fleet_engines import CardEngine, Role

SETTING = "mtp_speculation"
KEY = "nextn_predict_layers"
FLAG = "--spec-type"
MTP_VALUE = "draft-mtp"
NGRAM_VALUE = "ngram-simple"
_GB = 1024**3
_MIB = 1024**2
_ROLES = [WorkerRole.CHAT, WorkerRole.EMBED, WorkerRole.RERANK, WorkerRole.VISION]
_ARGV_ENGINES = [MLX, MISTRAL, TEI, OVMS]
_OTHER_ENGINES = [*_ARGV_ENGINES, LEMONADE]
_MODEL = Path("/m/x.gguf")
IK_LLAMA_LOGGER = "lilbee.providers.fleet.engines.ik_llama"


def _pair(argv: list[str]) -> list[str]:
    return [argv[i + 1] for i, item in enumerate(argv) if item == FLAG]


def _without_pair(argv: list[str]) -> list[str]:
    out: list[str] = []
    skip = 0
    for item in argv:
        if skip:
            skip -= 1
        elif item == FLAG:
            skip = 1
        else:
            out.append(item)
    return out


def _expected(role: WorkerRole, layers: str | None, mtp: bool, ngram: bool) -> str | None:
    """The one value the rule picks, written out by hand from the rule and not from the planner."""
    if role is not WorkerRole.CHAT:
        return None
    if int(layers or 0) > 0 and mtp:
        return MTP_VALUE
    return NGRAM_VALUE if ngram else None


def _planned_argv(tmp_path: Path, monkeypatch, role: WorkerRole, layers: str | None) -> list[str]:
    model = tmp_path / "m.gguf"
    model.write_bytes(b"x" * 2048)
    meta = {} if layers is None else {KEY: layers}
    monkeypatch.setattr("lilbee.providers.engine_params.resolve_model_path", lambda _r: model)
    monkeypatch.setattr(
        "lilbee.providers.fleet.engines.llama.read_gguf_metadata", lambda _p: dict(meta)
    )
    monkeypatch.setattr(planning_mod, "vision_mmproj", lambda _r: Path("/m/mmproj.gguf"))
    monkeypatch.setattr(planning_mod, "_role_ctx", lambda _r, _p, _m, *_a, engine: 4096)
    monkeypatch.setattr(planning_mod, "_aux_role_ctx", lambda _r, _p, _m: 4096)
    monkeypatch.setattr(
        "lilbee.providers.fleet.engines.llama.resolve_llama_server",
        lambda: Path("/bin/llama-server"),
    )
    device = FleetDevice("CUDA", 0, "gpu", 24 * _GB, 23 * _GB)
    plan = InstancePlan(role=role, devices=(0,))
    return planning_mod._launch_for(plan, "ref", {0: device}, engine=LLAMA).argv


def _request(**extra) -> LaunchRequest:
    fields: dict = {
        "binary": Path("/bin/llama-server"),
        "model_path": _MODEL,
        "devices": (0,),
        "n_gpu_layers": 99,
        "slots": 1,
        "ctx_per_slot": 4096,
        "flash_attn": "on",
        "cache_type": "q8_0",
        "target": RoleTarget.CPU,
    }
    return LaunchRequest(**{**fields, **extra})


class TestTheReader:
    @pytest.mark.parametrize("arch", ["qwen35", "qwen35moe", "glm4moe", "llama"])
    @pytest.mark.parametrize("count", [None, "0", "1", "2"])
    def test_the_layer_count_of_any_architecture_is_read_from_its_own_prefix(
        self, monkeypatch, arch, count
    ) -> None:
        kv = {
            gguf_meta.GGUF_ARCH_KEY: gguf_meta._Scalar(arch, True),
            f"{arch}.block_count": gguf_meta._Scalar("33", False),
            "other.nextn_predict_layers": gguf_meta._Scalar("9", False),
        }
        if count is not None:
            kv[f"{arch}.{KEY}"] = gguf_meta._Scalar(count, False)
        monkeypatch.setattr(gguf_meta, "_kv_via_parser", lambda *_: kv)
        meta = gguf_meta._read_gguf_metadata_uncached(Path("m.gguf"))
        assert isinstance(meta, dict)
        assert meta.get(KEY) == count
        assert meta["block_count"] == "33"

    @pytest.mark.parametrize(
        ("meta", "layers"),
        [
            (None, 0),
            ({}, 0),
            ({KEY: ""}, 0),
            ({KEY: "0"}, 0),
            ({KEY: "1"}, 1),
            ({KEY: "3"}, 3),
            ({KEY: "-1"}, 0),
            ({KEY: "many"}, 0),
            ({KEY: "1.5"}, 0),
        ],
    )
    def test_the_count_is_zero_unless_the_header_holds_a_whole_number(self, meta, layers) -> None:
        assert planning_mod.mtp_layer_count(meta) == layers


class TestTheSetting:
    def test_it_is_a_global_bool_on_by_default(self) -> None:
        field = Config.model_fields[SETTING]
        assert field.annotation is bool
        assert field.get_default() is True
        assert Config(mtp_speculation=False).mtp_speculation is False
        definition = SETTINGS_MAP[SETTING]
        assert definition.type is bool
        assert definition.nullable is False

    def test_every_entry_point_lists_it(self) -> None:
        assert SETTING in LOAD_AFFECTING_KEYS
        assert SETTING in FLEET_RELOAD_KEYS
        assert SETTING in ENGINE_TUNING_KEYS
        assert SETTING in StatusConfig.model_fields
        assert SETTING in StatusConfigInfo.model_fields

    @pytest.mark.parametrize("value", [True, False])
    def test_the_status_carries_its_value(self, monkeypatch, value) -> None:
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
        assert status.config.mtp_speculation is value


@pytest.mark.parametrize(
    ("role", "layers", "mtp", "ngram"),
    list(
        itertools.product(_ROLES, [None, "0", "1"], [True, False], [False, True]),
    ),
    ids=str,
)
def test_the_planned_launch_sends_the_one_type_the_rule_picks(
    tmp_path, monkeypatch, role, layers, mtp, ngram
) -> None:
    ref = _planned_argv(tmp_path, monkeypatch, role, None)
    assert FLAG not in ref
    monkeypatch.setattr(cfg, SETTING, mtp)
    monkeypatch.setattr(cfg, "ngram_speculation", ngram)
    on = _planned_argv(tmp_path, monkeypatch, role, layers)
    want = _expected(role, layers, mtp, ngram)
    assert _pair(on) == ([want] if want else [])
    assert _without_pair(on) == _without_pair(ref)


def test_a_default_config_drafts_with_the_layers_of_the_file(tmp_path, monkeypatch) -> None:
    argv = _planned_argv(tmp_path, monkeypatch, WorkerRole.CHAT, "1")
    assert _pair(argv) == [MTP_VALUE]


def _ik_lines(caplog) -> list[str]:
    """What the ik_llama.cpp adapter logged; the help gate's own lines are not its."""
    return [r.getMessage() for r in caplog.records if r.name == IK_LLAMA_LOGGER]


class TestTheEngines:
    @pytest.mark.parametrize(
        ("engine", "token"),
        [(LLAMA, MTP_VALUE), (OPENVINO, MTP_VALUE), (IK_LLAMA, "mtp:n_max=3")],
        ids=["llama", "openvino", "ik_llama"],
    )
    def test_each_llama_family_engine_names_the_type_in_its_own_words(
        self, engine, token, monkeypatch
    ) -> None:
        list_intel_graphics(monkeypatch)
        spec = engine.role_spec(WorkerRole.CHAT, None, None)
        off = engine.launch_argv(spec, _request())
        on = engine.launch_argv(spec, _request(speculation=SpecType.DRAFT_MTP))
        assert _pair(on) == [token]
        assert _without_pair(on) == off
        ngram = engine.launch_argv(spec, _request(speculation=SpecType.NGRAM_SIMPLE))
        assert _pair(ngram) == [NGRAM_VALUE]

    def test_ik_llama_keeps_the_type_with_one_slot_and_logs_nothing(self, caplog) -> None:
        spec = IK_LLAMA.role_spec(WorkerRole.CHAT, None, None)
        with caplog.at_level("WARNING"):
            on = IK_LLAMA.launch_argv(spec, _request(speculation=SpecType.DRAFT_MTP))
        assert _pair(on) == ["mtp:n_max=3"]
        assert not _ik_lines(caplog)

    @pytest.mark.parametrize("engine", _OTHER_ENGINES, ids=lambda e: e.name.value)
    def test_an_engine_that_drafts_no_tokens_lists_no_type(self, engine) -> None:
        assert not engine.spec_values

    @pytest.mark.parametrize("engine", _ARGV_ENGINES, ids=lambda e: e.name.value)
    def test_an_engine_that_drafts_no_tokens_sends_no_type(self, engine) -> None:
        role = WorkerRole.CHAT if WorkerRole.CHAT in engine.served_roles else WorkerRole.EMBED
        spec = engine.role_spec(role, None, None)
        off = engine.launch_argv(spec, _request())
        assert engine.launch_argv(spec, _request(speculation=SpecType.DRAFT_MTP)) == off

    def test_a_request_with_no_speculation_sends_no_pair(self) -> None:
        spec = LLAMA.role_spec(WorkerRole.CHAT, None, None)
        assert FLAG not in LLAMA.launch_argv(spec, _request())


_HEAD = "options:\n  --flash-attn, -fa FLAG   flash attention\n"
_IK_BLOCK = (
    "  --spec-type SPEC[:k=v,...]      canonical speculative stage entry.\n"
    "                                  types: none, draft, {types}\n"
    "                                  each type takes its own parameters\n"
    "  --other FLAG    another option\n"
)


class TestTheHelpGate:
    @pytest.mark.parametrize(
        ("help_text", "keeps"),
        [
            (_HEAD, False),
            (_HEAD + f"  {FLAG} none,draft-simple,ngram-simple   type\n", False),
            (_HEAD + f"  {FLAG} none,draft-simple,draft-mtp,ngram-simple   type\n", True),
            (_HEAD + f"  {FLAG} TYPE   what\n                    types: none, draft-mtp\n", True),
            (_HEAD + f"  {FLAG} TYPE   what\n  --other X   types: none, draft-mtp\n", False),
            (_HEAD + f"  --other X   types: none, draft-mtp\n  {FLAG} TYPE   what\n", False),
            (_HEAD + f"  {FLAG} none,nodraft-mtp   what\n", False),
            (_HEAD + f"  {FLAG} none,draft-mtps   what\n", False),
            (_HEAD + f"  {FLAG} none   what\n                    types: none, draft-mtp\n", True),
            (
                _HEAD + f"  {FLAG} none   what\n  --other X   what\n      types: none, draft-mtp\n",
                False,
            ),
        ],
        ids=[
            "no-flag",
            "type-missing",
            "type-listed",
            "type-on-next-line",
            "type-of-next-option",
            "type-of-previous-option",
            "type-ends-a-longer-word",
            "type-starts-a-longer-word",
            "type-repeated-on-a-later-line",
            "type-on-a-wrapped-line-of-the-next-option",
        ],
    )
    def test_the_pair_stays_only_when_the_help_names_the_type(
        self, monkeypatch, help_text, keeps
    ) -> None:
        monkeypatch.setattr("lilbee.providers.fleet.adapters.engine_help", lambda _b: help_text)
        spec = LLAMA.role_spec(WorkerRole.CHAT, None, None)
        on = LLAMA.launch_argv(spec, _request(speculation=SpecType.DRAFT_MTP))
        assert (FLAG in on) is keeps
        assert (MTP_VALUE in on) is keeps

    @pytest.mark.parametrize(
        ("types", "keeps"),
        [("mtp, ngram-simple", True), ("draft-mtp, ngram-simple", False), ("ngram-simple", False)],
        ids=["mtp-listed", "only-draft-mtp-listed", "mtp-missing"],
    )
    def test_a_value_with_parameters_is_checked_by_its_type_name(
        self, monkeypatch, types, keeps
    ) -> None:
        help_text = _HEAD + _IK_BLOCK.format(types=types)
        monkeypatch.setattr("lilbee.providers.fleet.adapters.engine_help", lambda _b: help_text)
        spec = IK_LLAMA.role_spec(WorkerRole.CHAT, None, None)
        on = IK_LLAMA.launch_argv(spec, _request(speculation=SpecType.DRAFT_MTP))
        assert (FLAG in on) is keeps
        assert ("mtp:n_max=3" in on) is keeps


@pytest.fixture
def settings(monkeypatch):
    """The launch settings text of a role, for a file with *layers* MTP layers (None: no key)."""

    def text(role: WorkerRole, layers: str | None, engine=LLAMA) -> str:
        _file_layers(monkeypatch, engine, layers)
        return planning_mod.launch_settings(role, None, None, _MODEL, engine=engine)

    return text


class TestWhatPeersCompare:
    def test_the_settings_of_chat_name_the_type_and_other_roles_do_not(self, settings) -> None:
        plain = {role: settings(role, None) for role in _ROLES}
        assert all("speculation" not in text for text in plain.values())
        assert f"speculation={MTP_VALUE}" in settings(WorkerRole.CHAT, "1")
        for role in _ROLES[1:]:
            assert settings(role, "1") == plain[role]

    def test_a_file_with_no_layers_has_the_settings_of_no_file_info(self, settings) -> None:
        assert settings(WorkerRole.CHAT, "0") == settings(WorkerRole.CHAT, None)

    def test_the_off_setting_has_the_settings_of_a_file_with_no_layers(
        self, monkeypatch, settings
    ) -> None:
        monkeypatch.setattr(cfg, SETTING, False)
        assert settings(WorkerRole.CHAT, "1") == settings(WorkerRole.CHAT, None)

    def test_the_type_that_wins_is_the_one_in_the_text(self, monkeypatch, settings) -> None:
        monkeypatch.setattr(cfg, "ngram_speculation", True)
        assert f"speculation={MTP_VALUE}" in settings(WorkerRole.CHAT, "1")
        assert f"speculation={NGRAM_VALUE}" in settings(WorkerRole.CHAT, None)
        monkeypatch.setattr(cfg, SETTING, False)
        assert f"speculation={NGRAM_VALUE}" in settings(WorkerRole.CHAT, "1")

    def test_an_engine_that_lists_no_type_has_the_plain_text(
        self, monkeypatch, tmp_path, settings
    ) -> None:
        engine = CardEngine("plain", tmp_path / "plain-server", (Role(WorkerRole.CHAT, 1),), [])
        before = settings(WorkerRole.CHAT, "1", engine)
        monkeypatch.setattr(cfg, "ngram_speculation", True)
        assert settings(WorkerRole.CHAT, "1", engine) == before
        assert "speculation" not in before


def _file_layers(monkeypatch, engine, layers: str | None) -> None:
    """Give every adapter of *engine*'s class a file with *layers* MTP layers (None: no key)."""
    meta = {} if layers is None else {KEY: layers}
    monkeypatch.setattr(type(engine), "model_meta", lambda _self, _p: dict(meta))


class TestTheChoice:
    def test_an_engine_without_mtp_falls_back_to_the_ngram_type(self, monkeypatch) -> None:
        monkeypatch.setattr(type(LLAMA), "spec_values", {SpecType.NGRAM_SIMPLE: NGRAM_VALUE})
        monkeypatch.setattr(cfg, "ngram_speculation", True)
        _file_layers(monkeypatch, LLAMA, "1")
        chosen = planning_mod._chosen_speculation(WorkerRole.CHAT, _MODEL, LLAMA)
        assert chosen is SpecType.NGRAM_SIMPLE

    def test_an_engine_that_lists_no_type_never_reads_the_file(self, monkeypatch, tmp_path) -> None:
        engine = CardEngine("plain", tmp_path / "plain-server", (Role(WorkerRole.CHAT, 1),), [])
        reads: list[Path] = []
        monkeypatch.setattr(engine, "model_meta", lambda path: reads.append(path))
        assert planning_mod._chosen_speculation(WorkerRole.CHAT, _MODEL, engine) is None
        assert planning_mod._role_mtp_layers(WorkerRole.CHAT, _MODEL, engine=engine, slots=1) == 0
        assert reads == []

    def test_both_settings_on_logs_that_ngram_was_set_aside_once_per_plan(
        self, monkeypatch, caplog
    ) -> None:
        monkeypatch.setattr(cfg, "ngram_speculation", True)
        _file_layers(monkeypatch, LLAMA, "1")
        with caplog.at_level("WARNING"), planning_mod._one_warning_per_plan():
            first = planning_mod._chat_speculation(WorkerRole.CHAT, _MODEL, LLAMA, slots=1)
            second = planning_mod._chat_speculation(WorkerRole.CHAT, _MODEL, LLAMA, slots=1)
        assert first is second is SpecType.DRAFT_MTP
        assert [r.getMessage() for r in caplog.records] == [
            "ngram_speculation is on, and chat model x.gguf carries MTP layers, "
            "so MTP drafting is used instead."
        ]

    @pytest.mark.parametrize(
        ("layers", "ngram"), [("1", False), (None, True), (None, False)], ids=str
    )
    def test_no_other_case_logs_a_line(self, monkeypatch, caplog, layers, ngram) -> None:
        monkeypatch.setattr(cfg, "ngram_speculation", ngram)
        _file_layers(monkeypatch, LLAMA, layers)
        with caplog.at_level("WARNING"):
            planning_mod._chat_speculation(WorkerRole.CHAT, _MODEL, LLAMA, slots=1)
        assert not caplog.records

    def test_an_engine_that_lists_no_type_logs_the_ngram_line_and_not_the_mtp_one(
        self, monkeypatch, caplog, tmp_path
    ) -> None:
        engine = CardEngine("plain", tmp_path / "plain-server", (Role(WorkerRole.CHAT, 1),), [])
        monkeypatch.setattr(cfg, "ngram_speculation", True)
        _file_layers(monkeypatch, engine, "1")
        with caplog.at_level("WARNING"):
            chosen = planning_mod._chat_speculation(WorkerRole.CHAT, _MODEL, engine, slots=1)
        assert chosen is None
        assert [r.getMessage() for r in caplog.records] == [
            "ngram_speculation is on, and engine plain has no n-gram speculation, "
            "so it is not used."
        ]

    def test_a_default_on_setting_that_an_engine_cannot_honour_logs_nothing(
        self, monkeypatch, caplog, tmp_path
    ) -> None:
        engine = CardEngine("plain", tmp_path / "plain-server", (Role(WorkerRole.CHAT, 1),), [])
        _file_layers(monkeypatch, engine, "1")
        with caplog.at_level("WARNING"):
            assert planning_mod._chat_speculation(WorkerRole.CHAT, _MODEL, engine, slots=1) is None
        assert not caplog.records


class TestTheMemoryCharge:
    @pytest.mark.parametrize(
        ("layers", "ctx", "slots", "weights", "charge"),
        [
            (1, 4096, 1, 0, 300 * _MIB + 1 * 6144 * 4096),
            (1, 8192, 2, 0, 300 * _MIB + 6144 * 8192 * 2 + 150 * _MIB),
            (2, 4096, 4, 0, 300 * _MIB + 2 * 6144 * 4096 * 4 + 150 * _MIB * 3),
            (1, 4096, 1, 20 * _MIB, 300 * _MIB + _MIB + 6144 * 4096),
        ],
    )
    def test_the_charge_is_fixed_part_weights_share_cache_and_slots(
        self, tmp_path, layers, ctx, slots, weights, charge
    ) -> None:
        model = tmp_path / "m.gguf"
        model.write_bytes(b"\0" * weights)
        request = MemoryRequest(
            model_path=model,
            ctx=ctx,
            slots=slots,
            gpu_layers=-1,
            flash_attn=True,
            kv_cache_type=cfg.kv_cache_type,
            mtp_layers=layers,
        )
        assert model_memory_mod.mtp_draft_context_bytes(request) == charge

    def test_a_request_without_layers_is_charged_nothing(self, tmp_path) -> None:
        model = tmp_path / "m.gguf"
        model.write_bytes(b"\0" * 1024)
        request = MemoryRequest(
            model_path=model,
            ctx=4096,
            slots=2,
            gpu_layers=-1,
            flash_attn=True,
            kv_cache_type=cfg.kv_cache_type,
        )
        assert model_memory_mod.mtp_draft_context_bytes(request) == 0

    @pytest.mark.parametrize("per_device", [(), (1000, 500)], ids=["one-figure", "two-cards"])
    def test_the_estimate_of_a_chat_with_layers_gains_the_charge_on_the_first_card(
        self, monkeypatch, tmp_path, per_device
    ) -> None:
        model = tmp_path / "m.gguf"
        model.write_bytes(b"\0" * (20 * _MIB))
        parsed = GgufVramEstimate(
            vram_bytes=1500,
            ram_bytes=70,
            unified_bytes=900,
            per_device_vram=per_device,
            per_device_unified=per_device,
        )
        monkeypatch.setattr(model_memory_mod, "gguf_is_incomplete", lambda _p: False)
        monkeypatch.setattr(
            model_memory_mod, "estimate_instance_footprint", lambda *_a, **_k: parsed
        )

        def estimate(layers: int):
            return model_memory_mod.estimate_gguf(
                MemoryRequest(
                    model_path=model,
                    ctx=4096,
                    slots=1,
                    gpu_layers=-1,
                    flash_attn=True,
                    kv_cache_type=cfg.kv_cache_type,
                    mtp_layers=layers,
                )
            )

        base, drafted = estimate(0), estimate(1)
        charge = 300 * _MIB + _MIB + 6144 * 4096
        assert drafted.device_bytes - base.device_bytes == charge
        assert drafted.shared_bytes - base.shared_bytes == charge
        assert drafted.host_bytes == base.host_bytes
        assert drafted.mapped_weights_bytes == base.mapped_weights_bytes
        if per_device:
            assert drafted.per_device == (per_device[0] + charge, *per_device[1:])
            assert drafted.per_device_shared == (per_device[0] + charge, *per_device[1:])
        else:
            assert drafted.per_device == drafted.per_device_shared == ()


class TestTheLayersAnEstimateCharges:
    @pytest.mark.parametrize(
        ("role", "layers", "mtp", "ngram", "want"),
        [
            (WorkerRole.CHAT, "2", True, False, 2),
            (WorkerRole.CHAT, "2", True, True, 2),
            (WorkerRole.CHAT, "2", False, True, 0),
            (WorkerRole.CHAT, "2", False, False, 0),
            (WorkerRole.CHAT, "0", True, True, 0),
            (WorkerRole.CHAT, None, True, True, 0),
            (WorkerRole.EMBED, "2", True, True, 0),
            (WorkerRole.RERANK, "2", True, True, 0),
            (WorkerRole.VISION, "2", True, True, 0),
        ],
        ids=str,
    )
    def test_only_a_chat_launch_that_sends_mtp_is_charged(
        self, monkeypatch, role, layers, mtp, ngram, want
    ) -> None:
        _file_layers(monkeypatch, LLAMA, layers)
        monkeypatch.setattr(cfg, SETTING, mtp)
        monkeypatch.setattr(cfg, "ngram_speculation", ngram)
        assert planning_mod._role_mtp_layers(role, _MODEL, engine=LLAMA, slots=1) == want

    def test_an_engine_that_lists_no_type_is_charged_nothing(self, monkeypatch) -> None:
        _file_layers(monkeypatch, LLAMA, "2")
        monkeypatch.setattr(type(LLAMA), "spec_values", NO_SPEC_VALUES)
        assert planning_mod._role_mtp_layers(WorkerRole.CHAT, _MODEL, engine=LLAMA, slots=1) == 0


def _probe_sites(
    monkeypatch,
    tmp_path: Path,
    *,
    devices: int,
    launched: list | None = None,
    calls: list | None = None,
    slots: int | None = None,
) -> dict[str, int]:
    """Launch a chat file with two MTP layers on *devices* cards; the layers each site is given.

    The launch is appended to *launched*, and each estimate as (site, slots, layers) to *calls*.
    """
    calls = [] if calls is None else calls
    if slots is not None:
        monkeypatch.setattr(planning_mod, "_slots_for", lambda *_a, **_k: slots)
    model = tmp_path / "mtp.gguf"
    model.write_bytes(b"x" * 2048)
    monkeypatch.setattr("lilbee.providers.engine_params.resolve_model_path", lambda _r: model)
    monkeypatch.setattr(
        "lilbee.providers.fleet.engines.llama.read_gguf_metadata", lambda _p: {KEY: "2"}
    )
    monkeypatch.setattr(cfg, "num_ctx", None)
    monkeypatch.setattr(
        "lilbee.providers.fleet.engines.llama.resolve_llama_server",
        lambda: Path("/bin/llama-server"),
    )
    seen: dict[str, int] = {}

    def _split(_model_path, *, mtp_layers, slots, **_k) -> int:
        seen["split"] = mtp_layers
        calls.append(("split", slots, mtp_layers))
        return 4096

    def _single(_model_path, *, mtp_layers, slots, **_k) -> int:
        seen["single"] = mtp_layers
        calls.append(("single", slots, mtp_layers))
        return 4096

    def _reserve(_engine, request, *, unified) -> int:
        seen["reserve"] = request.mtp_layers
        calls.append(("reserve", request.slots, request.mtp_layers))
        return 4 * _GB

    def _held(_engine, request, *, one_pool, weights_bytes) -> tuple[int, int]:
        seen["held"] = request.mtp_layers
        calls.append(("held", request.slots, request.mtp_layers))
        return 0, 0

    monkeypatch.setattr("lilbee.providers.fleet.ctx.fit_split_ctx", _split)
    monkeypatch.setattr("lilbee.providers.fleet.ctx.fit_single_ctx", _single)
    monkeypatch.setattr(planning_mod, "_declared_reserve", _reserve)
    monkeypatch.setattr(planning_mod, "_held_host_memory", _held)
    cards = {i: FleetDevice("CUDA", i, "gpu", 80 * _GB, 70 * _GB) for i in range(devices)}
    plan = InstancePlan(
        role=WorkerRole.CHAT,
        devices=tuple(cards),
        tensor_split=(1,) * devices if devices > 1 else (),
    )
    launch = planning_mod._launch_for(plan, "ref", cards, engine=LLAMA)
    if launched is not None:
        launched.append(launch)
    return seen


class TestAnEngineThatCannotDraftAtTheSlotCount:
    """Config and file choose the type once; each estimate and the launch apply the slot limit."""

    @pytest.fixture
    def one_slot_engine(self, monkeypatch):
        monkeypatch.setattr(type(LLAMA), "max_spec_slots", 1)

    def test_a_launch_of_many_slots_has_no_mtp_charge_type_or_flag(
        self, monkeypatch, tmp_path, one_slot_engine
    ) -> None:
        monkeypatch.setattr(planning_mod, "_slots_for", lambda *_a, **_k: 3)
        launched: list = []
        calls: list = []
        _probe_sites(monkeypatch, tmp_path, devices=1, launched=launched, calls=calls)
        launch = launched[0]
        assert launch.slots == 3
        assert FLAG not in launch.argv
        assert {("reserve", 3, 0), ("held", 3, 0)} <= set(calls)
        assert all(layers == 0 for _site, slots, layers in calls if slots > 1)

    def test_the_same_launch_of_an_engine_with_no_limit_has_the_type_and_the_flag(
        self, monkeypatch, tmp_path
    ) -> None:
        monkeypatch.setattr(planning_mod, "_slots_for", lambda *_a, **_k: 3)
        launched: list = []
        calls: list = []
        _probe_sites(monkeypatch, tmp_path, devices=1, launched=launched, calls=calls)
        launch = launched[0]
        assert FLAG in launch.argv
        assert "speculation=draft-mtp" in launch.settings
        assert {("reserve", 3, 2), ("held", 3, 2)} <= set(calls)

    def test_the_split_estimates_charge_layers_at_one_slot_only(
        self, monkeypatch, tmp_path, one_slot_engine
    ) -> None:
        launched: list = []
        calls: list = []
        _probe_sites(monkeypatch, tmp_path, devices=2, launched=launched, calls=calls)
        assert launched[0].slots > 1
        split = {(slots, layers) for site, slots, layers in calls if site == "split"}
        assert (1, 2) in split
        assert all(layers == 0 for slots, layers in split if slots > 1)
        assert FLAG not in launched[0].argv

    def test_one_slot_keeps_the_charge_and_the_type(self, monkeypatch) -> None:
        monkeypatch.setattr(type(LLAMA), "max_spec_slots", 1)
        _file_layers(monkeypatch, LLAMA, "2")
        at = planning_mod._speculation_at
        assert at(WorkerRole.CHAT, _MODEL, LLAMA, slots=1) is SpecType.DRAFT_MTP
        assert at(WorkerRole.CHAT, _MODEL, LLAMA, slots=2) is None
        assert planning_mod._role_mtp_layers(WorkerRole.CHAT, _MODEL, engine=LLAMA, slots=1) == 2
        assert planning_mod._role_mtp_layers(WorkerRole.CHAT, _MODEL, engine=LLAMA, slots=2) == 0

    def test_an_engine_with_no_limit_drafts_at_any_slot_count(self, monkeypatch) -> None:
        _file_layers(monkeypatch, LLAMA, "2")
        assert LLAMA.max_spec_slots is None
        for slots in (1, 2, 4):
            chosen = planning_mod._speculation_at(WorkerRole.CHAT, _MODEL, LLAMA, slots=slots)
            assert chosen is SpecType.DRAFT_MTP

    def test_ik_llama_states_a_limit_of_one_slot(self) -> None:
        assert IK_LLAMA.max_spec_slots == 1

    def test_openvino_states_no_slot_limit_and_drafts_at_any_slot_count(self, monkeypatch) -> None:
        _file_layers(monkeypatch, OPENVINO, "2")
        assert OPENVINO.max_spec_slots is None
        for slots in (1, 2, 4):
            chosen = planning_mod._speculation_at(WorkerRole.CHAT, _MODEL, OPENVINO, slots=slots)
            assert chosen is SpecType.DRAFT_MTP
        assert planning_mod._role_mtp_layers(WorkerRole.CHAT, _MODEL, engine=OPENVINO, slots=4) == 2

    def test_the_launch_logs_the_limit_once_per_plan(
        self, monkeypatch, caplog, one_slot_engine
    ) -> None:
        _file_layers(monkeypatch, LLAMA, "2")
        with caplog.at_level("WARNING"), planning_mod._one_warning_per_plan():
            first = planning_mod._chat_speculation(WorkerRole.CHAT, _MODEL, LLAMA, slots=3)
            second = planning_mod._chat_speculation(WorkerRole.CHAT, _MODEL, LLAMA, slots=3)
        assert first is second is None
        assert [r.getMessage() for r in caplog.records] == [
            f"{LLAMA.name} drafts with 1 server slot at most, and this launch has 3, "
            "so it starts without speculation."
        ]

    def test_the_launch_at_one_slot_logs_nothing(
        self, monkeypatch, caplog, one_slot_engine
    ) -> None:
        _file_layers(monkeypatch, LLAMA, "2")
        with caplog.at_level("WARNING"):
            chosen = planning_mod._chat_speculation(WorkerRole.CHAT, _MODEL, LLAMA, slots=1)
        assert chosen is SpecType.DRAFT_MTP
        assert not caplog.records


class TestThePeerTextDoesNotFollowTheSlotCount:
    """Slots change with occupancy, so two plans of one config compare equal at any count."""

    @pytest.mark.parametrize("ngram,layers", [(False, "2"), (True, None)])
    @pytest.mark.parametrize("engine", [IK_LLAMA, LLAMA], ids=["ik", "llama"])
    def test_the_settings_of_an_engine_with_a_limit_name_the_type_and_bind_themselves(
        self, monkeypatch, engine, ngram, layers
    ) -> None:
        monkeypatch.setattr(cfg, "ngram_speculation", ngram)
        _file_layers(monkeypatch, LLAMA, layers)
        text = planning_mod.launch_settings(WorkerRole.CHAT, None, None, _MODEL, engine=engine)
        assert "speculation=" in text
        state = _state(text)
        assert contract_matches(state, (), "pin", {WorkerRole.CHAT: text})

    def test_two_plans_at_other_slot_counts_bind_one_engine_and_only_one_sends_the_flag(
        self, monkeypatch, tmp_path
    ) -> None:
        monkeypatch.setattr(type(LLAMA), "max_spec_slots", 1)
        many: list = []
        one: list = []
        _probe_sites(monkeypatch, tmp_path, devices=1, launched=many, slots=3)
        _probe_sites(monkeypatch, tmp_path, devices=1, launched=one, slots=1)
        assert (many[0].slots, one[0].slots) == (3, 1)
        assert many[0].settings == one[0].settings
        assert "speculation=draft-mtp" in one[0].settings
        assert FLAG not in many[0].argv
        assert FLAG in one[0].argv
        state = SwapState(pid=1, pgid=1, launches=(many[0].to_state(),), engine_pin="pin")
        assert contract_matches(state, (), "pin", {WorkerRole.CHAT: one[0].settings})

    def test_a_setting_change_still_breaks_the_match(self, monkeypatch) -> None:
        _file_layers(monkeypatch, LLAMA, "2")
        on = planning_mod.launch_settings(WorkerRole.CHAT, None, None, _MODEL, engine=IK_LLAMA)
        monkeypatch.setattr(cfg, SETTING, False)
        off = planning_mod.launch_settings(WorkerRole.CHAT, None, None, _MODEL, engine=IK_LLAMA)
        assert on != off
        assert not contract_matches(_state(on), (), "pin", {WorkerRole.CHAT: off})


def _state(text: str) -> SwapState:
    launch = InstanceLaunch(WorkerRole.CHAT, ["x"], {}, "ref", settings=text)
    return SwapState(pid=1, pgid=1, launches=(launch.to_state(),), engine_pin="pin")


class TestTheRealIkAdapterAtEverySlotCountSite:
    """Each site that sizes a slot count charges the layers its own request will run."""

    @pytest.fixture
    def asked(self, monkeypatch) -> list:
        """The memory requests the real ik_llama.cpp adapter hands to the llama.cpp estimate."""
        requests: list = []

        def estimate(_self, request) -> MemoryEstimate:
            requests.append(request)
            return MemoryEstimate(
                kind=MemoryKind.SIZED, device_bytes=1, host_bytes=2, shared_bytes=1
            )

        _file_layers(monkeypatch, LLAMA, "2")
        monkeypatch.setattr(type(LLAMA), "estimate_memory", estimate)
        monkeypatch.setattr(cfg, "num_ctx", None)
        monkeypatch.setattr("lilbee.providers.engine_params.resolve_model_path", lambda _r: _MODEL)
        return requests

    @staticmethod
    def _charged(requests: list) -> list[tuple[int, int]]:
        return [(r.slots, r.mtp_layers) for r in requests]

    def test_the_slot_fit_charges_nothing_above_one_slot(self, asked) -> None:
        fit = planning_mod._fit_slots(
            3,
            WorkerRole.CHAT,
            _MODEL,
            4096,
            mmproj_path=None,
            unified=False,
            budget=10**12,
            engine=IK_LLAMA,
        )
        assert fit == 3
        assert self._charged(asked) == [(3, 0)]

    def test_the_slot_fit_that_steps_down_to_one_slot_charges_the_layers(self, asked) -> None:
        fit = planning_mod._fit_slots(
            3,
            WorkerRole.CHAT,
            _MODEL,
            4096,
            mmproj_path=None,
            unified=False,
            budget=0,
            engine=IK_LLAMA,
        )
        assert fit == 1
        assert self._charged(asked) == [(3, 0), (2, 0)]

    def test_the_window_fit_sizes_one_slot_with_the_layers(self, monkeypatch, asked) -> None:
        sized: list = []

        def single(_path, *, slots, mtp_layers, **_k) -> int:
            sized.append((slots, mtp_layers))
            return 10**6

        monkeypatch.setattr("lilbee.providers.fleet.ctx.fit_single_ctx", single)
        planning_mod.fit_chat_ctx(
            _MODEL, None, available_bytes=10**10, ctx_ceiling=8192, engine=IK_LLAMA
        )
        assert sized == [(1, 2)]

    @pytest.mark.parametrize("slots,layers", [(1, 2), (3, 0)])
    def test_the_host_estimate_charges_what_its_slot_count_runs(self, asked, slots, layers) -> None:
        planning_mod._chat_host_estimate(_MODEL, 4096, slots, IK_LLAMA)
        assert self._charged(asked) == [(slots, layers)]

    @pytest.mark.parametrize("slots,layers", [(1, 2), (3, 0)])
    def test_the_role_estimate_charges_what_its_slot_count_runs(self, asked, slots, layers) -> None:
        planning_mod._estimate_role(WorkerRole.CHAT, "ref", engine=IK_LLAMA, slots=slots)
        assert self._charged(asked) == [(slots, layers)]

    @pytest.mark.parametrize("slots,layers", [(1, 2), (3, 0)])
    def test_the_peak_estimate_charges_what_its_slot_count_runs(
        self, monkeypatch, asked, slots, layers
    ) -> None:
        monkeypatch.setattr(planning_mod, "_placement_estimate_slots", lambda *_a, **_k: slots)
        estimate = planning_mod._peak_estimator(
            {WorkerRole.CHAT: "ref"}, {WorkerRole.CHAT: IK_LLAMA}
        )
        estimate(WorkerRole.CHAT, (1,), (0,))
        assert self._charged(asked) == [(slots, layers)]

    @pytest.mark.parametrize("slots,layers", [(1, 2), (3, 0)])
    def test_the_split_objective_charges_what_its_slot_count_runs(
        self, monkeypatch, asked, slots, layers
    ) -> None:
        sized: list = []

        def split(_path, *, slots, mtp_layers, **_k) -> int:
            sized.append((slots, mtp_layers))
            return 4096

        monkeypatch.setattr(planning_mod, "_SPLIT_CHAT_SLOTS", slots)
        monkeypatch.setattr("lilbee.providers.fleet.ctx.fit_split_ctx", split)
        fit, _target = planning_mod._chat_split_ctx_objective(
            {WorkerRole.CHAT: "ref"}, {WorkerRole.CHAT: IK_LLAMA}
        )
        assert fit is not None
        fit((1, 1), [10**10, 10**10])
        assert sized == [(slots, layers)]


class TestEveryLaunchEstimateChargesTheLayers:
    def test_the_split_fit_is_given_the_layers(self, monkeypatch, tmp_path) -> None:
        assert _probe_sites(monkeypatch, tmp_path, devices=2)["split"] == 2

    def test_the_single_fit_is_given_the_layers(self, monkeypatch, tmp_path) -> None:
        assert _probe_sites(monkeypatch, tmp_path, devices=1)["single"] == 2

    def test_the_declared_reserve_is_given_the_layers(self, monkeypatch, tmp_path) -> None:
        assert _probe_sites(monkeypatch, tmp_path, devices=1)["reserve"] == 2

    def test_the_held_host_memory_is_given_the_layers(self, monkeypatch, tmp_path) -> None:
        assert _probe_sites(monkeypatch, tmp_path, devices=2)["held"] == 2

    def test_a_file_with_the_setting_off_is_given_none(self, monkeypatch, tmp_path) -> None:
        monkeypatch.setattr(cfg, SETTING, False)
        seen = _probe_sites(monkeypatch, tmp_path, devices=2)
        assert set(seen) == {"split", "reserve", "held"}
        assert set(seen.values()) == {0}

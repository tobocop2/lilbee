"""A SafeTensors, OpenVINO or XDNA model runs on the first installed engine that fits it."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from lilbee.app import engine_choice, engine_service
from lilbee.app import models as app_models
from lilbee.app import settings as appset
from lilbee.catalog import runnable
from lilbee.catalog.types import DeclaredArch, ModelFormat, ModelTask
from lilbee.cli.app import apply_overrides, chat_model_overridden, clear_overrides
from lilbee.core import settings as persistent_settings
from lilbee.core.config import cfg
from lilbee.core.config.enums import EngineSetting, SettingCaller
from lilbee.providers.fleet.engines.base import EngineName
from lilbee.providers.fleet.engines.choice import ADAPTERS, choose_engine
from lilbee.providers.fleet.host_caps import HostCaps, collect
from lilbee.providers.roles import WorkerRole

SAFETENSORS_REF = "org/model#safetensors"
OPENVINO_REF = "OpenVINO/Qwen3-1.7B-int4-ov#openvino"
XDNA_REF = "model:1b#xdna"
MLX_REF = "org/m#mlx"
GGUF_REF = "org/Model-GGUF/m-Q4_K_M.gguf"
LINUX = collect(
    system="Linux", machine="x86_64", cpu_info={"flags": ["avx2"], "brand_raw": "Xeon"}, nvidia=None
)
MAC = collect(system="Darwin", machine="arm64", cpu_info={}, nvidia=None, mac_ver="15.5")
UNREAD = collect(system="", machine="", cpu_info={}, nvidia=None)

_L, _MIS, _TEI, _MLX, _LEM, _OVMS = (
    EngineName.LLAMA,
    EngineName.MISTRAL,
    EngineName.TEI,
    EngineName.MLX,
    EngineName.LEMONADE,
    EngineName.OVMS,
)


_BERT = DeclaredArch(ModelFormat.SAFETENSORS, model_type="bert", classes=("BertModel",))


def _installed(*names: EngineName) -> dict[EngineName, frozenset[str]]:
    return {name: ADAPTERS[name].formats for name in names}


@pytest.fixture
def host(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """A host and its installed engines; call it to set them. Nothing is stored or preferred."""

    def _set(*names: EngineName, caps: HostCaps = LINUX) -> set[EngineName]:
        installed = set(names)
        monkeypatch.setattr(runnable, "session_host", lambda: caps)
        for module in (engine_choice, engine_service):
            monkeypatch.setattr(
                module,
                "installed_engines",
                lambda: _installed(*[n for n in EngineName if n in installed]),
            )
        return installed

    monkeypatch.setattr(cfg, "data_root", tmp_path)
    monkeypatch.setattr(cfg, "preferred_engine", EngineSetting.AUTO)
    monkeypatch.setattr(cfg, "engine_choices", None)
    monkeypatch.setattr(cfg, "embedding_model", "")
    return _set


def _runs_on(ref: str, role: WorkerRole) -> str | None:
    """The engine a run of *ref* for *role* takes, or ``None``."""
    name = (
        engine_choice.resolve_engines(
            cfg.model_copy(
                update={"chat_model": ref, "embedding_model": ref, "reranker_model": ref}
            )
        )
        .choices[role]
        .name
    )
    return None if name is None else str(name)


@pytest.mark.parametrize(
    ("installed", "ref", "role", "engine"),
    [
        pytest.param((_L, _MIS), SAFETENSORS_REF, WorkerRole.CHAT, _MIS, id="chat"),
        pytest.param((_L, _TEI), SAFETENSORS_REF, WorkerRole.EMBED, _TEI, id="embed"),
        pytest.param((_L, _MIS, _TEI), SAFETENSORS_REF, WorkerRole.EMBED, _MIS, id="first-wins"),
        pytest.param((_L, _MIS, _TEI), SAFETENSORS_REF, WorkerRole.RERANK, _TEI, id="role-served"),
        pytest.param((_L, _OVMS), OPENVINO_REF, WorkerRole.CHAT, _OVMS, id="openvino"),
        pytest.param((_L, _LEM), XDNA_REF, WorkerRole.CHAT, _LEM, id="xdna"),
    ],
)
def test_the_default_is_the_first_installed_engine_that_fits(
    host, installed: tuple[EngineName, ...], ref: str, role: WorkerRole, engine: EngineName
) -> None:
    host(*installed)
    assert _runs_on(ref, role) == engine


def test_an_unread_host_takes_the_first_fitting_engine(host) -> None:
    host(_L, _OVMS, caps=UNREAD)
    assert _runs_on(OPENVINO_REF, WorkerRole.CHAT) == _OVMS


@pytest.mark.parametrize(
    ("installed", "caps", "ref"),
    [
        pytest.param((_L,), LINUX, SAFETENSORS_REF, id="no-engine-loads-it"),
        pytest.param((_L, _OVMS), MAC, OPENVINO_REF, id="host-cannot-run-it"),
    ],
)
def test_a_model_that_no_engine_can_run_here_has_none(
    host, installed: tuple[EngineName, ...], caps: HostCaps, ref: str
) -> None:
    host(*installed, caps=caps)
    assert _runs_on(ref, WorkerRole.CHAT) is None


def test_an_engine_that_is_not_proven_stays_off_the_mlx_default(
    host, monkeypatch: pytest.MonkeyPatch
) -> None:
    host(_L, _MLX, caps=MAC)
    assert _runs_on(MLX_REF, WorkerRole.CHAT) == _MLX
    monkeypatch.setattr("lilbee.providers.fleet.engines.choice.is_proven", lambda _engine: False)
    assert _runs_on(MLX_REF, WorkerRole.CHAT) is None


def test_gguf_keeps_llama_cpp(host) -> None:
    host(_L, _MIS)
    assert _runs_on(GGUF_REF, WorkerRole.CHAT) == _L


def test_an_installed_engine_takes_its_place_in_the_order(host) -> None:
    host(_L, _TEI)
    engine = engine_choice.engine_once_installed(WorkerRole.EMBED, SAFETENSORS_REF, _MIS, cfg)
    assert engine == _MIS


def test_a_removed_stored_engine_gives_the_default(host) -> None:
    host(_L, _MIS)
    stored = {SAFETENSORS_REF: str(_TEI)}
    chosen = choose_engine(
        fmt=ModelFormat.SAFETENSORS,
        host=lambda: LINUX,
        installed=_installed(_L, _MIS),
        preferred="auto",
        override=stored[SAFETENSORS_REF],
        role=WorkerRole.EMBED,
    )
    assert chosen.name == _MIS
    assert chosen.notice == (
        "Engine tei is not installed. Using mistral.rs. "
        "Run lilbee engine list to see the installed engines."
    )


def test_auto_removes_the_stored_choice_and_the_default_applies(host) -> None:
    host(_L, _MIS, _TEI)
    cfg.engine_choices = engine_choice.choices_with(None, SAFETENSORS_REF, str(_TEI))
    assert _runs_on(SAFETENSORS_REF, WorkerRole.EMBED) == _TEI
    cfg.engine_choices = engine_choice.choices_with(cfg.engine_choices, SAFETENSORS_REF, "auto")
    assert cfg.engine_choices is None
    assert _runs_on(SAFETENSORS_REF, WorkerRole.EMBED) == _MIS


def _saved() -> dict[str, str]:
    return json.loads(cfg.engine_choices or "{}")


def test_a_pick_stores_the_default_so_a_later_install_does_not_move_it(host) -> None:
    installed = host(_L, _TEI)
    appset.apply_settings_update({"embedding_model": SAFETENSORS_REF}, caller=SettingCaller.HOST)
    assert _saved() == {SAFETENSORS_REF: str(_TEI)}
    on_disk = persistent_settings.load(cfg.data_root)["engine_choices"]
    assert json.loads(on_disk) == {SAFETENSORS_REF: str(_TEI)}
    installed.add(_MIS)
    assert _runs_on(SAFETENSORS_REF, WorkerRole.EMBED) == _TEI


def test_a_model_that_was_never_picked_moves_with_a_later_install(host) -> None:
    installed = host(_L, _TEI)
    assert _runs_on(SAFETENSORS_REF, WorkerRole.EMBED) == _TEI
    installed.add(_MIS)
    assert _runs_on(SAFETENSORS_REF, WorkerRole.EMBED) == _MIS


def test_a_pick_stores_nothing_for_the_preferred_engine(
    host, monkeypatch: pytest.MonkeyPatch
) -> None:
    host(_L, _MIS, _TEI)
    monkeypatch.setattr(cfg, "preferred_engine", EngineSetting.TEI)
    assert _runs_on(SAFETENSORS_REF, WorkerRole.EMBED) == _TEI
    saved = engine_choice.engine_a_pick_saves(cfg, SAFETENSORS_REF, WorkerRole.EMBED)
    assert saved is None


def test_a_pick_stores_the_default_that_skips_the_preference(
    host, monkeypatch: pytest.MonkeyPatch
) -> None:
    host(_L, _MIS)
    monkeypatch.setattr(cfg, "preferred_engine", EngineSetting.TEI)
    saved = engine_choice.engine_a_pick_saves(cfg, SAFETENSORS_REF, WorkerRole.EMBED)
    assert saved == _MIS


def test_a_model_that_only_a_missing_engine_lists_has_no_default(
    host, monkeypatch: pytest.MonkeyPatch
) -> None:
    host(_L, _MIS)
    monkeypatch.setattr(engine_choice, "_installed_arch", lambda _config, _ref: _BERT)
    saved = engine_choice.engine_a_pick_saves(cfg, SAFETENSORS_REF, WorkerRole.EMBED)
    assert saved is None
    assert _runs_on(SAFETENSORS_REF, WorkerRole.EMBED) is None
    notice = (
        engine_choice.resolve_engines(cfg.model_copy(update={"embedding_model": SAFETENSORS_REF}))
        .choices[WorkerRole.EMBED]
        .notice
    )
    assert notice is not None
    assert notice.startswith(
        f"For embed: No installed engine loads the architecture of {SAFETENSORS_REF}. tei loads it."
    )


def test_the_only_installed_engine_is_no_default_for_a_model_it_does_not_list(
    host, monkeypatch: pytest.MonkeyPatch
) -> None:
    host(_MIS)
    monkeypatch.setattr(engine_choice, "_installed_arch", lambda _config, _ref: _BERT)
    assert _runs_on(SAFETENSORS_REF, WorkerRole.EMBED) is None


def test_an_installed_model_takes_the_default_of_its_own_role(
    host, monkeypatch: pytest.MonkeyPatch
) -> None:
    host(_L, _MIS, _TEI)
    monkeypatch.setattr(engine_choice, "_installed_arch", lambda _config, _ref: None)
    with patch.object(engine_choice, "ModelRegistry") as registry:
        registry.return_value.get_manifest.return_value.task = ModelTask.RERANK
        assert engine_choice.engine_for_ref(SAFETENSORS_REF, cfg).name == _TEI


def test_auto_names_the_engine_that_a_run_of_this_model_takes(
    host, monkeypatch: pytest.MonkeyPatch
) -> None:
    host(_L, _MIS, _TEI)
    monkeypatch.setattr(engine_choice, "_installed_arch", lambda _config, _ref: _BERT)
    options = engine_service.engine_options(SAFETENSORS_REF, role=WorkerRole.EMBED)
    assert options[0].auto_now == _TEI
    engine, missing = engine_service.format_engine(SAFETENSORS_REF, role=WorkerRole.EMBED)
    assert (engine, missing) == (str(_TEI), None)


def test_a_preference_stands_when_no_installed_engine_lists_the_model(
    host, monkeypatch: pytest.MonkeyPatch
) -> None:
    host(_L, _MIS)
    monkeypatch.setattr(engine_choice, "_installed_arch", lambda _config, _ref: _BERT)
    cfg.preferred_engine = str(_MIS)
    assert _runs_on(SAFETENSORS_REF, WorkerRole.EMBED) == _MIS


def test_a_catalog_row_offers_the_install_of_the_engine_that_lists_it(host) -> None:
    host(_L, _MIS)
    engine, missing = engine_service.format_engine(
        SAFETENSORS_REF, role=WorkerRole.EMBED, declared=_BERT
    )
    assert engine == str(_TEI)
    assert missing is not None and missing.name == str(_TEI)


def test_a_gguf_pick_stores_nothing(host) -> None:
    host(_L, _MIS)
    assert engine_choice.engine_a_pick_saves(cfg, GGUF_REF, WorkerRole.CHAT) is None


def test_use_embedder_downloads_a_pick_that_only_an_opt_in_engine_runs(host) -> None:
    host(_L, _OVMS)
    with (
        patch.object(app_models, "pull_model_data", side_effect=RuntimeError("pulled")),
        patch.object(app_models, "get_services") as services,
        pytest.raises(RuntimeError, match="pulled"),
    ):
        services.return_value.model_manager.is_installed.return_value = False
        app_models.adopt_embedder(OPENVINO_REF)


def test_the_model_flag_takes_a_model_that_only_an_opt_in_engine_loads(
    host, monkeypatch: pytest.MonkeyPatch
) -> None:
    host(_L, _OVMS)
    monkeypatch.setattr(cfg, "chat_model", cfg.chat_model)
    try:
        apply_overrides(model=OPENVINO_REF)
        assert cfg.chat_model == OPENVINO_REF
        assert chat_model_overridden()
        assert engine_choice.engine_for_role(WorkerRole.CHAT, cfg.chat_model, cfg).name == _OVMS
    finally:
        clear_overrides()

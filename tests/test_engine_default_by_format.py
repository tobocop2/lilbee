"""A SafeTensors, OpenVINO or XDNA model runs on the first installed engine that fits it."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from lilbee.app import engine_choice, engine_service
from lilbee.app import models as app_models
from lilbee.app import settings as appset
from lilbee.catalog import runnable
from lilbee.catalog.types import DeclaredArch, ModelFormat, ModelTask
from lilbee.cli.app import apply_overrides, chat_model_overridden, clear_overrides
from lilbee.core import settings as persistent_settings
from lilbee.core.client_text import for_client, full_text
from lilbee.core.config import cfg
from lilbee.core.config.enums import EngineSetting, SettingCaller
from lilbee.providers.fleet import engine_manifest
from lilbee.providers.fleet.engines import choice as choice_rule
from lilbee.providers.fleet.engines.base import EngineName
from lilbee.providers.fleet.engines.choice import ADAPTERS, PinError, choose_engine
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
MAC_14 = collect(system="Darwin", machine="arm64", cpu_info={}, nvidia=None, mac_ver="14.5")
WINDOWS = collect(system="Windows", machine="AMD64", cpu_info={"flags": ["avx2"]}, nvidia=None)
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
# mistral.rs and tei both list it for embed.
_QWEN3 = DeclaredArch(ModelFormat.SAFETENSORS, model_type="qwen3", classes=("Qwen3ForCausalLM",))
# mistral.rs lists the class for chat only; tei lists the type for embed.
_CHAT_CLASS = DeclaredArch(
    ModelFormat.SAFETENSORS, model_type="qwen3", classes=("LlamaForCausalLM",)
)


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


def test_a_preference_gives_way_when_no_installed_engine_lists_the_model(
    host, monkeypatch: pytest.MonkeyPatch
) -> None:
    host(_L, _MIS)
    monkeypatch.setattr(engine_choice, "_installed_arch", lambda _config, _ref: _BERT)
    cfg.preferred_engine = str(_MIS)
    assert _runs_on(SAFETENSORS_REF, WorkerRole.EMBED) is None
    assert "tei loads it. Run lilbee engine install tei." in _notice()


def _notice(role: WorkerRole = WorkerRole.EMBED) -> str:
    """The notice of a run of the SafeTensors model for *role*."""
    config = cfg.model_copy(
        update={"embedding_model": SAFETENSORS_REF, "reranker_model": SAFETENSORS_REF}
    )
    return engine_choice.resolve_engines(config).choices[role].notice or ""


def _declares(monkeypatch: pytest.MonkeyPatch, arch: DeclaredArch | None) -> None:
    """Make every installed model declare *arch*."""
    monkeypatch.setattr(engine_choice, "_installed_arch", lambda _config, _ref: arch)


@pytest.mark.parametrize("asked", ["saved", "preferred"])
def test_a_missing_engine_that_lists_the_model_is_named_with_its_install(
    host, monkeypatch: pytest.MonkeyPatch, asked: str
) -> None:
    host(_L, _MIS)
    _declares(monkeypatch, _BERT)
    if asked == "saved":
        cfg.engine_choices = json.dumps({SAFETENSORS_REF: str(_TEI)})
    else:
        cfg.preferred_engine = EngineSetting.TEI
    assert _notice() == (
        f"Engine tei is not installed. No installed engine loads the architecture of "
        f"{SAFETENSORS_REF}. tei loads it. Run lilbee engine install tei."
    )


@pytest.mark.parametrize(
    ("caps", "preferred", "advice"),
    [
        pytest.param(
            MAC_14,
            EngineSetting.AUTO,
            "mistral.rs or tei loads it. Run lilbee engine install tei.",
            id="the-first-does-not-install-here",
        ),
        pytest.param(
            LINUX,
            EngineSetting.AUTO,
            "mistral.rs or tei loads it. Run lilbee engine install mistral.rs.",
            id="the-first-installs-here",
        ),
        pytest.param(
            LINUX,
            EngineSetting.TEI,
            "tei or mistral.rs loads it. Run lilbee engine install tei.",
            id="the-preferred-comes-first",
        ),
    ],
)
def test_the_advice_names_a_listing_engine_that_installs_here(
    host,
    monkeypatch: pytest.MonkeyPatch,
    caps: HostCaps,
    preferred: EngineSetting,
    advice: str,
) -> None:
    host(_L, _MLX, caps=caps)
    version = "14.5" if caps is MAC_14 else "2.39"
    monkeypatch.setattr(engine_manifest, "host_os_version", lambda _os: version)
    _declares(monkeypatch, _QWEN3)
    cfg.preferred_engine = preferred
    assert _notice().endswith(
        f"No installed engine loads the architecture of {SAFETENSORS_REF}. {advice}"
    )


@pytest.mark.parametrize("asked", ["none", "saved"])
def test_the_notice_keeps_the_cause_of_a_broken_pin_from_a_client(
    host, monkeypatch: pytest.MonkeyPatch, asked: str
) -> None:
    full = "The pin at /srv/pins/tei.json is broken"
    broken = for_client(PinError(full), "The pin is broken")
    host(_L, _MIS)
    _declares(monkeypatch, _BERT)
    monkeypatch.setattr(choice_rule, "pin_lock", Mock(side_effect=broken))
    if asked == "saved":
        cfg.engine_choices = json.dumps({SAFETENSORS_REF: str(_TEI)})
    notice = _notice()
    assert notice.endswith("Engine tei cannot be installed: The pin is broken.")
    assert full_text(notice).endswith(f"Engine tei cannot be installed: {full}.")


def test_a_model_that_no_engine_for_this_computer_lists_has_no_engine(
    host, monkeypatch: pytest.MonkeyPatch
) -> None:
    host(_L, _MIS, caps=WINDOWS)
    _declares(monkeypatch, _BERT)
    assert _runs_on(SAFETENSORS_REF, WorkerRole.EMBED) is None
    assert _notice() == (
        "For embed: No engine that can run on this computer supports the architecture of "
        f"{SAFETENSORS_REF} for embed."
    )
    assert engine_choice.engine_a_pick_saves(cfg, SAFETENSORS_REF, WorkerRole.EMBED) is None
    assert engine_service.format_engine(SAFETENSORS_REF, role=WorkerRole.EMBED) == (None, None)


def test_the_notice_names_the_role_that_no_engine_lists_the_model_for(
    host, monkeypatch: pytest.MonkeyPatch
) -> None:
    """tei lists the model for embed, so the sentence holds for chat only."""
    host(_L, _MIS, _TEI)
    _declares(monkeypatch, _BERT)
    cfg.engine_choices = json.dumps({SAFETENSORS_REF: str(_LEM)})
    config = cfg.model_copy(update={"chat_model": SAFETENSORS_REF})
    notice = engine_choice.resolve_engines(config).choices[WorkerRole.CHAT].notice
    assert notice is not None and notice.endswith(
        "No engine that can run on this computer supports the architecture of "
        f"{SAFETENSORS_REF} for chat."
    )
    assert _runs_on(SAFETENSORS_REF, WorkerRole.EMBED) == _TEI


def test_an_unread_architecture_keeps_the_default(host, monkeypatch: pytest.MonkeyPatch) -> None:
    host(_L, _MIS, caps=WINDOWS)
    _declares(monkeypatch, None)
    assert _runs_on(SAFETENSORS_REF, WorkerRole.EMBED) == _MIS


def test_a_role_that_no_engine_serves_here_does_not_blame_the_architecture(
    host, monkeypatch: pytest.MonkeyPatch
) -> None:
    host(_L, _MIS, caps=WINDOWS)
    _declares(monkeypatch, _BERT)
    notice = _notice(WorkerRole.RERANK)
    assert f"serves the safetensors format of {SAFETENSORS_REF} for rerank." in notice
    assert "architecture" not in notice


def test_a_lone_engine_of_another_format_is_told_about_the_architecture(
    host, monkeypatch: pytest.MonkeyPatch
) -> None:
    host(_L)
    _declares(monkeypatch, _BERT)
    assert _notice() == (
        f"For embed: No installed engine loads the architecture of {SAFETENSORS_REF}. "
        "tei loads it. Run lilbee engine install tei."
    )


def test_an_installed_lister_that_does_not_serve_the_role_keeps_the_role_notice() -> None:
    chosen = choose_engine(
        fmt=ModelFormat.SAFETENSORS,
        host=lambda: LINUX,
        installed=_installed(_L, _MIS),
        preferred="auto",
        override=None,
        role=WorkerRole.RERANK,
        listed=frozenset({_MIS, _TEI}),
    )
    assert chosen.name is None
    assert chosen.notice == (
        "For rerank: No installed engine serves the safetensors format for rerank. "
        "tei serves it. Run lilbee engine install tei."
    )


def test_a_pick_of_a_catalog_row_saves_the_engine_that_lists_its_architecture(host) -> None:
    host(_L, _MIS, _TEI)
    engine_service.save_pick(SAFETENSORS_REF, WorkerRole.EMBED, _BERT)
    assert _saved() == {SAFETENSORS_REF: str(_TEI)}


def test_a_pick_of_a_gguf_model_that_no_engine_lists_saves_the_installed_engine(host) -> None:
    host(_MIS)
    engine_service.save_pick(GGUF_REF, WorkerRole.CHAT, DeclaredArch(gguf="nosuch"))
    assert _saved() == {GGUF_REF: str(_MIS)}


def test_the_auto_row_of_an_installed_model_is_for_its_own_role(
    host, monkeypatch: pytest.MonkeyPatch
) -> None:
    host(_L, _MIS, _TEI)
    _declares(monkeypatch, None)
    with patch.object(engine_choice, "ModelRegistry") as registry:
        registry.return_value.get_manifest.return_value.task = ModelTask.RERANK
        assert engine_service.engine_options(SAFETENSORS_REF)[0].auto_now == _TEI


def test_the_auto_row_is_for_the_role_that_is_asked(host) -> None:
    host(_L, _MIS, _TEI)
    options = engine_service.engine_options(SAFETENSORS_REF, role=WorkerRole.RERANK)
    assert options[0].auto_now == _TEI


def test_the_auto_row_does_not_name_the_saved_engine(host) -> None:
    host(_L, _MIS, _TEI)
    cfg.engine_choices = json.dumps({SAFETENSORS_REF: str(_TEI)})
    options = engine_service.engine_options(SAFETENSORS_REF, role=WorkerRole.EMBED)
    assert options[0].auto_now == _MIS


def test_a_catalog_row_names_the_preferred_engine(host) -> None:
    host(_L, _MIS, _TEI)
    cfg.preferred_engine = EngineSetting.TEI
    engine = engine_service.format_engine(SAFETENSORS_REF, role=WorkerRole.EMBED)
    assert engine == (str(_TEI), None)


def test_an_engine_that_lists_the_model_for_another_role_is_no_default(
    host, monkeypatch: pytest.MonkeyPatch
) -> None:
    host(_L, _MIS, _TEI)
    _declares(monkeypatch, _CHAT_CLASS)
    assert _runs_on(SAFETENSORS_REF, WorkerRole.CHAT) == _MIS
    assert _runs_on(SAFETENSORS_REF, WorkerRole.EMBED) == _TEI
    engine = engine_service.format_engine(
        SAFETENSORS_REF, role=WorkerRole.EMBED, declared=_CHAT_CLASS
    )
    assert engine == (str(_TEI), None)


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

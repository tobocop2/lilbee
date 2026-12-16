"""Picking a model that only an unchosen engine loads is refused with the engine and its command."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
import typer

from lilbee.app import engine_choice
from lilbee.app import models as app_models
from lilbee.app import settings as appset
from lilbee.app.engine_choice import pick_refusal
from lilbee.catalog import runnable
from lilbee.cli.app import apply_overrides, chat_model_overridden, clear_overrides
from lilbee.cli.tui.app import LilbeeApp
from lilbee.core.config import cfg
from lilbee.core.config.enums import EngineSetting
from lilbee.modelhub.role_validator import validate_model_task_assignment
from lilbee.providers.fleet.engines.base import EngineName
from lilbee.providers.fleet.engines.choice import ADAPTERS
from lilbee.providers.fleet.host_caps import HostCaps, collect

OPENVINO_REF = "OpenVINO/Qwen3-1.7B-int4-ov#openvino"
GGUF_REF = "org/Model-GGUF/m-Q4_K_M.gguf"
SAFETENSORS_REF = "org/embedder#safetensors"
MLX_REF = "org/m#mlx"
LINUX = collect(
    system="Linux", machine="x86_64", cpu_info={"flags": ["avx2"], "brand_raw": "Xeon"}, nvidia=None
)
MAC = collect(system="Darwin", machine="arm64", cpu_info={}, nvidia=None)


def _installed(*names: EngineName) -> dict[EngineName, frozenset[str]]:
    return {name: ADAPTERS[name].formats for name in names}


def _host(monkeypatch: pytest.MonkeyPatch, caps: HostCaps, *names: EngineName) -> None:
    monkeypatch.setattr(runnable, "session_host", lambda: caps)
    monkeypatch.setattr(engine_choice, "installed_engines", lambda: _installed(*names))
    monkeypatch.setattr(cfg, "preferred_engine", EngineSetting.AUTO)
    monkeypatch.setattr(cfg, "engine_choices", None)


def test_the_pick_names_the_engine_and_the_command_that_selects_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _host(monkeypatch, LINUX, EngineName.LLAMA, EngineName.OVMS)
    refusal = pick_refusal("chat_model", OPENVINO_REF, cfg)
    assert refusal == (
        f"Engine ovms is the only engine that loads the openvino format of {OPENVINO_REF}, "
        "and auto never chooses it. "
        "Run lilbee engine prefer ovms, then choose the chat model again."
    )


def test_the_role_write_refuses_the_pick_at_once(monkeypatch: pytest.MonkeyPatch) -> None:
    _host(monkeypatch, LINUX, EngineName.LLAMA, EngineName.OVMS)
    with pytest.raises(ValueError, match="Run lilbee engine prefer ovms"):
        validate_model_task_assignment(
            "chat_model", OPENVINO_REF, hf_client_for=lambda: pytest.fail("no lookup")
        )


def test_a_preferred_engine_lets_the_pick_through(monkeypatch: pytest.MonkeyPatch) -> None:
    _host(monkeypatch, LINUX, EngineName.LLAMA, EngineName.OVMS)
    monkeypatch.setattr(cfg, "preferred_engine", EngineSetting.OVMS)
    assert pick_refusal("chat_model", OPENVINO_REF, cfg) is None


def test_a_saved_choice_for_the_model_lets_the_pick_through(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _host(monkeypatch, LINUX, EngineName.LLAMA, EngineName.OVMS)
    monkeypatch.setattr(cfg, "engine_choices", f'{{"{OPENVINO_REF}": "ovms"}}')
    assert pick_refusal("chat_model", OPENVINO_REF, cfg) is None


@pytest.mark.parametrize(
    ("ref", "caps", "installed"),
    [
        pytest.param(GGUF_REF, LINUX, (EngineName.LLAMA, EngineName.OVMS), id="llama-loads-it"),
        pytest.param(
            SAFETENSORS_REF, LINUX, (EngineName.TEI, EngineName.MISTRAL), id="two-engines-load-it"
        ),
        pytest.param(OPENVINO_REF, LINUX, (EngineName.LLAMA,), id="the-engine-is-not-installed"),
        pytest.param(OPENVINO_REF, MAC, (EngineName.LLAMA, EngineName.OVMS), id="host-cannot-run"),
    ],
)
def test_no_other_pick_is_refused(
    monkeypatch: pytest.MonkeyPatch, ref: str, caps: HostCaps, installed: tuple[EngineName, ...]
) -> None:
    _host(monkeypatch, caps, *installed)
    assert pick_refusal("chat_model", ref, cfg) is None


def test_a_field_that_is_no_role_is_never_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _host(monkeypatch, LINUX, EngineName.LLAMA, EngineName.OVMS)
    assert pick_refusal("chunk_size", OPENVINO_REF, cfg) is None


@pytest.mark.parametrize(
    ("field", "refused"),
    [
        pytest.param("chat_model", True, id="chat"),
        pytest.param("embedding_model", True, id="embedding"),
        pytest.param("reranker_model", True, id="rerank"),
        pytest.param("vision_model", False, id="vision-mlx-serves-no-vision"),
    ],
)
def test_the_refusal_follows_the_role_the_only_loader_serves(
    monkeypatch: pytest.MonkeyPatch, field: str, refused: bool
) -> None:
    _host(monkeypatch, MAC, EngineName.MLX)
    refusal = pick_refusal(field, MLX_REF, cfg)
    if refused:
        assert refusal is not None
        assert "Run lilbee engine prefer mlx" in refusal
    else:
        assert refusal is None


@pytest.mark.parametrize("field", ["embedding_model", "reranker_model"])
def test_a_non_chat_pick_that_only_ovms_loads_is_refused(
    monkeypatch: pytest.MonkeyPatch, field: str
) -> None:
    _host(monkeypatch, LINUX, EngineName.LLAMA, EngineName.OVMS)
    refusal = pick_refusal(field, OPENVINO_REF, cfg)
    assert refusal is not None
    assert "Run lilbee engine prefer ovms" in refusal


def test_the_settings_update_refuses_the_pick_and_keeps_the_role(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _host(monkeypatch, LINUX, EngineName.LLAMA, EngineName.OVMS)
    monkeypatch.setattr(cfg, "data_root", tmp_path)
    before = cfg.chat_model
    with pytest.raises(ValueError, match="Run lilbee engine prefer ovms"):
        appset.apply_settings_update({"chat_model": OPENVINO_REF})
    assert cfg.chat_model == before
    assert not (tmp_path / "config.toml").exists()


def test_the_tui_toasts_the_refusal_and_keeps_the_role(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _host(monkeypatch, LINUX, EngineName.LLAMA, EngineName.OVMS)
    monkeypatch.setattr(cfg, "data_root", tmp_path)
    toasts: list[str] = []
    host = SimpleNamespace(
        _reject_if_downloading=lambda value: False,
        notify=lambda message, severity: toasts.append(message),
    )
    set_active_model: Any = LilbeeApp.set_active_model
    before = cfg.chat_model
    assert set_active_model(host, "chat_model", OPENVINO_REF) is None
    assert "Run lilbee engine prefer ovms" in toasts[0]
    assert cfg.chat_model == before


def test_use_embedder_refuses_the_pick_before_it_downloads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _host(monkeypatch, LINUX, EngineName.LLAMA, EngineName.OVMS)
    with (
        patch.object(app_models, "pull_model_data") as pull,
        pytest.raises(ValueError, match="Run lilbee engine prefer ovms"),
    ):
        app_models.adopt_embedder(OPENVINO_REF)
    pull.assert_not_called()


def test_the_model_flag_refuses_the_pick_and_keeps_the_role(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _host(monkeypatch, LINUX, EngineName.LLAMA, EngineName.OVMS)
    before = cfg.chat_model
    with pytest.raises(typer.BadParameter, match="Run lilbee engine prefer ovms"):
        apply_overrides(model=OPENVINO_REF)
    assert cfg.chat_model == before
    assert not chat_model_overridden()


def test_the_model_flag_accepts_a_pick_that_other_engines_load(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _host(monkeypatch, LINUX, EngineName.LLAMA, EngineName.OVMS)
    monkeypatch.setattr(cfg, "chat_model", cfg.chat_model)
    try:
        apply_overrides(model=GGUF_REF)
        assert cfg.chat_model == GGUF_REF
        assert chat_model_overridden()
    finally:
        clear_overrides()

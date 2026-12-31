"""An engine that cannot load a model's architecture is refused, and no surface names it."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import Mock, patch

import pytest
from typer.testing import CliRunner

import lilbee.mcp_server as mcp_server
from lilbee.app import download_label, engine_choice, engine_service, status
from lilbee.catalog import runnable
from lilbee.catalog.models import CatalogModel
from lilbee.catalog.types import DeclaredArch, ModelFormat, ModelSource, ModelTask
from lilbee.cli import app as cli_app
from lilbee.cli import model as cli_model
from lilbee.cli.helpers import render_status_result
from lilbee.cli.tui.engine_commands import run_engine_command
from lilbee.cli.tui.widgets import catalog_detail
from lilbee.cli.tui.widgets.task_bar_controller import download_label as row_label
from lilbee.core import settings
from lilbee.core.client_text import (
    FULL_SIDE,
    client_words,
    for_client,
    full_text,
    split_text,
)
from lilbee.core.config import cfg
from lilbee.core.config.enums import EngineSetting
from lilbee.providers.fleet.engines import choice
from lilbee.providers.fleet.engines.base import EngineName
from lilbee.providers.fleet.engines.choice import (
    ADAPTERS,
    NoEngineError,
    PinError,
    listing_advice,
)
from lilbee.providers.fleet.engines.host_gate import HostGate
from lilbee.providers.fleet.host_caps import collect
from lilbee.providers.roles import WorkerRole
from lilbee.server.route_names import name_routes, name_tools
from lilbee.server.routes import engines as routes
from tests._litestar_test_client import create_test_client

REF = "BAAI/bge-small-en-v1.5#safetensors"
GGUF_REF = "org/Model-GGUF/m-Q4_K_M.gguf"
LINUX = collect(
    system="Linux", machine="x86_64", cpu_info={"flags": ["avx2"], "brand_raw": "Xeon"}, nvidia=None
)
_L, _MIS, _TEI = EngineName.LLAMA, EngineName.MISTRAL, EngineName.TEI
_BERT = DeclaredArch(ModelFormat.SAFETENSORS, model_type="bert", classes=("BertModel",))
_NOBODY = DeclaredArch(ModelFormat.SAFETENSORS, model_type="nosuch", classes=("NoSuchModel",))
_REFUSED = f"Engine mistral.rs does not support the architecture of {REF}. tei loads it."
_NO_TEI = f"{_REFUSED} Run lilbee engine install tei."
_PIN_FULL = "The record at /srv/pins/tei.json is broken"
_PIN_CLIENT = "The record is broken"


@pytest.fixture
def host(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """A Linux host; call it with the installed engines."""

    def _set(*names: EngineName) -> None:
        installed = {n: ADAPTERS[n].formats for n in EngineName if n in names}
        for module in (engine_choice, engine_service, download_label):
            monkeypatch.setattr(module, "installed_engines", lambda: installed)

    monkeypatch.setattr(runnable, "session_host", lambda: LINUX)
    monkeypatch.setattr(cfg, "data_root", tmp_path)
    monkeypatch.setattr(cfg, "preferred_engine", EngineSetting.AUTO)
    monkeypatch.setattr(cfg, "engine_choices", None)
    monkeypatch.setattr(cfg, "llama_server_path", "")
    monkeypatch.setattr(cfg, "embedding_model", REF)
    monkeypatch.setattr(cfg, "chat_model", "")
    monkeypatch.setattr(cfg, "vision_model", "")
    monkeypatch.setattr(cfg, "reranker_model", "")
    return _set


def _declares(monkeypatch: pytest.MonkeyPatch, arch: DeclaredArch | None) -> None:
    monkeypatch.setattr(engine_choice, "_installed_arch", lambda _config, _ref: arch)


def _stored() -> object:
    return settings.load(cfg.data_root).get("engine_choices")


def _refusal(name: str, role: WorkerRole | None = WorkerRole.EMBED) -> str:
    with pytest.raises(engine_service.EngineRefusedError) as raised:
        engine_service.use(REF, name, confirmed=True, role=role)
    return str(raised.value)


@pytest.mark.parametrize(
    ("installed", "text"),
    [
        pytest.param((_L, _MIS, _TEI), _REFUSED, id="lister-installed"),
        pytest.param((_L, _MIS), _NO_TEI, id="lister-missing"),
    ],
)
def test_an_engine_that_does_not_list_the_model_is_refused(
    host, monkeypatch: pytest.MonkeyPatch, installed: tuple[EngineName, ...], text: str
) -> None:
    host(*installed)
    _declares(monkeypatch, _BERT)
    assert _refusal("mistral.rs") == text
    assert _stored() is None


def test_a_model_that_no_engine_lists_names_no_engine(host, monkeypatch) -> None:
    host(_L, _MIS)
    _declares(monkeypatch, _NOBODY)
    assert _refusal("mistral.rs") == (
        f"Engine mistral.rs does not support the architecture of {REF}. "
        "No engine that can run on this computer supports it for embed."
    )


def test_a_choice_with_no_role_takes_the_role_of_the_installed_model(host, monkeypatch) -> None:
    host(_L, _MIS, _TEI)
    _declares(monkeypatch, _BERT)
    with patch.object(engine_choice, "ModelRegistry") as registry:
        registry.return_value.get_manifest.return_value.task = ModelTask.EMBEDDING
        assert _refusal("mistral.rs", role=None) == _REFUSED


@pytest.mark.parametrize(
    "declared",
    [
        pytest.param(None, id="unread"),
        pytest.param(DeclaredArch(ModelFormat.SAFETENSORS), id="states-nothing"),
    ],
)
def test_an_engine_is_kept_when_the_architecture_is_not_known(
    host, monkeypatch: pytest.MonkeyPatch, declared: DeclaredArch | None
) -> None:
    host(_L, _MIS, _TEI)
    _declares(monkeypatch, declared)
    engine_service.use(REF, "mistral.rs", confirmed=True, role=WorkerRole.EMBED)
    assert json.loads(str(_stored())) == {REF: "mistral.rs"}


def test_a_listed_engine_is_stored(host, monkeypatch: pytest.MonkeyPatch) -> None:
    host(_L, _MIS, _TEI)
    _declares(monkeypatch, _BERT)
    engine_service.use(REF, "tei", confirmed=True, role=WorkerRole.EMBED)
    assert json.loads(str(_stored())) == {REF: "tei"}


def test_a_role_that_the_engine_gates_is_not_judged_by_the_list(host, monkeypatch) -> None:
    host(_L, _MIS, _TEI)
    _declares(monkeypatch, _BERT)
    installed = {name: ADAPTERS[name].formats for name in (_L, _MIS, _TEI)}
    assert WorkerRole.RERANK not in ADAPTERS[_MIS].served_roles
    assert engine_choice.refusal_for(cfg, REF, _MIS, WorkerRole.RERANK, installed) == ""


def test_a_set_llama_server_keeps_llama_cpp_beside_the_listers(host, monkeypatch) -> None:
    host(_L, _MIS)
    monkeypatch.setattr(cfg, "llama_server_path", "/opt/llama-server")
    assert engine_choice._with_custom_build(cfg, frozenset({_MIS})) == {_MIS, _L}
    assert engine_choice._with_custom_build(cfg, frozenset()) == frozenset()
    monkeypatch.setattr(cfg, "llama_server_path", "")
    assert engine_choice._with_custom_build(cfg, frozenset({_MIS})) == {_MIS}


def test_a_saved_choice_that_cannot_load_the_model_gives_the_listed_engine(
    host, monkeypatch: pytest.MonkeyPatch
) -> None:
    host(_L, _MIS, _TEI)
    _declares(monkeypatch, _BERT)
    cfg.engine_choices = json.dumps({REF: "mistral.rs"})
    chosen = engine_choice.resolve_engines(cfg).choices[WorkerRole.EMBED]
    assert chosen.name == _TEI
    cause = f"Engine mistral.rs does not support the architecture of {REF}."
    assert chosen.notice == f"{cause} Using tei."


@pytest.mark.parametrize("asked", ["saved", "preferred"])
def test_a_choice_with_no_lister_installed_gives_a_plain_sentence(
    host, monkeypatch: pytest.MonkeyPatch, asked: str
) -> None:
    host(_L, _MIS)
    _declares(monkeypatch, _BERT)
    if asked == "saved":
        cfg.engine_choices = json.dumps({REF: "mistral.rs"})
    else:
        cfg.preferred_engine = EngineSetting.MISTRAL
    with pytest.raises(NoEngineError) as raised:
        engine_choice.engine_for_role(WorkerRole.EMBED, REF, cfg)
    assert "tei loads it. Run lilbee engine install tei." in str(raised.value)


def test_the_no_engine_for_the_format_notice_names_an_engine_to_install(host, monkeypatch) -> None:
    host(_L)
    _declares(monkeypatch, None)
    notice = engine_choice.resolve_engines(cfg).choices[WorkerRole.EMBED].notice
    assert notice == (
        f"For embed: No installed engine loads the safetensors format of {REF}. "
        "mistral.rs or tei loads it. Run lilbee engine install mistral.rs."
    )


def test_advice_for_an_installed_lister_names_no_install() -> None:
    installed = {_TEI: ADAPTERS[_TEI].formats}
    assert listing_advice(frozenset({_TEI}), installed, LINUX, None) == "tei loads it."


def test_advice_with_no_role_and_no_lister_names_no_role() -> None:
    assert listing_advice(frozenset(), {}, LINUX, None) == (
        "No engine that can run on this computer supports it."
    )


def _break_the_pins(monkeypatch: pytest.MonkeyPatch) -> None:
    broken = for_client(PinError(_PIN_FULL), _PIN_CLIENT)
    monkeypatch.setattr(choice, "pin_lock", Mock(side_effect=broken))


def _keeps_both_sides(text: str) -> None:
    assert _PIN_CLIENT in text
    assert _PIN_FULL not in text
    assert _PIN_FULL in full_text(text)


def test_a_refusal_keeps_the_cause_of_a_broken_pin_from_a_client(host, monkeypatch) -> None:
    host(_L, _MIS)
    _declares(monkeypatch, _BERT)
    _break_the_pins(monkeypatch)
    with pytest.raises(engine_service.EngineRefusedError) as raised:
        engine_service.use(REF, "mistral.rs", confirmed=True, role=WorkerRole.EMBED)
    assert _PIN_FULL in str(raised.value)
    assert _PIN_FULL not in client_words(raised.value)
    assert _PIN_CLIENT in client_words(raised.value)


def test_a_refusal_keeps_the_cause_of_this_computer_from_a_client(host, monkeypatch) -> None:
    host(_L, _MIS, _TEI)
    _declares(monkeypatch, _BERT)
    gate = HostGate(False, split_text(_PIN_FULL, _PIN_CLIENT))
    monkeypatch.setattr(engine_choice, "host_answer", lambda _name, _host: gate)
    installed = {name: ADAPTERS[name].formats for name in (_L, _MIS, _TEI)}
    text = engine_choice.refusal_for(cfg, REF, _MIS, WorkerRole.EMBED, installed)
    assert text.startswith("Engine mistral.rs cannot run on this computer. ")
    _keeps_both_sides(text)


@pytest.mark.parametrize("outdated", [False, True], ids=["missing", "outdated"])
def test_the_format_notice_keeps_the_cause_of_a_broken_pin_from_a_client(
    host, monkeypatch: pytest.MonkeyPatch, outdated: bool
) -> None:
    host(_L)
    _declares(monkeypatch, None)
    _break_the_pins(monkeypatch)
    old = {_MIS} if outdated else set()
    monkeypatch.setattr(engine_choice, "outdated_engines", lambda _installed: old)
    notice = engine_choice.resolve_engines(cfg).choices[WorkerRole.EMBED].notice
    assert notice is not None
    assert ("build is not the one this lilbee uses" in notice) is outdated
    _keeps_both_sides(notice)


def _status_row(monkeypatch: pytest.MonkeyPatch) -> status.ServingStatus:
    monkeypatch.setattr(status, "routes_native", lambda _model: True)
    monkeypatch.setattr("lilbee.providers.serving.role_engine", lambda _role: None)
    monkeypatch.setattr("lilbee.providers.serving.routes_native", lambda _model: True)
    (row,) = status.serving_roles()
    return row


def test_status_says_why_a_role_has_no_engine(host, monkeypatch: pytest.MonkeyPatch) -> None:
    host(_L)
    _declares(monkeypatch, _BERT)
    row = _status_row(monkeypatch)
    assert row.notice is not None
    assert row.notice.startswith(
        f"For embed: No installed engine loads the architecture of {REF}. tei loads it."
    )
    result = status.gather_status()
    result.serving = [row]
    lines = [str(line) for line in render_status_result(result)]
    assert any("Embed engine" in line and row.notice in line for line in lines)
    assert not any("unknown unknown" in line for line in lines)


def test_status_gives_no_notice_for_a_role_with_an_engine(host, monkeypatch) -> None:
    host(_L, _TEI)
    _declares(monkeypatch, _BERT)
    monkeypatch.setattr("lilbee.providers.serving.routes_native", lambda _model: True)
    monkeypatch.setattr("lilbee.providers.serving.role_engine", lambda _role: ADAPTERS[_TEI])
    (row,) = status.serving_roles()
    assert row.notice is None


@pytest.mark.parametrize("surface", ["rest", "mcp"])
def test_the_status_notice_names_the_route_or_the_tool(
    host, monkeypatch: pytest.MonkeyPatch, surface: str
) -> None:
    host(_L)
    _declares(monkeypatch, _BERT)
    notice = _status_row(monkeypatch).notice
    assert notice is not None
    if surface == "mcp":
        shown = mcp_server.status()["serving"][0]["notice"]
        assert shown == name_tools(notice, http_mounted=False)
    else:
        from lilbee.server import handlers

        response = _run(handlers.status())
        shown = response.serving[0].notice
        assert shown == name_routes(notice)
    assert shown != notice


@pytest.mark.parametrize("surface", ["cli", "cli-json", "rest", "mcp"])
def test_only_the_terminal_shows_the_cause_in_the_status_notice(
    host, monkeypatch: pytest.MonkeyPatch, surface: str
) -> None:
    host(_L)
    _declares(monkeypatch, _BERT)
    _break_the_pins(monkeypatch)
    row = _status_row(monkeypatch)
    result = status.gather_status()
    result.serving = [row]
    if surface == "cli":
        shown = "\n".join(str(line) for line in render_status_result(result))
    elif surface == "cli-json":
        shown = str(result.model_dump(context=FULL_SIDE)["serving"][0]["notice"])
    elif surface == "mcp":
        shown = mcp_server.status()["serving"][0]["notice"]
    else:
        from lilbee.server import handlers

        shown = str(_run(handlers.status()).serving[0].notice)
    in_the_terminal = surface.startswith("cli")
    assert (_PIN_FULL in shown) is in_the_terminal
    assert (_PIN_CLIENT in shown) is not in_the_terminal


def _run(coroutine: Any) -> Any:
    import asyncio

    return asyncio.run(coroutine)


@pytest.mark.parametrize("surface", ["cli", "rest", "mcp", "slash"])
def test_every_write_surface_refuses(host, monkeypatch: pytest.MonkeyPatch, surface: str) -> None:
    host(_L, _MIS, _TEI)
    _declares(monkeypatch, _BERT)
    monkeypatch.setattr(cfg, "allow_http_engines", True)
    monkeypatch.setattr(cfg, "mcp_engines_enabled", True)
    monkeypatch.setenv("LILBEE_DATA", str(cfg.data_root))
    if surface == "cli":
        result = CliRunner().invoke(
            cli_app, ["--json", "engine", "use", "embed", REF, "mistral.rs", "--yes"]
        )
        assert result.exit_code == 1
        text = json.loads(result.stdout.strip().splitlines()[-1])["error"]
    elif surface == "rest":
        with create_test_client([routes.engine_use_route], debug=False) as client:
            res = client.put(
                "/api/engines/roles/embed", json={"model": REF, "engine": "mistral.rs"}
            )
        assert res.status_code == 422
        text = res.json()["detail"]
    elif surface == "mcp":
        text = mcp_server.engine_use_tool(WorkerRole.EMBED, REF, "mistral.rs")["error"]
    else:
        out = run_engine_command(f"use embed {REF} mistral.rs")
        assert not out.ok
        text = out.text
    assert text.startswith(f"Engine mistral.rs does not support the architecture of {REF}.")
    assert _stored() is None


@pytest.fixture
def pulled(host, monkeypatch: pytest.MonkeyPatch):
    """A model that is not on disk; the Hub states it is a BERT."""
    config = {"model_type": "bert", "architectures": ["BertModel"]}
    monkeypatch.setattr(
        engine_service,
        "read_model_config",
        lambda repo: config if repo == "BAAI/bge-small-en-v1.5" else None,
    )
    monkeypatch.setattr(cfg, "embedding_model", "")
    return host


@pytest.mark.parametrize(
    "installed",
    [
        pytest.param((_L, _MIS, _TEI), id="lister-installed"),
        pytest.param((_L, _MIS), id="lister-missing"),
    ],
)
def test_the_pull_label_names_an_engine_that_lists_the_model(
    pulled, installed: tuple[EngineName, ...]
) -> None:
    pulled(*installed)
    assert download_label.pull_wire_fields(REF, ModelSource.NATIVE)["engine"] == "tei"
    assert download_label.describe_download(REF).endswith("safetensors · tei")


def test_the_pull_label_skips_a_saved_engine_that_cannot_load_the_model(pulled) -> None:
    pulled(_L, _MIS, _TEI)
    cfg.engine_choices = json.dumps({REF: "mistral.rs"})
    assert download_label.pull_target(REF).engine == "tei"


def test_the_pull_label_keeps_a_saved_engine_that_loads_the_model(pulled) -> None:
    pulled(_L, _MIS, _TEI)
    cfg.engine_choices = json.dumps({REF: "tei"})
    assert download_label.pull_target(REF).engine == "tei"


def test_the_hub_is_not_asked_for_a_gguf_pull(host, monkeypatch: pytest.MonkeyPatch) -> None:
    host(_L)
    monkeypatch.setattr(download_label, "hub_declared", _never_asked)
    assert download_label.pull_target(GGUF_REF).engine == "llama.cpp"


def _never_asked(_repo: str, _fmt: ModelFormat) -> DeclaredArch:
    raise AssertionError("the Hub was asked")


def test_a_saved_name_that_no_build_ships_is_named_as_saved(pulled) -> None:
    pulled(_L, _TEI)
    cfg.engine_choices = json.dumps({REF: "nonesuch"})
    assert download_label.pull_target(REF).engine == "nonesuch"


def test_the_app_download_label_reads_what_the_catalog_row_states(pulled) -> None:
    pulled(_L, _MIS, _TEI)
    model = CatalogModel(
        hf_repo="BAAI/bge-small-en-v1.5",
        gguf_filename="",
        size_gb=0.1,
        min_ram_gb=1.0,
        description="",
        featured=False,
        downloads=0,
        task=ModelTask.EMBEDDING,
        format=ModelFormat.SAFETENSORS,
        model_type="bert",
        classes=("BertModel",),
    )
    assert row_label(model).endswith("safetensors · tei")


def _rows(role: WorkerRole | None = WorkerRole.EMBED) -> list[str]:
    return [option.name for option in engine_service.engine_options(REF, role=role)]


@pytest.mark.parametrize("installed", [(_L, _MIS, _TEI), (_L,)])
def test_the_picker_has_no_row_for_an_engine_that_does_not_list_the_model(
    host, monkeypatch: pytest.MonkeyPatch, installed: tuple[EngineName, ...]
) -> None:
    host(*installed)
    _declares(monkeypatch, _BERT)
    rows = _rows()
    assert str(_TEI) in rows
    assert str(_MIS) not in rows


def test_the_picker_keeps_each_engine_when_the_architecture_is_not_known(
    host, monkeypatch: pytest.MonkeyPatch
) -> None:
    host(_L, _MIS, _TEI)
    _declares(monkeypatch, None)
    assert {str(_MIS), str(_TEI)} <= set(_rows())


def test_a_refusal_for_an_engine_the_host_cannot_run_gives_the_host_reason(
    host, monkeypatch: pytest.MonkeyPatch
) -> None:
    host(_L, _MIS, _TEI)
    _declares(monkeypatch, _BERT)
    refused = HostGate(False, "No build exists for this computer.")
    monkeypatch.setattr(engine_choice, "host_answer", lambda _name, _host: refused)
    monkeypatch.setattr(engine_choice, "_listing_engines", lambda *_args: frozenset())
    text = engine_choice.refusal_for(cfg, REF, _TEI, WorkerRole.EMBED, {})
    assert text == "Engine tei cannot run on this computer. No build exists for this computer."


def test_the_role_of_a_choice_decides_which_architectures_count(host, monkeypatch) -> None:
    host(_L, _MIS, _TEI)
    chat_only = DeclaredArch(
        ModelFormat.SAFETENSORS, model_type="llama", classes=("LlamaForCausalLM",)
    )
    _declares(monkeypatch, chat_only)
    with pytest.raises(engine_service.EngineRefusedError, match="does not support"):
        engine_service.use_for_role(WorkerRole.EMBED, REF, "mistral.rs", confirmed=True)
    assert _stored() is None


def _chat_only(monkeypatch: pytest.MonkeyPatch) -> DeclaredArch:
    """An architecture that mistral.rs lists for chat and not for embed; nothing is on disk."""
    _declares(monkeypatch, None)
    return DeclaredArch(ModelFormat.SAFETENSORS, model_type="phi3", classes=("Phi3ForCausalLM",))


def test_the_picker_of_a_new_model_reads_the_role_and_the_stated_architecture(
    host, monkeypatch: pytest.MonkeyPatch
) -> None:
    host(_L, _MIS, _TEI)
    declared = _chat_only(monkeypatch)
    options = engine_service.engine_options(REF, role=WorkerRole.EMBED, declared=declared)
    assert str(_MIS) not in [option.name for option in options]


def test_the_label_of_a_new_model_reads_the_role_of_a_saved_engine(
    host, monkeypatch: pytest.MonkeyPatch
) -> None:
    host(_L, _MIS, _TEI)
    declared = _chat_only(monkeypatch)
    cfg.engine_choices = json.dumps({REF: "mistral.rs"})
    target = download_label.download_target(REF, WorkerRole.EMBED, declared=declared)
    assert target.engine != str(_MIS)


def test_a_set_llama_server_keeps_llama_cpp_among_the_listing_names(host, monkeypatch) -> None:
    host(_L, _MIS)
    monkeypatch.setattr(engine_choice, "lists", lambda adapter, *_: adapter.name == _MIS)
    names = [str(_L), str(_MIS)]
    declared = DeclaredArch(gguf="mamba")

    def listed() -> list[str]:
        return engine_choice.listing_names(cfg, GGUF_REF, names, WorkerRole.CHAT, declared)

    assert listed() == [str(_MIS)]
    monkeypatch.setattr(cfg, "llama_server_path", "/opt/llama-server")
    assert listed() == names


@pytest.mark.parametrize(
    ("arch", "shown"),
    [pytest.param("mamba", True, id="listed"), pytest.param("bert", False, id="not-listed")],
)
def test_a_missing_engine_has_a_row_only_when_it_lists_the_gguf_model(
    host, arch: str, shown: bool
) -> None:
    host(_L)
    options = engine_service.engine_options(
        GGUF_REF, role=WorkerRole.CHAT, declared=DeclaredArch(gguf=arch)
    )
    assert (str(_MIS) in [option.name for option in options]) is shown


def test_the_pull_progress_line_names_an_engine_that_lists_the_model(
    pulled, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    pulled(_L, _MIS, _TEI)
    monkeypatch.setenv("COLUMNS", "200")
    with (
        patch.object(cli_model, "pull_model_data", side_effect=KeyboardInterrupt),
        pytest.raises(KeyboardInterrupt),
    ):
        cli_model._pull_interactive_progress(REF, ModelSource.NATIVE, allow_unsupported=False)
    assert f"Downloading {REF} \u00b7 safetensors \u00b7 tei" in capsys.readouterr().err


def test_the_detail_panel_names_a_missing_engine_that_lists_the_model(host) -> None:
    host(_L)
    model = CatalogModel(
        hf_repo="BAAI/bge-small-en-v1.5",
        gguf_filename="",
        size_gb=0.1,
        min_ram_gb=1.0,
        description="",
        featured=False,
        downloads=0,
        task=ModelTask.EMBEDDING,
        format=ModelFormat.SAFETENSORS,
        model_type="bert",
        classes=("BertModel",),
    )
    line = catalog_detail._format_engine(model, ModelFormat.SAFETENSORS).plain
    assert str(_TEI) in line
    assert str(_MIS) not in line

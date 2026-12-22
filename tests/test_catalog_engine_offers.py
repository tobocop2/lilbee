"""The catalog offers the models of every engine that the fleet planner knows."""

from __future__ import annotations

import dataclasses

import pytest

from lilbee.app.services import get_services
from lilbee.catalog import query as _query
from lilbee.catalog import runnable
from lilbee.catalog.models import CatalogModel, HfPage
from lilbee.catalog.query import get_catalog
from lilbee.catalog.runnable import TASK_ROLE, EngineOffer, EngineState
from lilbee.catalog.types import ModelFormat, ModelTask
from lilbee.cli.tui.screens.catalog_utils import catalog_to_row
from lilbee.core.config import cfg
from lilbee.core.config.enums import EngineSetting
from lilbee.providers.fleet import host_caps
from lilbee.providers.fleet.engines import LLAMA, choice
from lilbee.providers.fleet.engines.base import EngineName
from lilbee.providers.fleet.engines.choice import ADAPTERS, install_offer

MAC = host_caps.collect(system="Darwin", machine="arm64", cpu_info={}, nvidia=None, mac_ver="14.5")
LINUX = host_caps.collect(
    system="Linux", machine="x86_64", cpu_info={"flags": ["avx2"]}, nvidia=None
)

# One case for each engine whose models come from the Hub, and each task that it serves.
# Lemonade lists its models from its own list.
CASES = [
    pytest.param(name, task, id=f"{name}-{task}")
    for name, adapter in ADAPTERS.items()
    for task, role in TASK_ROLE.items()
    if role in adapter.served_roles and name is not EngineName.LEMONADE
]


def _host_for(name: EngineName) -> host_caps.HostCaps:
    """The first host that lets *name* run and lets it be installed."""
    adapter = ADAPTERS[name]
    return next(h for h in (MAC, LINUX) if adapter.host_gate(h).ok and install_offer(adapter, h).ok)


def _world(monkeypatch: pytest.MonkeyPatch, name: EngineName, *, installed: bool) -> list[str]:
    """Set *name* installed or only installable on its host; return the formats the Hub is asked."""
    host = _host_for(name)
    here = {str(name)} if installed else set()
    monkeypatch.setattr(
        choice, "_is_installed", lambda n, adapter, store: bool(adapter.bundled) or str(n) in here
    )
    monkeypatch.setattr(runnable, "session_host", lambda: host)
    monkeypatch.setattr(runnable, "_read_host", lambda: host)
    monkeypatch.setattr(_query, "get_picks", lambda **_: [])
    asked: list[str] = []

    def _fetch(**kwargs: object) -> HfPage:
        asked.append(str(kwargs["fmt"]))
        return HfPage(models=[], next_cursor=None)

    monkeypatch.setattr(get_services().hf_client, "fetch_models", _fetch)
    return asked


def test_the_cases_cover_every_engine_with_a_hub_format() -> None:
    assert {c.values[0] for c in CASES} == set(ADAPTERS) - {EngineName.LEMONADE}
    assert len(CASES) > 8


@pytest.mark.parametrize("state_installed", [True, False], ids=["installed", "installable"])
@pytest.mark.parametrize(("name", "task"), CASES)
def test_the_hub_scan_asks_for_every_format_the_engine_loads(
    monkeypatch: pytest.MonkeyPatch, name: EngineName, task: ModelTask, state_installed: bool
) -> None:
    asked = _world(monkeypatch, name, installed=state_installed)
    get_catalog(task=task, hf_client=get_services().hf_client)
    wanted = {str(f) for f in ADAPTERS[name].formats if f is not ModelFormat.XDNA}
    assert wanted <= set(asked)


def test_an_engine_with_only_a_list_of_its_own_adds_no_hub_format(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked = _world(monkeypatch, EngineName.LEMONADE, installed=True)
    get_catalog(task=ModelTask.CHAT, hf_client=get_services().hf_client)
    assert ModelFormat.XDNA not in asked
    assert asked


def test_an_engine_that_does_not_serve_the_task_adds_no_format() -> None:
    offers = [
        EngineOffer(LLAMA, EngineState.INSTALLED),
        EngineOffer(ADAPTERS[EngineName.TEI], EngineState.INSTALLED),
    ]
    assert _query._scan_formats(offers, MAC, ModelTask.CHAT) == [ModelFormat.GGUF]
    assert _query._scan_formats(offers, MAC, ModelTask.EMBEDDING) == [
        ModelFormat.GGUF,
        ModelFormat.SAFETENSORS,
    ]


def _model(fmt: ModelFormat, task: ModelTask) -> CatalogModel:
    return CatalogModel(
        hf_repo="org/some-model",
        gguf_filename="model.bin",
        size_gb=1.0,
        min_ram_gb=2.0,
        description="",
        featured=False,
        downloads=1,
        task=task,
        format=fmt,
        formats=frozenset({fmt}),
    )


@pytest.mark.parametrize(("name", "task"), CASES)
def test_a_row_of_the_selected_engine_carries_that_engine(
    monkeypatch: pytest.MonkeyPatch, name: EngineName, task: ModelTask
) -> None:
    role = TASK_ROLE[task]
    serving_formats = {f for f in ADAPTERS[name].formats if name in choice.serving_engines(f, role)}
    _world(monkeypatch, name, installed=True)
    monkeypatch.setattr(cfg, "preferred_engine", EngineSetting(str(name)))
    fmt = next(f for f in sorted(ADAPTERS[name].formats) if f in serving_formats)
    row = catalog_to_row(_model(fmt, task), False)
    assert row.engine == str(name)


def test_a_row_of_an_engine_with_no_hub_format_says_so(monkeypatch: pytest.MonkeyPatch) -> None:
    _world(monkeypatch, EngineName.LEMONADE, installed=True)
    row = catalog_to_row(
        dataclasses.replace(_model(ModelFormat.XDNA, ModelTask.CHAT), hf_repo="name:tag"), False
    )
    assert row.engine == str(EngineName.LEMONADE)


def test_a_row_never_names_an_engine_that_does_not_serve_its_role(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from lilbee.app import engine_service
    from lilbee.providers.roles import WorkerRole

    _world(monkeypatch, EngineName.TEI, installed=True)
    monkeypatch.setattr(cfg, "preferred_engine", EngineSetting(str(EngineName.TEI)))
    ref = "org/some-model#safetensors"
    chat, _ = engine_service.format_engine(ref, None, WorkerRole.CHAT)
    embed, _ = engine_service.format_engine(ref, None, WorkerRole.EMBED)
    assert chat != str(EngineName.TEI)
    assert embed == str(EngineName.TEI)

"""The pull callers name the engine of their container's config, not the global config's."""

from __future__ import annotations

import dataclasses
import json
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
from litestar.exceptions import HTTPException

from lilbee.app.engine_choice import EngineBook
from lilbee.app.services import get_services
from lilbee.catalog import runnable
from lilbee.catalog.compat import UnsupportedArchError
from lilbee.catalog.models import CatalogModel
from lilbee.catalog.types import ModelTask
from lilbee.core.config import Config, cfg
from lilbee.core.config.enums import EngineSetting
from lilbee.providers.fleet.engines import choice
from lilbee.providers.fleet.engines.base import EngineName
from lilbee.providers.fleet.host_caps import collect
from lilbee.server import handlers
from tests._async_wait import wait_for_pull_check
from tests._lilbee_app_test_host import LilbeeAppHost
from tests.conformance.fake_adapter import BundledFakeAdapter

REF = "org/repo/file.gguf"


class _GlobalEngine(BundledFakeAdapter):
    name = "llama.cpp"
    formats = frozenset({"gguf"})
    architectures = frozenset({"global_arch"})


class _LibraryEngine(BundledFakeAdapter):
    name = "openvino"
    formats = frozenset({"gguf"})
    architectures = frozenset({"library_arch"})


GLOBAL_ENGINE = _GlobalEngine()
LIBRARY_ENGINE = _LibraryEngine()


@pytest.fixture(autouse=True)
def _two_engines(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        runnable,
        "session_host",
        lambda: collect(system="Darwin", machine="arm64", cpu_info={}, nvidia=None),
    )
    monkeypatch.setitem(choice.ADAPTERS, EngineName.LLAMA, GLOBAL_ENGINE)  # type: ignore[arg-type]
    monkeypatch.setitem(choice.ADAPTERS, EngineName.OPENVINO, LIBRARY_ENGINE)  # type: ignore[arg-type]


@pytest.fixture
def library_book() -> EngineBook:
    """The engine book of a container whose config names an engine the global config does not."""
    library = Config()
    library.preferred_engine = EngineSetting.OPENVINO
    library.engine_choices = json.dumps({REF: "openvino"})
    assert cfg.preferred_engine is EngineSetting.AUTO
    assert cfg.engine_choices is None
    return EngineBook(library)


def test_the_two_configs_name_different_engines(library_book: EngineBook) -> None:
    assert library_book.for_ref(REF) is LIBRARY_ENGINE
    assert EngineBook(cfg).for_ref(REF) is GLOBAL_ENGINE


@pytest.mark.asyncio
async def test_the_mcp_pull_error_lists_the_architectures_the_error_carries(
    monkeypatch: pytest.MonkeyPatch, library_book: EngineBook
) -> None:
    from lilbee import mcp_server

    def _raise(*_a: object, **_kw: object) -> object:
        raise UnsupportedArchError(REF, "kimi_k2", frozenset({"library_arch"}))

    monkeypatch.setattr("lilbee.app.models.pull_model_data", _raise)
    monkeypatch.setattr(mcp_server, "get_services", lambda: SimpleNamespace(engines=library_book))
    result = await mcp_server.model_pull(model=REF)
    assert result["error"]["supported_examples"] == ["library_arch"]
    assert result["error"]["total_supported"] == 1


@pytest.mark.asyncio
async def test_the_rest_pull_refusal_lists_the_architectures_the_error_carries(
    monkeypatch: pytest.MonkeyPatch, library_book: EngineBook
) -> None:
    manager = MagicMock()
    manager.enforce_arch_compat.side_effect = UnsupportedArchError(
        REF, "kimi_k2", frozenset({"library_arch"})
    )
    monkeypatch.setattr(
        "lilbee.server.handlers.models.get_services",
        lambda: SimpleNamespace(model_manager=manager, engines=library_book),
    )
    with pytest.raises(HTTPException) as excinfo:
        await handlers.enforce_pull_arch_compat(REF, source="native")
    assert excinfo.value.extra["supported_examples"] == ["library_arch"]
    assert excinfo.value.extra["total_supported"] == 1


class _Host(LilbeeAppHost):
    pass


async def test_the_catalog_screen_resolves_the_file_with_the_container_engine(
    monkeypatch: pytest.MonkeyPatch, library_book: EngineBook
) -> None:
    from lilbee.catalog.download import PullPlan
    from lilbee.cli.tui.screens import catalog as catalog_screen
    from lilbee.cli.tui.screens.catalog import CatalogScreen

    model = CatalogModel(
        hf_repo=REF,
        gguf_filename="model.gguf",
        size_gb=1.0,
        min_ram_gb=2.0,
        description="",
        featured=False,
        downloads=0,
        task=ModelTask.CHAT,
    )
    async with _Host().run_test(size=(120, 40)) as pilot:
        screen = CatalogScreen()
        await pilot.app.push_screen(screen)
        await pilot.pause()
        seen: list[object] = []

        def _plan(entry: CatalogModel, _models_dir: object, engine: object, _token: object) -> Any:
            seen.append(engine)
            return PullPlan(entry.hf_repo)

        monkeypatch.setattr(catalog_screen, "plan_pull", _plan)
        # The screen's mount-time grid refresh can still run after this patch, and it reads
        # the other services too, so the stand-in keeps every service and swaps only the engines.
        services = dataclasses.replace(get_services(), engines=library_book)
        monkeypatch.setattr(catalog_screen, "get_services", lambda: services)
        monkeypatch.setattr(screen, "_enqueue_download", lambda _m: None)
        monkeypatch.setattr(screen, "notify", lambda *_a, **_kw: None)
        screen._install_model(model)
        await wait_for_pull_check(screen.app)
        assert seen == [LIBRARY_ENGINE]

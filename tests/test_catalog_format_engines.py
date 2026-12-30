"""The catalog rows carry the engine of each format, from the same service the TUI reads."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import asdict
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from lilbee.app import engine_service
from lilbee.app.engine_service import EngineOption, EngineReads
from lilbee.catalog import CatalogResult, enrich_catalog, hf_client, runnable
from lilbee.catalog.compat import LayoutProbes
from lilbee.catalog.models import CatalogModel
from lilbee.catalog.types import ModelFormat, ModelSource, ModelTask
from lilbee.cli.tui.format_rows import format_rows
from lilbee.modelhub.model_manager.types import RemoteModel
from lilbee.providers.fleet.engines import choice
from lilbee.providers.fleet.engines.base import EngineName
from lilbee.providers.fleet.host_caps import collect
from lilbee.server.handlers import models as handlers
from lilbee.server.routes.models import models_catalog_route
from tests._litestar_test_client import create_test_client
from tests.conftest import make_mock_services
from tests.test_engine_surfaces import _isolated  # noqa: F401


def _probes() -> LayoutProbes:
    """Layout probes for rows built without a fit budget, which never read a header."""
    return MagicMock(spec=LayoutProbes)


def _no_hub_reads(monkeypatch: pytest.MonkeyPatch) -> None:
    """Answer the two Hub reads that sizing a safetensors encoder row makes."""
    monkeypatch.setattr(hf_client, "read_parameter_count", lambda *_a, **_kw: {"F16": 1 << 30})
    monkeypatch.setattr(hf_client, "read_model_config", lambda *_a, **_kw: {})


ALL_FORMATS = frozenset({ModelFormat.GGUF, ModelFormat.MLX, ModelFormat.SAFETENSORS})


def _model(repo: str = "acme/two", formats: frozenset[ModelFormat] = ALL_FORMATS) -> CatalogModel:
    """An embedding row: its sizes come from the catalog, so building TUI rows reads no Hub."""
    return CatalogModel(
        hf_repo=repo,
        gguf_filename="*.gguf",
        size_gb=2.0,
        min_ram_gb=2.0,
        description="",
        featured=False,
        downloads=10,
        task=ModelTask.EMBEDDING,
        formats=formats,
    )


@pytest.fixture(autouse=True)
def _services() -> Iterator[None]:
    from lilbee.app import services as svc_mod

    svc_mod.set_services(make_mock_services())
    handlers._hosted_cache.clear()
    with patch.object(handlers, "get_families", return_value=[]):
        yield
    svc_mod.set_services(None)


def _catalog(models: list[CatalogModel]) -> dict[str, Any]:
    result = CatalogResult(total=len(models), limit=20, offset=0, models=models, has_more=False)
    with (
        patch.object(handlers, "get_catalog", return_value=result),
        create_test_client([models_catalog_route], debug=False) as client,
    ):
        res = client.get("/api/models/catalog", params={"source": "native"})
    assert res.status_code == 200
    return res.json()


def _option_json(option: EngineOption) -> dict[str, Any]:
    fields = asdict(option)
    del fields["auto_now"]
    return fields


def _linux_cpu_host(monkeypatch: pytest.MonkeyPatch) -> None:
    host = collect(system="Linux", machine="x86_64", cpu_info={"flags": ["avx2"]}, nvidia=None)
    monkeypatch.setattr(runnable, "session_host", lambda: host)


def test_a_native_row_names_the_engine_of_each_format() -> None:
    body = _catalog([_model()])
    (row,) = body["models"]
    by_format = {entry["format"]: entry for entry in row["format_engines"]}
    assert list(by_format) == row["formats"] == ["gguf", "mlx", "safetensors"]
    assert by_format["gguf"] == {"format": "gguf", "engine": "llama.cpp", "missing": None}
    assert by_format["mlx"] == {"format": "mlx", "engine": "mlx", "missing": None}


def test_a_format_whose_engine_has_no_build_names_the_option_to_install_first(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _linux_cpu_host(monkeypatch)
    (row,) = _catalog([_model()])["models"]
    missing = {e["format"]: e["missing"] for e in row["format_engines"]}
    assert missing["gguf"] is None
    assert missing["safetensors"] is not None
    assert missing["safetensors"]["installed"] is False
    assert set(missing["safetensors"]) == set(_option_json(EngineOption("x")))


def test_the_catalog_rows_equal_the_rows_the_tui_picker_builds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _linux_cpu_host(monkeypatch)
    _no_hub_reads(monkeypatch)
    model = _model()
    (row,) = _catalog([model])["models"]
    route_rows = {e["format"]: e for e in row["format_engines"]}
    tui_rows = {r.fmt.value: r for r in format_rows(model, None, _probes())}
    assert route_rows.keys() == tui_rows.keys() == {"gguf", "mlx", "safetensors"}
    for fmt, tui in tui_rows.items():
        assert route_rows[fmt]["engine"] == tui.engine
        expected = None if tui.missing is None else _option_json(tui.missing)
        assert route_rows[fmt]["missing"] == expected
    assert any(r.missing is not None for r in tui_rows.values())


def test_the_catalog_page_reads_the_engines_on_disk_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: dict[str, int] = {"builds": 0, "installed": 0}
    real_builds, real_installed = engine_service.builds, engine_service.installed_engines

    def builds(*args: Any, **kwargs: Any) -> Any:
        calls["builds"] += 1
        return real_builds(*args, **kwargs)

    def installed() -> Any:
        calls["installed"] += 1
        return real_installed()

    monkeypatch.setattr(engine_service, "builds", builds)
    monkeypatch.setattr(engine_service, "installed_engines", installed)
    body = _catalog([_model("acme/one"), _model("acme/two"), _model("acme/three")])
    assert [len(r["format_engines"]) for r in body["models"]] == [3, 3, 3]
    assert calls == {"builds": 1, "installed": 1}


def test_the_tui_picker_reads_the_engines_on_disk_once(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = {"builds": 0}
    real_builds = engine_service.builds

    def builds(*args: Any, **kwargs: Any) -> Any:
        calls["builds"] += 1
        return real_builds(*args, **kwargs)

    monkeypatch.setattr(engine_service, "builds", builds)
    _no_hub_reads(monkeypatch)
    assert len(format_rows(_model(), None, _probes())) == 3
    assert calls == {"builds": 1}


def test_the_options_follow_the_reads_they_are_given() -> None:
    nothing = EngineReads(installed={}, offered={}, backends={})
    first, *rest = engine_service.engine_options("acme/two", nothing)
    assert first.auto_now is None
    assert rest
    assert not any(option.installed for option in rest)


def test_an_installed_build_shows_its_backend_in_the_options(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        engine_service, "builds", lambda: [engine_service.BuildView("mlx", "1.0", "metal-x")]
    )
    reads = engine_service.read_engines()
    assert reads.backends == {"mlx": "metal-x"}
    row = {o.name: o for o in engine_service.engine_options("acme/two#mlx", reads)}["mlx"]
    assert row.backend == "metal-x"


def _host_refuses_the_installed_ik_llama(monkeypatch: pytest.MonkeyPatch) -> None:
    host = collect(system="Linux", machine="x86_64", cpu_info={"flags": ["sse4_2"]}, nvidia=None)
    monkeypatch.setattr(runnable, "session_host", lambda: host)
    monkeypatch.setattr(
        engine_service, "installed_engines", lambda: {EngineName.IK_LLAMA: frozenset({"gguf"})}
    )


def test_a_catalog_row_never_names_an_installed_engine_the_host_refuses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _host_refuses_the_installed_ik_llama(monkeypatch)
    (row,) = _catalog([_model(formats=frozenset({ModelFormat.GGUF}))])["models"]
    (entry,) = row["format_engines"]
    assert entry["engine"] != "ik_llama.cpp"


def test_the_tui_picker_never_names_an_installed_engine_the_host_refuses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _host_refuses_the_installed_ik_llama(monkeypatch)
    (row,) = format_rows(_model(formats=frozenset({ModelFormat.GGUF})), None, _probes())
    assert row.engine != "ik_llama.cpp"


def test_a_hosted_row_carries_no_format_engines() -> None:
    remote = RemoteModel(
        name="gemini", task=ModelTask.CHAT, family="", parameter_size="", provider="Gemini"
    )
    assert handlers._hosted_entry(remote, ModelSource.FRONTIER).format_engines == []


def test_a_row_built_without_engines_carries_an_empty_list() -> None:
    result = CatalogResult(total=1, limit=20, offset=0, models=[_model()], has_more=False)
    (enriched,) = enrich_catalog(result, set())
    entry = handlers._build_catalog_entry(
        enriched, budget=None, probes=_probes(), families_by_repo={}
    )
    assert entry.format_engines == []


def _stub_options(
    monkeypatch: pytest.MonkeyPatch, rows: list[EngineOption]
) -> Callable[[], tuple[str | None, EngineOption | None]]:
    monkeypatch.setattr(
        engine_service, "engine_options", lambda _ref, _reads=None, declared=None: list(rows)
    )
    return lambda: engine_service.format_engine("org/repo")


def test_the_engine_auto_picks_runs_the_format(monkeypatch: pytest.MonkeyPatch) -> None:
    ask = _stub_options(monkeypatch, [EngineOption(choice.AUTO, auto_now="mlx")])
    assert ask() == ("mlx", None)


def test_an_installed_engine_wins_when_auto_picks_none(monkeypatch: pytest.MonkeyPatch) -> None:
    missing = EngineOption("a", installed=False)
    ask = _stub_options(
        monkeypatch, [EngineOption(choice.AUTO), missing, EngineOption("b", installed=True)]
    )
    assert ask() == ("b", None)


def test_the_first_engine_is_missing_when_none_is_installed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = EngineOption("a", installed=False)
    ask = _stub_options(
        monkeypatch, [EngineOption(choice.AUTO), first, EngineOption("b", installed=False)]
    )
    assert ask() == ("a", first)


def test_no_engine_loads_a_format_with_no_rows_but_auto(monkeypatch: pytest.MonkeyPatch) -> None:
    ask = _stub_options(monkeypatch, [EngineOption(choice.AUTO)])
    assert ask() == (None, None)

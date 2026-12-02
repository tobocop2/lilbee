"""GET /api/engines/options lists the engines a model can run on, as the service returns them."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

import pytest

from lilbee.app import engine_service
from lilbee.catalog import runnable
from lilbee.catalog.refs import canonical_ref
from lilbee.core.config import cfg
from lilbee.providers.fleet.engines import choice
from lilbee.providers.fleet.engines.base import EngineName
from lilbee.providers.fleet.host_caps import collect
from tests._engine_model_routes import rest
from tests.test_engine_options import _ByHand
from tests.test_engine_service import GGUF_REF, MLX_REF
from tests.test_engine_surfaces import _isolated  # noqa: F401


def _options(model: str) -> tuple[int, Any]:
    return rest("GET", "/api/engines/options", params={"model": model})


def _option_json(row: engine_service.EngineOption) -> dict[str, Any]:
    fields = asdict(row)
    del fields["auto_now"]
    return fields


def _linux_cpu_host(monkeypatch: pytest.MonkeyPatch) -> None:
    host = collect(system="Linux", machine="x86_64", cpu_info={"flags": ["avx2"]}, nvidia=None)
    monkeypatch.setattr(runnable, "session_host", lambda: host)


def test_the_options_of_a_gguf_model_equal_the_rows_of_the_service() -> None:
    code, body = _options(GGUF_REF)
    rows = engine_service.engine_options(GGUF_REF)
    assert code == 200
    assert body["model"] == GGUF_REF
    assert body["format"] == "gguf"
    assert body["options"] == [_option_json(row) for row in rows]
    assert [row["name"] for row in body["options"]][:2] == ["auto", "llama.cpp"]


def test_the_options_of_an_mlx_model_name_its_format_and_what_auto_picks() -> None:
    code, body = _options(MLX_REF)
    assert code == 200
    assert (body["format"], body["auto_now"]) == ("mlx", "mlx")
    assert body["options"] == [_option_json(r) for r in engine_service.engine_options(MLX_REF)]
    assert [row["name"] for row in body["options"]][:2] == ["auto", "mlx"]


def test_the_options_read_a_ref_in_its_canonical_form() -> None:
    raw = "org/repo#gguf"
    assert canonical_ref(raw) != raw
    code, body = _options(raw)
    assert code == 200
    assert body["model"] == canonical_ref(raw)


def test_auto_now_is_null_when_no_engine_loads_the_model() -> None:
    code, body = _options("org/repo#safetensors")
    assert code == 200
    assert body["auto_now"] is None


def test_an_engine_with_no_build_shows_its_download_size_and_route(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _linux_cpu_host(monkeypatch)
    code, body = _options(GGUF_REF)
    row = {r["name"]: r for r in body["options"]}["ik_llama.cpp"]
    assert code == 200
    assert (row["installed"], row["route"], row["backend"]) == (False, "download", "cpu")
    assert isinstance(row["download_bytes"], int) and row["download_bytes"] > 0
    assert body["options"] == [_option_json(r) for r in engine_service.engine_options(GGUF_REF)]


def test_an_engine_the_user_installs_shows_its_docs_link(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(choice.ADAPTERS, EngineName.LEMONADE, _ByHand())  # type: ignore[arg-type]
    _, body = _options(GGUF_REF)
    row = {r["name"]: r for r in body["options"]}["lemonade"]
    assert (row["installed"], row["route"], row["docs_url"]) == (
        False,
        "by_hand",
        "https://example.org/install",
    )


def test_the_options_show_the_saved_choice_and_null_when_none_is_saved(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    other = "org/other/other-Q4_0.gguf"
    assert _options(other)[1]["saved"] is None
    monkeypatch.setattr(cfg, "engine_choices", '{"org/other/other-Q4_0.gguf": "llama.cpp"}')
    assert _options(other)[1]["saved"] == "llama.cpp"
    assert _options(GGUF_REF)[1]["saved"] is None


@pytest.mark.parametrize("model", ["", "   ", "org/repo#nonesuch"])
def test_the_options_refuse_a_blank_or_unparseable_ref_with_422(model: str) -> None:
    code, body = _options(model)
    assert code == 422
    assert body["detail"]


def test_the_options_need_a_model() -> None:
    code, _ = rest("GET", "/api/engines/options")
    assert code == 400


def test_the_options_stay_open_while_the_flag_is_off() -> None:
    cfg.allow_http_engines = False
    assert _options(GGUF_REF)[0] == 200

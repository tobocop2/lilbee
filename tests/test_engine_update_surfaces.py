"""Engine update over REST and MCP: the service decides, each surface gates and reports."""

from __future__ import annotations

from typing import Any

import pytest

import lilbee.mcp_server as mcp_server
from lilbee.app import engine_service
from lilbee.core.config import cfg
from lilbee.server.routes import engines as routes
from tests._litestar_test_client import create_test_client
from tests.cli.test_engine_builds import install
from tests.test_engine_builds_surfaces import _folder, _isolated, _rest  # noqa: F401

CHANGE = engine_service.EngineUpdate("fx", "1", "cpu", "2", "fx-2-cpu.whl")
LABEL = "fx 1 (cpu) to 2"
CONFIRM = engine_service.EmbedConfirmRequiredError("docs", 3)


def _post(body: dict[str, Any]) -> tuple[int, Any]:
    with create_test_client([routes.engine_update_route], debug=False) as client:
        res = client.post("/api/engines/update", json=body)
        return res.status_code, res.json()


def _service_updates(monkeypatch: pytest.MonkeyPatch, changed: list[Any]) -> list[tuple]:
    """Replace the service update; the list collects each (name, confirmed) call."""
    calls: list[tuple] = []

    def fake(name: str | None = None, *, confirmed: bool = False, **_: Any) -> list[Any]:
        calls.append((name, confirmed))
        return changed

    monkeypatch.setattr(engine_service, "update", fake)
    return calls


def test_rest_update_reports_each_change_and_the_folder(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _service_updates(monkeypatch, [CHANGE])
    assert _post({"engine": "fx"}) == (200, {"updated": [LABEL], "engines_folder": _folder()})
    assert calls == [("fx", False)]


def test_rest_update_with_no_engine_updates_every_engine(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _service_updates(monkeypatch, [])
    assert _post({}) == (200, {"updated": [], "engines_folder": _folder()})
    assert calls == [(None, False)]


def test_rest_update_passes_the_embed_confirmation_on(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _service_updates(monkeypatch, [CHANGE])
    assert _post({"confirm_embed_change": True})[0] == 200
    assert calls == [(None, True)]


def test_rest_update_is_refused_while_http_engines_are_off(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _service_updates(monkeypatch, [CHANGE])
    cfg.allow_http_engines = False
    code, body = _post({})
    assert (code, body["detail"]) == (409, engine_service.http_refused_message())
    assert calls == []


def test_rest_update_answers_422_with_the_service_refusal(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*_: Any, **__: Any) -> list[Any]:
        raise engine_service.EngineRefusedError("Engine fx 1 (cpu) is running.")

    monkeypatch.setattr(engine_service, "update", refuse)
    code, body = _post({"engine": "fx"})
    assert (code, body["detail"]) == (422, "Engine fx 1 (cpu) is running.")


def test_rest_update_asks_before_it_changes_the_embedder_build(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def ask(*_: Any, **__: Any) -> list[Any]:
        raise CONFIRM

    monkeypatch.setattr(engine_service, "update", ask)
    code, body = _post({})
    assert code == 409
    assert body["extra"] == {
        "code": engine_service.CONFIRM_CODE,
        "library": "docs",
        "documents": 3,
    }
    assert "confirm_embed_change" in body["detail"]


def test_mcp_update_matches_rest(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _service_updates(monkeypatch, [CHANGE])
    expected = {"updated": [LABEL], "engines_folder": _folder()}
    assert mcp_server.engine_update_tool("fx", confirm_embed_change=True) == expected
    assert _post({"engine": "fx", "confirm_embed_change": True}) == (200, expected)
    assert calls == [("fx", True), ("fx", True)]


def test_mcp_update_with_no_engine_updates_every_engine(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _service_updates(monkeypatch, [])
    assert mcp_server.engine_update_tool() == {"updated": [], "engines_folder": _folder()}
    assert calls == [(None, False)]


def test_mcp_update_returns_the_service_refusal(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*_: Any, **__: Any) -> list[Any]:
        raise engine_service.EngineRefusedError("Engine fx 1 (cpu) is running.")

    monkeypatch.setattr(engine_service, "update", refuse)
    assert mcp_server.engine_update_tool("fx") == {"error": "Engine fx 1 (cpu) is running."}


def test_mcp_update_asks_with_the_confirm_code(monkeypatch: pytest.MonkeyPatch) -> None:
    def ask(*_: Any, **__: Any) -> list[Any]:
        raise CONFIRM

    monkeypatch.setattr(engine_service, "update", ask)
    answer = mcp_server.engine_update_tool()
    assert answer["code"] == engine_service.CONFIRM_CODE
    assert (answer["library"], answer["documents"]) == ("docs", 3)
    assert "confirm_embed_change=true" in answer["error"]


def test_mcp_update_refuses_while_the_engine_tools_are_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _service_updates(monkeypatch, [CHANGE])
    cfg.mcp_engines_enabled = False
    assert mcp_server.engine_update_tool() == {"error": mcp_server.ENGINES_DISABLED_ERROR}
    assert calls == []


def test_mcp_update_is_refused_on_the_http_server_unless_allowed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _service_updates(monkeypatch, [CHANGE])
    cfg.allow_http_engines = False
    mcp_server.set_http_mounted(True)
    assert mcp_server.engine_update_tool() == {"error": engine_service.http_refused_message()}
    assert calls == []


def test_mcp_update_is_on_the_wire_only_with_the_engine_tools_on() -> None:
    cfg.mcp_engines_enabled = False
    off = {t.name for t in mcp_server.build_mcp_server()._tool_manager.list_tools()}
    cfg.mcp_engines_enabled = True
    on = {t.name for t in mcp_server.build_mcp_server()._tool_manager.list_tools()}
    assert "engine_update" not in off
    assert "engine_update" in on


def test_the_list_shows_the_newer_version_on_the_build_it_replaces(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install(cfg.models_dir)
    monkeypatch.setattr(engine_service, "available_updates", lambda config=cfg: [CHANGE])
    with create_test_client([routes.engine_builds_route], debug=False) as client:
        rest = client.get("/api/engines").json()["builds"]
    assert [b["update"] for b in rest] == ["2"]
    assert [b["update"] for b in mcp_server.engine_list_tool()["builds"]] == ["2"]


def test_the_list_leaves_update_empty_when_no_newer_pack_exists(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install(cfg.models_dir)
    monkeypatch.setattr(engine_service, "available_updates", lambda config=cfg: [])
    assert [b["update"] for b in mcp_server.engine_list_tool()["builds"]] == [None]


def test_the_update_body_names_no_engine_and_asks_for_no_confirmation_by_default() -> None:
    from lilbee.server.models import EngineBuildResponse, EngineUpdateBody, EngineUpdatedResponse

    body = EngineUpdateBody()
    assert (body.engine, body.confirm_embed_change) == (None, False)
    assert EngineUpdateBody(engine="tei", confirm_embed_change=True).engine == "tei"
    reply = EngineUpdatedResponse(updated=[LABEL], engines_folder="/e")
    assert reply.model_dump() == {"updated": [LABEL], "engines_folder": "/e"}
    build = EngineBuildResponse(engine="fx", version="1", backend="cpu")
    assert build.update is None
    assert EngineBuildResponse(engine="fx", version="1", backend="cpu", update="2").update == "2"

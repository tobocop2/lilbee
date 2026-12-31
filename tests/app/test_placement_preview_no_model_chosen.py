"""A preview on a host with no chosen model says that no model is chosen.

The planner is the real one, on an engine that has a card. No role has a model, so a spec that
names a role has nothing to place. Every surface reads the same view.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from textual.widgets import Static
from typer.testing import CliRunner

from lilbee.app import placement as app_placement
from lilbee.app.engine_choice import BookReading
from lilbee.cli.placement import placement_app
from lilbee.cli.tui.messages import in_app
from lilbee.cli.tui.widgets import fleet_body
from lilbee.core import settings
from lilbee.core.config import cfg
from lilbee.mcp_server import preview_placement_tool
from lilbee.providers import engine_params
from lilbee.providers.base import ProviderError, ProviderErrorKind
from lilbee.providers.fleet.placement_spec import PlacementSpec, RolePlacement
from lilbee.providers.fleet.planning import ResolvedPlacement
from lilbee.providers.roles import RoleTarget, WorkerRole
from lilbee.server.routes.placement import placement_preview_route
from tests._async_wait import wait_until
from tests._fleet_engines import CardEngine, Role, cards_of, engines_for_all_roles, prepare_host
from tests._litestar_test_client import create_test_client
from tests.test_tui_fleet import FleetTestApp

GIB = 1 << 30
CPU_CHAT = '{"chat": {"target": "cpu"}}'
ON_CPU = RolePlacement(devices=(), target=RoleTarget.CPU)
CHAT_AND_EMBED_ON_CPU = PlacementSpec({WorkerRole.CHAT: ON_CPU, WorkerRole.EMBED: ON_CPU})
NO_CHAT_MODEL = (
    "This placement would not be used: no model is chosen for the chat role. "
    "Run 'lilbee model use chat <ref>' to choose one."
)
NO_CHAT_OR_EMBED_MODEL = (
    "This placement would not be used: no model is chosen for the chat and embed roles. "
    "Run 'lilbee model use chat <ref>' or 'lilbee use-embedder <ref>' to choose one."
)
NO_CHAT_MODEL_IN_APP = (
    "This placement would not be used: no model is chosen for the chat role. "
    "Run /models to choose one."
)
NO_CHAT_OR_EMBED_MODEL_IN_APP = (
    "This placement would not be used: no model is chosen for the chat and embed roles. "
    "Run /models to choose one."
)
NOT_INSTALLED = "This placement would not be used: no model is installed for any role it names."
NO_ROLE_NAMED = "This placement would not be used: it places no role on this machine."
SAVED_PLACES_NO_ROLE = (
    "The saved placement is kept but not used: it places no role on this machine."
)
CLI = CliRunner()


def _not_installed(ref: str) -> Path:
    raise ProviderError(f"model {ref} is not installed", kind=ProviderErrorKind.NOT_FOUND)


def _host(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, roles: tuple[Role, ...]) -> Path:
    """A fresh data folder on a host with an engine and a card; *roles* have a model."""
    prepare_host(monkeypatch, tmp_path, roles, 64 * GIB)
    roles_served = roles or (Role(WorkerRole.CHAT, 1),)
    engine = CardEngine("engine-a", tmp_path / "engine-server", roles_served, cards_of((8,)))
    reading = BookReading(adapters=engines_for_all_roles(engine), notices={})
    monkeypatch.setattr(app_placement, "_planning_engines", lambda: reading)
    monkeypatch.setattr(app_placement, "peek_services", lambda: None)
    monkeypatch.setattr(cfg, "data_root", tmp_path)
    return tmp_path


@pytest.fixture
def no_model_chosen(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """A fresh data folder with no chat and no embedding model."""
    host = _host(monkeypatch, tmp_path, ())
    assert cfg.chat_model == ""
    assert cfg.embedding_model == ""
    return host


@pytest.fixture
def both_models_chosen(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """A fresh data folder with a chat and an embedding model, both installed."""
    return _host(monkeypatch, tmp_path, (Role(WorkerRole.CHAT, 1), Role(WorkerRole.EMBED, 1)))


def _save(host: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    settings.update_values(host, {"placement": CPU_CHAT})
    monkeypatch.setattr(cfg, "placement", CPU_CHAT)


def _words(output: str) -> str:
    return " ".join(output.split())


def test_the_cli_preview_with_no_model_chosen_says_so_and_names_the_command(
    no_model_chosen: Path,
) -> None:
    result = CLI.invoke(
        placement_app, ["preview", "--spec", CPU_CHAT, "--data-dir", str(no_model_chosen)]
    )
    assert result.exit_code == 0
    shown = _words(result.output)
    assert "Placement (auto)" in shown
    assert NO_CHAT_MODEL in shown
    assert "saved" not in shown
    assert "placement clear" not in shown
    assert cfg.placement is None


def test_the_cli_json_preview_with_no_model_chosen_carries_the_reason(
    monkeypatch: pytest.MonkeyPatch, no_model_chosen: Path
) -> None:
    monkeypatch.setattr(cfg, "json_mode", True)
    result = CLI.invoke(
        placement_app, ["preview", "--spec", CPU_CHAT, "--data-dir", str(no_model_chosen)]
    )
    assert result.exit_code == 0
    body = json.loads(result.stdout)
    assert body["manual"] is False
    assert body["refusal"] == NO_CHAT_MODEL
    assert body["refusal_kind"] == "refused"
    assert body["rejected_spec_json"] == CPU_CHAT
    assert body["roles"] == []


def test_the_library_preview_names_each_role_that_has_no_model(no_model_chosen: Path) -> None:
    view = app_placement.preview_placement(CHAT_AND_EMBED_ON_CPU)
    assert view.refusal == NO_CHAT_OR_EMBED_MODEL
    assert view.refusal is not None
    assert in_app(view.refusal) == NO_CHAT_OR_EMBED_MODEL_IN_APP


def test_the_http_preview_with_no_model_chosen_says_so(no_model_chosen: Path) -> None:
    with create_test_client(route_handlers=[placement_preview_route]) as client:
        response = client.post("/api/placement/preview", json={"spec": json.loads(CPU_CHAT)})
    assert response.status_code == 200
    assert response.json()["refusal"] == NO_CHAT_MODEL


def test_the_mcp_preview_with_no_model_chosen_says_so(no_model_chosen: Path) -> None:
    assert preview_placement_tool(json.loads(CPU_CHAT))["refusal"] == NO_CHAT_MODEL


def test_a_spec_that_names_no_role_is_not_a_missing_model(no_model_chosen: Path) -> None:
    assert app_placement.preview_placement(PlacementSpec({})).refusal == NO_ROLE_NAMED


def test_a_spec_that_names_a_missing_model_beside_a_chosen_one_keeps_the_install_reason(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _host(monkeypatch, tmp_path, (Role(WorkerRole.EMBED, 1),))
    monkeypatch.setattr(engine_params, "resolve_model_path", _not_installed)
    view = app_placement.preview_placement(CHAT_AND_EMBED_ON_CPU)
    assert view.refusal == NOT_INSTALLED


def test_the_cli_preview_with_both_models_chosen_is_manual_and_unchanged(
    both_models_chosen: Path,
) -> None:
    spec = CHAT_AND_EMBED_ON_CPU.to_json()
    result = CLI.invoke(
        placement_app, ["preview", "--spec", spec, "--data-dir", str(both_models_chosen)]
    )
    shown = _words(result.output)
    assert result.exit_code == 0
    assert "Placement (manual)" in shown
    assert "chat: target=cpu" in shown
    assert "embed: target=cpu" in shown
    assert "no model is chosen" not in shown
    assert "would not be used" not in shown


def test_the_cli_show_on_a_saved_placement_with_no_model_chosen_is_unchanged(
    monkeypatch: pytest.MonkeyPatch, no_model_chosen: Path
) -> None:
    _save(no_model_chosen, monkeypatch)
    result = CLI.invoke(placement_app, ["show", "--data-dir", str(no_model_chosen)])
    shown = _words(result.output)
    assert result.exit_code == 0
    assert "Placement (auto)" in shown
    assert SAVED_PLACES_NO_ROLE in shown
    assert "no model is chosen" not in shown


def test_the_cli_set_with_no_model_chosen_is_unchanged(no_model_chosen: Path) -> None:
    result = CLI.invoke(
        placement_app, ["set", "--spec", CPU_CHAT, "--data-dir", str(no_model_chosen)]
    )
    shown = _words(result.output)
    assert result.exit_code == 0
    assert SAVED_PLACES_NO_ROLE in shown
    assert "no model is chosen" not in shown
    assert cfg.placement == CPU_CHAT


def test_a_spec_with_one_role_unchosen_and_one_refused_keeps_the_no_role_reason(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _host(monkeypatch, tmp_path, (Role(WorkerRole.EMBED, 1),))
    empty = ResolvedPlacement(devices=(), instances=(), unplaceable_roles=(), model_refs={})
    monkeypatch.setattr(app_placement, "resolve_placement_plan", lambda spec, **_kw: empty)
    assert cfg.chat_model == ""
    assert cfg.embedding_model != ""
    view = app_placement.preview_placement(CHAT_AND_EMBED_ON_CPU)
    assert view.refusal == NO_ROLE_NAMED
    assert view.refusal_kind is app_placement.PlacementRefusal.REFUSED


def test_the_library_preview_names_the_roles_in_name_order_whatever_the_spec_order(
    no_model_chosen: Path,
) -> None:
    embed_first = PlacementSpec({WorkerRole.EMBED: ON_CPU, WorkerRole.CHAT: ON_CPU})
    assert list(embed_first.roles) == [WorkerRole.EMBED, WorkerRole.CHAT]
    view = app_placement.preview_placement(embed_first)
    assert view.refusal == NO_CHAT_OR_EMBED_MODEL


@pytest.mark.parametrize("size", [(80, 30), (140, 44)])
async def test_the_tui_fleet_body_shows_the_no_model_sentence(
    monkeypatch: pytest.MonkeyPatch, no_model_chosen: Path, size: tuple[int, int]
) -> None:
    view = app_placement.preview_placement(PlacementSpec({WorkerRole.CHAT: ON_CPU}))
    monkeypatch.setattr(fleet_body, "get_placement", lambda: view)
    app = FleetTestApp()
    async with app.run_test(size=size) as pilot:
        skipped = app.screen.query_one("#placement-skipped", Static)
        assert await wait_until(pilot, lambda: skipped.display)
        assert _words(str(skipped.render())) == NO_CHAT_MODEL_IN_APP

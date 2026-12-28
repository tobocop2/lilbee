"""A role that the user did not place keeps its server when the hardware or the models change.

The planner is the real one, on a test engine with several cards.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from lilbee.app import engine_service
from lilbee.app import placement as app_placement
from lilbee.app.engine_choice import BookReading
from lilbee.app.placement import PlacementChangedError, PlacementDraft
from lilbee.core import settings
from lilbee.core.config import cfg
from lilbee.providers.base import ProviderError
from lilbee.providers.fleet import planning
from lilbee.providers.fleet.engines import ovms
from lilbee.providers.fleet.placement_spec import PlacementSpec, RolePlacement
from lilbee.providers.roles import RoleTarget, WorkerRole
from tests._fleet_engines import CardEngine, Role, cards_of, engines_for_all_roles, prepare_host

GIB = 1 << 30
ROLES = (Role(WorkerRole.CHAT, 4), Role(WorkerRole.EMBED, 1), Role(WorkerRole.VISION, 2))
_AUTO = RolePlacement(devices=(), target=RoleTarget.AUTO)
_SHOWN = (WorkerRole.EMBED, WorkerRole.CHAT)
_BOTH = {WorkerRole.CHAT, WorkerRole.EMBED}
_ALL = {*_BOTH, WorkerRole.VISION}


class UseCards:
    """Gives the planner a host with cards of the sizes in GiB."""

    def __init__(self, use: Callable[..., None], vision_model: str) -> None:
        self._use = use
        self.vision_model = vision_model

    def __call__(self, *gib: int) -> None:
        self._use(*gib)


@pytest.fixture
def cards(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> UseCards:
    """Four 24 GiB cards, with a chat and an embedding model and no vision model."""
    prepare_host(monkeypatch, tmp_path, ROLES, 64 * GIB)
    vision_model = cfg.vision_model
    monkeypatch.setattr(cfg, "vision_model", "")

    def use(*gib: int) -> None:
        engine = CardEngine("engine-a", tmp_path / "a", ROLES, cards_of(gib))
        reading = BookReading(adapters=engines_for_all_roles(engine), notices={})
        monkeypatch.setattr(app_placement, "_planning_engines", lambda: reading)
        planning.clear_read_device_cache()

    use(24, 24, 24, 24)
    return UseCards(use, vision_model)


def _card(index: int) -> RolePlacement:
    return RolePlacement(devices=(index,))


def _apply(changed: dict[WorkerRole, RolePlacement]) -> None:
    """Apply the rows in *changed* from a screen that loaded no saved placement."""
    draft = PlacementDraft({}, changed, frozenset(), _SHOWN)
    app_placement.set_placement(draft.onto_saved())


def _served() -> set[WorkerRole]:
    return {row.role for row in app_placement.get_placement().roles}


@pytest.mark.parametrize(
    "changed",
    [
        {WorkerRole.CHAT: _card(3)},
        {WorkerRole.EMBED: _card(3)},
        {WorkerRole.CHAT: _AUTO, WorkerRole.EMBED: _card(3)},
    ],
    ids=["chat pressed", "embed pressed", "chat set to auto on purpose"],
)
def test_every_role_is_served_after_a_pinned_card_goes_away(
    cards: UseCards, changed: dict[WorkerRole, RolePlacement]
) -> None:
    _apply(changed)
    cards(24, 24)
    assert _served() == _BOTH
    assert "The pins are dropped" in app_placement.get_placement().pins_dropped


def _save(**roles: RolePlacement) -> str:
    spec = PlacementSpec(roles={WorkerRole(name): entry for name, entry in roles.items()})
    settings.update_values(cfg.data_root, {"placement": spec.to_json()})
    settings.sync_from_resolver(cfg, ["placement"])
    return spec.to_json()


def _cards_of_role(role: WorkerRole) -> set[tuple[int, ...]]:
    return {row.devices for row in app_placement.get_placement().roles if row.role is role}


def test_the_fallback_names_the_dropped_pin_and_leaves_the_saved_file(cards: UseCards) -> None:
    saved = _save(chat=_card(3), embed=_AUTO)
    cards(24, 24)
    assert _served() == _BOTH
    assert "chat was pinned to device 3" in app_placement.get_placement().pins_dropped
    assert settings.load(cfg.data_root)["placement"] == saved
    cards(24, 24, 24, 24)
    assert app_placement.get_placement().pins_dropped == ""
    assert _cards_of_role(WorkerRole.CHAT) == {(3,)}


def test_a_role_kept_on_the_cpu_still_refuses_the_gone_pin_alone(cards: UseCards) -> None:
    _save(chat=_card(3), embed=RolePlacement(devices=(), target=RoleTarget.CPU))
    cards(24, 24)
    view = app_placement.get_placement()
    assert {row.role for row in view.roles} == {WorkerRole.EMBED}
    assert view.refusal is not None
    assert "chat" in view.refusal
    assert view.pins_dropped == ""


@pytest.mark.parametrize(
    "changed", [{}, {WorkerRole.EMBED: _card(3)}], ids=["nothing pressed", "embed pressed"]
)
def test_a_model_chosen_after_the_apply_is_served(
    cards: UseCards,
    monkeypatch: pytest.MonkeyPatch,
    changed: dict[WorkerRole, RolePlacement],
) -> None:
    _apply(changed)
    monkeypatch.setattr(cfg, "vision_model", cards.vision_model)
    assert _served() == _ALL


@pytest.mark.parametrize(
    ("at_open", "during_plan", "changed"),
    [
        (None, '{"chat": {"devices": [2]}}', {}),
        (None, '{"chat": {"devices": [2]}}', {WorkerRole.EMBED: _card(1)}),
        ('{"embed": {"devices": [0]}}', '{"embed": {"devices": [2]}}', {}),
    ],
    ids=["a clear", "another row", "a saved row"],
)
def test_a_write_that_arrives_during_planning_is_kept(
    cards: UseCards,
    monkeypatch: pytest.MonkeyPatch,
    at_open: str | None,
    during_plan: str,
    changed: dict[WorkerRole, RolePlacement],
) -> None:
    if at_open:
        settings.update_values(cfg.data_root, {"placement": at_open})
    loaded = PlacementSpec.from_json(at_open).roles if at_open else {}
    plan = app_placement._plan_for_write

    def plan_while_another_writer_saves(*args):  # type: ignore[no-untyped-def]
        settings.update_values(cfg.data_root, {"placement": during_plan})
        return plan(*args)

    monkeypatch.setattr(app_placement, "_plan_for_write", plan_while_another_writer_saves)
    draft = PlacementDraft(loaded, changed, frozenset(), _SHOWN)
    with pytest.raises(PlacementChangedError, match="nothing was saved"):
        app_placement.set_placement(*draft.onto_saved_for_write())
    assert settings.load(cfg.data_root)["placement"] == during_plan


def test_releasing_every_saved_row_clears_the_placement(cards: UseCards) -> None:
    spec = PlacementSpec(roles={WorkerRole.CHAT: _card(0), WorkerRole.EMBED: _card(1)})
    settings.update_values(cfg.data_root, {"placement": spec.to_json()})
    released = {WorkerRole.CHAT: _AUTO, WorkerRole.EMBED: _AUTO}
    draft = PlacementDraft(spec.roles, released, frozenset(released), _SHOWN)
    assert draft.onto_saved() is None


def test_a_draft_on_a_file_that_cannot_be_read_gives_the_error_of_the_file(
    cards: UseCards,
) -> None:
    settings.update_values(cfg.data_root, {"placement": '{"embed": {"devices": [0]}}'})
    (cfg.data_root / "config.toml").write_text("placement = \n", encoding="utf-8")
    loaded, changed = {WorkerRole.EMBED: _card(0)}, {WorkerRole.EMBED: _card(1)}
    draft = PlacementDraft(loaded, changed, frozenset(), _SHOWN)
    with pytest.raises(ValueError, match="line 1"):
        draft.onto_saved()


_GPU_0 = RolePlacement(devices=(0,), target=RoleTarget.GPU)
_GPU_3 = RolePlacement(devices=(3,), target=RoleTarget.GPU)


def test_a_written_gpu_pin_too_big_for_its_card_refuses_alone_beside_auto(cards: UseCards) -> None:
    _save(chat=_GPU_0, embed=_AUTO)
    cards(3, 24)
    view = app_placement.get_placement()
    assert {row.role for row in view.roles} == {WorkerRole.EMBED}
    assert "chat pinned to device 0" in (view.refusal or "")
    assert view.pins_dropped == ""


def test_a_written_gpu_pin_beside_auto_stays_when_a_model_is_chosen(
    cards: UseCards, monkeypatch: pytest.MonkeyPatch
) -> None:
    _save(chat=_GPU_3, embed=_AUTO)
    monkeypatch.setattr(cfg, "vision_model", cards.vision_model)
    view = app_placement.get_placement()
    assert {row.role for row in view.roles} == _BOTH
    assert _cards_of_role(WorkerRole.CHAT) == {(3,)}
    assert "vision has a model but the placement has no entry" in (view.refusal or "")
    assert view.pins_dropped == ""


def test_a_write_refused_after_planning_names_the_role_the_other_writer_changed(
    cards: UseCards,
) -> None:
    settings.update_values(cfg.data_root, {"placement": '{"chat": {"devices": [0]}}'})
    loaded = PlacementSpec.from_json('{"chat": {"devices": [0]}}').roles
    draft = PlacementDraft(loaded, {WorkerRole.EMBED: _card(1)}, frozenset(), _SHOWN)
    _, unchanged = draft.onto_saved_for_write()
    with pytest.raises(PlacementChangedError, match="placement of chat changed"):
        unchanged({"placement": '{"chat": {"devices": [2]}}'})
    with pytest.raises(PlacementChangedError, match="placement changed"):
        unchanged({"placement": "not a placement"})


def test_the_engine_check_of_an_auto_role_gets_the_card_that_serves_it(cards: UseCards) -> None:
    _save(chat=_card(3), embed=_AUTO)
    target = engine_service._placed_target(WorkerRole.EMBED)
    assert target is RoleTarget.GPU
    assert ovms._DEVICES[target] == "GPU"


def _no_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cfg, "embedding_model", "")


def _no_plan(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail() -> BookReading:
        raise ProviderError("the engine does not answer")

    monkeypatch.setattr(app_placement, "_planning_engines", fail)


@pytest.mark.parametrize("lose", [_no_model, _no_plan], ids=["no instance", "no plan"])
def test_the_engine_check_of_an_auto_role_with_no_planned_instance_keeps_auto(
    cards: UseCards,
    monkeypatch: pytest.MonkeyPatch,
    lose: Callable[[pytest.MonkeyPatch], None],
) -> None:
    _save(chat=_card(3), embed=_AUTO)
    lose(monkeypatch)
    assert engine_service._placed_target(WorkerRole.EMBED) is RoleTarget.AUTO


def test_a_written_gpu_pin_on_a_gone_card_refuses_alone_beside_auto(cards: UseCards) -> None:
    _save(chat=_GPU_3, embed=_AUTO)
    cards(24, 24)
    view = app_placement.get_placement()
    assert {row.role for row in view.roles} == {WorkerRole.EMBED}
    assert "chat is pinned to device 3" in (view.refusal or "")
    assert view.pins_dropped == ""


@pytest.mark.parametrize(
    ("chat", "dropped"),
    [(_card(3), "chat was pinned to device 3"), (_AUTO, "")],
    ids=["a pin beside auto", "auto entries only"],
)
def test_a_model_with_no_entry_beside_auto_gets_a_server_and_the_file_stays(
    cards: UseCards, monkeypatch: pytest.MonkeyPatch, chat: RolePlacement, dropped: str
) -> None:
    saved = _save(chat=chat, embed=_AUTO)
    monkeypatch.setattr(cfg, "vision_model", cards.vision_model)
    view = app_placement.get_placement()
    assert {row.role for row in view.roles} == _ALL
    assert dropped in view.pins_dropped
    assert bool(view.pins_dropped) is bool(dropped)
    assert settings.load(cfg.data_root)["placement"] == saved

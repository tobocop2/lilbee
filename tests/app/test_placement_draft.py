"""A placement draft lays the changed rows on the placement that is saved now."""

from __future__ import annotations

import pytest

from lilbee.app.placement import PlacementChangedError, PlacementDraft
from lilbee.core import settings
from lilbee.core.config import cfg
from lilbee.providers.fleet.placement_spec import PlacementSpec, RolePlacement
from lilbee.providers.roles import RoleTarget, WorkerRole

_AUTO = RolePlacement(devices=(), target=RoleTarget.AUTO)
_SHOWN = (WorkerRole.EMBED, WorkerRole.CHAT)


def _card(index: int) -> RolePlacement:
    return RolePlacement(devices=(index,))


def _save(**roles: RolePlacement) -> None:
    spec = PlacementSpec(roles={WorkerRole(name): entry for name, entry in roles.items()})
    settings.update_values(cfg.data_root, {"placement": spec.to_json()})


def _draft(
    loaded: dict[WorkerRole, RolePlacement] | None = None,
    changed: dict[WorkerRole, RolePlacement] | None = None,
    released: frozenset[WorkerRole] = frozenset(),
) -> PlacementDraft:
    return PlacementDraft(loaded or {}, changed or {}, released, _SHOWN)


def test_a_draft_with_no_change_and_nothing_saved_is_the_automatic_plan() -> None:
    assert _draft().onto_saved() is None


def test_one_changed_row_leaves_every_other_shown_row_to_the_planner() -> None:
    spec = _draft(changed={WorkerRole.EMBED: _card(1)}).onto_saved()
    assert spec is not None
    assert spec.roles == {WorkerRole.EMBED: _card(1), WorkerRole.CHAT: _AUTO}


def test_an_entry_that_another_writer_added_is_kept() -> None:
    _save(chat=RolePlacement(devices=(), target=RoleTarget.CPU))
    spec = _draft(changed={WorkerRole.EMBED: _card(1)}).onto_saved()
    assert spec is not None
    assert spec.roles[WorkerRole.CHAT].target is RoleTarget.CPU


def test_an_entry_with_no_row_is_kept_when_nothing_is_chosen() -> None:
    _save(vision=_card(2))
    spec = _draft().onto_saved()
    assert spec is not None
    assert spec.roles[WorkerRole.VISION] == _card(2)


def test_a_changed_row_that_another_writer_also_changed_is_refused() -> None:
    _save(embed=_card(2))
    draft = _draft(loaded={WorkerRole.EMBED: _card(0)}, changed={WorkerRole.EMBED: _card(1)})
    with pytest.raises(PlacementChangedError, match="placement of embed changed"):
        draft.onto_saved()


def test_a_changed_row_that_another_writer_removed_is_refused() -> None:
    draft = _draft(loaded={WorkerRole.EMBED: _card(0)}, changed={WorkerRole.EMBED: _card(1)})
    with pytest.raises(PlacementChangedError):
        draft.onto_saved()


def test_another_writer_that_saved_the_same_value_is_no_clash() -> None:
    _save(embed=_card(1))
    spec = _draft(
        loaded={WorkerRole.EMBED: _card(0)}, changed={WorkerRole.EMBED: _card(1)}
    ).onto_saved()
    assert spec is not None
    assert spec.roles[WorkerRole.EMBED] == _card(1)


def test_giving_the_only_saved_row_back_to_the_planner_clears_the_placement() -> None:
    _save(embed=_card(0))
    draft = _draft(
        loaded={WorkerRole.EMBED: _card(0)},
        changed={WorkerRole.EMBED: _AUTO},
        released=frozenset({WorkerRole.EMBED}),
    )
    assert draft.onto_saved() is None


def test_two_changed_rows_that_another_writer_changed_are_both_named() -> None:
    _save(embed=_card(2), chat=_card(3))
    draft = _draft(
        loaded={WorkerRole.EMBED: _card(0), WorkerRole.CHAT: _card(0)},
        changed={WorkerRole.EMBED: _card(1), WorkerRole.CHAT: _card(1)},
    )
    with pytest.raises(PlacementChangedError, match="placement of chat and embed changed"):
        draft.onto_saved()


def test_a_write_check_names_only_the_role_that_another_writer_changed() -> None:
    _save(embed=_card(2), chat=_card(3))
    _, unchanged = _draft().onto_saved_for_write()
    now = PlacementSpec(roles={WorkerRole.EMBED: _card(1), WorkerRole.CHAT: _card(3)})
    with pytest.raises(PlacementChangedError, match="placement of embed changed"):
        unchanged({"placement": now.to_json()})


def test_a_write_check_names_the_role_of_a_placement_that_another_writer_created() -> None:
    _, unchanged = _draft(changed={WorkerRole.EMBED: _card(1)}).onto_saved_for_write()
    now = PlacementSpec(roles={WorkerRole.EMBED: _card(2)})
    with pytest.raises(PlacementChangedError, match="placement of embed changed"):
        unchanged({"placement": now.to_json()})


def test_a_pressed_card_of_a_role_with_no_row_is_kept() -> None:
    spec = _draft(changed={WorkerRole.VISION: _card(1)}).onto_saved()
    assert spec is not None
    assert spec.roles[WorkerRole.VISION] == _card(1)

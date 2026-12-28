"""Apply on the Fleet screen saves the rows the user pressed, on the placement saved now."""

from __future__ import annotations

from dataclasses import replace

import pytest

from lilbee.cli.tui.widgets import fleet_body as fbm
from lilbee.core import settings
from lilbee.core.config import cfg
from lilbee.providers.fleet.placement_spec import PlacementError, PlacementSpec
from lilbee.providers.roles import RoleTarget, RunsOn, WorkerRole
from tests.test_tui_fleet import FleetTestApp, _make_view, _toggle_device

_EMBED_SAVED = '{"embed": {"devices": [0]}}'


def _save(spec_json: str) -> None:
    settings.update_values(cfg.data_root, {"placement": spec_json})


async def _press_embed_and_apply(
    monkeypatch: pytest.MonkeyPatch,
    *,
    at_open: str | None,
    written_after_open: str | None,
    key: str = "ctrl+s",
) -> tuple[list[PlacementSpec | None], list[str]]:
    """Open the screen, let another writer save, add GPU 3 to embed, then press *key*."""
    if at_open:
        _save(at_open)
    monkeypatch.setattr(fbm, "get_placement", lambda: _make_view(spec_json=at_open))
    sent: list[PlacementSpec | None] = []
    for name in ("set_placement", "preview_placement"):
        monkeypatch.setattr(fbm, name, lambda spec, check=None: sent.append(spec) or _make_view())

    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()
        if written_after_open:
            _save(written_after_open)
        await _toggle_device(pilot, "#dev-embed-3")
        await pilot.press(key)
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()
        notes = [note.message for note in app._notifications]
    return sent, notes


@pytest.mark.asyncio
async def test_apply_saves_only_the_pressed_row(monkeypatch: pytest.MonkeyPatch) -> None:
    sent, _ = await _press_embed_and_apply(monkeypatch, at_open=None, written_after_open=None)
    [spec] = sent
    assert spec is not None
    assert spec.roles[WorkerRole.EMBED].devices == (0, 3)
    assert spec.roles[WorkerRole.CHAT].target is RoleTarget.AUTO


@pytest.mark.asyncio
async def test_apply_keeps_what_another_writer_saved_for_another_role(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sent, _ = await _press_embed_and_apply(
        monkeypatch,
        at_open=_EMBED_SAVED,
        written_after_open='{"embed": {"devices": [0]}, "chat": {"target": "cpu"}}',
    )
    [spec] = sent
    assert spec is not None
    assert spec.roles[WorkerRole.EMBED].devices == (0, 3)
    assert spec.roles[WorkerRole.CHAT].target is RoleTarget.CPU


@pytest.mark.parametrize("key", ["ctrl+s", "ctrl+r"], ids=["apply", "preview"])
@pytest.mark.asyncio
async def test_a_pressed_row_that_another_writer_changed_is_not_overwritten(
    monkeypatch: pytest.MonkeyPatch, key: str
) -> None:
    sent, notes = await _press_embed_and_apply(
        monkeypatch,
        at_open=_EMBED_SAVED,
        written_after_open='{"embed": {"devices": [2]}}',
        key=key,
    )
    assert sent == []
    assert any("placement of embed changed" in note for note in notes)


@pytest.mark.asyncio
async def test_a_row_given_back_to_the_planner_leaves_no_entry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    saved = '{"embed": {"target": "cpu"}}'
    _save(saved)
    view = _make_view(spec_json=saved)
    on_cpu = replace(view.roles[0], devices=(), runs_on=RunsOn.CPU)
    view = replace(view, roles=(on_cpu, view.roles[1]))
    monkeypatch.setattr(fbm, "get_placement", lambda: view)
    sent: list[PlacementSpec | None] = []
    monkeypatch.setattr(
        fbm, "set_placement", lambda spec, check=None: sent.append(spec) or _make_view()
    )

    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()
        await _toggle_device(pilot, "#tgt-embed-cpu", expect_on=False)
        await pilot.press("ctrl+s")
        await pilot.app.workers.wait_for_complete()
    assert sent == [None]


@pytest.mark.asyncio
async def test_a_refused_preview_loads_the_saved_placement_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loads: list[str] = []

    def load():  # type: ignore[no-untyped-def]
        loads.append("load")
        return _make_view(spec_json=_EMBED_SAVED)

    _save(_EMBED_SAVED)
    monkeypatch.setattr(fbm, "get_placement", load)
    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()
        await pilot.app.workers.wait_for_complete()
        first = len(loads)
        _save('{"embed": {"devices": [2]}}')
        await _toggle_device(pilot, "#dev-embed-3")
        await pilot.press("ctrl+r")
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()
        await pilot.app.workers.wait_for_complete()
    assert len(loads) == first + 1


@pytest.mark.parametrize(
    ("during_write", "embed_cards"),
    [(None, (0, 3)), ('{"embed": {"devices": [2]}}', (2,))],
    ids=["no other writer", "another writer saves during the write"],
)
@pytest.mark.asyncio
async def test_apply_over_a_saved_placement_writes_only_an_unchanged_file(
    monkeypatch: pytest.MonkeyPatch, during_write: str | None, embed_cards: tuple[int, ...]
) -> None:
    _save(_EMBED_SAVED)
    seen: list[str] = []

    def load():  # type: ignore[no-untyped-def]
        seen.append(cfg.placement)
        return _make_view(spec_json=cfg.placement)

    def write(spec, check=None):  # type: ignore[no-untyped-def]
        if during_write:
            _save(during_write)
        settings.update_values(cfg.data_root, {"placement": spec.to_json()}, check=check)
        return _make_view(spec_json=spec.to_json())

    settings.sync_from_resolver(cfg, ["placement"])
    monkeypatch.setattr(fbm, "get_placement", load)
    monkeypatch.setattr(fbm, "set_placement", write)
    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()
        await pilot.app.workers.wait_for_complete()
        await _toggle_device(pilot, "#dev-embed-3")
        await pilot.press("ctrl+s")
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()
        notes = [note.message for note in app._notifications]

    saved = PlacementSpec.from_json(settings.load(cfg.data_root)["placement"])
    assert saved.roles[WorkerRole.EMBED].devices == embed_cards
    assert any("placement of embed changed" in note for note in notes) is bool(during_write)
    if during_write:
        # The screen is drawn again from the file, not from the copy it opened with.
        assert PlacementSpec.from_json(seen[-1]).roles[WorkerRole.EMBED].devices == (2,)


@pytest.mark.parametrize(
    ("row", "press", "replicas_after"),
    [
        ({"replicas": 3}, "#tgt-chat-auto", 3),
        ({"devices": set(), "holds_no_card": True, "plan_replicas": 0, "replicas": 2},
         "#tgt-chat-auto", 1),
        ({"devices": set(), "holds_no_card": True, "plan_replicas": 2, "replicas": 3,
          "target": RoleTarget.CPU}, "#tgt-chat-cpu", 3),
    ],
    ids=["a row on a card keeps its count", "a planner count of 0 gives 1",
         "a choice taken back keeps its count"],
)  # fmt: skip
@pytest.mark.asyncio
async def test_a_target_press_resets_the_count_only_of_an_automatic_row_on_no_card(
    monkeypatch: pytest.MonkeyPatch, row: dict[str, object], press: str, replicas_after: int
) -> None:
    monkeypatch.setattr(fbm, "get_placement", _make_view)
    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()
        await pilot.app.workers.wait_for_complete()
        edit = app.screen.query_one(fbm.FleetBody)._edits[WorkerRole.CHAT]
        for name, value in row.items():
            setattr(edit, name, value)
        app.screen.query_one(press, fbm.FleetPill).press()
        await pilot.pause()
        assert edit.replicas == replicas_after


@pytest.mark.parametrize(
    ("row", "entry"),
    [
        ({"target": RoleTarget.CPU, "devices": set()}, ((), None)),
        ({"devices": {0, 1}, "tensor_split": (3, 1)}, ((0, 1), (3, 1))),
        ({"devices": {0, 1, 2}, "tensor_split": (3, 1)}, ((0, 1, 2), None)),
    ],
    ids=["off the cards", "split of the right length", "split of the wrong length"],
)
@pytest.mark.asyncio
async def test_the_entry_of_a_row_holds_its_cards_and_a_split_that_fits_them(
    monkeypatch: pytest.MonkeyPatch,
    row: dict[str, object],
    entry: tuple[tuple[int, ...], tuple[int, ...] | None],
) -> None:
    monkeypatch.setattr(fbm, "get_placement", _make_view)
    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()
        await pilot.app.workers.wait_for_complete()
        body = app.screen.query_one(fbm.FleetBody)
        edit = replace(body._edits[WorkerRole.CHAT], **row)
        made = body._entry_of(edit)
        assert (made.devices, made.tensor_split) == entry


@pytest.mark.asyncio
async def test_a_row_on_no_card_with_a_planner_count_of_0_takes_one_server_at_most(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(fbm, "get_placement", _make_view)
    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()
        await pilot.app.workers.wait_for_complete()
        body = app.screen.query_one(fbm.FleetBody)
        row = body._edits[WorkerRole.CHAT]
        edit = replace(
            row, devices=set(), holds_no_card=True, plan_replicas=0, replicas=2, planned=True
        )
        with pytest.raises(PlacementError):
            body._entry_of(edit)

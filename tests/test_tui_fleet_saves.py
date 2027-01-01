"""Apply on the Fleet screen saves the rows the user pressed, on the placement saved now."""

from __future__ import annotations

import threading
from dataclasses import replace

import pytest
from textual.widgets import Static

from lilbee.app.placement import PlacementView
from lilbee.cli.tui import messages as msg
from lilbee.cli.tui.widgets import fleet_body as fbm
from lilbee.cli.tui.widgets.gpu_fleet_panel import GpuFleetPanel
from lilbee.core import settings
from lilbee.core.config import cfg
from lilbee.providers.fleet.placement_spec import PlacementError, PlacementSpec
from lilbee.providers.roles import RoleTarget, RunsOn, WorkerRole
from tests._async_wait import comes, wait_for_widget, wait_until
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


class _SlowPreview:
    """A planner stand-in: a preview shows the embed cards it was sent, once *answer* is set."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.answer = threading.Event()
        self.previewed: list[tuple[int, ...] | None] = []
        self.applied: list[PlacementSpec | None] = []
        monkeypatch.setattr(fbm, "get_placement", _make_view)
        monkeypatch.setattr(fbm, "preview_placement", self._preview)
        monkeypatch.setattr(fbm, "set_placement", self._apply)

    def _preview(self, spec: PlacementSpec | None) -> PlacementView:
        self.previewed.append(spec.roles[WorkerRole.EMBED].devices if spec else None)
        assert self.answer.wait(30)
        if spec is None:
            return _make_view()
        view = _make_view(spec_json=spec.to_json(), manual=True)
        embed, chat = view.roles
        cards = spec.roles[WorkerRole.EMBED].devices
        return replace(view, roles=(replace(embed, devices=cards), chat))

    def _apply(self, spec: PlacementSpec | None, check: object = None) -> PlacementView:
        self.applied.append(spec)
        return _make_view()


def _lit_embed_pills(app: FleetTestApp) -> list[str]:
    """The ids of the lit choices of embed, as the newest rows show them."""
    pills = {
        pill.id: pill.has_class("on")
        for pill in app.screen.query(".dev-toggle")
        if "-embed-" in (pill.id or "")
    }
    return sorted(pill_id for pill_id, on in pills.items() if pill_id and on)


@pytest.mark.asyncio
async def test_a_press_by_key_during_a_preview_is_shown_and_applied(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    planner = _SlowPreview(monkeypatch)
    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        try:
            await wait_for_widget(pilot, app, "#dev-embed-3")
            await _toggle_device(pilot, "#dev-embed-3")
            await pilot.press("ctrl+r")
            assert await wait_until(pilot, lambda: planner.previewed == [(0, 3)], timeout=10.0)
            late = app.screen.query_one("#dev-embed-2", fbm.FleetPill)
            app.screen.set_focus(late)
            await pilot.press("space")
            assert await wait_until(pilot, lambda: late.has_class("on"), timeout=10.0)
        finally:
            planner.answer.set()
        assert await wait_until(pilot, lambda: len(planner.previewed) == 2, timeout=10.0)
        await app.workers.wait_for_complete()
        both = ["dev-embed-0", "dev-embed-2", "dev-embed-3"]
        assert await wait_until(pilot, lambda: _lit_embed_pills(app) == both, timeout=10.0)
        await pilot.press("ctrl+s")
        assert await wait_until(pilot, lambda: bool(planner.applied), timeout=10.0)
    assert planner.previewed == [(0, 3), (0, 2, 3)]
    [spec] = planner.applied
    assert spec is not None
    assert spec.roles[WorkerRole.EMBED].devices == (0, 2, 3)


@pytest.mark.asyncio
async def test_a_press_during_a_preview_that_leaves_a_row_unset_keeps_the_row(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    planner = _SlowPreview(monkeypatch)
    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        try:
            await wait_for_widget(pilot, app, "#dev-embed-3")
            await _toggle_device(pilot, "#dev-embed-3")
            await pilot.press("ctrl+r")
            assert await wait_until(pilot, lambda: bool(planner.previewed), timeout=10.0)
            # The CPU choice, taken back: the row holds no card and no choice.
            await _toggle_device(pilot, "#tgt-embed-cpu")
            await _toggle_device(pilot, "#tgt-embed-cpu", expect_on=False)
        finally:
            planner.answer.set()
        await app.workers.wait_for_complete()
        assert await wait_until(pilot, lambda: bool(app._notifications), timeout=10.0)
        assert [note.message for note in app._notifications] == ["embed needs at least one GPU"]
        assert not await comes(pilot, lambda: _lit_embed_pills(app) != [])
    assert planner.previewed == [(0, 3)]


@pytest.mark.asyncio
async def test_a_preview_that_ends_after_auto_does_not_show_its_cards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    planner = _SlowPreview(monkeypatch)
    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        try:
            await wait_for_widget(pilot, app, "#dev-embed-3")
            await _toggle_device(pilot, "#dev-embed-3")
            await pilot.press("ctrl+r")
            assert await wait_until(pilot, lambda: bool(planner.previewed), timeout=10.0)
            body = app.screen.query_one(fbm.FleetBody)
            await pilot.press("ctrl+x")
            assert await wait_until(
                pilot, lambda: bool(planner.applied) and not body.applying, timeout=30.0
            )
        finally:
            planner.answer.set()
        assert not await comes(pilot, lambda: "dev-embed-3" in _lit_embed_pills(app))
        assert await wait_until(pilot, lambda: len(planner.previewed) == 2, timeout=10.0)
        await app.workers.wait_for_complete()
        saved = ["dev-embed-0"]
        assert await wait_until(pilot, lambda: _lit_embed_pills(app) == saved, timeout=10.0)
    assert planner.applied == [None]
    assert planner.previewed == [(0, 3), None]


@pytest.mark.parametrize("key", ["ctrl+s", "ctrl+r"], ids=["apply", "preview"])
@pytest.mark.asyncio
async def test_a_command_key_before_the_first_load_keeps_the_saved_placement(
    monkeypatch: pytest.MonkeyPatch, key: str
) -> None:
    _save(_EMBED_SAVED)
    loaded = threading.Event()
    monkeypatch.setattr(
        fbm, "get_placement", lambda: loaded.wait(30) and _make_view(spec_json=_EMBED_SAVED)
    )
    sent: list[PlacementSpec | None] = []
    for name in ("set_placement", "preview_placement"):
        monkeypatch.setattr(fbm, name, lambda spec, check=None: sent.append(spec) or _make_view())

    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        try:
            assert not app.screen.query("#dev-embed-0")
            await pilot.press(key)
            assert await wait_until(pilot, lambda: bool(sent), timeout=10.0)
        finally:
            loaded.set()
    assert sent[0] == PlacementSpec.from_json(_EMBED_SAVED)


@pytest.mark.asyncio
async def test_a_press_after_a_failed_first_load_is_saved(monkeypatch: pytest.MonkeyPatch) -> None:
    _save(_EMBED_SAVED)

    def _no_answer() -> None:
        raise RuntimeError("the engine does not answer")

    monkeypatch.setattr(fbm, "get_placement", _no_answer)
    sent: list[PlacementSpec | None] = []
    for name in ("set_placement", "preview_placement"):
        monkeypatch.setattr(
            fbm,
            name,
            lambda spec, check=None: sent.append(spec) or _make_view(spec_json=_EMBED_SAVED),
        )
    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        assert await wait_until(pilot, lambda: bool(app._notifications), timeout=10.0)
        await pilot.press("ctrl+r")
        await wait_for_widget(pilot, app, "#dev-embed-3")
        await _toggle_device(pilot, "#dev-embed-3")
        await pilot.press("ctrl+s")
        await app.workers.wait_for_complete()
        await pilot.pause()
        notes = [note.message for note in app._notifications]
    assert notes == ["the engine does not answer"]
    assert len(sent) == 2
    assert sent[1] is not None
    assert sent[1].roles[WorkerRole.EMBED].devices == (0, 3)


@pytest.mark.asyncio
async def test_a_preview_with_no_press_that_ends_after_auto_is_previewed_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    planner = _SlowPreview(monkeypatch)
    saved = '{"embed": {"devices": [3]}}'
    _save(saved)
    monkeypatch.setattr(fbm, "get_placement", lambda: _make_view(spec_json=saved))

    cleared: list[PlacementSpec | None] = []

    def _clear(spec: PlacementSpec | None) -> PlacementView:
        settings.delete_values(cfg.data_root, ["placement"])
        cleared.append(spec)
        return _make_view()

    monkeypatch.setattr(fbm, "set_placement", _clear)
    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        try:
            await wait_for_widget(pilot, app, "#dev-embed-3")
            await pilot.press("ctrl+r")
            assert await wait_until(pilot, lambda: planner.previewed == [(3,)], timeout=10.0)
            body = app.screen.query_one(fbm.FleetBody)
            await pilot.press("ctrl+x")
            assert await wait_until(
                pilot, lambda: bool(cleared) and not body.applying, timeout=30.0
            )
        finally:
            planner.answer.set()
        await app.workers.wait_for_complete()
        assert await wait_until(pilot, lambda: planner.previewed == [(3,), None], timeout=10.0)
        await app.workers.wait_for_complete()
        assert await wait_until(
            pilot, lambda: _lit_embed_pills(app) == ["dev-embed-0"], timeout=10.0
        )


@pytest.mark.parametrize("key", ["ctrl+x", "ctrl+s"], ids=["auto", "apply"])
@pytest.mark.asyncio
async def test_a_preview_that_ends_while_a_change_runs_is_not_shown(
    monkeypatch: pytest.MonkeyPatch, key: str
) -> None:
    planner = _SlowPreview(monkeypatch)
    saved = '{"embed": {"devices": [3]}}'
    _save(saved)
    monkeypatch.setattr(fbm, "get_placement", lambda: _make_view(spec_json=saved))
    finish = threading.Event()
    monkeypatch.setattr(
        fbm, "set_placement", lambda spec, check=None: finish.wait(30) and _make_view()
    )
    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        try:
            await wait_for_widget(pilot, app, "#dev-embed-3")
            await pilot.press("ctrl+r")
            assert await wait_until(pilot, lambda: planner.previewed == [(3,)], timeout=30.0)
            previews = [w for w in app.workers if w.name == "_preview_worker"]
            assert len(previews) == 1
            body = app.screen.query_one(fbm.FleetBody)
            await pilot.press(key)
            assert await wait_until(pilot, lambda: body.applying, timeout=30.0)
            planner.answer.set()
            await app.workers.wait_for_complete(previews)
            await pilot.pause()
            state = app.screen.query_one("#placement-state", Static)
            assert str(state.render()) == msg.FLEET_STATE_REBUILDING
            assert _lit_embed_pills(app) == ["dev-embed-0"]
        finally:
            planner.answer.set()
            finish.set()
        await app.workers.wait_for_complete()
        assert await wait_until(pilot, lambda: not body.applying, timeout=30.0)
    assert planner.previewed == [(3,)]


def _state(app: FleetTestApp) -> str:
    return str(app.screen.query_one("#placement-state", Static).render())


def _reading(app: FleetTestApp) -> bool:
    """True while a preview or a load runs; a worker ends after its draw call returns."""
    return any(w.name in ("_preview_worker", "_load_worker") for w in app.workers)


@pytest.mark.asyncio
async def test_a_refused_preview_does_not_reload_over_a_running_change(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    saved = '{"embed": {"devices": [3]}}'
    _save(saved)
    loads: list[str] = []

    def load():  # type: ignore[no-untyped-def]
        loads.append("load")
        return _make_view(spec_json=saved if len(loads) == 1 else None)

    writing, finish = threading.Event(), threading.Event()

    def change(spec, check=None):  # type: ignore[no-untyped-def]
        settings.delete_values(cfg.data_root, ["placement"])  # the write comes first
        writing.set()
        finish.wait(30)
        return _make_view()

    monkeypatch.setattr(fbm, "get_placement", load)
    monkeypatch.setattr(fbm, "set_placement", change)
    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        try:
            await wait_for_widget(pilot, app, "#dev-embed-3")
            await _toggle_device(pilot, "#dev-embed-1")
            await pilot.press("ctrl+x")
            assert await wait_until(pilot, writing.is_set, timeout=30.0)
            await pilot.press("ctrl+r")
            assert await wait_until(
                pilot, lambda: len(loads) == 2 and not _reading(app), timeout=30.0
            )
            await pilot.pause()
            assert _state(app) == msg.FLEET_STATE_REBUILDING
            assert "dev-embed-1" in _lit_embed_pills(app)
        finally:
            finish.set()
        await app.workers.wait_for_complete()


@pytest.mark.asyncio
async def test_the_first_load_does_not_draw_over_a_running_change(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loaded, finish = threading.Event(), threading.Event()
    loads: list[str] = []

    def load():  # type: ignore[no-untyped-def]
        loads.append("load")
        loaded.wait(30)
        return _make_view()

    monkeypatch.setattr(fbm, "get_placement", load)
    monkeypatch.setattr(
        fbm, "set_placement", lambda spec, check=None: finish.wait(30) and _make_view()
    )
    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        try:
            assert await wait_until(pilot, lambda: bool(loads), timeout=30.0)
            body = app.screen.query_one(fbm.FleetBody)
            await pilot.press("ctrl+x")
            assert await wait_until(pilot, lambda: body.applying, timeout=30.0)
            loaded.set()
            assert await wait_until(pilot, lambda: not _reading(app), timeout=30.0)
            await pilot.pause()
            assert _state(app) == msg.FLEET_STATE_REBUILDING
            assert _lit_embed_pills(app) == []
        finally:
            loaded.set()
            finish.set()
        await app.workers.wait_for_complete()


@pytest.mark.parametrize("reload_fails", [False, True], ids=["reload-works", "reload-fails"])
@pytest.mark.parametrize("first_load_held", [False, True], ids=["loaded", "before-first-load"])
@pytest.mark.asyncio
async def test_a_change_that_leaves_no_view_loads_again(
    monkeypatch: pytest.MonkeyPatch, first_load_held: bool, reload_fails: bool
) -> None:
    loaded, finish = threading.Event(), threading.Event()
    if not first_load_held:
        loaded.set()
    loads: list[str] = []

    def load():  # type: ignore[no-untyped-def]
        loads.append("load")
        call = len(loads)
        if call == 1:
            loaded.wait(30)
            return _make_view()
        if call == 2 or reload_fails:
            raise RuntimeError("no planner")
        return _make_view()

    def change(spec, check=None):  # type: ignore[no-untyped-def]
        finish.wait(30)
        raise RuntimeError("change failed")

    monkeypatch.setattr(fbm, "get_placement", load)
    monkeypatch.setattr(fbm, "set_placement", change)
    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        try:
            assert await wait_until(pilot, lambda: bool(loads), timeout=30.0)
            if not first_load_held:
                await wait_for_widget(pilot, app, "#dev-embed-3")
            body = app.screen.query_one(fbm.FleetBody)
            await pilot.press("ctrl+x")
            assert await wait_until(pilot, lambda: body.applying, timeout=30.0)
            loaded.set()
            assert await wait_until(pilot, lambda: not _reading(app), timeout=30.0)
        finally:
            loaded.set()
            finish.set()
        assert await wait_until(
            pilot, lambda: len(loads) == 3 and not body.applying and not _reading(app), timeout=30.0
        )
        await pilot.pause()
        assert _state(app) != msg.FLEET_STATE_REBUILDING
        panel = str(app.screen.query_one(GpuFleetPanel).render())
        if reload_fails:
            assert msg.FLEET_GPU_PROBE_FAILED.format(reason="no planner") in panel
        else:
            assert _lit_embed_pills(app) == ["dev-embed-0"]


@pytest.mark.asyncio
async def test_a_removed_body_does_not_load_again(monkeypatch: pytest.MonkeyPatch) -> None:
    loads: list[str] = []
    monkeypatch.setattr(fbm, "get_placement", lambda: loads.append("load") or _make_view())
    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        await wait_for_widget(pilot, app, "#dev-embed-3")
        body = app.screen.query_one(fbm.FleetBody)
        await body.remove()
        before = len(loads)
        body._load_again()
        await app.workers.wait_for_complete()
        assert len(loads) == before


@pytest.mark.asyncio
async def test_a_load_again_leaves_a_newer_change_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    loads: list[str] = []
    monkeypatch.setattr(fbm, "get_placement", lambda: loads.append("load") or _make_view())
    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        await wait_for_widget(pilot, app, "#dev-embed-3")
        body = app.screen.query_one(fbm.FleetBody)
        body.applying = True  # the next change started before the last one loaded again
        await pilot.pause()
        before = len(loads)
        body._load_again()
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert len(loads) == before
        assert _state(app) == msg.FLEET_STATE_REBUILDING

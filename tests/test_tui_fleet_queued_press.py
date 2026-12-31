"""Key presses that wait while a new placement view reaches the Fleet screen."""

from __future__ import annotations

import asyncio
import json
import threading
from dataclasses import replace

import pytest
from textual.widgets import Static

from lilbee.app.placement import GpuInfo, PlacementChangedError, PlacementView, RolePlacementView
from lilbee.cli.tui import messages as msg
from lilbee.cli.tui.widgets import fleet_body as fbm
from lilbee.providers.roles import WorkerRole
from tests._async_wait import wait_until
from tests.test_tui_fleet import FleetTestApp, _notices, _record_calls

GIB = 1024**3
ALL_ROLES = (WorkerRole.CHAT, WorkerRole.EMBED, WorkerRole.VISION, WorkerRole.RERANK)


def _view(
    cards: tuple[int, ...] = (0, 1, 2, 3), roles: tuple[WorkerRole, ...] = ALL_ROLES
) -> PlacementView:
    """A view of *roles* on *cards*; each role holds one card of its own where it can."""
    own = {WorkerRole.EMBED: 0, WorkerRole.CHAT: 1, WorkerRole.VISION: 2, WorkerRole.RERANK: 3}
    return PlacementView(
        gpus=tuple(GpuInfo(i, "CUDA", f"CUDA{i}", "A40", 44 * GIB, 44 * GIB) for i in cards),
        roles=tuple(
            RolePlacementView(
                role, f"org/{role}.gguf", (cards[own[role] % len(cards)],), None, 1, "llama.cpp"
            )
            for role in roles
        ),
        unplaceable=(),
        manual=False,
        spec_json=None,
    )


def _lit(app: FleetTestApp, role: str) -> set[str]:
    """The cards and targets the row of *role* shows as chosen."""
    lit = set()
    for pill in app.screen.query(".dev-toggle.on"):
        kind, name, choice = (pill.id or "").split("-")
        if name == role and kind in ("dev", "tgt"):
            lit.add(choice)
    return lit


def _count(app: FleetTestApp, role: str) -> str:
    return str(app.screen.query_one(f"#repn-{role}", Static).render())


async def _press_behind_a_view(  # type: ignore[no-untyped-def]
    app: FleetTestApp,
    pilot,
    monkeypatch: pytest.MonkeyPatch,
    pill_id: str,
    key: str,
    refresh: str,
    view: PlacementView,
) -> None:
    """Press *key* on the pill, and hold the press until *view* is on the screen.

    A ``preview`` draws the view as a preview. A ``reload`` draws it as the saved
    placement, after a preview that finds the saved file changed.
    """
    body = app.screen.query_one(fbm.FleetBody)
    gate, waiting, drawn, release = (
        threading.Event(),
        asyncio.Event(),
        asyncio.Event(),
        asyncio.Event(),
    )

    def _preview(spec):  # type: ignore[no-untyped-def]
        gate.wait(20)
        if refresh == "reload":
            raise PlacementChangedError((WorkerRole.EMBED,))
        return view

    monkeypatch.setattr(fbm, "preview_placement", _preview)
    monkeypatch.setattr(fbm, "get_placement", lambda: view)
    name = "_render_saved" if refresh == "reload" else "_render_preview"
    render, post = getattr(body, name), body.post_message

    def _render(*args) -> None:  # type: ignore[no-untyped-def]
        render(*args)
        # The press runs right behind the draw, before new controls can compose.
        release.set()
        drawn.set()

    def _post(message) -> bool:  # type: ignore[no-untyped-def]
        if isinstance(message, fbm.FleetPill.Pressed) and not waiting.is_set():
            waiting.set()
            # The hold goes into the queue of the body ahead of the press.
            body.call_later(release.wait)
        return post(message)

    monkeypatch.setattr(body, name, _render)
    app.screen.set_focus(app.screen.query_one(f"#{pill_id}", fbm.FleetPill))
    await pilot.press("ctrl+r")
    monkeypatch.setattr(body, "post_message", _post)
    press = asyncio.create_task(pilot.press(key))
    try:
        await asyncio.wait_for(waiting.wait(), 10)
        gate.set()
        await asyncio.wait_for(drawn.wait(), 10)
    finally:
        gate.set()
        release.set()
    await press
    await app.workers.wait_for_complete()
    await pilot.pause()


@pytest.mark.asyncio
@pytest.mark.parametrize("refresh", ["preview", "reload"])
@pytest.mark.parametrize(
    ("pill_id", "key", "lit", "count"),
    [
        ("dev-chat-2", "space", {"1", "2"}, None),
        ("dev-embed-2", "enter", {"0", "2"}, "x1"),
        ("dev-vision-0", "space", {"0", "2"}, "x1"),
        ("dev-rerank-0", "enter", {"0"}, None),
        ("tgt-embed-cpu", "space", {"cpu"}, "x1"),
        ("tgt-chat-auto", "enter", {"auto"}, None),
        ("rep-embed-inc", "enter", {"0"}, "x2"),
    ],
)
async def test_a_press_that_waits_behind_a_new_view_shows_what_apply_sends(
    monkeypatch, refresh, pill_id, key, lit, count
):
    calls = _record_calls(monkeypatch, _view())
    role = pill_id.split("-")[1]

    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        await wait_until(pilot, lambda: bool(app.screen.query(f"#{pill_id}")))
        await _press_behind_a_view(app, pilot, monkeypatch, pill_id, key, refresh, _view())
        assert _lit(app, role) == lit
        if count is not None:
            assert _count(app, role) == count
        await pilot.press("ctrl+s")
        await wait_until(pilot, lambda: bool(calls))

    entry = json.loads(calls[-1])[role]
    sent = {str(card) for card in entry.get("devices", [])} or {entry["target"]}
    assert sent == lit
    assert f"x{entry.get('replicas', 1)}" == (count or "x1")


@pytest.mark.asyncio
@pytest.mark.parametrize("refresh", ["preview", "reload"])
@pytest.mark.parametrize(
    ("pill_id", "view"),
    [
        ("dev-embed-2", _view(roles=(WorkerRole.CHAT,))),
        ("tgt-embed-cpu", _view(roles=(WorkerRole.CHAT,))),
        ("rep-embed-inc", _view(roles=(WorkerRole.CHAT,))),
        ("dev-chat-3", _view(cards=(0, 1, 2))),
        ("eng-embed", _view(roles=(WorkerRole.CHAT,))),
    ],
    ids=["card-of-a-row", "target-of-a-row", "step-of-a-row", "card", "engine-of-a-row"],
)
async def test_a_press_that_waits_for_a_control_the_view_lacks_says_so(
    monkeypatch, refresh, pill_id, view
):
    calls = _record_calls(monkeypatch, _view())
    role = pill_id.split("-")[1]

    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        await wait_until(pilot, lambda: bool(app.screen.query(f"#{pill_id}")))
        await _press_behind_a_view(app, pilot, monkeypatch, pill_id, "space", refresh, view)
        assert app.is_running
        assert (msg.FLEET_PRESS_GONE.format(role=role), "warning") in _notices(app)
        assert not any(pill.display for pill in app.screen.query(f"#{pill_id}"))
        target = "#cmd-preview" if refresh == "reload" else "#cmd-apply"
        assert app.focused is app.screen.query_one(target)
        await pilot.press("ctrl+s")
        await wait_until(pilot, lambda: bool(calls))

    assert calls[-1] is None or role not in json.loads(calls[-1])


def _card_of(widget) -> int | None:  # type: ignore[no-untyped-def]
    """The card a header cell or a toggle belongs to, or None for any other widget."""
    if widget.has_class("gpu-hdr"):
        return int(str(widget.render()))
    last = (widget.id or "").split("-")[-1]
    return int(last) if (widget.id or "").startswith("dev-") else None


def _grid(app: FleetTestApp, view: PlacementView) -> list:
    """Every widget of the editor in screen order; a card *view* lacks must be hidden."""
    cards = {gpu.index for gpu in view.gpus}
    grid = []
    for widget in app.screen.query_one("#placement-editor").query("*"):
        if _card_of(widget) not in (None, *cards):
            assert not widget.display
            continue
        grid.append(
            (
                type(widget).__name__,
                widget.id,
                tuple(sorted(widget.classes)),
                widget.display,
                str(widget.render()) if isinstance(widget, Static) else "",
            )
        )
    return grid


async def _fresh_grid(monkeypatch: pytest.MonkeyPatch, view: PlacementView) -> list:
    monkeypatch.setattr(fbm, "get_placement", lambda: view)
    app = FleetTestApp()
    async with app.run_test(size=(160, 44)) as pilot:
        await app.workers.wait_for_complete()
        await pilot.pause()
        return _grid(app, view)


TEN = tuple(range(10))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("first", "then"),
    [
        (_view(), _view(cards=(0,))),
        (_view(cards=(0,)), _view()),
        (_view(cards=(0, 2)), _view()),
        (_view(), _view(cards=(1, 3))),
        (_view(), _view(cards=TEN)),
        (_view(cards=TEN), _view()),
        (_view(roles=(WorkerRole.EMBED,)), _view()),
        (_view(), _view(roles=(WorkerRole.EMBED, WorkerRole.RERANK))),
        (_view(roles=(WorkerRole.CHAT, WorkerRole.RERANK)), _view(roles=(WorkerRole.VISION,))),
        (_view(cards=TEN, roles=(WorkerRole.CHAT,)), _view(cards=TEN)),
        (_view(cards=(0,), roles=(WorkerRole.CHAT,)), _view(cards=TEN, roles=ALL_ROLES)),
    ],
    ids=[
        "cards-to-one",
        "one-to-cards",
        "cards-between",
        "cards-removed",
        "pager-added",
        "pager-removed",
        "rows-added",
        "rows-removed",
        "rows-swapped",
        "row-added-over-a-pager",
        "all-added",
    ],
)
async def test_a_view_leaves_the_editor_a_fresh_screen_would_build(monkeypatch, first, then):
    fresh = await _fresh_grid(monkeypatch, then)
    _record_calls(monkeypatch, first)

    app = FleetTestApp()
    async with app.run_test(size=(160, 44)) as pilot:
        await app.workers.wait_for_complete()
        await pilot.pause()
        kept = {pill.id: pill for pill in app.screen.query(fbm.FleetPill)}
        monkeypatch.setattr(fbm, "preview_placement", lambda spec: then)
        await pilot.press("ctrl+r")
        await app.workers.wait_for_complete()
        await pilot.pause()

        assert _grid(app, then) == fresh
        pills = {pill.id: pill for pill in app.screen.query(fbm.FleetPill)}
        stayed = kept.keys() & pills.keys()
        assert stayed
        assert [i for i in stayed if pills[i] is not kept[i]] == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "views",
    [
        [_view(roles=(WorkerRole.CHAT,)), _view(cards=(0, 1, 2)), _view()],
        [_view(), _view(cards=(3, 1, 0, 2))],
        [_view(cards=(1, 0)), _view(cards=(2, 0, 3, 1))],
    ],
    ids=["card-returns-to-a-new-row", "cards-change-places", "cards-added-in-a-new-order"],
)
async def test_views_in_turn_leave_the_editor_a_fresh_screen_would_build(monkeypatch, views):
    fresh = await _fresh_grid(monkeypatch, views[-1])
    _record_calls(monkeypatch, views[0])

    app = FleetTestApp()
    async with app.run_test(size=(160, 44)) as pilot:
        await app.workers.wait_for_complete()
        await pilot.pause()
        for view in views[1:]:
            monkeypatch.setattr(fbm, "preview_placement", lambda spec, view=view: view)
            await pilot.press("ctrl+r")
            await app.workers.wait_for_complete()
            await pilot.pause()

        assert _grid(app, views[-1]) == fresh


@pytest.mark.asyncio
@pytest.mark.parametrize("key", ["enter", "space"])
@pytest.mark.parametrize(
    ("pill_id", "view"),
    [
        ("dev-embed-2", _view(roles=(WorkerRole.CHAT,))),
        ("dev-chat-3", _view(cards=(0, 1, 2))),
    ],
    ids=["row", "card"],
)
async def test_the_key_after_a_reload_takes_the_control_saves_nothing(
    monkeypatch, pill_id, view, key
):
    calls = _record_calls(monkeypatch, _view())

    def _changed(spec):  # type: ignore[no-untyped-def]
        raise PlacementChangedError((WorkerRole.EMBED,))

    app = FleetTestApp()
    async with app.run_test(size=(160, 44)) as pilot:
        await wait_until(pilot, lambda: bool(app.screen.query(f"#{pill_id}")))
        monkeypatch.setattr(fbm, "preview_placement", _changed)
        monkeypatch.setattr(fbm, "get_placement", lambda: view)
        app.screen.set_focus(app.screen.query_one(f"#{pill_id}", fbm.FleetPill))
        await pilot.press("ctrl+r")
        await app.workers.wait_for_complete()
        await pilot.pause()

        assert app.focused is app.screen.query_one("#cmd-preview")
        await pilot.press(key)
        await app.workers.wait_for_complete()
        await pilot.pause()

    assert calls == []


def _two_embed_servers() -> PlacementView:
    view = _view()
    chat, embed, *rest = view.roles
    return replace(view, roles=(chat, replace(embed, replicas=2), *rest))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("first", "then", "last"),
    [
        (_view(cards=(0, 1), roles=(WorkerRole.CHAT,)), _view(cards=(0, 1)), _view()),
        (_view(roles=(WorkerRole.CHAT,)), _view(), _two_embed_servers()),
        (_view(), _view(cards=TEN), _view(cards=tuple(range(20)))),
        (_view(), _view(cards=(0, 1)), _view()),
    ],
    ids=["cards-into-a-new-row", "count-of-a-new-row", "pages-of-a-new-pager", "cards-back"],
)
async def test_a_view_right_behind_another_reaches_the_new_controls(monkeypatch, first, then, last):
    """Two results can arrive in one turn, before the controls of the first one compose."""
    fresh = await _fresh_grid(monkeypatch, last)
    _record_calls(monkeypatch, first)

    app = FleetTestApp()
    async with app.run_test(size=(160, 44)) as pilot:
        await app.workers.wait_for_complete()
        await pilot.pause()
        body = app.screen.query_one(fbm.FleetBody)
        body._render_view(then)
        body._render_view(last)
        await pilot.pause()

        assert _grid(app, last) == fresh


@pytest.mark.asyncio
async def test_a_view_repaints_the_rows_it_keeps(monkeypatch):
    """The choices, the count, the split tag and the engine follow the new view."""
    first = _view()
    chat, embed = first.roles[0], first.roles[1]
    then = replace(
        first,
        roles=(
            replace(chat, devices=(0, 1), engine="vllm"),
            replace(embed, devices=(2,), replicas=3),
            *first.roles[2:],
        ),
    )
    fresh = await _fresh_grid(monkeypatch, then)
    _record_calls(monkeypatch, first)

    app = FleetTestApp()
    async with app.run_test(size=(160, 44)) as pilot:
        await app.workers.wait_for_complete()
        await pilot.pause()
        before = _grid(app, first)
        monkeypatch.setattr(fbm, "preview_placement", lambda spec: then)
        await pilot.press("ctrl+r")
        await app.workers.wait_for_complete()
        await pilot.pause()

        assert before != fresh
        assert _grid(app, then) == fresh

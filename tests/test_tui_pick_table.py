"""The rule for the picks of a role: one row for each state of a pick and each event.

A pick waits while its engine installs, is ready when the install ended but a newer
pick loads, and then loads in the role. The vision role reloads its worker, so its
picks go through every state.
"""

from __future__ import annotations

import threading
from collections.abc import Awaitable, Callable, Iterator
from typing import Any, NamedTuple
from unittest import mock

import pytest

from lilbee.app import engine_service
from lilbee.app.settings import UpdateReceipt, apply_settings_update
from lilbee.catalog.types import ModelTask
from lilbee.cli.tui import messages as msg
from lilbee.cli.tui.pick_order import Pick, PickOrder
from lilbee.cli.tui.screens.catalog import CatalogScreen
from lilbee.cli.tui.task_queue import TaskStatus
from lilbee.cli.tui.widgets.confirm_dialog import ConfirmDialog
from lilbee.cli.tui.widgets.model_bar import ModelOption, RoleRow
from lilbee.core import settings as persistent_settings
from lilbee.core.config import cfg
from lilbee.providers.roles import WorkerRole
from tests import test_tui_model_picker_late_pick as late
from tests._async_wait import comes, wait_until
from tests._lilbee_app_test_host import LilbeeAppHost
from tests.test_tui_model_picker_engine import (  # noqa: F401 - _engines is the autouse fixture
    GGUF_REF,
    OTHER_REF,
    _engine_tasks,
    _engines,
    _toasts,
)
from tests.test_tui_model_picker_late_pick import services  # noqa: F401 - autouse fixture

GEMMA, OTHER, THIRD, FOURTH = "fil", "oth", "thi", "fou"
FOURTH_REF = "org/fourth/fourth.gguf"
REFS = {GEMMA: GGUF_REF, OTHER: OTHER_REF, THIRD: late.THIRD_REF, FOURTH: FOURTH_REF}
WORDS = {ref: word for word, ref in REFS.items()}
ROLE = "vision_model"
WAIT_S = 10.0


class Row(NamedTuple):
    """The steps of the user and of the machine, each with the model of the role after it."""

    name: str
    steps: list[tuple[str, str]]
    # The models with a "not used" toast at the end, in order.
    skipped: tuple[str, ...] = ()


WAITS = [("pick oth", GEMMA), ("yes", GEMMA)]
WAITS_THEN_THIRD_LOADS = [*WAITS, ("pick thi", THIRD)]

ROWS = [
    Row("waiting-install-ends-and-load-holds", [*WAITS, ("install oth", OTHER), ("load 0", OTHER)]),
    Row("load-fails", [("pick thi", THIRD), ("fail 0", GEMMA)]),
    Row(
        "waiting-newer-pick-holds",
        [*WAITS_THEN_THIRD_LOADS, ("load 0", THIRD), ("install oth", THIRD)],
        (OTHER,),
    ),
    Row(
        "waiting-newer-load-fails",
        [*WAITS_THEN_THIRD_LOADS, ("fail 0", GEMMA), ("install oth", OTHER), ("load 1", OTHER)],
    ),
    Row(
        "waiting-older-load-fails",
        [
            ("pick thi", THIRD),
            ("pick oth", THIRD),
            ("yes", THIRD),
            ("fail 0", GEMMA),
            ("install oth", OTHER),
            ("load 1", OTHER),
        ],
    ),
    Row(
        "waiting-older-load-holds",
        [
            ("pick thi", THIRD),
            ("pick oth", THIRD),
            ("yes", THIRD),
            ("load 0", THIRD),
            ("install oth", OTHER),
            ("load 1", OTHER),
        ],
    ),
    Row(
        "waiting-a-beaten-load-holds",
        [
            ("pick thi", THIRD),
            ("set fou", FOURTH),
            ("pick oth", FOURTH),
            ("yes", FOURTH),
            ("load 0", FOURTH),
            ("install oth", OTHER),
        ],
    ),
    Row(
        "waiting-newer-pick-is-declined",
        [*WAITS, ("needs thi", GEMMA), ("pick thi", GEMMA), ("no", GEMMA), ("install oth", OTHER)],
    ),
    Row(
        "waiting-newer-install-fails",
        [
            *WAITS,
            ("needs thi", GEMMA),
            ("pick thi", GEMMA),
            ("yes", GEMMA),
            ("install oth", OTHER),
            ("load 0", OTHER),
            ("refuse thi", OTHER),
        ],
    ),
    Row(
        "waiting-newer-install-is-cancelled",
        [
            *WAITS,
            ("needs thi", GEMMA),
            ("pick thi", GEMMA),
            ("yes", GEMMA),
            ("cancel thi", GEMMA),
            ("install oth", OTHER),
        ],
    ),
    Row(
        "waiting-newer-write-is-refused",
        [*WAITS, ("downloading thi", GEMMA), ("pick thi", GEMMA), ("install oth", OTHER)],
    ),
    Row("waiting-role-set-at-once", [*WAITS, ("set thi", THIRD), ("install oth", THIRD)], (OTHER,)),
    Row(
        "waiting-role-filled-by-a-download",
        [
            ("empty", ""),
            ("pick oth", ""),
            ("yes", ""),
            ("adopt thi", THIRD),
            ("install oth", OTHER),
        ],
    ),
    Row(
        "ready-newer-load-holds",
        [*WAITS_THEN_THIRD_LOADS, ("install oth", THIRD), ("load 0", THIRD)],
        (OTHER,),
    ),
    Row(
        "ready-newer-load-fails",
        [
            *WAITS_THEN_THIRD_LOADS,
            ("install oth", THIRD),
            ("fail 0", OTHER),
            ("load 1", OTHER),
        ],
    ),
    Row(
        "ready-then-loading-role-set-at-once",
        [
            *WAITS_THEN_THIRD_LOADS,
            ("install oth", THIRD),
            ("fail 0", OTHER),
            ("set fou", FOURTH),
            ("load 1", FOURTH),
        ],
    ),
    Row(
        "ready-role-set-at-once",
        [*WAITS_THEN_THIRD_LOADS, ("install oth", THIRD), ("set fou", FOURTH), ("fail 0", FOURTH)],
        (OTHER,),
    ),
    Row(
        "ready-newer-pick-is-declined",
        [
            *WAITS_THEN_THIRD_LOADS,
            ("install oth", THIRD),
            ("needs fou", THIRD),
            ("pick fou", THIRD),
            ("no", THIRD),
            ("fail 0", OTHER),
        ],
    ),
    Row(
        "ready-newer-pick-waits",
        [
            *WAITS_THEN_THIRD_LOADS,
            ("install oth", THIRD),
            ("needs fou", THIRD),
            ("pick fou", THIRD),
            ("yes", THIRD),
            ("fail 0", OTHER),
            ("load 1", OTHER),
            ("install fou", FOURTH),
        ],
    ),
    Row(
        "two-ready-newest-is-written-and-holds",
        [
            *WAITS,
            ("needs thi", GEMMA),
            ("pick thi", GEMMA),
            ("yes", GEMMA),
            ("pick fou", FOURTH),
            ("install oth", FOURTH),
            ("install thi", FOURTH),
            ("fail 0", THIRD),
            ("load 1", THIRD),
        ],
        (OTHER,),
    ),
    Row(
        "two-ready-newest-fails-too",
        [
            *WAITS,
            ("needs thi", GEMMA),
            ("pick thi", GEMMA),
            ("yes", GEMMA),
            ("pick fou", FOURTH),
            ("install oth", FOURTH),
            ("install thi", FOURTH),
            ("fail 0", THIRD),
            ("fail 1", OTHER),
            ("load 2", OTHER),
        ],
    ),
    Row(
        "loading-newer-load-holds",
        [("pick thi", THIRD), ("pick fou", FOURTH), ("load 1", FOURTH), ("fail 0", FOURTH)],
    ),
    Row(
        "loading-older-load-holds-newer-fails",
        [("pick thi", THIRD), ("pick fou", FOURTH), ("load 0", FOURTH), ("fail 1", THIRD)],
    ),
    Row(
        "loading-both-fail-oldest-first",
        [("pick thi", THIRD), ("pick fou", FOURTH), ("fail 0", FOURTH), ("fail 1", GEMMA)],
    ),
    Row(
        "loading-three-fail-middle-first",
        [
            ("pick thi", THIRD),
            ("pick fou", FOURTH),
            ("pick oth", FOURTH),
            ("yes", FOURTH),
            ("install oth", OTHER),
            ("fail 1", OTHER),
            ("fail 0", OTHER),
            ("fail 2", GEMMA),
        ],
    ),
    Row(
        "waiting-two-newer-fail-oldest-first",
        [
            *WAITS_THEN_THIRD_LOADS,
            ("pick fil", GEMMA),
            ("fail 0", GEMMA),
            ("fail 1", GEMMA),
            ("install oth", OTHER),
        ],
    ),
    Row(
        "waiting-two-newer-fail-newest-first",
        [
            *WAITS_THEN_THIRD_LOADS,
            ("pick fil", GEMMA),
            ("fail 1", THIRD),
            ("fail 0", GEMMA),
            ("install oth", OTHER),
        ],
    ),
    Row(
        "loading-role-set-at-once",
        [("pick thi", THIRD), ("set fou", FOURTH), ("fail 0", FOURTH)],
    ),
    Row(
        "loading-a-download-ends",
        [("pick thi", THIRD), ("adopt fou", THIRD), ("fail 0", GEMMA)],
    ),
    Row(
        "loading-turn-off-fails",
        [("pick off", ""), ("fail 0", GEMMA)],
    ),
]

# The bar writes nothing for the model that the role holds; the load counts as the newest pick.
AGAIN_AT_THE_BAR = [
    Row(
        "again-older-waits-load-fails",
        [
            *WAITS_THEN_THIRD_LOADS,
            ("pick thi", THIRD),
            ("fail 0", GEMMA),
            ("install oth", OTHER),
        ],
    ),
    Row(
        "again-after-a-waiting-pick-load-holds",
        [
            ("pick thi", THIRD),
            ("pick oth", THIRD),
            ("yes", THIRD),
            ("pick thi", THIRD),
            ("install oth", THIRD),
            ("load 0", THIRD),
        ],
        (OTHER,),
    ),
    Row(
        "again-after-a-waiting-pick-load-fails",
        [
            ("pick thi", THIRD),
            ("pick oth", THIRD),
            ("yes", THIRD),
            ("pick thi", THIRD),
            ("install oth", THIRD),
            ("fail 0", OTHER),
        ],
    ),
    Row("again-nothing-loads", [*WAITS, ("pick fil", GEMMA), ("install oth", GEMMA)], (OTHER,)),
]

# The settings screen and the catalog write the same model again, which loads again.
AGAIN_ELSEWHERE = [
    Row(
        "again-second-load-holds-before-the-first-fails",
        [("pick thi", THIRD), ("pick thi", THIRD), ("load 1", THIRD), ("fail 0", THIRD)],
    ),
    Row(
        "again-both-loads-fail",
        [
            *WAITS_THEN_THIRD_LOADS,
            ("pick thi", THIRD),
            ("fail 0", THIRD),
            ("fail 1", GEMMA),
            ("install oth", OTHER),
        ],
    ),
    Row(
        "again-second-load-holds",
        [
            *WAITS_THEN_THIRD_LOADS,
            ("pick thi", THIRD),
            ("fail 0", THIRD),
            ("load 1", THIRD),
            ("install oth", THIRD),
        ],
        (OTHER,),
    ),
]


ENGINES = {OTHER: "openvino", THIRD: "mistral.rs", FOURTH: "ik_llama"}


class _World:
    """The engines and the worker loads, each of which ends when a step says so."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, get_services: mock.MagicMock) -> None:
        self.missing = {OTHER}
        self.refused: set[str] = set()
        self.installs = {word: threading.Event() for word in ENGINES}
        self.loads = [threading.Event() for _ in range(4)]
        self.failing: set[int] = set()
        self.begun = 0
        self.started = 0
        self._loads = PickOrder.loads
        monkeypatch.setattr(PickOrder, "loads", lambda *call: self._begin(*call))
        get_services.return_value.reload_role.side_effect = self._load
        monkeypatch.setattr(engine_service, "engine_to_install", self._engine_to_install)
        monkeypatch.setattr(engine_service, "install", self._install)

    def _engine_to_install(
        self, ref: str, _role: WorkerRole, declared: str | None = None
    ) -> engine_service.EngineOption | None:
        word = WORDS.get(ref, "")
        if word not in self.missing:
            return None
        return engine_service.EngineOption(
            ENGINES[word], installed=False, backend="cpu", download_bytes=1
        )

    def _install(self, name: str, *, cancel: Any, **_kw: Any) -> engine_service.InstalledBuild:
        word = next(word for word, engine in ENGINES.items() if engine == name)
        assert self.installs[word].wait(30)
        cancel.check_cancelled()
        if word in self.refused:
            raise engine_service.EngineInstallRefusedError(f"No pack of {name} is published.")
        self.missing.discard(word)
        return engine_service.InstalledBuild(name, "1", "cpu")

    def _begin(self, order: PickOrder, pick: Pick, receipt: UpdateReceipt | None) -> None:
        self.begun += 1
        self._loads(order, pick, receipt)

    def _load(self, _role: WorkerRole, *, wait: bool) -> None:
        number = self.started
        self.started += 1
        assert self.loads[number].wait(30)
        if number in self.failing:
            raise RuntimeError(f"load {number} failed")

    def release(self) -> None:
        for gate in [*self.installs.values(), *self.loads]:
            gate.set()


class _Play:
    """Runs the steps of a row on the screen."""

    def __init__(self, app: LilbeeAppHost, pilot: Any, pick: late.Pick, world: _World) -> None:
        self.app, self.pilot, self.pick, self.world = app, pilot, pick, world
        self._steps: dict[str, Callable[[str], Awaitable[None]]] = {
            "pick": self._pick,
            "yes": self._yes,
            "no": self._no,
            "install": self._install,
            "refuse": self._refuse,
            "cancel": self._cancel,
            "load": self._load,
            "fail": self._fail,
            "set": self._set,
            "adopt": self._adopt,
            "needs": self._needs,
            "downloading": self._downloading,
            "empty": self._empty,
        }

    async def step(self, text: str) -> None:
        # A load gets its number when its thread arrives, so each arrives before the next pick.
        await self._ends(lambda: self.world.started == self.world.begun)
        name, _, argument = text.partition(" ")
        await self._steps[name](argument)

    async def _ends(self, predicate: Any) -> None:
        assert await wait_until(self.pilot, predicate, timeout=WAIT_S)

    async def _pick(self, word: str) -> None:
        if word == "off":
            RoleRow.on_click(mock.Mock(app=self.app, _key=ROLE), mock.Mock())
            return
        await self.pick(self.app, self.pilot, ROLE, word)
        await self._ends(lambda: late._no_picker(self.app))

    async def _yes(self, _: str) -> None:
        await late._confirm(self.app, self.pilot)

    async def _no(self, _: str) -> None:
        await late._confirm(self.app, self.pilot, "n")

    async def _install(self, word: str) -> None:
        task_id = self._task(word).task_id
        self.world.installs[word].set()
        await self._task_ends(word, TaskStatus.DONE)
        # The pick is applied after DONE, and the task bar drops the task after that.
        await self._ends(lambda: task_id not in self.app.task_bar._task_targets)

    async def _refuse(self, word: str) -> None:
        self.world.refused.add(word)
        self.world.installs[word].set()
        await self._task_ends(word, TaskStatus.FAILED)

    async def _cancel(self, word: str) -> None:
        self.app.task_bar.cancel_task(self._task(word).task_id)
        await self._task_ends(word, TaskStatus.CANCELLED)

    def _task(self, word: str) -> Any:
        engine = msg.ENGINE_TASK_NAME.format(engine=ENGINES[word])
        return next(task for task in self._all_tasks() if task.name == engine)

    def _all_tasks(self) -> list[Any]:
        queue = self.app.task_bar.queue
        return [*_engine_tasks(self.app), *queue.queued_tasks]

    async def _task_ends(self, word: str, status: TaskStatus) -> None:
        await self._ends(lambda: self._task(word).status is status)

    async def _load(self, number: str) -> None:
        await self._load_ends(int(number), msg.MODEL_SWAP_DONE.split("{")[0])

    async def _fail(self, number: str) -> None:
        self.world.failing.add(int(number))
        await self._load_ends(int(number), f"load {number} failed")

    async def _load_ends(self, number: int, said: str) -> None:
        await self._ends(lambda: self.world.started > number)
        before = sum(said in toast for toast in _toasts())
        self.world.loads[number].set()
        await self._ends(lambda: sum(said in toast for toast in _toasts()) > before)

    async def _set(self, word: str) -> None:
        assert self.app.set_setting(ROLE, REFS[word])

    async def _adopt(self, word: str) -> None:
        self.app.task_bar._adopt_download(
            mock.Mock(task=ModelTask.VISION, pull_ref=REFS[word], display_name=word)
        )

    async def _needs(self, word: str) -> None:
        self.world.missing.add(word)

    async def _downloading(self, word: str) -> None:
        busy = {REFS[word]: word}
        self.app.task_bar.downloading_label_for = busy.get  # type: ignore[method-assign]

    async def _empty(self, _: str) -> None:
        cfg.vision_model = ""


@pytest.fixture(autouse=True)
def _models(
    monkeypatch: pytest.MonkeyPatch,
    services: mock.MagicMock,  # noqa: F811 - its fake write must be under the real one
) -> Iterator[None]:
    """A fourth model in the pickers, and the real config write, so a rollback restores it."""
    monkeypatch.setitem(late.WORDS, FOURTH, FOURTH_REF)
    monkeypatch.setattr(late, "OPTIONS", [*late.OPTIONS, ModelOption("Fourth", FOURTH_REF)])
    with mock.patch("lilbee.cli.tui.app.apply_settings_update", apply_settings_update):
        yield


BAR, *ELSEWHERE = late.VISION_CALLERS


def _cells() -> list[Any]:
    """Each row at each caller that can show it."""
    rows = [(caller, row) for caller in late.VISION_CALLERS for row in ROWS]
    rows += [(BAR, row) for row in AGAIN_AT_THE_BAR]
    rows += [(caller, row) for caller in ELSEWHERE for row in AGAIN_ELSEWHERE]
    return [pytest.param(*caller.values, row, id=f"{caller.id}-{row.name}") for caller, row in rows]


@pytest.mark.parametrize(("app_type", "pick", "row"), _cells())
async def test_the_role_holds_the_newest_pick_that_did_not_fail(
    monkeypatch: pytest.MonkeyPatch,
    services: mock.MagicMock,  # noqa: F811 - the fixture imported above
    app_type: Any,
    pick: late.Pick,
    row: Row,
) -> None:
    cfg.vision_model = GGUF_REF
    world = _World(monkeypatch, services)
    app = app_type()
    async with app.run_test(size=(140, 50)) as pilot:
        play = _Play(app, pilot, pick, world)
        try:
            for number, (step, expected) in enumerate(row.steps):
                await play.step(step)
                want = REFS.get(expected, "")
                holds = await wait_until(
                    pilot, lambda want=want: cfg.vision_model == want, timeout=WAIT_S
                )
                assert holds, f"ROLE after step {number} ({step}): {cfg.vision_model}, not {want}"
            wanted = [late._skipped(REFS[word]) for word in row.skipped]
            assert await wait_until(pilot, lambda: _skips() == wanted), f"TOASTS {_skips()}"
            moved = await comes(pilot, lambda: cfg.vision_model != want or _skips() != wanted)
            assert not moved, f"ROLE moved after the last step: {cfg.vision_model}, {_skips()}"
            saved = persistent_settings.load(cfg.data_root).get(ROLE, GGUF_REF)
            assert saved == want
        finally:
            world.release()


def _skips() -> list[str]:
    ending = msg.MODEL_PICKER_LATE_PICK_SKIPPED.partition("{model}")[2]
    return [toast for toast in _toasts() if toast.endswith(ending)]


@pytest.mark.parametrize(
    ("steps", "said"),
    [
        (
            ["pick thi", "pick fou", "fail 0", "fail 1"],
            [
                msg.MODEL_SWAP_REPLACED.format(error="load 0 failed", name=FOURTH_REF),
                msg.MODEL_SWAP_FAILED.format(error="load 1 failed"),
            ],
        ),
        (
            ["pick thi", "pick thi", "fail 0", "fail 1"],
            [
                msg.MODEL_SWAP_REPLACED.format(error="load 0 failed", name=late.THIRD_REF),
                msg.MODEL_SWAP_FAILED.format(error="load 1 failed"),
            ],
        ),
    ],
    ids=["another-model", "the-same-model"],
)
async def test_a_failed_load_says_which_model_the_role_holds(
    monkeypatch: pytest.MonkeyPatch,
    services: mock.MagicMock,  # noqa: F811 - the fixture imported above
    steps: list[str],
    said: list[str],
) -> None:
    cfg.vision_model = GGUF_REF
    world = _World(monkeypatch, services)
    app = late._BarApp()
    async with app.run_test(size=(140, 50)) as pilot:
        play = _Play(app, pilot, late._use_installed_pick, world)
        try:
            for step in steps:
                await play.step(step)
            assert [toast for toast in _toasts() if " failed" in toast] == said
        finally:
            world.release()


async def test_a_pick_that_waits_when_the_app_closes_changes_nothing(
    monkeypatch: pytest.MonkeyPatch,
    services: mock.MagicMock,  # noqa: F811 - the fixture imported above
) -> None:
    cfg.vision_model = GGUF_REF
    world = _World(monkeypatch, services)
    app = late._VisionBarApp()
    async with app.run_test(size=(140, 50)) as pilot:
        await late._pick_and_download(app, pilot, late._bar_pick, OTHER, ROLE)
        app.exit()
        world.release()
    assert cfg.vision_model == GGUF_REF
    assert ROLE not in persistent_settings.load(cfg.data_root)


async def test_a_rebuild_answered_while_a_newer_embedder_loads_waits_for_that_load(
    monkeypatch: pytest.MonkeyPatch,
    services: mock.MagicMock,  # noqa: F811 - the fixture imported above
) -> None:
    """Both picks wait on an engine, and the question of the newer one opens on top."""
    pick_module = "lilbee.cli.tui.widgets.model_pick"
    monkeypatch.setattr(f"{pick_module}.index_has_chunks", lambda: True)
    monkeypatch.setattr(f"{pick_module}.embed_pick_needs_rebuild", lambda _ref: True)
    cfg.embedding_model = GGUF_REF
    world = _World(monkeypatch, services)
    world.missing.add(THIRD)
    world.failing.add(0)
    app = late._BarApp()

    def questions() -> int:
        return sum(isinstance(screen, ConfirmDialog) for screen in app.screen_stack)

    fake_write = mock.patch("lilbee.cli.tui.app.apply_settings_update", late._store)
    async with app.run_test(size=(140, 50)) as pilot:
        fake_write.start()
        try:
            for word in (OTHER, THIRD):
                CatalogScreen._activate(mock.Mock(app=app), "embedding_model", REFS[word], word)
                await late._confirm(app, pilot)
            world.installs[OTHER].set()
            assert await wait_until(pilot, lambda: questions() == 1, timeout=WAIT_S)
            world.installs[THIRD].set()
            assert await wait_until(pilot, lambda: questions() == 2, timeout=WAIT_S)
            await pilot.press("y")
            assert await wait_until(
                pilot, lambda: cfg.embedding_model == late.THIRD_REF, timeout=WAIT_S
            )
            await pilot.press("y")
            assert await wait_until(pilot, lambda: questions() == 0)
            assert cfg.embedding_model == late.THIRD_REF
            world.loads[0].set()
            assert await wait_until(pilot, lambda: cfg.embedding_model == OTHER_REF, timeout=WAIT_S)
            assert _skips() == []
        finally:
            world.release()
            fake_write.stop()

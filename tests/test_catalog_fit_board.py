"""Tests for the fit answers of one open catalog, and the order they give its rows."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

import pytest

from conftest import make_test_catalog_model
from lilbee.catalog.models import ModelFamily, ModelVariant
from lilbee.catalog.types import ModelTask
from lilbee.cli.tui.screens.catalog_fit import (
    FitBoard,
    FitWork,
    key_of,
    refused_keys,
    row_model,
    work_for,
)
from lilbee.cli.tui.screens.catalog_utils import LocalCatalogRow
from lilbee.modelhub.fit_judge import KeptFits
from lilbee.providers.roles import WorkerRole
from lilbee.runtime.hardware import FitChip, FitLevel

_FITS = FitChip(FitLevel.FITS)
_REFUSED = FitChip(FitLevel.WONT_RUN, "No room.")
_CHAT = ("chat", "Picks")
_GB = 1024**3


def _row(name: str, fit: FitChip | None = None, **fields: object) -> LocalCatalogRow:
    ref = f"org/{name}"
    values: dict[str, object] = {
        "name": name,
        "task": ModelTask.CHAT,
        "params": "--",
        "size": "--",
        "quant": "--",
        "downloads": "--",
        "featured": True,
        "installed": False,
        "sort_downloads": 0,
        "sort_size": 1.0,
        "ref": ref,
        "fit": fit,
        "catalog_model": make_test_catalog_model(hf_repo=ref, size_gb=1.0),
    }
    return LocalCatalogRow(**{**values, **fields})  # type: ignore[arg-type]


def _names(rows: list[LocalCatalogRow]) -> str:
    return " ".join(r.name for r in rows)


def _not_installed(row: LocalCatalogRow) -> str | None:
    return None


def _kept(facts: str = "now", largest_file: int | None = None) -> KeptFits:
    return KeptFits(dict.fromkeys(WorkerRole, facts), {}, largest_file)


def _quiet_board() -> FitBoard:
    board = FitBoard()
    board.settle("chat", frozenset())
    return board


def test_a_remote_row_has_no_model_and_a_pick_has_the_model_of_its_size() -> None:
    variant = ModelVariant(
        hf_repo="org/a", filename="a.gguf", param_count="8B", quant="Q4", size_mb=2048
    )
    family = ModelFamily(
        slug="a", name="A", task=ModelTask.CHAT, description="x", variants=(variant,)
    )

    model = row_model(_row("a", catalog_model=None, variant=variant, family=family))

    assert model is not None
    assert (model.hf_repo, model.gguf_filename, model.size_gb) == ("org/a", "a.gguf", 2.0)
    assert row_model(_row("a", catalog_model=None)) is None


def test_the_work_reads_installed_files_and_ends_each_section_at_one_that_runs() -> None:
    here, other, remote = _row("here", installed=True), _row("other"), _row("r", catalog_model=None)

    work = work_for(
        [here, other, remote], [[other], [remote]], lambda r: "f" if r.installed else None
    )

    assert work.installed == ((key_of(here), "f"),)
    assert [([m.hf_repo for m in w.models], w.wanted) for w in work.walks] == [
        (["org/other"], 3),
        (["org/other"], 1),
    ]
    assert work and not FitWork()


def test_a_row_says_only_what_was_answered() -> None:
    board = FitBoard()
    rows = [_row("fits"), _row("open"), _row("browse", featured=False), _row("remote")]
    rows[-1].catalog_model = None
    board.record(key_of(rows[0]), _FITS)
    board.record(key_of(rows[1]), None)

    board.stamp(rows, _not_installed)

    assert [r.fit for r in rows] == [_FITS, None, None, None]
    assert [r.unchecked for r in rows] == [False, True, False, False]


def test_a_row_without_an_answer_shows_the_kept_one() -> None:
    board = FitBoard()
    board.renew(_kept(largest_file=_GB // 2))
    row = _row("large")

    board.stamp([row], _not_installed)
    assert row.fit is not None and row.fit.level is FitLevel.WONT_RUN

    board.stamp([row], lambda r: "org/large/f.gguf")
    assert row.fit is None


def test_changed_facts_drop_every_answer() -> None:
    board = FitBoard()
    row = _row("a")
    assert board.renew(_kept()) is False
    board.record(key_of(row), _FITS)
    board.shown.add(key_of(row))
    board.finished.add("chat")

    assert board.renew(_kept()) is False
    assert board.shown and board.finished

    assert board.renew(_kept("later")) is True
    board.stamp([row], _not_installed)
    assert row.fit is None
    assert not board.shown and not board.finished


@pytest.mark.parametrize(
    ("rows", "answers", "to_ask"),
    [
        ([_row("a"), _row("b")], {}, "a b"),
        ([_row("a"), _row("b")], {"a": _FITS}, ""),
        ([_row("a"), _row("b")], {"b": _FITS}, "a"),
        ([_row("a"), _row("b")], {"a": _REFUSED}, "b"),
        ([_row("a"), _row("b")], {"a": _REFUSED, "b": _REFUSED}, ""),
        ([_row("a"), _row("b"), _row("c")], {"a": _REFUSED, "b": _FITS}, ""),
        ([_row("a"), _row("b")], {"a": None, "b": _FITS}, ""),
        ([_row("a", _FITS), _row("b")], {}, "a b"),
        ([_row("remote", catalog_model=None), _row("here", installed=True)], {}, ""),
    ],
    ids=[
        "none-asked",
        "leads",
        "open-before-one-that-runs",
        "open-behind-refused",
        "none-left",
        "one-that-runs-behind-refused",
        "asked-without-answer",
        "old-chip-on-the-row",
        "nothing-to-ask",
    ],
)
def test_a_section_is_asked_until_a_row_that_runs_leads(
    rows: list[LocalCatalogRow], answers: dict[str, FitChip | None], to_ask: str
) -> None:
    """The answers count, and not the chips that an earlier paint left on the rows."""
    board = FitBoard()
    for name, answer in answers.items():
        board.record(key_of(_row(name)), answer)

    open_rows = board.lead_rows(rows, lambda r: "f" if r.installed else None)

    assert _names(open_rows) == to_ask


def test_a_row_counts_as_answered_only_with_an_answer() -> None:
    board = FitBoard()
    board.record(key_of(_row("a")), _FITS)
    board.record(key_of(_row("b")), None)

    assert [board.answered(_row(name)) for name in "abc"] == [True, False, False]


def test_a_refusal_kept_from_before_is_asked_again_with_the_rows_behind_it() -> None:
    board = FitBoard()
    board.renew(_kept(largest_file=2 * _GB))
    large = make_test_catalog_model(hf_repo="org/large", size_gb=4.0)
    rows = [_row("large", catalog_model=large), _row("open")]
    assert board.chip(rows[0], _not_installed) is not None

    assert _names(board.lead_rows(rows, _not_installed)) == "large open"
    assert _names(board.lead_rows(rows[:1], _not_installed)) == ""


def _arranged(rows: list[LocalCatalogRow], held: frozenset[tuple[str, str]]) -> str:
    """The order of *rows* that were painted before their answers landed."""
    board = _quiet_board()
    board.arrange(_CHAT, [replace(r, fit=None) for r in rows], held)
    board.record(("org/asked", "chat"), None)
    return _names(board.arrange(_CHAT, rows, held))


def test_refused_rows_go_last_and_the_others_keep_their_order() -> None:
    rows = [_row("a", _REFUSED), _row("b"), _row("c", _FITS), _row("d", _REFUSED), _row("e")]

    assert _arranged(rows, frozenset()) == "b c e a d"
    assert refused_keys(rows) == {("org/a", "chat"), ("org/d", "chat")}


@pytest.mark.parametrize("held", ["a", "b", "c", "d", "e"])
def test_a_held_row_keeps_its_index(held: str) -> None:
    rows = [_row("a", _REFUSED), _row("b"), _row("c", _FITS), _row("d", _REFUSED), _row("e")]

    order = _arranged(rows, frozenset({(f"org/{held}", "chat")})).split()

    assert order.index(held) == "abcde".index(held)
    assert sorted(order) == list("abcde")


def test_a_row_without_an_answer_goes_between_the_ones_that_run_and_the_refused_ones() -> None:
    rows = [_row("asked"), _row("a", _REFUSED), _row("open"), _row("b", _FITS)]

    assert _arranged(rows, frozenset()) == "open b asked a"
    assert _arranged(rows, frozenset({("org/asked", "chat")})) == "asked a open b"


@pytest.mark.parametrize("answer", [_REFUSED, None], ids=["refused", "no-answer"])
def test_an_answer_that_lands_on_another_tab_counts_at_the_next_opening(
    answer: FitChip | None,
) -> None:
    board = _quiet_board()
    rows = [_row("a"), _row("b")]
    board.arrange(_CHAT, rows, frozenset())
    board.arrange(("embed", "Picks"), [_row("x")], frozenset())

    rows[0].fit = answer
    board.record(key_of(rows[0]), answer)

    assert board.open_tab("embed", rows) is False
    assert board.open_tab("chat", rows) is True
    assert _names(board.arrange(_CHAT, rows, frozenset())) == "b a"


def test_the_end_of_the_first_check_of_a_tab_paints_it() -> None:
    board = FitBoard()

    assert [board.settle(tab, frozenset()) for tab in ("chat", "chat", "embed")] == [
        True,
        False,
        True,
    ]


def test_a_section_waits_for_the_end_of_the_run_then_moves_once() -> None:
    board = FitBoard()
    first, second, third = _row("a"), _row("b"), _row("c")
    rows = [first, second, third]
    board.start()
    assert _names(board.arrange(_CHAT, rows, frozenset())) == "a b c"
    first.fit = _REFUSED
    assert _names(board.arrange(_CHAT, rows, frozenset())) == "a b c"

    assert board.settle("chat", frozenset()) is True
    assert _names(board.arrange(_CHAT, rows, frozenset())) == "b c a"

    second.fit = _REFUSED
    board.settle("chat", {("org/c", "chat")})
    assert _names(board.arrange(_CHAT, rows, frozenset())) == "b c a"

    assert board.open_tab("chat", rows) is True
    assert _names(board.arrange(_CHAT, rows, frozenset())) == "c a b"
    assert board.open_tab("chat", rows) is False


def test_an_opening_keeps_the_section_of_a_held_row_until_the_end_of_the_run() -> None:
    board, installed = FitBoard(), ("chat", "Installed")
    rows, others = [_row(n) for n in "abcd"], [_row("x"), _row("y")]
    on_c = {("org/c", "chat")}
    board.start()
    board.arrange(_CHAT, rows, on_c)
    board.arrange(installed, others, on_c)
    rows[0].fit = others[0].fit = _REFUSED

    assert board.open_tab("chat", rows + others) is True
    assert _names(board.arrange(_CHAT, rows, on_c)) == "a b c d"
    assert _names(board.arrange(installed, others, on_c)) == "y x"

    assert board.settle("chat", on_c) is True
    assert _names(board.arrange(_CHAT, rows, on_c)) == "b d c a"


def test_changed_facts_move_a_held_row_only_once_it_is_free() -> None:
    board = _quiet_board()
    rows = [_row("a", _REFUSED), _row("b"), _row("c")]
    on_c = {("org/c", "chat")}
    board.renew(_kept())
    assert _names(board.arrange(_CHAT, rows, frozenset())) == "b c a"

    board.renew(_kept("later"))
    rows[0].fit = None
    assert _names(board.arrange(_CHAT, rows, on_c)) == "b c a"
    assert board.settle("chat", on_c) is True
    assert _names(board.arrange(_CHAT, rows, on_c)) == "b c a"

    assert board.settle("chat", frozenset()) is True
    assert _names(board.arrange(_CHAT, rows, frozenset())) == "a b c"
    assert board.settle("chat", on_c) is False


def test_an_answer_after_an_opening_leaves_its_rail_alone_until_the_end_of_the_run() -> None:
    board, rails = FitBoard(), _rails("a", "b", "c", "d")
    refused = frozenset({("org/a", "chat")})
    board.start()
    board.open_tab("chat", [_row("a")])

    painted = board.arrange_rails("chat", rails(frozenset()), refused, rails, frozenset())

    assert _shown(painted) == "a | b c"


def test_changed_facts_bring_back_a_model_once_the_held_one_is_free() -> None:
    board, rails = _quiet_board(), _rails("a", "b", "c", "d")
    refused, on_b = frozenset({("org/a", "chat")}), {("org/b", "chat")}
    board.renew(_kept())
    painted = board.arrange_rails("chat", rails(refused), refused, rails, frozenset())
    assert _shown(painted) == "b | c d"

    board.renew(_kept("later"))
    assert _shown(board.arrange_rails("chat", painted, frozenset(), rails, on_b)) == "b | c d"
    board.settle("chat", on_b)

    assert board.settle("chat", frozenset()) is True
    painted = board.arrange_rails("chat", painted, frozenset(), rails, frozenset())
    assert _shown(painted) == "a | b c"


def test_a_held_refused_row_stays_until_the_cursor_leaves() -> None:
    board = FitBoard()
    rows = [_row("a", None), _row("b")]
    on_a, on_b = {("org/a", "chat")}, {("org/b", "chat")}
    board.arrange(_CHAT, rows, on_a)
    rows[0].fit = _REFUSED

    board.settle("chat", on_a)
    assert _names(board.arrange(_CHAT, rows, on_a)) == "a b"
    assert board.settle("chat", on_a) is False

    assert board.settle("chat", frozenset()) is True
    assert _names(board.arrange(_CHAT, rows, frozenset())) == "b a"
    assert board.settle("chat", on_b) is False


def test_a_new_row_that_is_refused_already_joins_at_the_end() -> None:
    board = FitBoard()
    board.arrange(_CHAT, [_row("a")], frozenset())

    order = board.arrange(_CHAT, [_row("x", _REFUSED), _row("y"), _row("a")], frozenset())

    assert _names(order) == "a y x"


def _rails(*names: str) -> Callable[[frozenset[tuple[str, str]]], dict[str, list[LocalCatalogRow]]]:
    """Discover with one place in For You and two in Fresh, filled from *names*."""

    def _without(hidden: frozenset[tuple[str, str]]) -> dict[str, list[LocalCatalogRow]]:
        left = [_row(n) for n in names if (f"org/{n}", "chat") not in hidden]
        return {"for_you": left[:1], "fresh": left[1:3]}

    return _without


def _shown(rails: dict[str, list[LocalCatalogRow]]) -> str:
    return " | ".join(_names(rows) for rows in rails.values())


def test_a_refused_row_of_a_rail_gives_its_place_to_the_next() -> None:
    board, rails = _quiet_board(), _rails("a", "b", "c", "d")
    painted = rails(frozenset())
    assert _shown(painted) == "a | b c"

    shown = board.arrange_rails("chat", painted, {("org/a", "chat")}, rails, frozenset())

    assert _shown(shown) == "b | c d"


def test_a_rail_keeps_a_painted_refused_row_while_a_run_goes_on() -> None:
    board, rails = _quiet_board(), _rails("a", "b", "c", "d")
    board.start()
    painted = rails(frozenset())
    refused = frozenset({("org/a", "chat")})

    assert _shown(board.arrange_rails("chat", painted, refused, rails, frozenset())) == "a | b c"
    assert board.settle("chat", frozenset()) is True
    assert _shown(board.arrange_rails("chat", painted, refused, rails, frozenset())) == "b | c d"


def test_a_rail_moves_no_held_row() -> None:
    board, rails = _quiet_board(), _rails("a", "b", "c", "d")
    painted = rails(frozenset())
    refused = frozenset({("org/a", "chat")})
    on_b = {("org/b", "chat")}

    assert _shown(board.arrange_rails("chat", painted, refused, rails, on_b)) == "a | b c"
    assert board.open_tab("chat", [_row("a", _REFUSED)]) is True
    assert _shown(board.arrange_rails("chat", painted, refused, rails, on_b)) == "a | b c"
    assert _shown(board.arrange_rails("chat", painted, refused, rails, frozenset())) == "b | c d"


def test_a_refused_row_that_does_not_show_never_takes_a_place() -> None:
    board, rails = _quiet_board(), _rails("a", "b", "c", "d")
    painted = rails(frozenset())

    board.arrange_rails("chat", painted, {("org/d", "chat")}, rails, frozenset())
    shown = board.arrange_rails(
        "chat", painted, frozenset({("org/a", "chat"), ("org/d", "chat")}), rails, frozenset()
    )

    assert _shown(shown) == "b | c"


def test_a_reopened_row_of_a_section_is_judged_again() -> None:
    board = _quiet_board()
    rows = [_row("a"), _row("b")]
    board.record(key_of(rows[0]), None)
    board.record(key_of(rows[1]), None, retry=True)

    assert not board.lead_rows(rows, _not_installed)
    assert board.reopen()

    assert _names(board.lead_rows(rows, _not_installed)) == "b"
    assert not board.reopen()


def test_an_answered_row_counts_as_asked() -> None:
    board = _quiet_board()

    board.record(key_of(_row("b")), None, retry=True)

    assert key_of(_row("b")) in board.shown


def test_a_release_makes_the_next_settle_paint_a_waiting_order() -> None:
    board = _quiet_board()
    board.renew(_kept())
    rows = [_row("a"), _row("b")]
    board.arrange(_CHAT, rows, frozenset())
    board.record(key_of(rows[0]), _REFUSED)
    rows[0].fit = _REFUSED
    board.finished.add("chat")
    board.settle("chat", frozenset())
    board.arrange(_CHAT, rows, {key_of(rows[0])})

    assert not board.settle("chat", frozenset())
    board.release()

    assert board.settle("chat", frozenset())

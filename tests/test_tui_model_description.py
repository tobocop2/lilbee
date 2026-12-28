"""The description part of the model details window."""

from __future__ import annotations

import threading
import unicodedata
from dataclasses import replace

import pytest
from markdown_it import MarkdownIt
from pygments import lexers
from textual.containers import VerticalScroll
from textual.widgets import Markdown, Static

from _async_wait import wait_until
from lilbee.app.model_description import ModelDescription
from lilbee.app.model_facts import model_facts
from lilbee.catalog import card_text, hf_client
from lilbee.catalog.card_text import clean_card, clean_line
from lilbee.catalog.hf_client import CardRead
from lilbee.catalog.types import DescriptionState
from lilbee.cli.tui import messages as msg
from lilbee.cli.tui.screens import model_info
from lilbee.cli.tui.screens.catalog_utils import LocalCatalogRow
from lilbee.cli.tui.screens.model_info import ModelInfoModal
from lilbee.modelhub.model_manager.types import RemoteModel
from tests._lilbee_app_test_host import LilbeeAppHost

REF = "acme/model-GGUF/model-Q4_K_M.gguf"


def _row(ref: str = REF, remote: RemoteModel | None = None) -> LocalCatalogRow:
    return LocalCatalogRow(
        name="Model",
        task="chat",
        params="7B",
        size="4 GB",
        quant="Q4_K_M",
        downloads="1",
        featured=False,
        installed=False,
        sort_downloads=1,
        sort_size=4.0,
        ref=ref,
        backend="native",
        remote_model=remote,
    )


class _Host(LilbeeAppHost):
    def __init__(self, row: LocalCatalogRow) -> None:
        super().__init__()
        self.row = row

    def on_mount(self) -> None:
        self.push_screen(ModelInfoModal(self.row))


def _reads(monkeypatch: pytest.MonkeyPatch, description: ModelDescription) -> None:
    monkeypatch.setattr(model_info, "read_description", lambda ref, cancelled: description)


def _available(text: str, **extra: object) -> ModelDescription:
    return ModelDescription(state=DescriptionState.AVAILABLE, text=text, **extra)


async def _loaded(pilot) -> ModelInfoModal:
    await wait_until(pilot, lambda: isinstance(pilot.app.screen, ModelInfoModal))
    await pilot.app.workers.wait_for_complete()
    await pilot.pause()
    screen = pilot.app.screen
    assert isinstance(screen, ModelInfoModal)
    return screen


def _note(screen: ModelInfoModal) -> Static:
    return screen.query_one("#info-card-state", Static)


async def test_the_window_shows_at_once_and_the_description_follows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    release = threading.Event()

    def slow(ref: str, cancelled) -> ModelDescription:
        release.wait(10)
        return _available("# Heading\n\nWords of the publisher.")

    monkeypatch.setattr(model_info, "read_description", slow)
    async with _Host(_row()).run_test(size=(100, 40)) as pilot:
        await wait_until(pilot, lambda: isinstance(pilot.app.screen, ModelInfoModal))
        screen = pilot.app.screen
        assert screen.query_one("#info-engine", Static)
        assert str(_note(screen).render()) == msg.MODEL_INFO_DESCRIPTION_LOADING
        release.set()
        await _loaded(pilot)
        assert screen.query_one("#info-card", Markdown).source.startswith("# Heading")
        assert not _note(screen).display


@pytest.mark.parametrize(
    ("state", "text"),
    [
        (DescriptionState.NONE, msg.MODEL_INFO_DESCRIPTION_NONE),
        (DescriptionState.OFFLINE, msg.MODEL_INFO_DESCRIPTION_OFFLINE),
        (DescriptionState.ACCOUNT_NEEDED, msg.MODEL_INFO_DESCRIPTION_ACCOUNT),
        (DescriptionState.TOO_SLOW, msg.MODEL_INFO_DESCRIPTION_TOO_SLOW),
    ],
)
async def test_each_missing_description_says_why(
    monkeypatch: pytest.MonkeyPatch, state: DescriptionState, text: str
) -> None:
    _reads(monkeypatch, ModelDescription(state=state))
    async with _Host(_row()).run_test(size=(100, 40)) as pilot:
        screen = await _loaded(pilot)
        assert str(_note(screen).render()) == text
        assert _note(screen).display


async def test_a_cut_description_says_so(monkeypatch: pytest.MonkeyPatch) -> None:
    _reads(monkeypatch, _available("words", truncated=True))
    async with _Host(_row()).run_test(size=(100, 40)) as pilot:
        screen = await _loaded(pilot)
        assert str(_note(screen).render()) == msg.MODEL_INFO_DESCRIPTION_CUT


@pytest.mark.parametrize(
    "row",
    [
        _row("ollama/llama3:8b"),
        _row(REF, RemoteModel(name="x", task="chat", family="", parameter_size="", provider="p")),
    ],
    ids=["provider-ref", "remote-row"],
)
async def test_a_model_from_elsewhere_has_no_description_part(
    monkeypatch: pytest.MonkeyPatch, row: LocalCatalogRow
) -> None:
    def never(ref: str, cancelled) -> ModelDescription:
        raise AssertionError("no read for a model that is not on HuggingFace")

    monkeypatch.setattr(model_info, "read_description", never)
    async with _Host(row).run_test(size=(100, 40)) as pilot:
        screen = await _loaded(pilot)
        assert not screen.query("#info-card, #info-card-heading, #info-card-state")


async def test_a_ref_that_names_no_repo_shows_no_description(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(model_info, "read_description", lambda ref, cancelled: None)
    async with _Host(_row()).run_test(size=(100, 40)) as pilot:
        screen = await _loaded(pilot)
        assert screen.query_one("#info-card", Markdown).source == ""


async def test_closing_the_window_ends_the_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    started, finish = threading.Event(), threading.Event()
    seen: list[bool] = []

    def slow(ref: str, cancelled) -> ModelDescription:
        started.set()
        finish.wait(10)
        seen.append(cancelled())
        return _available("late")

    monkeypatch.setattr(model_info, "read_description", slow)
    async with _Host(_row()).run_test(size=(100, 40)) as pilot:
        await wait_until(pilot, started.is_set)
        await pilot.press("escape")
        await wait_until(pilot, lambda: not isinstance(pilot.app.screen, ModelInfoModal))
        finish.set()
        await wait_until(pilot, lambda: bool(seen))
        assert seen == [True]


@pytest.mark.parametrize(
    ("href", "opened"),
    [
        ("https://example.com", True),
        ("HTTP://example.com", True),
        ("javascript:alert(1)", False),
        ("file:///etc/passwd", False),
        ("app://quit", False),
        ("relative/page.md", False),
        ("javascript:https://example.com", False),
        ("xhttp://example.com", False),
        ("http://[", False),
    ],
)
async def test_only_a_web_link_opens(
    monkeypatch: pytest.MonkeyPatch, href: str, opened: bool
) -> None:
    _reads(monkeypatch, _available("words"))
    visited: list[str] = []
    app = _Host(_row())
    monkeypatch.setattr(app, "open_url", lambda url, **_: visited.append(url))
    async with app.run_test(size=(100, 40)) as pilot:
        screen = await _loaded(pilot)
        card = screen.query_one("#info-card", Markdown)
        card.post_message(Markdown.LinkClicked(card, href))
        await pilot.pause()
        assert visited == ([href] if opened else [])


@pytest.mark.parametrize("height", [30, 50])
async def test_space_and_b_page_through_a_long_description(
    monkeypatch: pytest.MonkeyPatch, height: int
) -> None:
    _reads(monkeypatch, _available("\n\n".join(f"Line {n}." for n in range(200))))
    async with _Host(_row()).run_test(size=(100, height)) as pilot:
        screen = await _loaded(pilot)
        body = screen.query_one("#info-body", VerticalScroll)
        page = screen.query_one("#info-page", Static)
        await wait_until(pilot, lambda: page.display)
        pages = -(-body.virtual_size.height // body.scrollable_content_region.height)
        first = msg.MODEL_INFO_PAGE.format(page=1, pages=pages)
        assert str(page.render()) == first

        await pilot.press("space")
        second = msg.MODEL_INFO_PAGE.format(page=2, pages=pages)
        await wait_until(pilot, lambda: str(page.render()) == second)
        assert str(page.render()) == second
        await pilot.press("b")
        await wait_until(pilot, lambda: str(page.render()) == first)
        assert str(page.render()) == first

        body.scroll_end(animate=False)
        last = msg.MODEL_INFO_PAGE.format(page=pages, pages=pages)
        await wait_until(pilot, lambda: str(page.render()) == last)
        assert str(page.render()) == last


async def test_a_short_window_shows_no_page_count(monkeypatch: pytest.MonkeyPatch) -> None:
    _reads(monkeypatch, ModelDescription(state=DescriptionState.NONE))
    async with _Host(_row()).run_test(size=(120, 60)) as pilot:
        screen = await _loaded(pilot)
        assert not screen.query_one("#info-page", Static).display


async def test_a_card_of_too_many_blocks_shows_its_start_and_says_so(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(card_text, "_BLOCK_LIMIT", 1)
    _reads(monkeypatch, _available("one\n\ntwo"))
    app = _Host(_row())
    async with app.run_test(size=(112, 40)) as pilot:
        screen = await _loaded(pilot)
        assert screen.query_one("#info-card", Markdown).source == "one\n"
        assert str(_note(screen).render()) == msg.MODEL_INFO_DESCRIPTION_CUT


async def test_the_window_grows_with_the_terminal(monkeypatch: pytest.MonkeyPatch) -> None:
    _reads(monkeypatch, _available("words"))
    app = _Host(_row())
    async with app.run_test(size=(160, 50)) as pilot:
        screen = await _loaded(pilot)
        root = screen.query_one("#info-root")
        assert (root.region.width, root.region.height) == (100, 45)


async def test_a_description_that_arrives_after_the_close_is_dropped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _reads(monkeypatch, _available("words"))
    app = _Host(_row())
    async with app.run_test(size=(112, 40)) as pilot:
        screen = await _loaded(pilot)
        await pilot.press("escape")
        await pilot.pause()
        screen._show_description(_available("later"))
        assert not screen.is_attached


def _drawn(screen: ModelInfoModal) -> str:
    """The text of every strip the description's widgets draw."""
    widgets = screen.query_one("#info-card", Markdown).query("*")
    return "\n".join(strip.text for w in widgets for strip in w.render_lines(w.size.region))


@pytest.mark.parametrize(
    "card",
    [
        "Weights: <tp:%1B]0;PWNED%1B%5C>",
        "Weights: <tp:%1B]52;c;Y3VybA==%1B%5C>",
        "see http://`&#x1B;]0;PWNED&#x1B;&#x5C;`",
        "see http://`&#x202E;gpj.exe`",
    ],
    ids=["title", "clipboard", "title-in-code", "override-in-code"],
)
async def test_no_hidden_character_is_drawn(monkeypatch: pytest.MonkeyPatch, card: str) -> None:
    monkeypatch.setattr(
        hf_client,
        "read_model_card",
        lambda repo, **_: CardRead(DescriptionState.AVAILABLE, card),
    )
    async with _Host(_row()).run_test(size=(112, 40)) as pilot:
        screen = await _loaded(pilot)
        await wait_until(
            pilot,
            lambda: "gpj" in _drawn(screen) or "PWNED" in _drawn(screen) or "tp:" in _drawn(screen),
        )
        drawn = _drawn(screen)
        assert drawn
        assert [c for c in drawn if c != "\n" and unicodedata.category(c) in ("Cc", "Cf")] == []


async def test_the_summary_cannot_reach_the_terminal(monkeypatch: pytest.MonkeyPatch) -> None:
    facts = model_facts(REF).model_copy(
        update={"summary": clean_line("Weights: <tp:%1B]52;c;Y3VybA==%1B%5C>")}
    )
    monkeypatch.setattr(model_info, "_row_facts", lambda row: facts)
    _reads(monkeypatch, ModelDescription(state=DescriptionState.NONE))
    async with _Host(_row()).run_test(size=(112, 40)) as pilot:
        screen = await _loaded(pilot)
        head = screen.query_one("#info-md", Markdown)
        drawn = "".join(
            strip.text for w in head.query("*") for strip in w.render_lines(w.size.region)
        )
        assert "Weights" in drawn
        assert "\x1b" not in drawn


async def test_a_server_model_shows_no_engine(monkeypatch: pytest.MonkeyPatch) -> None:
    remote = RemoteModel(name="x", task="chat", family="", parameter_size="", provider="p")
    async with _Host(_row("ollama/x:latest", remote)).run_test(size=(112, 40)) as pilot:
        screen = await _loaded(pilot)
        assert not screen.query_one("#info-engine", Static).display


@pytest.mark.parametrize("failure", [ImportError("socksio"), ValueError("bad port")])
async def test_a_read_that_raises_leaves_the_window_open(
    monkeypatch: pytest.MonkeyPatch, failure: Exception
) -> None:
    def fail(ref: str, cancelled) -> ModelDescription:
        raise failure

    monkeypatch.setattr(model_info, "read_description", fail)
    app = _Host(_row())
    async with app.run_test(size=(112, 40)) as pilot:
        await wait_until(pilot, lambda: isinstance(pilot.app.screen, ModelInfoModal))
        screen = pilot.app.screen
        await wait_until(
            pilot,
            lambda: str(_note(screen).render()) == msg.MODEL_INFO_DESCRIPTION_FAILED,
        )
        assert isinstance(pilot.app.screen, ModelInfoModal)
    assert app.return_code in (None, 0)


async def test_the_window_draws_with_the_parser_that_checks_the_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    built: list[MarkdownIt] = []
    real = model_info.drawing_parser

    def build() -> MarkdownIt:
        built.append(real())
        return built[-1]

    monkeypatch.setattr(model_info, "drawing_parser", build)
    _reads(monkeypatch, _available("words"))
    async with _Host(_row()).run_test(size=(112, 40)) as pilot:
        await _loaded(pilot)
        assert len(built) >= 2


async def test_no_code_block_has_its_language_guessed(monkeypatch: pytest.MonkeyPatch) -> None:
    guessed: list[str] = []
    real = lexers.guess_lexer

    def guess(code: str, **options: object) -> object:
        guessed.append(code)
        return real(code, **options)

    monkeypatch.setattr(lexers, "guess_lexer", guess)
    urls = "http://a.co/x " * 200
    card = f"```\nfenced words\n```\n\n    indented words\n\n{urls * 40}"
    _reads(monkeypatch, _available(clean_card(card)))
    async with _Host(_row()).run_test(size=(112, 40)) as pilot:
        screen = await _loaded(pilot)
        await wait_until(pilot, lambda: "indented words" in _drawn(screen))
        assert "fenced words" in _drawn(screen)
    assert guessed == []


_HOSTILE = "a`<tp:%1B]0;PWNED%07>\x1b]52;c;eA==\x07\u202e<img src=x>b"


async def test_a_hostile_name_and_file_write_no_control_sequence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _reads(monkeypatch, ModelDescription(state=DescriptionState.NONE))
    row = replace(_row(f"acme/model-GGUF/{_HOSTILE}.gguf"), name=_HOSTILE)
    async with _Host(row).run_test(size=(112, 40)) as pilot:
        await _loaded(pilot)
        written = "".join(
            strip.render(pilot.app.console)
            for strip in pilot.app.screen._compositor.render_strips()
        )
        assert "GGUF file" in written
        assert "\x1b]" not in written
        assert "\u202e" not in written

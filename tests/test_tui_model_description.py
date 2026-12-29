"""The description part of the model details window."""

from __future__ import annotations

import threading
import unicodedata
from dataclasses import replace
from types import SimpleNamespace

import pytest
from markdown_it import MarkdownIt
from markdown_it.token import Token
from pygments import lexers
from textual.containers import VerticalScroll
from textual.widgets import Markdown, Static

from _async_wait import wait_until
from lilbee.app.engine_service import EngineOption
from lilbee.app.model_description import ModelDescription
from lilbee.app.model_facts import ModelFacts, model_facts
from lilbee.catalog import CatalogModel, card_text, hf_client
from lilbee.catalog.card_text import clean_card, clean_line
from lilbee.catalog.hf_client import CardRead
from lilbee.catalog.types import DescriptionState, ModelTask
from lilbee.cli.tui import messages as msg
from lilbee.cli.tui.engine_mark import engine_mark
from lilbee.cli.tui.screens import model_info
from lilbee.cli.tui.screens.catalog_utils import LocalCatalogRow
from lilbee.cli.tui.screens.engine_picker import option_detail
from lilbee.cli.tui.screens.model_info import ModelInfoModal
from lilbee.cli.tui.widgets.dialog import CancelButton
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
@pytest.mark.parametrize("widget", ["#info-md", "#info-md-tail", "#info-card"])
async def test_only_a_web_link_opens(
    monkeypatch: pytest.MonkeyPatch, widget: str, href: str, opened: bool
) -> None:
    _reads(monkeypatch, _available("words"))
    visited: list[str] = []
    app = _Host(_row())
    monkeypatch.setattr(app, "open_url", lambda url, **_: visited.append(url))
    async with app.run_test(size=(100, 40)) as pilot:
        screen = await _loaded(pilot)
        card = screen.query_one(widget, Markdown)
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


@pytest.mark.parametrize(
    "facts",
    [
        ModelFacts(ref=REF, name="Model", engine=EngineOption(name="aa")),
        ModelFacts(ref=REF, name="Model", other_engines=[EngineOption(name="bb")]),
        ModelFacts(ref=REF, name="Model", engine_problem="no engine here"),
    ],
    ids=["current", "others", "problem"],
)
async def test_any_engine_fact_shows_the_engine_section(
    monkeypatch: pytest.MonkeyPatch, facts: ModelFacts
) -> None:
    monkeypatch.setattr(model_info, "_row_facts", lambda row: facts)
    _reads(monkeypatch, ModelDescription(state=DescriptionState.NONE))
    async with _Host(_row()).run_test(size=(112, 60)) as pilot:
        screen = await _loaded(pilot)
        assert screen.query_one("#info-engine", Static).display
        assert _text(screen, "#info-engine") == model_info.engine_section(facts).plain.split("\n")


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
        assert _note(screen).display
    assert app.return_code in (None, 0)


async def test_the_window_draws_with_the_parser_that_checks_the_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parsed: list[str] = []
    real = model_info.drawing_parser

    def build() -> MarkdownIt:
        parser = real()
        parse = parser.parse

        def record(source: str, env: object = None) -> list[Token]:
            parsed.append(source)
            return parse(source, env)

        parser.parse = record
        return parser

    monkeypatch.setattr(model_info, "drawing_parser", build)
    _reads(monkeypatch, _available("card words"))
    async with _Host(_row()).run_test(size=(112, 40)) as pilot:
        screen = await _loaded(pilot)
        head, tail = model_info._markdown_parts(model_info._row_facts(screen._row))
        await wait_until(pilot, lambda: "card words" in parsed)
        assert {head, tail, "card words"} <= set(parsed)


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


def _text(screen: ModelInfoModal, selector: str) -> list[str]:
    """The drawn, non-blank lines of one widget and its children."""
    root = screen.query_one(selector)
    lines = [
        strip.text.strip()
        for widget in (root, *root.query("*"))
        if not widget.children
        for strip in widget.render_lines(widget.outer_size.region)
    ]
    return [line for line in lines if line]


@pytest.mark.parametrize(("estimated", "size"), [(True, "~4.0 GB"), (False, "4.0 GB")])
async def test_each_field_is_drawn_on_its_own_line(
    monkeypatch: pytest.MonkeyPatch, estimated: bool, size: str
) -> None:
    facts = ModelFacts(
        ref=REF,
        name="Model",
        summary="A small model.",
        task=ModelTask.CHAT,
        parameters="7B",
        quantization="Q4_K_M",
        size_gb=4.0,
        size_estimated=estimated,
        min_ram_gb=8.0,
        downloads=1234,
        installed=True,
        file="m.gguf",
        link="https://huggingface.co/acme/model-GGUF",
    )
    monkeypatch.setattr(model_info, "_row_facts", lambda row: facts)
    _reads(monkeypatch, ModelDescription(state=DescriptionState.NONE))
    async with _Host(_row()).run_test(size=(112, 60)) as pilot:
        screen = await _loaded(pilot)
        fields = [
            "A small model.",
            f"Task: {ModelTask.CHAT}",
            "Parameters: 7B",
            f"Download size: {size}",
            "Recommended RAM: 8 GB",
            "Quantization: Q4_K_M",
            "Downloads: 1,234",
            "Status: installed",
        ]
        assert _text(screen, "#info-md") == fields
        assert _text(screen, "#info-md-tail") == [
            "GGUF file: m.gguf",
            msg.MODEL_INFO_HF_LINK.format(url=facts.link),
        ]
        assert _text(screen, "#info-card-heading") == [msg.MODEL_INFO_DESCRIPTION_HEADING]
        assert _text(screen, "#info-hint") == [msg.MODEL_INFO_HINT]
        assert str(screen.query_one(CancelButton).label) == msg.DIALOG_CLOSE_LABEL


async def test_a_file_name_is_drawn_as_it_is(monkeypatch: pytest.MonkeyPatch) -> None:
    facts = ModelFacts(ref=REF, name="Model", file="**a**_b_[c](d).gguf")
    monkeypatch.setattr(model_info, "_row_facts", lambda row: facts)
    _reads(monkeypatch, ModelDescription(state=DescriptionState.NONE))
    async with _Host(_row()).run_test(size=(112, 40)) as pilot:
        screen = await _loaded(pilot)
        assert "GGUF file: **a**_b_[c](d).gguf" in _text(screen, "#info-md-tail")


async def test_a_model_no_engine_loads_says_why(monkeypatch: pytest.MonkeyPatch) -> None:
    facts = ModelFacts(ref=REF, name="Model", engine_problem="no engine here")
    drawn = model_info.engine_section(facts).plain
    assert drawn == f"{msg.MODEL_INFO_ENGINE_HEADING}\nno engine here"


def test_two_other_engines_are_separated() -> None:
    facts = ModelFacts(
        ref=REF,
        name="Model",
        other_engines=[EngineOption(name="aa"), EngineOption(name="bb")],
    )
    others = model_info.engine_section(facts).plain.split("\n")[1]
    first, second = (option_detail(o).plain for o in facts.other_engines)
    assert others == (
        f"{msg.MODEL_INFO_ENGINE_OTHERS} {engine_mark('aa').plain} {first}, "
        f"{engine_mark('bb').plain} {second}"
    )


async def test_a_pick_shows_the_facts_of_the_pick(monkeypatch: pytest.MonkeyPatch) -> None:
    pick = CatalogModel(
        hf_repo="acme/model-GGUF",
        gguf_filename="*Q4_K_M.gguf",
        size_gb=4.0,
        min_ram_gb=8.0,
        description="A pick of the catalog.",
        featured=True,
        downloads=77,
        task=ModelTask.CHAT,
    )
    asked: list[str] = []

    def find(ref: str, hf_client: object) -> CatalogModel:
        asked.append(ref)
        return pick

    monkeypatch.setattr(model_info, "find_pick", find)
    _reads(monkeypatch, ModelDescription(state=DescriptionState.NONE))
    async with _Host(_row()).run_test(size=(112, 60)) as pilot:
        screen = await _loaded(pilot)
        lines = _text(screen, "#info-md")
        assert lines[0] == "A pick of the catalog."
        assert "Downloads: 77" in lines
    assert asked[0] == REF


async def test_a_server_row_shows_the_facts_of_the_server(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def never(ref: str, hf_client: object) -> None:
        raise AssertionError("a server row is not looked up in the catalog")

    monkeypatch.setattr(model_info, "find_pick", never)
    remote = RemoteModel(name="x", task="chat", family="", parameter_size="12B", provider="p")
    row = replace(_row("ollama/x:latest", remote), installed=False)
    async with _Host(row).run_test(size=(112, 40)) as pilot:
        screen = await _loaded(pilot)
        lines = _text(screen, "#info-md")
        assert "Parameters: 12B" in lines
        assert "Status: installed" in lines


async def test_the_picker_marks_the_current_engine(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[dict[str, object]] = []
    monkeypatch.setattr(model_info, "open_engine_picker", lambda app, **kw: seen.append(kw))
    monkeypatch.setattr(
        model_info, "engine_for_ref", lambda ref, config: SimpleNamespace(name="llama.cpp")
    )
    monkeypatch.setattr(model_info.engine_service, "engine_options", lambda *_a, **_k: [])
    _reads(monkeypatch, ModelDescription(state=DescriptionState.NONE))
    ref = "acme/model-GGUF/a\x1b[2Jb.gguf"
    async with _Host(_row(ref)).run_test(size=(112, 40)) as pilot:
        await _loaded(pilot)
        await pilot.press("e")
        await wait_until(pilot, lambda: bool(seen))
        assert seen[0]["current"] == "llama.cpp"
        assert seen[0]["subtitle"] == "acme/model-GGUF/a\\x1b[2Jb.gguf"
        assert seen[0]["model"] == ref

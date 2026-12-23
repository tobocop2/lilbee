"""A source file removed after ingest gets no link in a Sources line."""

from __future__ import annotations

from pathlib import Path
from unittest import mock

import pytest

from lilbee.app.cited_source import cited_source_path_checked
from lilbee.app.services import get_services, set_services
from lilbee.cli.tui.app import LilbeeApp
from lilbee.cli.tui.widgets.message import AssistantMessage, _answer_markdown_parser
from lilbee.core import settings
from lilbee.core.config import cfg, config_scope
from lilbee.data.ingest.discovery import resolve_source_path_checked
from lilbee.retrieval.query.formatting import (
    SourceRef,
    markdown_source_line,
    source_ref_line,
    source_ref_link,
)
from lilbee.sessions import MessageRole, SessionMessage, StoredSourceRef
from tests._async_wait import wait_until
from tests._lilbee_app_test_host import await_chat
from tests.conftest import make_mock_services


@pytest.fixture()
def docs(tmp_path: Path):
    """A documents folder with one file, under its own config."""
    folder = (tmp_path / "docs").resolve()
    folder.mkdir()
    (folder / "kept.md").write_text("x", encoding="utf-8")
    (tmp_path / "data").mkdir()
    config = cfg.model_copy(
        update={
            "data_root": tmp_path / "data",
            "documents_dir": folder,
            "linked_roots": {},
        }
    )
    with config_scope(config):
        settings.update_values(config.data_root, {"linked_roots": {}})
        yield folder


def _ref(source: str) -> SourceRef:
    return SourceRef(source, source, 1)


class TestResolverMustExist:
    def test_a_file_on_disk_resolves(self, docs):
        assert resolve_source_path_checked("kept.md", must_exist=True) == (docs / "kept.md")

    def test_a_removed_file_gives_none_only_when_it_must_exist(self, docs):
        assert resolve_source_path_checked("gone.md", must_exist=True) is None
        assert resolve_source_path_checked("gone.md") == (docs / "gone.md")

    def test_a_path_outside_every_root_gives_none_even_when_the_file_exists(self, docs):
        outside = docs.parent / "outside.md"
        outside.write_text("x", encoding="utf-8")
        assert resolve_source_path_checked("../outside.md", must_exist=True) is None


class TestCitedSourceMustExist:
    def test_a_document_key_follows_the_resolver(self, docs):
        assert cited_source_path_checked("kept.md", must_exist=True) == (docs / "kept.md")
        assert cited_source_path_checked("gone.md", must_exist=True) is None

    @pytest.mark.parametrize(
        ("exists", "must_exist", "found"),
        [(True, True, True), (False, True, False), (False, False, True)],
        ids=["page-on-disk", "page-removed", "page-removed-not-required"],
    )
    def test_a_wiki_page_is_checked_on_disk(self, docs, exists, must_exist, found):
        page = docs.parent / "wiki-page.md"
        if exists:
            page.write_text("x", encoding="utf-8")
        with mock.patch(
            "lilbee.app.cited_source.cited_wiki_lookup", return_value={"wiki/a.md": page}
        ):
            result = cited_source_path_checked("wiki/a.md", must_exist=must_exist)
        assert result == (page if found else None)

    def test_a_wiki_page_that_climbs_out_of_its_folder_gives_none(self, docs):
        lookup = {"wiki/a.md": None}
        with mock.patch("lilbee.app.cited_source.cited_wiki_lookup", return_value=lookup):
            assert cited_source_path_checked("wiki/a.md", must_exist=True) is None


class TestSourcesLine:
    @pytest.mark.parametrize("render", [source_ref_link, source_ref_line, markdown_source_line])
    def test_a_kept_file_links_and_a_removed_one_is_plain_text(self, docs, render):
        assert f"]({(docs / 'kept.md').as_uri()})" in render(_ref("kept.md"))
        (docs / "kept.md").unlink()
        line = render(_ref("kept.md"))
        assert "file:" not in line
        assert "](" not in line
        assert line.startswith("kept.md") or line.startswith("kept\\.md")


@pytest.fixture()
def chat():
    """What the chat screen needs to open with no model."""
    store = mock.MagicMock()
    store.get_sources.return_value = []
    set_services(make_mock_services(store=store))
    with (
        mock.patch("lilbee.cli.tui.app.chat_ready", return_value=True),
        mock.patch("lilbee.cli.tui.app.embedding_ready", return_value=True),
        mock.patch("lilbee.cli.tui.screens.chat.ChatScreen._embedding_ready", return_value=False),
        mock.patch("lilbee.cli.tui.widgets.model_bar.ModelBar.on_mount"),
    ):
        yield
    set_services(None)


def _resumed_links(screen) -> tuple[list[str], str]:
    """The link targets and the shown text of the last answer's bubble."""
    from textual.widgets import Markdown

    source = screen.query(AssistantMessage).last().query_one(Markdown).source
    hrefs: list[str] = []
    shown: list[str] = []
    for token in _answer_markdown_parser().parse(source):
        for child in token.children or []:
            if child.type == "link_open":
                hrefs.append(str(child.attrGet("href")))
            elif child.type == "text":
                shown.append(child.content)
    return hrefs, "".join(shown)


@pytest.mark.parametrize("width", [60, 120])
async def test_a_cited_file_removed_before_a_resume_shows_as_plain_text(chat, width):
    cfg.documents_dir.mkdir(parents=True, exist_ok=True)
    cited = cfg.documents_dir / "notes.md"
    cited.write_text("x", encoding="utf-8")
    sessions = get_services().session_store
    session_id = sessions.create(model_ref=cfg.chat_model, scope="both")
    sessions.add_message(session_id, SessionMessage(role=MessageRole.USER, content="q"))
    sessions.add_message(
        session_id,
        SessionMessage(
            role=MessageRole.ASSISTANT,
            content="Answer [1].",
            sources=("notes.md",),
            source_refs=(StoredSourceRef("notes.md", 1, "page 3"),),
        ),
    )
    app = LilbeeApp()
    async with app.run_test(size=(width, 40)) as pilot:
        screen = await await_chat(app, pilot)
        screen.resume_session(session_id)
        assert await wait_until(pilot, lambda: bool(screen.query(AssistantMessage)))
        await pilot.pause()
        hrefs, shown = _resumed_links(screen)
        assert hrefs == [cited.resolve().as_uri()]
        assert "notes.md, page 3" in shown
        cited.unlink()
        screen.resume_session(session_id)
        await pilot.pause()
        hrefs, shown = _resumed_links(screen)
        assert hrefs == []
        assert "notes.md, page 3" in shown

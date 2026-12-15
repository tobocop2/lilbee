"""A cited wiki page is found under the wiki folder, by the source type of its row."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from conftest import make_citation, write_source, write_wiki_page
from lilbee.app.cited_source import cited_wiki_lookup
from lilbee.app.search import clean_result, resolve_vault_path
from lilbee.app.services import services_scope
from lilbee.core.config import cfg
from lilbee.data.ingest.discovery import cited_page_paths, wiki_page_paths
from lilbee.data.store import SearchChunk, SourceType, Store
from lilbee.retrieval.query.formatting import (
    SourceRef,
    source_file_urls,
    source_ref_line,
    source_ref_link,
    source_refs,
)
from lilbee.server.handlers.documents import _get_source_content_sync
from tests.test_source_writes import _batch, _replace

PAGE = "wiki/entities/member.md"
GONE = "wiki/entities/gone.md"
NOTES = "wiki/entities/notes.md"


@pytest.fixture(autouse=True)
def isolated_env(wiki_isolated_env: Path) -> Iterator[Path]:
    cfg.vault_base = wiki_isolated_env
    yield wiki_isolated_env


@pytest.fixture
def store(isolated_env: Path) -> Iterator[Store]:
    real = Store(cfg)
    services = MagicMock()
    services.store = real
    with services_scope(services):
        yield real


def _ref(source: str) -> SourceRef:
    return SourceRef(source, source, 1)


class TestVaultPath:
    def test_a_wiki_row_gets_its_page_path(self, store: Store, isolated_env: Path):
        write_wiki_page(isolated_env, "entities", "member", "# Member\n")
        _replace(store, PAGE, SourceType.WIKI)
        assert resolve_vault_path(PAGE) == PAGE

    def test_a_wiki_row_whose_page_is_gone_gets_no_path(self, store: Store):
        _replace(store, GONE, SourceType.WIKI)
        assert resolve_vault_path(GONE) is None

    def test_a_document_in_a_folder_named_like_the_wiki_keeps_its_documents_path(
        self, store: Store, isolated_env: Path
    ):
        write_wiki_page(isolated_env, "entities", "notes", "# Page\n")
        write_source(isolated_env, NOTES, "doc")
        _batch(store, NOTES, SourceType.DOCUMENT)
        assert resolve_vault_path(NOTES) == f"documents/{NOTES}"

    def test_a_plain_document_keeps_its_documents_path(self, store: Store, isolated_env: Path):
        write_source(isolated_env, "a.md", "doc")
        assert resolve_vault_path("a.md") == "documents/a.md"


class TestSourcesLink:
    def test_a_wiki_row_links_to_its_page(self, store: Store, isolated_env: Path):
        page = write_wiki_page(isolated_env, "entities", "member", "# Member\n")
        _replace(store, PAGE, SourceType.WIKI)
        assert source_ref_link(_ref(PAGE)) == f"[{PAGE}]({page.resolve().as_uri()})"

    def test_a_document_in_a_folder_named_like_the_wiki_links_to_the_document(
        self, store: Store, isolated_env: Path
    ):
        write_wiki_page(isolated_env, "entities", "notes", "# Page\n")
        doc = write_source(isolated_env, NOTES, "doc")
        _batch(store, NOTES, SourceType.DOCUMENT)
        assert source_ref_link(_ref(NOTES)) == f"[{NOTES}]({doc.resolve().as_uri()})"

    def test_a_plain_document_links_to_the_document(self, store: Store, isolated_env: Path):
        doc = write_source(isolated_env, "a.md", "doc")
        assert source_ref_link(_ref("a.md")) == f"[a.md]({doc.resolve().as_uri()})"


def _hit(source: str, chunk_type: str) -> SearchChunk:
    return SearchChunk(
        source=source,
        content_type="text",
        chunk_type=chunk_type,
        page_start=0,
        page_end=0,
        line_start=0,
        line_end=0,
        chunk="body",
        chunk_index=0,
        vector=[0.1] * cfg.embedding_dim,
    )


class TestAHitSharingANameWithAPage:
    """A document and a page of one name are two rows; a hit reads the row of its own type."""

    @pytest.fixture
    def both(self, store: Store, isolated_env: Path) -> tuple[Path, Path]:
        page = write_wiki_page(isolated_env, "entities", "notes", "# Page\n")
        doc = write_source(isolated_env, NOTES, "doc")
        _batch(store, NOTES, SourceType.DOCUMENT)
        _replace(store, NOTES, SourceType.WIKI)
        return doc, page

    def test_a_document_hit_sharing_a_name_with_a_page_links_to_the_document(
        self, both: tuple[Path, Path]
    ):
        doc, _ = both
        [ref] = source_refs([_hit(NOTES, "raw")], {})
        assert source_ref_link(ref) == f"[{NOTES}]({doc.resolve().as_uri()})"

    def test_a_page_hit_sharing_a_name_with_a_document_links_to_the_page(
        self, both: tuple[Path, Path]
    ):
        _, page = both
        [ref] = source_refs([_hit(NOTES, "wiki")], {})
        assert source_ref_link(ref) == f"[{NOTES}]({page.resolve().as_uri()})"

    def test_a_document_hit_sharing_a_name_with_a_page_gets_the_documents_vault_path(
        self, both: tuple[Path, Path]
    ):
        assert clean_result(_hit(NOTES, "raw"))["vault_path"] == f"documents/{NOTES}"

    def test_a_page_hit_sharing_a_name_with_a_document_gets_the_page_vault_path(
        self, both: tuple[Path, Path]
    ):
        assert clean_result(_hit(NOTES, "wiki"))["vault_path"] == NOTES

    def test_a_ref_that_names_no_type_keeps_the_page(self, both: tuple[Path, Path]):
        _, page = both
        assert source_ref_link(_ref(NOTES)) == f"[{NOTES}]({page.resolve().as_uri()})"

    def test_the_urls_of_a_listed_answer_follow_each_refs_type(self, both: tuple[Path, Path]):
        doc, _ = both
        refs = source_refs([_hit(NOTES, "raw")], {})
        assert source_file_urls(refs) == {NOTES: doc.resolve().as_uri()}

    def test_a_document_type_reads_no_wiki_row(self, store: Store):
        spy = MagicMock(wraps=store.source_ids)
        store.source_ids = spy  # type: ignore[method-assign]
        assert cited_wiki_lookup(NOTES, SourceType.DOCUMENT) == {}
        assert spy.call_count == 0


class TestSourceContentRoute:
    def test_a_wiki_row_returns_its_page(self, store: Store, isolated_env: Path):
        write_wiki_page(isolated_env, "entities", "member", "# Member\n")
        _replace(store, PAGE, SourceType.WIKI)
        response = _get_source_content_sync(PAGE, False)
        assert response.markdown == "# Member\n"

    def test_a_wiki_row_whose_page_is_gone_is_not_found(self, store: Store):
        _replace(store, GONE, SourceType.WIKI)
        with pytest.raises(FileNotFoundError, match=r"gone\.md"):
            _get_source_content_sync(GONE, False)

    def test_a_document_in_a_folder_named_like_the_wiki_returns_the_document(
        self, store: Store, isolated_env: Path
    ):
        write_wiki_page(isolated_env, "entities", "notes", "# Page\n")
        write_source(isolated_env, NOTES, "the document")
        _batch(store, NOTES, SourceType.DOCUMENT)
        assert _get_source_content_sync(NOTES, False).markdown == "the document"

    def test_a_plain_document_returns_the_document(self, store: Store, isolated_env: Path):
        write_source(isolated_env, "a.md", "the document")
        assert _get_source_content_sync("a.md", False).markdown == "the document"


class TestKeysThatAreNotPages:
    def test_a_wiki_row_that_climbs_out_of_the_data_root_gets_no_path_and_no_link(
        self, store: Store, isolated_env: Path
    ):
        (isolated_env.parent / "outside.md").write_text("secret\n", encoding="utf-8")
        _replace(store, "wiki/../../outside.md", SourceType.WIKI)
        assert resolve_vault_path("wiki/../../outside.md") is None
        assert source_ref_link(_ref("wiki/../../outside.md")) == "wiki/../../outside.md"

    def test_a_wiki_page_outside_the_vault_gets_no_path(self, store: Store, isolated_env: Path):
        write_wiki_page(isolated_env, "entities", "member", "# Member\n")
        _replace(store, PAGE, SourceType.WIKI)
        vault = isolated_env / "vault"
        vault.mkdir()
        cfg.vault_base = vault
        assert resolve_vault_path(PAGE) is None


class TestCitedPagePaths:
    def test_only_a_record_citing_a_page_names_one(self, store: Store, isolated_env: Path):
        write_wiki_page(isolated_env, "entities", "notes", "# Page\n")
        _batch(store, NOTES, SourceType.DOCUMENT)
        _replace(store, NOTES, SourceType.WIKI)
        document = make_citation(source_filename=NOTES)
        page = make_citation(source_filename=NOTES, source_type=SourceType.WIKI)
        assert cited_page_paths([document], store, cfg) == {}
        paths = cited_page_paths([document, page], store, cfg)
        assert list(paths) == [NOTES]
        assert paths[NOTES] is not None and paths[NOTES].name == "notes.md"


class TestKeysThatClimbOutOfTheWikiFolder:
    """A wiki row named ``wiki/../secret.txt`` stays inside the data root and outside the wiki."""

    KEY = "wiki/../secret.txt"

    @pytest.fixture
    def secret(self, store: Store, isolated_env: Path) -> Path:
        path = isolated_env / "secret.txt"
        path.write_text("secret\n", encoding="utf-8")
        (isolated_env / "documents" / "secret.txt").write_text("secret\n", encoding="utf-8")
        _replace(store, self.KEY, SourceType.WIKI)
        return path

    def test_the_shared_rule_gives_the_row_no_path(self, store: Store, secret: Path):
        assert wiki_page_paths([self.KEY], store, cfg) == {self.KEY: None}

    def test_search_gives_the_row_no_vault_path(self, secret: Path):
        assert resolve_vault_path(self.KEY) is None

    def test_the_sources_line_gives_the_row_no_link(self, secret: Path):
        assert source_ref_link(_ref(self.KEY)) == self.KEY

    def test_the_route_does_not_serve_the_file(self, secret: Path):
        with pytest.raises(ValueError, match=r"escapes its root: wiki/\.\./secret\.txt"):
            _get_source_content_sync(self.KEY, False)

    def test_a_wiki_row_outside_the_wiki_folder_is_read_as_a_document(
        self, store: Store, isolated_env: Path
    ):
        # The wiki folder prefix is the only key shape that reads the store.
        write_source(isolated_env, "elsewhere/page.md", "the document")
        _replace(store, "elsewhere/page.md", SourceType.WIKI)
        assert resolve_vault_path("elsewhere/page.md") == "documents/elsewhere/page.md"
        assert _get_source_content_sync("elsewhere/page.md", False).markdown == "the document"


class TestUrlsGivenToTheSourcesLine:
    """A urls map that the caller resolved wins over the per-source lookup."""

    def test_a_given_url_is_the_link_of_a_source_with_no_file(self, store: Store):
        urls = {"a.md": "file:///given/a.md"}
        assert source_ref_link(_ref("a.md"), urls) == "[a.md](file:///given/a.md)"
        assert source_ref_line(_ref("a.md"), urls) == "[a.md](file:///given/a.md)"

    def test_a_given_none_leaves_a_source_with_a_file_unlinked(
        self, store: Store, isolated_env: Path
    ):
        write_source(isolated_env, "a.md", "doc")
        urls: dict[str, str | None] = {"a.md": None}
        assert source_ref_link(_ref("a.md"), urls) == "a.md"
        assert source_ref_line(_ref("a.md"), urls) == "a.md"

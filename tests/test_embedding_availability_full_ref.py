"""A model reads as available only when the listed models hold it, matched by its full ref."""

from __future__ import annotations

from types import SimpleNamespace
from unittest import mock
from unittest.mock import MagicMock

import pytest

from lilbee.cli.tui.screens.chat import ChatScreen
from lilbee.cli.tui.widgets.model_bar import ChatModeToggle
from lilbee.core.config import cfg
from lilbee.providers.model_ref import listing_contains, parse_model_ref
from lilbee.retrieval.embedder import Embedder, is_model_available
from lilbee.server.handlers import models as handlers

REMOTE = "ollama/embed:v1"
LOCAL_ONLY = ["acme/embed-gguf"]


@pytest.fixture
def provider() -> MagicMock:
    provider = MagicMock()
    provider.list_models.return_value = list(LOCAL_ONLY)
    return provider


@pytest.fixture(autouse=True)
def _no_native_install():
    with mock.patch("lilbee.retrieval.embedder.is_model_installed", return_value=False):
        yield


class TestSharedCheck:
    def test_a_similar_local_name_does_not_list_the_remote_model(self) -> None:
        assert listing_contains(parse_model_ref(REMOTE), LOCAL_ONLY, fold=True) is False

    def test_the_bare_name_the_server_lists_holds_the_remote_model(self) -> None:
        assert listing_contains(parse_model_ref(REMOTE), ["embed:v1"], fold=True) is True

    def test_a_bare_ollama_name_gains_the_latest_tag_on_both_sides(self) -> None:
        ref = parse_model_ref("ollama/nomic-embed-text")
        assert listing_contains(ref, ["nomic-embed-text"], fold=True) is True
        assert listing_contains(ref, ["nomic-embed-text"], fold=False) is True

    def test_another_tag_of_the_same_name_is_a_different_model(self) -> None:
        assert listing_contains(parse_model_ref(REMOTE), ["embed:v2"], fold=True) is False

    def test_a_local_server_ref_matches_the_bare_id_its_server_lists(self) -> None:
        """LM Studio lists bare ids from /v1/models, as no hosted provider lists any."""
        ref = parse_model_ref("lm_studio/nomic-embed-text-v1.5")
        assert listing_contains(ref, ["nomic-embed-text-v1.5"], fold=True) is True
        assert listing_contains(ref, ["nomic-embed-text-v1.6"], fold=True) is False

    def test_a_prefixed_listing_entry_holds_the_remote_model(self) -> None:
        assert listing_contains(parse_model_ref(REMOTE), [REMOTE], fold=True) is True

    def test_a_local_ref_needs_the_whole_ref(self) -> None:
        ref = parse_model_ref("acme/embed-gguf/embed-Q4.gguf")
        assert listing_contains(ref, ["acme/embed-gguf/embed-Q4.gguf"], fold=True) is True
        assert listing_contains(ref, ["acme/embed-gguf/embed-Q8.gguf"], fold=True) is False

    @pytest.mark.parametrize(
        ("ref", "listed"),
        [
            ("ollama/Nomic-Embed:v1", "nomic-embed:v1"),
            ("ollama/nomic-embed:v1", "Nomic-Embed:v1"),
            ("ollama/nomic embed:v1", "nomic-embed:v1"),
            ("ollama/nomic-embed:v1", "nomic embed:v1"),
            ("acme/Embed-GGUF/Embed-Q4.gguf", "acme/embed-gguf/embed-q4.gguf"),
        ],
    )
    def test_case_and_space_versus_dash_still_match(self, ref: str, listed: str) -> None:
        assert listing_contains(parse_model_ref(ref), [listed], fold=True) is True

    @pytest.mark.parametrize(
        ("ref", "listed"),
        [
            ("ollama/Nomic-Embed:v1", "nomic-embed:v1"),
            ("ollama/nomic embed:v1", "nomic-embed:v1"),
            ("acme/Embed-GGUF/Embed-Q4.gguf", "acme/embed-gguf/embed-q4.gguf"),
        ],
    )
    def test_without_folding_a_case_or_space_difference_is_a_different_name(
        self, ref: str, listed: str
    ) -> None:
        assert listing_contains(parse_model_ref(ref), [listed], fold=False) is False

    def test_folding_does_not_make_a_different_name_match(self) -> None:
        ref = parse_model_ref("ollama/Nomic-Embed:v1")
        assert listing_contains(ref, ["nomic-embed-2:v1"], fold=True) is False

    def test_an_empty_listing_holds_nothing(self) -> None:
        assert listing_contains(parse_model_ref(REMOTE), [], fold=True) is False


class TestEmbedderSite:
    """The server and the ingest path ask the embedder."""

    def test_the_remote_model_is_not_available_beside_a_similar_local_model(
        self, provider: MagicMock, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(cfg, "embedding_model", REMOTE)
        assert Embedder(cfg, provider).embedding_available() is False

    def test_the_remote_model_is_available_when_the_server_lists_it(
        self, provider: MagicMock, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        provider.list_models.return_value = [*LOCAL_ONLY, "embed:v1"]
        monkeypatch.setattr(cfg, "embedding_model", REMOTE)
        assert Embedder(cfg, provider).embedding_available() is True

    @pytest.mark.parametrize(
        ("stored", "listed"),
        [
            ("ollama/Nomic-Embed:v1", "nomic-embed:v1"),
            ("ollama/nomic embed:v1", "nomic-embed:v1"),
        ],
    )
    def test_a_case_or_space_difference_still_reads_as_available(
        self, provider: MagicMock, stored: str, listed: str
    ) -> None:
        provider.list_models.return_value = [listed]
        assert is_model_available(stored, provider) is True

    def test_the_function_the_screens_call_agrees(self, provider: MagicMock) -> None:
        assert is_model_available(REMOTE, provider) is False
        provider.list_models.return_value = ["embed:v1"]
        assert is_model_available(REMOTE, provider) is True


class TestScreenSites:
    def test_the_chat_screen_reads_the_remote_model_as_missing(
        self, provider: MagicMock, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(cfg, "embedding_model", REMOTE)
        monkeypatch.setattr(
            "lilbee.cli.tui.screens.chat.get_services",
            lambda: SimpleNamespace(provider=provider),
        )
        assert ChatScreen._embedding_ready(mock.MagicMock()) is False

    def test_the_chat_screen_reads_a_listed_remote_model_as_ready(
        self, provider: MagicMock, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        provider.list_models.return_value = ["embed:v1"]
        monkeypatch.setattr(cfg, "embedding_model", REMOTE)
        monkeypatch.setattr(
            "lilbee.cli.tui.screens.chat.get_services",
            lambda: SimpleNamespace(provider=provider),
        )
        assert ChatScreen._embedding_ready(mock.MagicMock()) is True

    def test_the_model_bar_reads_the_remote_model_as_missing(
        self, provider: MagicMock, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(cfg, "embedding_model", REMOTE)
        monkeypatch.setattr(
            "lilbee.cli.tui.widgets.model_bar.peek_services",
            lambda: SimpleNamespace(provider=provider),
        )
        assert ChatModeToggle._embedding_ready(mock.MagicMock()) is False

    def test_the_model_bar_reads_a_listed_remote_model_as_ready(
        self, provider: MagicMock, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        provider.list_models.return_value = ["embed:v1"]
        monkeypatch.setattr(cfg, "embedding_model", REMOTE)
        monkeypatch.setattr(
            "lilbee.cli.tui.widgets.model_bar.peek_services",
            lambda: SimpleNamespace(provider=provider),
        )
        assert ChatModeToggle._embedding_ready(mock.MagicMock()) is True


class TestServerSelectionSite:
    def _services(self, monkeypatch: pytest.MonkeyPatch, listed: list[str]) -> None:
        provider = MagicMock()
        provider.list_models.return_value = listed
        monkeypatch.setattr(handlers, "get_services", lambda: SimpleNamespace(provider=provider))

    def test_a_listed_remote_model_is_accepted(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._services(monkeypatch, ["embed:v1"])
        assert handlers._require_model_available(REMOTE) == REMOTE

    def test_a_bare_ollama_name_is_accepted_for_its_latest_tagged_ref(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Listed ``nomic-embed-text`` now accepts ``ollama/nomic-embed-text:latest``."""
        self._services(monkeypatch, ["nomic-embed-text"])
        assert (
            handlers._require_model_available("ollama/nomic-embed-text:latest")
            == "ollama/nomic-embed-text:latest"
        )

    @pytest.mark.parametrize(
        ("selected", "listed"),
        [
            ("ollama/Nomic-Embed:v1", "nomic-embed:v1"),
            ("ollama/nomic embed:v1", "nomic-embed:v1"),
            ("ollama/nomic-embed:v1", "Nomic-Embed:v1"),
        ],
    )
    def test_a_case_or_space_difference_is_refused(
        self, monkeypatch: pytest.MonkeyPatch, selected: str, listed: str
    ) -> None:
        self._services(monkeypatch, [listed])
        with pytest.raises(ValueError, match="is not available"):
            handlers._require_model_available(selected)

    def test_a_similar_local_model_does_not_make_the_remote_one_available(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._services(monkeypatch, LOCAL_ONLY)
        with pytest.raises(ValueError, match=r"Model 'ollama/embed:v1' is not available"):
            handlers._require_model_available(REMOTE)

"""A repo id names one model in any letter case; a file name matches only as written."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

from lilbee.app import models as app_models
from lilbee.app.services import set_services
from lilbee.catalog.models import CatalogModel
from lilbee.catalog.refs import first_file_ref, hub_spelling, matching_ref
from lilbee.catalog.types import ModelFormat, ModelSource, ModelTask
from lilbee.cli.tui.screens.catalog import CatalogScreen, _installed_name
from lilbee.cli.tui.screens.catalog_utils import _installed_refs_by_format
from lilbee.core.config import cfg
from lilbee.core.config.enums import SettingCaller
from lilbee.modelhub.model_manager import ModelManager, discovery
from lilbee.modelhub.registry import ModelManifest, ModelRegistry
from lilbee.modelhub.role_validator import validate_model_task_assignment
from lilbee.providers.model_ref import matching_listed_ref
from lilbee.server.handlers import models as model_handlers
from tests.conftest import (
    SAMPLE_PICKS,
    install_fake_model,
    make_hf_client,
    make_mock_services,
    make_test_catalog_model,
)

_CHAT_REPO = "Acme/Aurora-8B-GGUF"
_CHAT_FILE = "Aurora-8B-Q4_K_M.gguf"
_CHAT_REF = f"{_CHAT_REPO}/{_CHAT_FILE}"
_CHAT_TYPED = f"{_CHAT_REPO.lower()}/{_CHAT_FILE}"
_CHAT_WRONG_FILE = f"{_CHAT_REPO}/{_CHAT_FILE.lower()}"
_EMBED_REPO = "Lantern/Harbor-Embed-GGUF"
_EMBED_FILE = "Harbor-Q8_0.gguf"
_EMBED_REF = f"{_EMBED_REPO}/{_EMBED_FILE}"
_EMBED_TYPED = f"{_EMBED_REPO.upper()}/{_EMBED_FILE}"
_MLX_REF = "Acme/Aurora-8B#mlx"


@pytest.fixture
def models_dir(tmp_path: Path) -> Path:
    cfg.models_dir = tmp_path / "models"
    return cfg.models_dir


@pytest.fixture
def two_spellings(models_dir: Path) -> None:
    """One repo installed under two spellings, which needs a case-sensitive file system."""
    models_dir.mkdir()
    (models_dir / "probe").touch()
    if (models_dir / "PROBE").exists():
        pytest.skip("the file system ignores letter case")
    install_fake_model(_CHAT_REPO, _CHAT_FILE, ModelTask.CHAT)
    install_fake_model(_CHAT_REPO.lower(), _CHAT_FILE, ModelTask.CHAT)


@pytest.fixture
def registry(models_dir: Path) -> ModelRegistry:
    """A registry that holds a chat model and an embedder of two unrelated repos."""
    install_fake_model(_CHAT_REPO, _CHAT_FILE, ModelTask.CHAT)
    install_fake_model(_EMBED_REPO, _EMBED_FILE, ModelTask.EMBEDDING)
    return ModelRegistry(models_dir)


@pytest.fixture
def services(registry: ModelRegistry, monkeypatch: pytest.MonkeyPatch) -> Iterator[SimpleNamespace]:
    """Services over the real registry, manager and known-model lookup."""
    monkeypatch.setattr(discovery, "classify_all_remote_models", lambda **_kw: [])
    monkeypatch.setattr(discovery, "discover_api_models", dict)
    hf_client = make_hf_client(cfg)
    container = make_mock_services(
        registry=registry,
        hf_client=hf_client,
        model_manager=ModelManager(cfg.models_dir, cfg, hf_client=hf_client),
        known_models=discovery.KnownModelCache(),
    )
    container.provider.list_models.return_value = [_CHAT_REF, _EMBED_REF]
    set_services(container)
    yield container
    set_services(None)


class TestMatchingRef:
    @pytest.mark.parametrize(
        ("ref", "held"),
        [
            (_CHAT_TYPED, _CHAT_REF),
            (_EMBED_TYPED, _EMBED_REF),
            (_MLX_REF.lower(), _MLX_REF),
            (_CHAT_WRONG_FILE, None),
            ("acme/aurora-8b#safetensors", None),
            ("Acme/Other-GGUF/Aurora-8B-Q4_K_M.gguf", None),
            ("Qwen3:0.6b", None),
            ("Qwen3:0.6b#xdna", None),
            (_CHAT_REPO.lower(), None),
            ("acme/aurora#no-such-format", None),
        ],
    )
    def test_only_the_repo_id_ignores_letter_case(self, ref: str, held: str | None) -> None:
        refs = [_CHAT_REF, _EMBED_REF, _MLX_REF, "qwen3:0.6b", "qwen3:0.6b#xdna", _CHAT_REPO]
        assert matching_ref(ref, refs) == held

    def test_the_exact_string_wins_over_another_spelling(self) -> None:
        assert matching_ref(_CHAT_TYPED, [_CHAT_REF, _CHAT_TYPED]) == _CHAT_TYPED
        assert matching_ref("ACME" + _CHAT_REF[4:], [_CHAT_TYPED, _CHAT_REF]) == _CHAT_REF

    def test_an_ollama_ref_matches_in_any_letter_case(self) -> None:
        listed = "ollama/Team-Model:V1"
        refs = [listed, "ollama/plain:latest", "lm_studio/team-model:v1", "team-model:v1"]
        assert matching_listed_ref("ollama/team-model:v1", refs) == listed
        assert matching_listed_ref("ollama/Plain", refs) == "ollama/plain:latest"
        assert matching_listed_ref("ollama/team model:v1", refs) is None
        assert matching_listed_ref("ollama/team-model:v1", refs[1:]) is None
        assert matching_listed_ref("openai/GPT-4o", ["openai/gpt-4o"]) is None

    def test_an_lm_studio_ref_matches_only_as_written(self) -> None:
        listed = "lm_studio/Acme/aurora.gguf"
        assert matching_listed_ref(listed, [listed]) == listed
        assert matching_listed_ref(listed.lower(), [listed]) is None
        assert matching_listed_ref("LM_Studio/Acme/aurora.gguf", [listed]) is None
        assert matching_listed_ref(_CHAT_TYPED, [listed, _CHAT_REF]) == _CHAT_REF

    def test_a_repo_gives_its_first_file_the_exact_spelling_first(self) -> None:
        refs = [_CHAT_REF, _CHAT_TYPED, _EMBED_REF, _MLX_REF]
        assert first_file_ref(_CHAT_REPO.lower(), refs) == _CHAT_TYPED
        assert first_file_ref(_EMBED_REPO.lower(), refs) == _EMBED_REF
        assert first_file_ref("acme/aurora", refs) is None

    def test_a_renamed_repo_keeps_the_local_spelling(self) -> None:
        assert hub_spelling(_CHAT_REPO.lower(), _CHAT_REPO) == _CHAT_REPO
        assert hub_spelling(_CHAT_REPO, "Acme/Borealis-8B-GGUF") == _CHAT_REPO


class TestRegistry:
    @pytest.mark.parametrize(
        ("typed", "held"), [(_CHAT_TYPED, _CHAT_REF), (_EMBED_TYPED, _EMBED_REF)]
    )
    def test_another_letter_case_of_the_repo_reads_the_installed_model(
        self, registry: ModelRegistry, typed: str, held: str
    ) -> None:
        assert registry.installed_ref(typed) == held
        assert registry.resolve(typed) == registry.resolve(held)
        assert registry.is_installed(typed)
        assert registry.has_manifest(typed)
        manifest = registry.get_manifest(typed)
        assert manifest is not None
        assert manifest.ref == held

    def test_a_bare_repo_in_another_letter_case_reads_the_installed_file(
        self, registry: ModelRegistry
    ) -> None:
        typed = _CHAT_REPO.lower()
        assert registry.installed_ref(typed) == _CHAT_REPO
        assert registry.installed_ref_for_repo(typed) == _CHAT_REF
        assert registry.resolve(typed) == registry.resolve(_CHAT_REF)
        assert registry.has_manifest(typed)

    def test_another_letter_case_of_the_repo_removes_the_installed_model(
        self, registry: ModelRegistry
    ) -> None:
        assert registry.remove(_CHAT_TYPED)
        assert [m.ref for m in registry.list_installed()] == [_EMBED_REF]

    @pytest.mark.parametrize(
        "ref",
        [
            "Acme/Borealis-GGUF/Aurora-8B-Q4_K_M.gguf",
            "acme/borealis-gguf",
            "acme/aurora-8b-gguf#mlx",
            "Qwen3:0.6b#xdna",
            "acme/aurora#no-such-format",
            "ollama/qwen3:0.6b",
            "",
        ],
    )
    def test_a_ref_that_names_no_installed_model_stays_as_written(
        self, registry: ModelRegistry, ref: str
    ) -> None:
        assert registry.installed_ref(ref) == ref
        assert registry.get_manifest(ref) is None
        assert not registry.is_installed(ref)

    def test_a_file_name_in_another_letter_case_is_not_installed(
        self, registry: ModelRegistry
    ) -> None:
        if (cfg.models_dir / "MANIFESTS").exists():
            pytest.skip("the file system ignores letter case")
        assert registry.installed_ref(_CHAT_WRONG_FILE) == _CHAT_WRONG_FILE
        assert not registry.is_installed(_CHAT_WRONG_FILE)
        assert not registry.remove(_CHAT_WRONG_FILE)

    def test_an_empty_models_folder_holds_no_spelling(self, tmp_path: Path) -> None:
        registry = ModelRegistry(tmp_path / "absent")
        assert registry.installed_ref(_CHAT_REF) == _CHAT_REF
        assert registry.repo_spelling(_CHAT_REPO) is None

    def test_a_miss_does_not_read_every_model(
        self, registry: ModelRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        listing = mock.Mock(side_effect=AssertionError("read every model"))
        monkeypatch.setattr(ModelRegistry, "list_installed", listing)
        assert registry.installed_ref(_CHAT_TYPED) == _CHAT_REF
        assert not registry.is_installed("acme/borealis-gguf/b.gguf")

    @pytest.mark.usefixtures("two_spellings")
    def test_the_exact_spelling_wins_when_two_are_installed(self) -> None:
        registry = ModelRegistry(cfg.models_dir)
        for ref in (_CHAT_REF, _CHAT_TYPED):
            assert registry.installed_ref(ref) == ref
            repo = ref.rsplit("/", 1)[0]
            assert registry.installed_ref_for_repo(repo) == ref
            assert registry.installed_ref(repo) == registry.repo_spelling(repo) == repo
        assert registry.remove(_CHAT_TYPED)
        assert [m.ref for m in registry.list_installed()] == [_CHAT_REF]

    def test_a_bare_repo_skips_a_spelling_with_no_file_on_disk(self, models_dir: Path) -> None:
        install_fake_model(_CHAT_REPO, _CHAT_FILE, ModelTask.CHAT)
        registry = ModelRegistry(models_dir)
        (manifest,) = registry.list_installed()
        gone = replace(manifest, hf_repo=_CHAT_REPO.lower(), blob="0" * 64)
        present = registry._blob_present
        with (
            mock.patch.object(registry, "_repo_manifests", return_value=[gone, manifest]),
            mock.patch.object(
                registry, "_blob_present", side_effect=lambda m: m is manifest and present(m)
            ),
        ):
            assert registry.installed_ref(_CHAT_REPO.lower()) == _CHAT_REPO


class _Pull:
    """A manager whose downloads are recorded; the Hub row of a repo is what a test sets."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.hub: CatalogModel | None = None
        self.asked: list[str] = []
        self.wrote: list[str] = []
        hf_client = mock.Mock()
        hf_client.fetch_model.side_effect = self._fetch
        self.manager = ModelManager(cfg.models_dir, cfg, hf_client=hf_client)
        monkeypatch.setattr("lilbee.catalog.download_model", self._download)
        monkeypatch.setattr(ModelManager, "_resolved_entry", lambda _s, entry, _e, **_kw: entry)

    def _fetch(self, repo: str, _fmt: ModelFormat) -> CatalogModel | None:
        self.asked.append(repo)
        return self.hub

    def _download(self, entry: CatalogModel, _engine: object, **_kw: object) -> Path:
        self.wrote.append(entry.hf_repo)
        return cfg.models_dir / "x.gguf"

    def __call__(self, ref: str) -> list[str]:
        self.manager._pull_native(ref, None)
        return self.wrote


class TestPull:
    def test_it_writes_the_installed_spelling_and_asks_no_hub(
        self, registry: ModelRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        pull = _Pull(monkeypatch)
        assert pull(f"{_CHAT_REPO.lower()}/another-Q8_0.gguf") == [_CHAT_REPO]
        assert pull.asked == []

    def test_it_writes_the_hub_spelling_of_a_new_repo(
        self, models_dir: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        pull = _Pull(monkeypatch)
        pull.hub = make_test_catalog_model(hf_repo=_EMBED_REPO)
        assert pull(_EMBED_TYPED) == [_EMBED_REPO]

    def test_it_asks_the_hub_for_the_typed_repo_and_format(
        self, models_dir: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        typed = (_EMBED_REPO.upper(), ModelFormat.GGUF)
        answers = {typed: make_test_catalog_model(hf_repo=_EMBED_REPO)}
        pull = _Pull(monkeypatch)
        monkeypatch.setattr(pull.manager._hf_client, "fetch_model", lambda *key: answers.get(key))
        assert pull(_EMBED_TYPED) == [_EMBED_REPO]

    @pytest.mark.parametrize("hub_id", [None, "Lantern/Beacon-GGUF"], ids=["silent", "renamed"])
    def test_it_writes_the_typed_repo_when_the_hub_names_no_spelling(
        self, models_dir: Path, monkeypatch: pytest.MonkeyPatch, hub_id: str | None
    ) -> None:
        pull = _Pull(monkeypatch)
        pull.hub = None if hub_id is None else make_test_catalog_model(hf_repo=hub_id)
        assert pull(_EMBED_TYPED) == [_EMBED_REPO.upper()]

    def test_an_npu_tag_is_no_repo_id(
        self, models_dir: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("lilbee.catalog.query._engine_rows", lambda *_a, **_kw: [])
        pull = _Pull(monkeypatch)
        assert pull("qwen3:0.6b#xdna") == ["qwen3:0.6b"]
        assert pull.asked == []


def test_a_second_pull_in_another_letter_case_fetches_the_projector_beside_the_model(
    services: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    missing = mock.Mock(side_effect=[True, False])
    fetch = mock.Mock(return_value=Path("mmproj-aurora.gguf"))
    monkeypatch.setattr(app_models, "_vision_projector_missing", missing)
    monkeypatch.setattr("lilbee.catalog.download_mmproj", fetch)
    assert app_models.ensure_vision_projector(_CHAT_TYPED, warn_unreadable=True) is None
    assert fetch.call_args.args[0].hf_repo == _CHAT_REPO


@pytest.mark.usefixtures("two_spellings")
def test_two_installed_spellings_are_one_row() -> None:
    manager = ModelManager(cfg.models_dir, cfg, hf_client=make_hf_client(cfg))
    (entry,) = manager.installed_entries()
    assert entry.hf_repo == _CHAT_REPO
    assert manager.list_installed(ModelSource.NATIVE) == [_CHAT_REF, _CHAT_TYPED]


class TestSurfaces:
    @pytest.mark.parametrize("typed", [_CHAT_TYPED, _CHAT_REPO.lower()])
    def test_the_http_model_selection_takes_the_installed_ref(
        self, services: SimpleNamespace, typed: str
    ) -> None:
        assert model_handlers._require_model_available(typed) == _CHAT_REF

    def test_the_http_model_selection_refuses_another_file_name(
        self, services: SimpleNamespace
    ) -> None:
        with pytest.raises(ValueError, match="not available"):
            model_handlers._require_model_available(_CHAT_WRONG_FILE)

    @pytest.mark.parametrize(
        ("installed", "marked"),
        [
            ({SAMPLE_PICKS[0].hf_repo.lower() + "/a.gguf"}, True),
            ({SAMPLE_PICKS[0].hf_repo.lower()}, True),
            ({SAMPLE_PICKS[0].hf_repo + "#mlx"}, False),
            ({_CHAT_REF}, False),
        ],
        ids=["file", "bare", "other-format", "other-repo"],
    )
    def test_a_pick_is_marked_installed_in_any_letter_case(
        self, installed: set[str], marked: bool
    ) -> None:
        section = model_handlers._catalog_section((SAMPLE_PICKS[0],), "", installed)
        assert [row.installed for row in section.catalog] == [marked]

    def test_the_chat_routes_serve_the_installed_ref(self, services: SimpleNamespace) -> None:
        assert services.known_models.resolve(_CHAT_TYPED) == _CHAT_REF
        assert services.known_models.resolve(_CHAT_WRONG_FILE) is None

    def test_a_configured_ref_in_another_letter_case_adds_no_second_row(
        self, services: SimpleNamespace
    ) -> None:
        assert app_models.with_configured_chat([_CHAT_REF], _CHAT_TYPED) == [_CHAT_REF]

    @pytest.mark.parametrize("typed", [_EMBED_TYPED, _EMBED_REPO.lower()])
    def test_a_role_setting_stores_the_installed_ref(
        self, services: SimpleNamespace, typed: str
    ) -> None:
        stored = validate_model_task_assignment(
            "embedding_model",
            typed,
            hf_client_for=lambda: services.hf_client,
            allow_bypass=False,
        )
        assert stored == _EMBED_REF

    def test_adopting_the_active_embedder_in_another_letter_case_changes_nothing(
        self, services: SimpleNamespace
    ) -> None:
        cfg.embedding_model = _EMBED_REF
        update = SimpleNamespace(reindex_required=False, warnings=())
        with mock.patch("lilbee.app.settings.apply_settings_update", return_value=update) as apply:
            result = app_models.adopt_embedder(_EMBED_TYPED)
        assert (result.model, result.status) == (_EMBED_REF, app_models.AdoptStatus.ALREADY_ACTIVE)
        apply.assert_called_once_with({"embedding_model": _EMBED_REF}, caller=SettingCaller.AGENT)

    def test_showing_a_model_reads_its_manifest(self, services: SimpleNamespace) -> None:
        shown = app_models.show_model_data(_CHAT_TYPED)
        assert (shown.model, shown.installed) == (_CHAT_REF, True)
        assert shown.manifest is not None
        assert shown.path is not None

    def test_removing_a_model_reports_the_space_it_frees(
        self, services: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(app_models, "_BYTES_PER_GB", 1)
        removed = app_models.remove_model_data(_CHAT_TYPED)
        assert (removed.model, removed.deleted, removed.freed_gb) == (_CHAT_REF, True, 5)


class TestCatalogScreen:
    @pytest.mark.parametrize(
        ("name", "entry"),
        [
            (_CHAT_TYPED, _CHAT_REF),
            (_CHAT_REPO.lower(), _CHAT_REPO),
            (_CHAT_WRONG_FILE, None),
            ("Aurora:latest", None),
            ("aurora:latest", "aurora:latest"),
        ],
    )
    def test_an_installed_name_matches_the_file_name_as_written(
        self, name: str, entry: str | None
    ) -> None:
        assert _installed_name(name, {_CHAT_REF, _CHAT_REPO, "aurora:latest"}) == entry

    def test_a_repo_row_names_the_file_of_its_own_spelling_first(self) -> None:
        screen = CatalogScreen()
        screen._installed_names = {_CHAT_REPO, _CHAT_REF, _CHAT_TYPED, _EMBED_REPO, _EMBED_REF}
        assert screen._installed_file_ref(_CHAT_REPO.lower()) == _CHAT_TYPED
        assert screen._installed_file_ref(_CHAT_REPO) == _CHAT_REF
        assert screen._installed_file_ref(_EMBED_REPO.lower()) == _EMBED_REF

    def test_the_library_lists_two_spellings_once(self) -> None:
        screen = CatalogScreen()
        screen._installed_entries = [
            make_test_catalog_model(hf_repo=repo)
            for repo in (_CHAT_REPO, _CHAT_REPO.lower(), _EMBED_REPO)
        ]
        with mock.patch.object(CatalogScreen, "_stamp_fit"):
            rows = screen._all_installed_rows()
        assert [row.ref for row in rows] == [_CHAT_REPO, _EMBED_REPO]

    def test_a_row_names_the_formats_installed_in_another_letter_case(self) -> None:
        found = _installed_refs_by_format(
            "ACME/aurora-8b", ["Acme/Aurora-8B", _MLX_REF, "Acme/Aurora-8B/a.gguf", _EMBED_REF]
        )
        assert found == {ModelFormat.MLX: _MLX_REF, ModelFormat.GGUF: "Acme/Aurora-8B/a.gguf"}


def test_a_manifest_folder_shared_by_two_repo_ids_reads_only_its_own(models_dir: Path) -> None:
    """``acme--tide/8b`` and ``acme/tide--8b`` share one folder name."""
    install_fake_model("acme--tide/8b", "t.gguf", ModelTask.CHAT)
    registry = ModelRegistry(models_dir)
    assert registry.repo_spelling("acme/tide--8b") is None
    assert registry.repo_spelling("ACME--tide/8b") == "acme--tide/8b"


def test_a_file_set_model_is_found_in_another_letter_case(models_dir: Path) -> None:
    manifest = ModelManifest(
        hf_repo="Acme/Aurora-8B",
        gguf_filename="model.safetensors",
        size_bytes=1,
        task=ModelTask.CHAT,
        downloaded_at="2026-05-15T00:00:00+00:00",
        blob=None,
        format=ModelFormat.MLX,
    )
    registry = ModelRegistry(models_dir)
    registry._write_manifest(manifest)
    assert registry.get_manifest(_MLX_REF.lower()) == manifest

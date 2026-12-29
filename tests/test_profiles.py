"""Profile use cases: list, show, the active profile, diff and apply."""

import tomllib
from pathlib import Path

import pytest

from lilbee.app import profiles
from lilbee.app.profiles import ProfileEffect, ProfileStatus
from lilbee.app.services import get_services, set_services
from lilbee.app.settings import apply_profile_layer, apply_settings_update
from lilbee.config_meta import PUBLIC_CONFIG_FIELDS, WRITABLE_CONFIG_FIELDS
from lilbee.core import settings
from lilbee.core.config import Config, cfg
from lilbee.core.config.enums import OcrMode, OcrPageStrategy, SettingCaller, SettingSource
from lilbee.core.config.resolve import PROFILE_FIELDS, ROOT_DERIVED_FIELDS, builtin_value
from lilbee.core.profile_files import PROFILES_DIRNAME, ProfileFolder, ProfileStore
from lilbee.core.system import default_data_dir
from lilbee.providers.roles import MODEL_ROLE_FIELDS
from tests.conftest import make_mock_services


@pytest.fixture(autouse=True)
def _services():
    set_services(make_mock_services())
    yield
    set_services(None)


@pytest.fixture
def store() -> ProfileStore:
    return get_services().profile_store


def _stored() -> dict:
    path = cfg.data_root / "config.toml"
    return tomllib.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _write_config(text: str) -> None:
    cfg.data_root.mkdir(parents=True, exist_ok=True)
    (cfg.data_root / "config.toml").write_text(text, encoding="utf-8")
    settings.overlay_persisted_settings(cfg.data_root)


def _global_profile(stem: str, text: str) -> Path:
    folder = default_data_dir() / PROFILES_DIRNAME
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{stem}.toml"
    path.write_text(text, encoding="utf-8")
    return path


_CHUNKED = (
    '[profile]\nname = "Chunked"\n[values]\nocr = "off"\nchunk_size = 384\nchunk_overlap = 64\n'
)


def _apply_chunked(store):
    """Apply a test profile with ocr off and chunk values 384 and 64."""
    _global_profile("chunked", _CHUNKED)
    return profiles.apply(store, "Chunked")


def _diff_chunked(store):
    """Plan the change to the same test profile."""
    _global_profile("chunked", _CHUNKED)
    return profiles.diff(store, "Chunked")


def test_services_carry_a_profile_store_that_sees_the_builtins(store):
    assert isinstance(store, ProfileStore)
    names = [e.name for e in profiles.list_profiles(store).entries]
    assert "Scanned archive" in names
    entry = profiles.show(store, "scanned-archive")
    assert entry.folder is ProfileFolder.BUILTIN
    with pytest.raises(ValueError, match="No profile named 'nope'"):
        profiles.show(store, "nope")


def test_apply_copies_values_into_profile_table(store):
    _write_config("top_k = 7\n")
    result = profiles.apply(store, "scanned archive")
    assert _stored() == {
        "top_k": 7,
        "profile": {
            "name": "Scanned archive",
            "values": {"ocr_strategy": "scanned_pages", "layout_detection": True},
        },
    }
    assert cfg.ocr_strategy is OcrPageStrategy.SCANNED_PAGES
    assert cfg.layout_detection is True
    assert result.name == "Scanned archive"
    assert result.reindex_required is True
    assert result.new_files_only == ("ocr_strategy",)
    assert {row.key for row in result.changes} == {"ocr_strategy", "layout_detection"}


def test_apply_warns_when_it_leaves_ocr_off_with_a_vision_model(store):
    cfg.vision_model = "org/Test-Vision-GGUF/test-vision-Q4_K_M.gguf"
    result = profiles.apply(store, "Notes and markdown")
    assert result.warnings == (
        "Scanned pages stay skipped because ocr is off. "
        "Set ocr to auto to read them with org/Test-Vision-GGUF/test-vision-Q4_K_M.gguf.",
    )
    assert cfg.ocr is OcrMode.OFF


def test_apply_warns_when_the_users_own_ocr_off_stays_with_a_vision_model(store):
    cfg.data_root.mkdir(parents=True, exist_ok=True)
    (cfg.data_root / "config.toml").write_text("ocr = 'off'\n", encoding="utf-8")
    cfg.ocr = OcrMode.OFF
    cfg.vision_model = "org/Test-Vision-GGUF/test-vision-Q4_K_M.gguf"
    result = profiles.apply(store, "Research papers")
    assert len(result.warnings) == 1
    assert cfg.vision_model in result.warnings[0]
    assert cfg.ocr is OcrMode.OFF


def test_apply_is_quiet_when_ocr_off_has_no_vision_model_to_keep_unused(store):
    assert cfg.vision_model == ""
    result = profiles.apply(store, "Notes and markdown")
    assert result.warnings == ()
    assert cfg.ocr is OcrMode.OFF


def test_apply_is_quiet_when_the_profile_leaves_ocr_on_with_a_vision_model(store):
    cfg.vision_model = "org/Test-Vision-GGUF/test-vision-Q4_K_M.gguf"
    result = profiles.apply(store, "Research papers")
    assert result.warnings == ()
    assert cfg.ocr is not OcrMode.OFF


def test_apply_is_quiet_when_the_users_ocr_setting_beats_the_profiles_off(store):
    cfg.data_root.mkdir(parents=True, exist_ok=True)
    (cfg.data_root / "config.toml").write_text("ocr = 'auto'\n", encoding="utf-8")
    cfg.vision_model = "org/Test-Vision-GGUF/test-vision-Q4_K_M.gguf"
    result = profiles.apply(store, "Notes and markdown")
    assert result.warnings == ()
    assert cfg.ocr is OcrMode.AUTO


def test_apply_recommended_warns_when_it_leaves_ocr_off_with_a_vision_model(store):
    cfg.vision_model = "org/Test-Vision-GGUF/test-vision-Q4_K_M.gguf"
    result = profiles.apply_recommended(store, "Mine", {"ocr": "off"}, ProfileFolder.PROJECT)
    assert len(result.warnings) == 1
    assert "ocr" in result.warnings[0]
    assert cfg.ocr is OcrMode.OFF


def test_apply_default_records_name_only(store):
    _apply_chunked(store)
    assert cfg.chunk_size == 384
    profiles.apply(store, "default")
    assert _stored() == {"profile": {"name": "Default"}}
    assert (cfg.chunk_size, cfg.chunk_overlap, cfg.ocr) == (512, 100, OcrMode.AUTO)


def test_apply_keeps_user_and_env_values_and_lists_them_as_kept(store, monkeypatch):
    monkeypatch.setenv("LILBEE_OCR", "all")
    _write_config("chunk_size = 900\ntop_k = 7\n")
    planned = _diff_chunked(store)
    assert planned.kept == ("ocr", "chunk_size")
    assert [row.key for row in planned.changes] == ["chunk_overlap"]
    _apply_chunked(store)
    assert (cfg.ocr, cfg.chunk_size, cfg.chunk_overlap) == (OcrMode.ALL, 900, 64)
    stored = _stored()
    assert (stored["chunk_size"], stored["top_k"]) == (900, 7)
    assert stored["profile"]["values"]["chunk_size"] == 384


def test_apply_reaches_cfg_when_the_file_is_not_read(store, monkeypatch):
    monkeypatch.setenv("LILBEE_SKIP_TOML_CONFIG", "1")
    monkeypatch.setenv("LILBEE_CHUNK_OVERLAP", "50")
    _apply_chunked(store)
    assert cfg.chunk_size == 384
    assert cfg.chunk_overlap == 50


def test_apply_settles_a_refused_env_value_on_its_default_when_the_file_is_not_read(
    store, monkeypatch
):
    monkeypatch.setenv("LILBEE_SKIP_TOML_CONFIG", "1")
    monkeypatch.setenv("LILBEE_SEMANTIC_CHUNKING", "not-a-bool")
    _global_profile("semantic", "[values]\nsemantic_chunking = true\n")
    profiles.apply(store, "semantic")
    assert cfg.semantic_chunking is builtin_value("semantic_chunking")


def test_apply_removes_keys_the_new_profile_does_not_set(store):
    _apply_chunked(store)
    profiles.apply(store, "Research papers")
    assert _stored()["profile"] == {
        "name": "Research papers",
        "values": {"layout_detection": True, "table_extraction": True},
    }
    assert (cfg.chunk_size, cfg.chunk_overlap, cfg.ocr) == (512, 100, OcrMode.AUTO)
    assert (cfg.layout_detection, cfg.table_extraction) == (True, True)


def test_apply_rejects_overlap_against_user_chunk_size(store):
    _global_profile("wide", "[values]\nchunk_overlap = 200\n")
    _write_config("chunk_size = 128\n")
    with pytest.raises(ValueError, match=r"chunk_overlap \(200\) must be < chunk_size \(128\)"):
        profiles.apply(store, "wide")
    assert _stored() == {"chunk_size": 128}
    assert (cfg.chunk_size, cfg.chunk_overlap) == (128, 100)


def test_a_profile_file_naming_the_retired_enable_ocr_is_refused_as_an_unknown_key(store):
    _global_profile("old", '[profile]\nname = "Old"\n[values]\nenable_ocr = false\n')
    with pytest.raises(ValueError, match="Unknown setting: enable_ocr"):
        profiles.apply(store, "old")
    assert _stored() == {}


def test_apply_profile_layer_refuses_keys_and_values_a_profile_cannot_hold():
    with pytest.raises(ValueError, match="Profiles cannot set chat_model"):
        apply_profile_layer("x", {"chat_model": "a/b/c.gguf"})
    with pytest.raises(ValueError, match=r"Cannot apply 'chunk_size': its profile value 10"):
        apply_profile_layer("x", {"chunk_size": 10})
    assert _stored() == {}


def test_diff_marks_ocr_keys_new_files_only_and_chunk_size_reindex(store):
    _global_profile("fast", '[profile]\nname = "Fast"\n[values]\ntop_k = 4\nchunk_size = 384\n')
    planned = _diff_chunked(store)
    rows = {row.key: row for row in planned.changes}
    assert rows["ocr"].effect is ProfileEffect.NEW_FILES_ONLY
    assert (rows["ocr"].current, rows["ocr"].new) == (OcrMode.AUTO, "off")
    assert rows["ocr"].current_source is SettingSource.BUILT_IN
    assert rows["chunk_size"].effect is ProfileEffect.REINDEX
    assert (rows["chunk_size"].current, rows["chunk_size"].new) == (512, 384)
    assert rows["chunk_size"].current_source is SettingSource.BUILT_IN
    assert rows["chunk_overlap"].effect is ProfileEffect.REINDEX
    assert planned.untouched_count == len(PUBLIC_CONFIG_FIELDS - set(PROFILE_FIELDS)) > 0
    fast = profiles.diff(store, "fast")
    assert {row.key: row.effect for row in fast.changes} == {
        "top_k": ProfileEffect.NOW,
        "chunk_size": ProfileEffect.REINDEX,
    }
    result = profiles.apply(store, "fast")
    assert (result.reindex_required, result.new_files_only) == (True, ())


def test_diff_back_to_builtin_after_a_profile_names_the_profile_as_source(store):
    _apply_chunked(store)
    rows = {row.key: row for row in profiles.diff(store, "Default").changes}
    assert (rows["chunk_size"].current, rows["chunk_size"].new) == (384, 512)
    assert rows["chunk_size"].current_source is SettingSource.PROFILE


def test_cfg_matches_fresh_config_after_apply(store, monkeypatch):
    monkeypatch.setenv("LILBEE_CHUNK_OVERLAP", "32")
    _write_config("top_k = 7\n")
    _apply_chunked(store)
    fresh = Config()
    keys = sorted((set(WRITABLE_CONFIG_FIELDS) | MODEL_ROLE_FIELDS) - ROOT_DERIVED_FIELDS)
    assert len(keys) > 100
    diverged = {k: (getattr(cfg, k), getattr(fresh, k)) for k in keys}
    assert {k: pair for k, pair in diverged.items() if pair[0] != pair[1]} == {}
    assert (cfg.chunk_size, cfg.chunk_overlap, cfg.top_k) == (384, 32, 7)


def test_changed_builtin_sets_banner_and_default_never_does(store):
    assert profiles.active(store).name == "Default"
    profiles.apply(store, "Scanned archive")
    assert profiles.active(store).status is ProfileStatus.CURRENT
    settings.write_profile_table(cfg.data_root, "Scanned archive", {"layout_detection": True})
    current = profiles.active(store)
    assert (current.name, current.status) == ("Scanned archive", ProfileStatus.CHANGED)
    assert dict(current.values) == {"layout_detection": True}
    settings.write_profile_table(cfg.data_root, "Default", {"chunk_size": 900})
    default = profiles.active(store)
    assert (default.name, default.status) == ("Default", ProfileStatus.CURRENT)


def test_deleted_profile_keeps_recorded_copy(store):
    path = _global_profile("court", '[profile]\nname = "Court"\n[values]\nchunk_size = 768\n')
    profiles.apply(store, "court")
    path.unlink()
    current = profiles.active(store)
    assert (current.name, current.status, current.error) == ("Court", ProfileStatus.MISSING, None)
    assert dict(current.values) == {"chunk_size": 768}
    settings.overlay_persisted_settings(cfg.data_root)
    assert cfg.chunk_size == 768


def test_show_of_the_active_profile_with_no_file_of_that_name_says_the_copy_stays(store):
    path = _global_profile("court", '[profile]\nname = "Court"\n[values]\nchunk_size = 768\n')
    profiles.apply(store, "court")
    path.unlink()
    with pytest.raises(profiles.ProfileNotFoundError) as caught:
        profiles.show(store, "Court")
    message = str(caught.value)
    assert "'Court' is this project's active profile" in message
    assert "no profile file has that name" in message
    assert "the copy saved when you applied it stays in use" in message
    assert "apply another profile" in message
    with pytest.raises(profiles.ProfileNotFoundError, match=r"^No profile named 'nope'$"):
        profiles.show(store, "nope")


def test_applied_profile_whose_file_broke_reports_broken_with_the_reason(store):
    path = _global_profile("court", '[profile]\nname = "Court"\n[values]\nchunk_size = 768\n')
    profiles.apply(store, "court")
    path.write_text('[profile]\nname = "Court"\n[values]\nchat_model = "x"\n', encoding="utf-8")
    current = profiles.active(store)
    assert (current.name, current.status) == ("Court", ProfileStatus.BROKEN)
    assert current.error == "Profiles cannot set chat_model"
    assert dict(current.values) == {"chunk_size": 768}


def test_broken_or_missing_profile_refuses_apply(store):
    _global_profile("bad", '[profile]\nname = "Bad"\n[values]\nchat_model = "a/b/c.gguf"\n')
    with pytest.raises(ValueError, match="No profile named 'nope'"):
        profiles.apply(store, "nope")
    with pytest.raises(ValueError, match="'Bad' cannot be used: Profiles cannot set chat_model"):
        profiles.apply(store, "bad")
    with pytest.raises(ValueError, match="'Bad' cannot be used"):
        profiles.diff(store, "bad")
    assert _stored() == {}


def test_usable_returns_the_file_of_a_valid_profile_and_refuses_the_rest(store):
    assert profiles.usable(store, "scanned-archive").values
    _global_profile("bad", '[profile]\nname = "Bad"\n[values]\nchat_model = "a/b/c.gguf"\n')
    with pytest.raises(ValueError, match="'Bad' cannot be used: Profiles cannot set chat_model"):
        profiles.usable(store, "bad")
    with pytest.raises(ValueError, match="No profile named 'nope'"):
        profiles.usable(store, "nope")


def test_profile_table_not_settable_through_settings_update(store):
    profiles.apply(store, "Research papers")
    with pytest.raises(ValueError, match="Unknown or read-only setting: profile"):
        apply_settings_update({"profile": {"name": "Other"}}, caller=SettingCaller.HOST)
    apply_settings_update({"top_k": 5}, caller=SettingCaller.HOST)
    assert _stored()["profile"]["name"] == "Research papers"
    assert _stored()["top_k"] == 5


def test_write_profile_table_replaces_the_table_and_keeps_user_keys():
    _write_config('top_k = 7\n[profile]\nname = "Old"\n[profile.values]\nchunk_size = 900\n')
    settings.write_profile_table(cfg.data_root, "New", {"layout_detection": True})
    assert _stored() == {
        "top_k": 7,
        "profile": {"name": "New", "values": {"layout_detection": True}},
    }


def test_diff_skips_an_invalid_user_value_it_does_not_change(store):
    _write_config("ocr_scan_confidence = 5.0\n")
    planned = _diff_chunked(store)
    assert {row.key for row in planned.changes} == {"ocr", "chunk_size", "chunk_overlap"}
    assert planned.kept == ()

"""The ``lilbee settings`` command group: list, get, set, and unset, as text and --json."""

import json
import os
from pathlib import Path

import pytest
from typer.testing import CliRunner

from lilbee.app import services as svc_mod
from lilbee.app.settings_map import SETTINGS_MAP
from lilbee.cli.app import app
from lilbee.core.config import cfg
from tests.conftest import make_mock_services

runner = CliRunner()


@pytest.fixture(autouse=True)
def isolated_env(monkeypatch):
    monkeypatch.delenv("LILBEE_DATA", raising=False)
    snapshot = cfg.model_copy()
    svc_mod.set_services(make_mock_services())
    yield
    svc_mod.set_services(None)
    for name in type(cfg).model_fields:
        setattr(cfg, name, getattr(snapshot, name))


@pytest.fixture()
def project(tmp_path) -> Path:
    root = tmp_path / "project"
    root.mkdir()
    return root


def _invoke(project: Path, *args: str, json_mode: bool = False):
    prefix = ["--json"] if json_mode else []
    return runner.invoke(app, [*prefix, "settings", *args, "--data-dir", str(project)])


def _json(project: Path, *args: str) -> dict:
    result = _invoke(project, *args, json_mode=True)
    return json.loads(result.output)


def _stored(project: Path) -> dict:
    import tomllib

    path = project / "config.toml"
    return tomllib.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


# -- list -----------------------------------------------------------------


def test_list_shows_every_setting_in_the_group_with_value_and_source(project):
    result = _invoke(project, "list", "--group", "Retrieval")
    assert result.exit_code == 0, result.output
    assert "top_k" in result.output
    assert "built in" in result.output
    payload = _json(project, "list", "--group", "Retrieval")
    row = {entry["key"]: entry for entry in payload["settings"]}["top_k"]
    assert row == {
        "key": "top_k",
        "value": 12,
        "default": 12,
        "type": "int",
        "nullable": False,
        "group": "Retrieval",
        "help": "Number of chunks returned by search",
        "choices": None,
        "reindex_required": False,
        "source": "built_in",
        "advanced": False,
    }


def test_list_shows_every_key_whole_at_80_columns(project):
    result = runner.invoke(
        app,
        ["settings", "list", "--advanced", "--data-dir", str(project)],
        env={"COLUMNS": "80"},
    )
    assert result.exit_code == 0, result.output
    longest = max(SETTINGS_MAP, key=len)
    assert longest in result.output


def test_list_filters_on_the_ocr_tuning_group_and_shows_the_profile_source(project):
    (project / "config.toml").write_text(
        '[profile]\nname = "Scans"\n[profile.values]\nocr_scan_confidence = 0.5\n',
        encoding="utf-8",
    )
    settings = _json(project, "list", "--advanced", "--group", "OCR-Tuning")["settings"]
    assert {entry["group"] for entry in settings} == {"OCR-Tuning"}
    row = {entry["key"]: entry for entry in settings}["ocr_scan_confidence"]
    assert (row["value"], row["source"]) == (0.5, "profile")


def test_list_excludes_write_only_api_keys(project):
    keys = {entry["key"] for entry in _json(project, "list")["settings"]}
    assert "hf_token" not in keys
    assert "openai_api_key" not in keys


def test_list_reflects_a_user_value_and_its_source(project):
    (project / "config.toml").write_text("top_k = 3\n", encoding="utf-8")
    row = {e["key"]: e for e in _json(project, "list")["settings"]}["top_k"]
    assert row["value"] == 3
    assert row["source"] == "user"


def test_list_reflects_a_profile_value_and_its_source(project):
    (project / "config.toml").write_text(
        '[profile]\nname = "custom"\n\n[profile.values]\ntop_k = 77\n', encoding="utf-8"
    )
    row = {e["key"]: e for e in _json(project, "list")["settings"]}["top_k"]
    assert row["value"] == 77
    assert row["source"] == "profile"


def test_list_and_get_report_which_settings_are_advanced(project):
    listed = _json(project, "list", "--advanced")["settings"]
    advanced_by_key = {e["key"]: e["advanced"] for e in listed}
    assert advanced_by_key["ocr_timeout"] is True
    assert advanced_by_key["top_k"] is False
    assert {key for key, advanced in advanced_by_key.items() if advanced} == {
        key for key in advanced_by_key if key in SETTINGS_MAP and SETTINGS_MAP[key].advanced
    }
    assert _json(project, "get", "ocr_timeout")["advanced"] is True
    assert _json(project, "get", "top_k")["advanced"] is False


def test_list_hides_an_advanced_setting_by_default(project):
    result = _invoke(project, "list")
    assert result.exit_code == 0, result.output
    assert "top_k" in result.output
    assert "ocr_timeout" not in result.output


def test_list_advanced_flag_shows_the_advanced_settings(project):
    result = _invoke(project, "list", "--advanced")
    assert result.exit_code == 0, result.output
    assert "top_k" in result.output
    assert "ocr_timeout" in result.output


def test_list_json_hides_an_advanced_setting_by_default(project):
    rows = _json(project, "list")["settings"]
    assert rows
    assert "ocr_timeout" not in {row["key"] for row in rows}
    assert not any(row["advanced"] for row in rows)


def test_list_json_advanced_flag_adds_exactly_the_advanced_settings(project):
    plain = {row["key"] for row in _json(project, "list")["settings"]}
    full = {row["key"]: row for row in _json(project, "list", "--advanced")["settings"]}
    assert plain < set(full)
    assert set(full) - plain == {key for key, row in full.items() if row["advanced"]}
    assert "ocr_timeout" in full


def test_get_set_and_unset_work_on_an_advanced_key_without_the_flag(project):
    assert _json(project, "get", "ocr_timeout")["advanced"] is True
    assert _invoke(project, "set", "ocr_timeout", "99").exit_code == 0
    assert _json(project, "get", "ocr_timeout")["value"] == 99
    assert _invoke(project, "unset", "ocr_timeout").exit_code == 0


def test_list_unknown_group_is_an_error(project):
    result = _invoke(project, "list", "--group", "bogus")
    assert result.exit_code == 1
    assert "Unknown setting group" in result.output
    payload = _json(project, "list", "--group", "bogus")
    assert "Unknown setting group" in payload["error"]


# -- get --------------------------------------------------------------------


def test_get_shows_value_source_and_help(project):
    result = _invoke(project, "get", "top_k")
    assert result.exit_code == 0, result.output
    assert "top_k = 12" in result.output
    assert "source: built in" in result.output
    assert "Number of chunks returned by search" in result.output
    assert _json(project, "get", "top_k")["source"] == "built_in"


def test_get_reflects_a_profile_value_and_its_source(project):
    (project / "config.toml").write_text(
        '[profile]\nname = "custom"\n\n[profile.values]\ntop_k = 77\n', encoding="utf-8"
    )
    result = _invoke(project, "get", "top_k")
    assert result.exit_code == 0, result.output
    assert "top_k = 77" in result.output
    assert "source: profile" in result.output
    assert _json(project, "get", "top_k")["source"] == "profile"


def test_get_unknown_key_is_an_error(project):
    result = _invoke(project, "get", "not-a-real-setting")
    assert result.exit_code == 1
    assert "Unknown or read-only setting" in result.output


def test_get_refuses_write_only_fields(project):
    result = _invoke(project, "get", "hf_token")
    assert result.exit_code == 1
    assert "Setting 'hf_token' is write-only and cannot be read back" in result.output
    assert '"Setting' not in result.output


# -- set ----------------------------------------------------------------------


def test_set_persists_the_value_and_confirms_it(project):
    result = _invoke(project, "set", "top_k", "9")
    assert result.exit_code == 0, result.output
    assert "Set top_k to 9." in result.output
    assert _stored(project) == {"top_k": 9}
    assert cfg.top_k == 9


@pytest.mark.parametrize(
    ("typed", "shown", "stored"),
    [
        ("1", "true", {"flash_attention": True}),
        ("off", "false", {"flash_attention": False}),
        ("", "auto", {}),
    ],
)
def test_set_a_bool_setting_echoes_the_value_it_stored(project, typed, shown, stored):
    result = _invoke(project, "set", "flash_attention", typed)
    assert result.exit_code == 0, result.output
    assert f"Set flash_attention to {shown}." in result.output
    assert _stored(project) == stored


def test_set_a_list_setting_echoes_its_items_on_one_line(project):
    result = _invoke(project, "set", "ocr_language", "eng\ndeu")
    assert result.exit_code == 0, result.output
    assert "Set ocr_language to eng, deu." in result.output


@pytest.mark.parametrize("key", ["n_gpu_layers", "gpu_devices"])
def test_set_a_blank_value_echoes_auto(project, key):
    result = _invoke(project, "set", key, "")
    assert result.exit_code == 0, result.output
    assert f"Set {key} to auto." in result.output


def test_set_on_a_read_only_config_toml_exits_1_and_leaves_the_file(project):
    assert _invoke(project, "set", "top_k", "3").exit_code == 0
    path = project / "config.toml"
    before = path.read_text(encoding="utf-8")
    path.chmod(0o444)
    try:
        result = _invoke(project, "set", "top_k", "2")
    finally:
        path.chmod(0o644)
    assert result.exit_code == 1
    assert "config.toml" in result.output
    assert "read-only" in result.output
    assert path.read_text(encoding="utf-8") == before


@pytest.mark.parametrize("key", ["ollama_base_url", "lm_studio_base_url"])
def test_set_a_server_address_that_is_refused_keeps_its_credentials_out(project, key):
    result = _invoke(project, "set", key, "http://user:s3cret@ollama:abc")
    assert result.exit_code == 1
    assert "s3cret" not in result.output
    assert result.output.count(key) == 1


def test_set_a_value_of_the_wrong_type_names_it_in_one_sentence(project):
    result = _invoke(project, "set", "chunk_size", "abc")
    assert result.exit_code == 1
    assert "chunk_size = 'abc' is not " in result.output
    assert "validation error" not in result.output
    assert "pydantic.dev" not in result.output


@pytest.mark.parametrize(("key", "bad"), [("flash_attention", "maybe"), ("n_gpu_layers", "many")])
def test_set_a_refused_value_exits_1_with_the_refusal_and_writes_nothing(project, key, bad):
    result = _invoke(project, "set", key, bad)
    assert result.exit_code == 1
    assert f"{key} = '{bad}'" in result.output
    assert "Set " not in result.output
    assert key not in _stored(project)
    assert getattr(cfg, key) is None


def test_set_a_refused_value_keeps_the_stored_one(project):
    assert _invoke(project, "set", "flash_attention", "false").exit_code == 0
    result = _invoke(project, "set", "flash_attention", "maybe")
    assert result.exit_code == 1
    assert _stored(project) == {"flash_attention": False}


def test_set_a_refused_value_in_json_mode_is_an_error_document(project):
    result = _invoke(project, "set", "flash_attention", "maybe", json_mode=True)
    assert result.exit_code == 1
    assert "flash_attention = 'maybe'" in json.loads(result.output)["error"]


def test_set_json_reuses_the_config_update_shape(project):
    payload = _json(project, "set", "top_k", "9")
    assert payload == {"updated": ["top_k"], "reindex_required": False, "warnings": []}


def test_set_json_carries_the_warnings_of_the_update(project, monkeypatch):
    monkeypatch.setattr("lilbee.app.settings._update_warnings", lambda _keys: ("Mind the gap.",))
    payload = _json(project, "set", "ocr", "off")
    assert payload["warnings"] == ["Mind the gap."]


def test_set_a_reindex_field_prints_the_rebuild_hint(project):
    result = _invoke(project, "set", "chunk_size", "900")
    assert result.exit_code == 0, result.output
    assert "Run lilbee rebuild so the index uses the new values." in result.output
    assert _json(project, "set", "chunk_size", "900")["reindex_required"] is True


def test_set_a_reindex_field_on_an_empty_index_reports_no_rebuild(project, index_is_empty):
    result = _invoke(project, "set", "chunk_size", "900")
    assert result.exit_code == 0, result.output
    assert "lilbee rebuild" not in result.output
    assert _json(project, "set", "chunk_size", "901")["reindex_required"] is False


def test_set_prints_a_warning_the_update_passes_through(project, monkeypatch):
    monkeypatch.setattr("lilbee.app.settings._update_warnings", lambda _keys: ("Mind the gap.",))
    result = _invoke(project, "set", "ocr", "off")
    assert result.exit_code == 0, result.output
    assert "Mind the gap." in result.output


def test_set_masks_a_secret_value_in_its_confirmation(project):
    result = _invoke(project, "set", "hf_token", "hf_super_secret_value")
    assert result.exit_code == 0, result.output
    assert "hf_super_secret_value" not in result.output
    assert "************" in result.output
    assert cfg.hf_token == "hf_super_secret_value"


def test_set_does_not_mask_a_non_secret_value(project):
    result = _invoke(project, "set", "top_k", "9")
    assert "9" in result.output
    assert "*" not in result.output


def test_set_a_setting_without_a_settings_map_entry_is_not_masked(project):
    """embed_batch_sequences is writable but absent from SETTINGS_MAP: the
    secret check must not crash on a key with no settings-map definition."""
    result = _invoke(project, "set", "embed_batch_sequences", "32")
    assert result.exit_code == 0, result.output
    assert "32" in result.output
    assert cfg.embed_batch_sequences == 32


def test_set_a_list_field_splits_the_value_on_newlines(project):
    result = _invoke(project, "set", "crawl_exclude_patterns", "a.*\nb.*")
    assert result.exit_code == 0, result.output
    assert cfg.crawl_exclude_patterns == ["a.*", "b.*"]
    payload = _json(project, "get", "crawl_exclude_patterns")
    assert payload["value"] == ["a.*", "b.*"]


@pytest.mark.parametrize(
    "flags",
    [["--lang=fr", "--mute-audio"], ["--user-data-dir=/tmp/profile"], ["--headless=new"]],
    ids=["accepted", "refused-by-the-crawler", "headless"],
)
def test_set_stores_browser_launch_flags_as_given(project, flags):
    """The crawler checks the flags when a crawl starts, not the settings write."""
    where = ["--data-dir", str(project)]
    key = "crawl_browser_extra_args"
    result = runner.invoke(app, ["settings", "set", *where, "--", key, "\n".join(flags)])
    assert result.exit_code == 0, result.output
    assert cfg.crawl_browser_extra_args == flags


def test_set_rejects_an_unknown_key(project):
    result = _invoke(project, "set", "not-a-real-setting", "1")
    assert result.exit_code == 1
    assert "Unknown or read-only setting" in result.output


def test_set_refuses_a_model_role_field(project):
    result = _invoke(project, "set", "chat_model", "some/Model-GGUF/model.gguf")
    assert result.exit_code == 1
    assert "dedicated model route" in result.output


def test_set_rejects_overlap_at_or_above_chunk_size(project):
    (project / "config.toml").write_text("chunk_size = 512\n", encoding="utf-8")
    result = _invoke(project, "set", "chunk_overlap", "1024")
    assert result.exit_code == 1
    assert "chunk_overlap" in result.output


@pytest.mark.parametrize("command", [("get", "top_k"), ("list",)])
def test_get_and_list_report_a_failed_read_as_a_read(project, monkeypatch, command):
    from lilbee.app import settings as settings_mod

    def refuse(*_args, **_kwargs):
        raise PermissionError(13, "The process cannot access the file")

    monkeypatch.setattr(settings_mod, "get_setting", refuse)
    monkeypatch.setattr(settings_mod, "list_settings", refuse)
    result = _invoke(project, *command)
    assert result.exit_code == 1
    assert "Could not read config.toml" in result.output
    assert "Could not write" not in result.output


def test_set_reports_a_failed_write_with_the_cause(project, monkeypatch):
    def refuse(_src, _dst):
        raise PermissionError(13, "The process cannot access the file")

    monkeypatch.setattr(os, "replace", refuse)
    result = _invoke(project, "set", "top_k", "9")
    assert result.exit_code == 1
    assert "Could not write config.toml" in result.output
    assert cfg.top_k != 9


# -- unset ----------------------------------------------------------------


def test_unset_reports_the_value_and_source_it_falls_back_to(project):
    (project / "config.toml").write_text("top_k = 3\n", encoding="utf-8")
    result = _invoke(project, "unset", "top_k")
    assert result.exit_code == 0, result.output
    assert "top_k = 12 (built in)" in result.output
    assert cfg.top_k == 12
    assert "top_k" not in _stored(project)


def test_unset_json_reuses_the_config_update_shape(project):
    (project / "config.toml").write_text("top_k = 3\n", encoding="utf-8")
    payload = _json(project, "unset", "top_k")
    assert payload == {"updated": ["top_k"], "reindex_required": False, "warnings": []}


def test_unset_several_keys_at_once(project):
    (project / "config.toml").write_text("top_k = 3\nmax_distance = 0.4\n", encoding="utf-8")
    result = _invoke(project, "unset", "top_k", "max_distance")
    assert result.exit_code == 0, result.output
    assert "top_k = 12 (built in)" in result.output
    assert "max_distance = 0.75 (built in)" in result.output


def test_unset_of_a_reindex_field_prints_the_rebuild_hint(project):
    (project / "config.toml").write_text("chunk_size = 900\n", encoding="utf-8")
    result = _invoke(project, "unset", "chunk_size")
    assert result.exit_code == 0, result.output
    assert "Run lilbee rebuild so the index uses the new values." in result.output


def test_unset_a_write_only_field_hides_its_new_value(project):
    (project / "config.toml").write_text('hf_token = "hf_secret"\n', encoding="utf-8")
    result = _invoke(project, "unset", "hf_token")
    assert result.exit_code == 0, result.output
    assert "hf_secret" not in result.output
    assert "write-only" in result.output
    assert cfg.hf_token == ""


def test_unset_refuses_a_field_with_no_reset_target(project):
    result = _invoke(project, "unset", "documents_dir")
    assert result.exit_code == 1
    assert "no default to reset to" in result.output


def test_unset_refuses_a_model_role_field(project):
    result = _invoke(project, "unset", "chat_model")
    assert result.exit_code == 1
    assert "dedicated model route" in result.output


# -- unknown key, across commands ------------------------------------------


def test_get_set_and_unset_print_the_same_unknown_key_message(project):
    expected = "Error: Unknown or read-only setting: not-a-real-setting\n"
    get_result = _invoke(project, "get", "not-a-real-setting")
    set_result = _invoke(project, "set", "not-a-real-setting", "1")
    unset_result = _invoke(project, "unset", "not-a-real-setting")
    assert get_result.output == expected
    assert set_result.output == expected
    assert unset_result.output == expected


# -- groups, project folders, bare group commands ---------------------------


def test_every_listed_group_lists_settings_and_general_is_not_a_group(project):
    from lilbee.app.settings_map import SettingGroup

    for group in SettingGroup:
        assert _json(project, "list", "--advanced", "--group", group.value)["settings"], group
    assert "General" not in {group.value for group in SettingGroup}
    assert _invoke(project, "list", "--group", "General").exit_code == 1


def test_set_refusing_a_model_role_names_the_model_command(project):
    result = _invoke(project, "set", "chat_model", "some/Model-GGUF/model.gguf")
    assert result.exit_code == 1
    assert "lilbee model" in result.output


def test_a_data_dir_holding_a_lilbee_folder_writes_inside_it(project):
    (project / ".lilbee").mkdir()
    result = _invoke(project, "set", "chunk_size", "300")
    assert result.exit_code == 0, result.output
    assert (project / ".lilbee" / "config.toml").exists()
    assert not (project / "config.toml").exists()


@pytest.mark.parametrize("group", ["profile", "settings", "wiki"])
def test_a_bare_group_command_prints_its_help(group):
    result = runner.invoke(app, [group])
    assert "Missing command" not in result.output
    assert "Usage:" in result.output
    assert "Commands" in result.output

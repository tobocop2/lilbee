"""The MCP profile tools: list, show, apply and manage, behind mcp_profiles_enabled."""

from __future__ import annotations

import asyncio
import threading
import tomllib
from pathlib import Path
from typing import Any

import pytest

from lilbee.app import services as svc_mod
from lilbee.app.profiles import MCP_PROFILES_DISABLED_HINT
from lilbee.core.client_text import for_client
from lilbee.core.config import Config, cfg
from lilbee.core.config.enums import OcrMode
from lilbee.core.profile_files import PROFILES_DIRNAME, ProfileFolder
from lilbee.core.system import default_data_dir
from lilbee.data.types import SyncResult
from lilbee.mcp_server import (
    ProfileAction,
    build_mcp_server,
    profile_apply,
    profile_list,
    profile_manage,
    profile_show,
)
from lilbee.providers.base import BACKEND_FAILURE_MESSAGE
from tests._unread_profile import UNREAD_FOR_CLIENT, refuse_to_open
from tests.conftest import make_mock_services

CREDITED = (
    '[profile]\nname = "Court filings"\n'
    'authors = [{ name = "Jane Doe", github = "janedoe" }]\n'
    'tested_on = "4,000 county court filings"\n[values]\nchunk_size = 768\n'
)
PROFILE_TOOLS = ["profile_apply", "profile_list", "profile_manage", "profile_show"]


@pytest.fixture(autouse=True)
def isolated_env(tmp_path):
    snapshot = cfg.model_copy()
    cfg.data_root = tmp_path / "project"
    cfg.data_dir = cfg.data_root / "data"
    cfg.mcp_profiles_enabled = True
    svc_mod.set_services(make_mock_services())
    yield
    svc_mod.set_services(None)
    for name in type(cfg).model_fields:
        setattr(cfg, name, getattr(snapshot, name))


def _global_dir() -> Path:
    return default_data_dir() / PROFILES_DIRNAME


def _write(folder: Path, stem: str, text: str) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{stem}.toml"
    path.write_text(text, encoding="utf-8")
    return path


def _stored() -> dict:
    path = cfg.data_root / "config.toml"
    return tomllib.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def test_list_returns_the_active_profile_and_every_profile_with_credit():
    _write(_global_dir(), "court-filings", CREDITED)
    result = profile_list()
    assert result["active"]["name"] == "Default"
    court = next(p for p in result["profiles"] if p["name"] == "Court filings")
    assert court["credit"] == "by Jane Doe (@janedoe)"
    assert court["tested_on"] == "4,000 county court filings"


def test_show_returns_the_profile_and_its_diff():
    _write(_global_dir(), "court-filings", CREDITED)
    result = profile_show("court filings")
    assert result["profile"]["credit"] == "by Jane Doe (@janedoe)"
    assert [row["key"] for row in result["diff"]["changes"]] == ["chunk_size"]
    assert result["diff"]["changes"][0]["effect"] == "reindex"


def test_show_a_broken_profile_has_no_diff_and_names_the_reason():
    _write(_global_dir(), "broken", "[values]\nchat_model = 'x'\n")
    result = profile_show("broken")
    assert result["diff"] is None
    assert result["profile"]["error"] == "Profiles cannot set chat_model"


async def test_apply_records_the_profile_and_reports_the_reindex():
    _write(_global_dir(), "court-filings", CREDITED)
    result = await profile_apply("Court filings")
    assert result["reindex_required"] is True
    assert _stored()["profile"]["name"] == "Court filings"
    assert profile_list()["active"]["profile"]["credit"] == "by Jane Doe (@janedoe)"


async def test_apply_reports_no_reindex_when_the_index_holds_no_chunks(index_is_empty):
    _write(_global_dir(), "court-filings", CREDITED)
    result = await profile_apply("Court filings")
    assert result["reindex_required"] is False


def _recording_sync(calls: list[dict[str, Any]]):
    async def _sync(**kwargs: Any) -> SyncResult:
        calls.append(kwargs)
        return SyncResult(added=["filing.pdf"])

    return _sync


async def test_apply_with_reindex_applies_then_returns_the_rebuild_result(monkeypatch):
    _write(_global_dir(), "court-filings", CREDITED)
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr("lilbee.data.ingest.sync", _recording_sync(calls))
    result = await profile_apply("Court filings", reindex=True)
    assert _stored()["profile"]["name"] == "Court filings"
    assert [(c["force_rebuild"], c["started_by"]) for c in calls] == [(True, "lilbee mcp")]
    assert result["reindex_required"] is True
    assert result["rebuild"]["added"] == ["filing.pdf"]


async def test_the_rebuild_runs_quiet_and_with_a_stop_token(monkeypatch):
    _write(_global_dir(), "court-filings", CREDITED)
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr("lilbee.data.ingest.sync", _recording_sync(calls))
    await profile_apply("Court filings", reindex=True)
    assert calls[0]["quiet"] is True
    assert isinstance(calls[0]["cancel"], threading.Event)
    assert not calls[0]["cancel"].is_set()


async def test_apply_with_reindex_skips_the_rebuild_when_nothing_needs_it(monkeypatch):
    _write(_global_dir(), "tight", '[profile]\nname = "Tight"\n[values]\ntop_k = 4\n')
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr("lilbee.data.ingest.sync", _recording_sync(calls))
    result = await profile_apply("Tight", reindex=True)
    assert calls == []
    assert (result["name"], result["rebuild"]) == ("Tight", None)


async def test_apply_without_reindex_only_applies(monkeypatch):
    _write(_global_dir(), "court-filings", CREDITED)
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr("lilbee.data.ingest.sync", _recording_sync(calls))
    result = await profile_apply("Court filings")
    assert result["reindex_required"] is True
    assert "rebuild" not in result
    assert calls == []


async def test_apply_with_reindex_reports_a_refused_rebuild_after_the_apply(monkeypatch):
    from lilbee.runtime.lock import LibraryUnlockableError

    async def _refused(**_kwargs: Any) -> SyncResult:
        raise for_client(LibraryUnlockableError("The library is locked."))

    _write(_global_dir(), "court-filings", CREDITED)
    monkeypatch.setattr("lilbee.data.ingest.sync", _refused)
    result = await profile_apply("Court filings", reindex=True)
    assert _stored()["profile"]["name"] == "Court filings"
    assert (result["rebuild"], result["rebuild_error"]) == (None, "The library is locked.")


async def test_apply_with_reindex_reports_an_embedder_failure_after_the_apply(monkeypatch):
    from lilbee.providers.base import ProviderError, ProviderErrorKind

    failure = ProviderError("The embedder is not running.", kind=ProviderErrorKind.CONNECTION)

    async def _failed(**_kwargs: Any) -> SyncResult:
        raise failure

    _write(_global_dir(), "court-filings", CREDITED)
    monkeypatch.setattr("lilbee.data.ingest.sync", _failed)
    result = await profile_apply("Court filings", reindex=True)
    assert _stored()["profile"]["name"] == "Court filings"
    assert (result["rebuild"], result["rebuild_error"]) == (None, BACKEND_FAILURE_MESSAGE)


async def test_a_rebuild_reply_leaves_out_what_the_engine_wrote(monkeypatch):
    from lilbee.providers.base import ProviderError

    failure = ProviderError("Log: /opt/planted.log", public_message="The engine stopped.")

    async def _failed(**_kwargs: Any) -> SyncResult:
        raise failure

    _write(_global_dir(), "court-filings", CREDITED)
    monkeypatch.setattr("lilbee.data.ingest.sync", _failed)
    result = await profile_apply("Court filings", reindex=True)
    assert result["rebuild_error"] == "The engine stopped."


async def test_a_failed_sync_tool_leaves_out_what_the_engine_wrote(monkeypatch):
    from lilbee.mcp_server import sync
    from lilbee.providers.base import ProviderError

    failure = ProviderError("Log: /opt/planted.log", public_message="The engine stopped.")

    async def _failed(**_kwargs: Any) -> SyncResult:
        raise failure

    monkeypatch.setattr("lilbee.data.ingest.sync", _failed)
    assert await sync() == {"error": "The engine stopped."}


async def test_apply_with_reindex_of_a_missing_profile_rebuilds_nothing(monkeypatch):
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr("lilbee.data.ingest.sync", _recording_sync(calls))
    assert await profile_apply("nope", reindex=True) == {"error": "No profile named 'nope'"}
    assert calls == []


async def test_show_of_the_active_profile_after_its_file_is_deleted_says_how_to_recover():
    path = _write(_global_dir(), "court-filings", CREDITED)
    await profile_apply("Court filings")
    path.unlink()
    assert profile_list()["active"]["status"] == "missing"
    error = profile_show("Court filings")["error"]
    assert "active profile, but no profile file has that name" in error
    assert "the copy saved when you applied it stays in use" in error
    assert "apply another profile" in error


async def test_a_refusal_returns_the_core_message():
    assert await profile_apply("nope") == {"error": "No profile named 'nope'"}
    assert await profile_manage(ProfileAction.DELETE, name="Scanned archive") == {
        "error": "Scanned archive ships with lilbee and cannot be changed; duplicate it instead"
    }


async def test_a_failed_file_write_returns_the_shared_message(monkeypatch):
    def fail(*_args, **_kwargs):
        raise PermissionError(13, "Permission denied", "/x/mine.toml")

    monkeypatch.setattr("lilbee.app.profiles.delete", fail)
    assert await profile_manage(ProfileAction.DELETE, name="mine") == {
        "error": (
            "Could not save the change to mine.toml: Permission denied. "
            "Check the server logs for details."
        )
    }


async def test_manage_new_save_update_and_discard():
    wrote = await profile_manage(
        ProfileAction.NEW, name="Short notes", from_profile="notes-and-markdown"
    )
    assert Path(wrote["path"]) == _global_dir() / "short-notes.toml"
    cfg.data_root.mkdir(parents=True, exist_ok=True)
    (cfg.data_root / "config.toml").write_text("chunk_size = 900\n", encoding="utf-8")
    saved = await profile_manage(ProfileAction.SAVE, name="Mine", folder=ProfileFolder.PROJECT)
    assert (saved["folder"], saved["absorbed"]) == ("project", ["chunk_size"])
    config = cfg.data_root / "config.toml"
    config.write_text("top_k = 13\n" + config.read_text(encoding="utf-8"), encoding="utf-8")
    assert (await profile_manage(ProfileAction.UPDATE))["absorbed"] == ["top_k"]
    config.write_text("top_k = 14\n" + config.read_text(encoding="utf-8"), encoding="utf-8")
    assert await profile_manage(ProfileAction.DISCARD) == {
        "dropped": ["top_k"],
        "reindex_required": False,
        "warnings": [],
    }


async def test_manage_update_refuses_a_name_that_is_not_the_active_profile():
    result = await profile_manage(ProfileAction.UPDATE, name="research-papers")
    assert "research-papers is not this project's profile" in result["error"]


async def test_manage_discard_of_a_reindex_setting_reports_the_reindex():
    cfg.data_root.mkdir(parents=True, exist_ok=True)
    (cfg.data_root / "config.toml").write_text("chunk_size = 900\n", encoding="utf-8")
    assert await profile_manage(ProfileAction.DISCARD) == {
        "dropped": ["chunk_size"],
        "reindex_required": True,
        "warnings": [],
    }


async def test_manage_discard_with_reindex_discards_then_returns_the_rebuild_result(monkeypatch):
    cfg.data_root.mkdir(parents=True, exist_ok=True)
    (cfg.data_root / "config.toml").write_text("chunk_size = 900\n", encoding="utf-8")
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr("lilbee.data.ingest.sync", _recording_sync(calls))
    result = await profile_manage(ProfileAction.DISCARD, reindex=True)
    assert "chunk_size" not in _stored()
    assert [(c["force_rebuild"], c["started_by"]) for c in calls] == [(True, "lilbee mcp")]
    assert (result["dropped"], result["reindex_required"]) == (["chunk_size"], True)
    assert result["rebuild"]["added"] == ["filing.pdf"]


async def test_manage_discard_with_reindex_skips_the_rebuild_when_nothing_needs_it(monkeypatch):
    cfg.data_root.mkdir(parents=True, exist_ok=True)
    (cfg.data_root / "config.toml").write_text("top_k = 7\n", encoding="utf-8")
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr("lilbee.data.ingest.sync", _recording_sync(calls))
    result = await profile_manage(ProfileAction.DISCARD, reindex=True)
    assert calls == []
    assert (result["dropped"], result["rebuild"]) == (["top_k"], None)


async def test_manage_discard_without_reindex_only_discards(monkeypatch):
    cfg.data_root.mkdir(parents=True, exist_ok=True)
    (cfg.data_root / "config.toml").write_text("chunk_size = 900\n", encoding="utf-8")
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr("lilbee.data.ingest.sync", _recording_sync(calls))
    result = await profile_manage(ProfileAction.DISCARD)
    assert result == {"dropped": ["chunk_size"], "reindex_required": True, "warnings": []}
    assert calls == []


async def test_manage_discard_with_reindex_reports_a_refused_rebuild(monkeypatch):
    from lilbee.runtime.lock import LibraryUnlockableError

    async def _refused(**_kwargs: Any) -> SyncResult:
        raise for_client(LibraryUnlockableError("The library is locked."))

    cfg.data_root.mkdir(parents=True, exist_ok=True)
    (cfg.data_root / "config.toml").write_text("chunk_size = 900\n", encoding="utf-8")
    monkeypatch.setattr("lilbee.data.ingest.sync", _refused)
    result = await profile_manage(ProfileAction.DISCARD, reindex=True)
    assert "chunk_size" not in _stored()
    assert (result["rebuild"], result["rebuild_error"]) == (None, "The library is locked.")


async def test_reindex_is_ignored_by_actions_other_than_discard(monkeypatch):
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr("lilbee.data.ingest.sync", _recording_sync(calls))
    result = await profile_manage(
        ProfileAction.DUPLICATE, name="Scanned archive", new_name="Copy", reindex=True
    )
    assert "rebuild" not in result
    assert calls == []


async def test_manage_discard_warns_when_it_leaves_ocr_off_with_a_vision_model():
    cfg.data_root.mkdir(parents=True, exist_ok=True)
    (cfg.data_root / "config.toml").write_text(
        "ocr = 'all'\n[profile.values]\nocr = 'off'\n", encoding="utf-8"
    )
    cfg.ocr = OcrMode.ALL
    cfg.vision_model = "org/Test-Vision-GGUF/test-vision-Q4_K_M.gguf"
    result = await profile_manage(ProfileAction.DISCARD)
    assert len(result["warnings"]) == 1
    assert "ocr" in result["warnings"][0]
    assert cfg.ocr is OcrMode.OFF


async def test_apply_warns_when_it_leaves_ocr_off_with_a_vision_model():
    cfg.vision_model = "org/Test-Vision-GGUF/test-vision-Q4_K_M.gguf"
    result = await profile_apply("Notes and markdown")
    assert len(result["warnings"]) == 1
    assert "ocr" in result["warnings"][0]
    assert cfg.ocr is OcrMode.OFF


async def test_manage_save_and_update_warn_when_they_leave_ocr_off_with_a_vision_model():
    cfg.data_root.mkdir(parents=True, exist_ok=True)
    cfg.vision_model = "org/Test-Vision-GGUF/test-vision-Q4_K_M.gguf"
    (cfg.data_root / "config.toml").write_text("ocr = 'off'\n", encoding="utf-8")
    saved = await profile_manage(ProfileAction.SAVE, name="Mine", folder=ProfileFolder.PROJECT)
    assert len(saved["warnings"]) == 1
    assert "ocr" in saved["warnings"][0]
    config = cfg.data_root / "config.toml"
    config.write_text("top_k = 3\n" + config.read_text(encoding="utf-8"), encoding="utf-8")
    updated = await profile_manage(ProfileAction.UPDATE)
    assert len(updated["warnings"]) == 1
    assert "ocr" in updated["warnings"][0]


def test_list_carries_your_changes_on_the_active_profile():
    cfg.data_root.mkdir(parents=True, exist_ok=True)
    (cfg.data_root / "config.toml").write_text("chunk_size = 900\n", encoding="utf-8")
    assert profile_list()["active"]["changes"] == [
        {
            "key": "chunk_size",
            "yours": 900,
            "profile_value": 512,
            "profile_source": "built_in",
            "effect": "reindex",
        }
    ]


async def test_manage_duplicate_rename_and_delete():
    dup = await profile_manage(ProfileAction.DUPLICATE, name="Scanned archive", new_name="My scans")
    assert Path(dup["path"]) == _global_dir() / "my-scans.toml"
    renamed = await profile_manage(ProfileAction.RENAME, name="my scans", new_name="Old scans")
    assert Path(renamed["path"]) == _global_dir() / "old-scans.toml"
    deleted = await profile_manage(ProfileAction.DELETE, name="old scans")
    assert deleted["name"] == "Old scans"
    assert not (_global_dir() / "old-scans.toml").exists()


async def test_manage_export_import_and_validate_use_content_not_a_path():
    _write(_global_dir(), "court-filings", CREDITED)
    exported = await profile_manage(ProfileAction.EXPORT, name="Court filings")
    assert exported["name"] == "Court filings"
    assert exported["folder"] == "global"
    assert exported["filename"] == "court-filings.toml"
    imported = await profile_manage(
        ProfileAction.IMPORT,
        content=exported["content"],
        filename=exported["filename"],
        folder=ProfileFolder.PROJECT,
    )
    assert Path(imported["path"]) == cfg.data_root / PROFILES_DIRNAME / "court-filings.toml"
    checked = await profile_manage(
        ProfileAction.VALIDATE,
        content=exported["content"],
        filename=exported["filename"],
        folder=ProfileFolder.BUILTIN,
    )
    assert checked == {"name": "Court filings", "valid": True, "problems": []}


async def test_import_and_validate_never_read_a_filename_that_looks_like_a_host_path(tmp_path):
    outside = tmp_path / "outside.toml"
    outside.write_text('[profile]\nname = "Not this"\n[values]\ntop_k = 99\n', encoding="utf-8")
    imported = await profile_manage(
        ProfileAction.IMPORT,
        content="[values]\nchunk_size = 640\n",
        filename=str(outside),
        folder=ProfileFolder.PROJECT,
    )
    assert imported["name"] == "outside"
    assert Path(imported["path"]) == cfg.data_root / PROFILES_DIRNAME / "outside.toml"
    assert tomllib.loads(Path(imported["path"]).read_text(encoding="utf-8"))["values"] == {
        "chunk_size": 640
    }
    checked = await profile_manage(
        ProfileAction.VALIDATE, content="[values]\n", filename="/etc/passwd"
    )
    assert checked == {"name": "passwd", "valid": True, "problems": []}
    assert outside.read_text(encoding="utf-8").startswith('[profile]\nname = "Not this"')


async def test_import_without_content_is_refused():
    result = await profile_manage(ProfileAction.IMPORT, filename="fine.toml")
    assert result == {"error": "Action 'import' needs: content."}


async def test_validate_without_content_names_the_missing_parameter():
    result = await profile_manage(ProfileAction.VALIDATE, filename="fine.toml")
    assert result == {"error": "Action 'validate' needs: content."}


@pytest.mark.parametrize("action", ["", "frobnicate"])
async def test_manage_refuses_a_missing_or_unknown_action_with_the_allowed_list(action):
    result = await profile_manage(action)
    assert result["error"].startswith(f"Unknown profile action {action!r}. Use one of: new, save,")
    assert result["error"].endswith("import, validate.")
    assert "validation error" not in result["error"]
    assert "pydantic" not in result["error"]


def test_every_action_has_a_handler():
    from lilbee.mcp_server import _MANAGE_ACTIONS

    assert set(_MANAGE_ACTIONS) == set(ProfileAction)


_CALLS = {
    "profile_list": lambda: profile_list(),
    "profile_show": lambda: profile_show("Scanned archive"),
    "profile_apply": lambda: asyncio.run(profile_apply("Scanned archive", reindex=True)),
    "profile_manage": lambda: asyncio.run(profile_manage(ProfileAction.DISCARD, reindex=True)),
}


@pytest.mark.parametrize("tool", sorted(_CALLS))
def test_each_tool_refuses_once_the_setting_is_off(tool, monkeypatch):
    cfg.mcp_profiles_enabled = False
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr("lilbee.data.ingest.sync", _recording_sync(calls))
    assert _CALLS[tool]() == {"error": MCP_PROFILES_DISABLED_HINT}
    assert calls == []
    assert "profile" not in _stored()


async def test_the_tools_are_off_the_wire_by_default_and_on_when_enabled():
    assert Config.model_fields["mcp_profiles_enabled"].default is False
    cfg.mcp_profiles_enabled = False
    off = [t.name for t in await build_mcp_server().list_tools() if t.name.startswith("profile")]
    assert off == []
    cfg.mcp_profiles_enabled = True
    tools = {t.name: t for t in await build_mcp_server().list_tools()}
    assert sorted(n for n in tools if n.startswith("profile")) == PROFILE_TOOLS
    actions = tools["profile_manage"].input_schema["properties"]["action"]["enum"]
    assert sorted(actions) == sorted(a.value for a in ProfileAction)


async def test_manage_duplicate_writes_to_the_folder_it_names():
    dup = await profile_manage(
        ProfileAction.DUPLICATE,
        name="Scanned archive",
        new_name="My scans",
        folder=ProfileFolder.PROJECT,
    )
    written = cfg.data_root / PROFILES_DIRNAME / "my-scans.toml"
    assert (Path(dup["path"]), dup["folder"]) == (written, "project")
    assert written.exists()
    assert not _global_dir().exists()


@pytest.mark.parametrize(
    ("action", "args", "missing"),
    [
        (ProfileAction.DELETE, {}, "name"),
        (ProfileAction.EXPORT, {}, "name"),
        (ProfileAction.RENAME, {"name": "mine"}, "new_name"),
        (ProfileAction.DUPLICATE, {}, "name, new_name"),
        (ProfileAction.IMPORT, {}, "content"),
        (ProfileAction.VALIDATE, {}, "content"),
    ],
)
async def test_a_missing_parameter_is_named_in_the_refusal(action, args, missing):
    result = await profile_manage(action, **args)
    assert result == {"error": f"Action {action.value!r} needs: {missing}."}


def test_the_reason_a_profile_file_is_unread_names_no_path(monkeypatch):
    _write(_global_dir(), "court-filings", CREDITED)
    refuse_to_open(monkeypatch, _global_dir() / "court-filings.toml")
    [listed] = [p for p in profile_list()["profiles"] if p["name"] == "court-filings"]
    shown = profile_show("court-filings")["profile"]
    assert [listed["error"], shown["error"]] == [UNREAD_FOR_CLIENT] * 2

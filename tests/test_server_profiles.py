"""The /api/profiles routes: every profile operation over HTTP, and URL-name path safety."""

import asyncio
import contextlib
import json
import tomllib
from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock
from urllib.parse import quote

import pytest
from litestar.testing import TestClient

from lilbee.app import profiles
from lilbee.app.services import set_services
from lilbee.core.config import cfg
from lilbee.core.config.enums import OcrMode
from lilbee.core.profile_files import PROFILES_DIRNAME
from lilbee.core.system import default_data_dir
from lilbee.data.types import SyncResult
from tests._unread_profile import UNREAD_FOR_CLIENT, refuse_to_open
from tests.conftest import make_mock_services

CREDITED = (
    '[profile]\nname = "Court filings"\ndescription = "Scanned court PDFs."\n'
    'authors = [{ name = "Jane Doe", github = "janedoe" }, { name = "Sam Roe" }]\n'
    'tested_on = "4,000 county court filings"\n[values]\nchunk_size = 768\n'
)


@pytest.fixture(autouse=True)
def isolated_env(tmp_path):
    snapshot = cfg.model_copy()
    cfg.data_root = tmp_path / "project"
    cfg.data_dir = cfg.data_root / "data"
    cfg.documents_dir = cfg.data_root / "documents"
    cfg.lancedb_dir = cfg.data_dir / "lancedb"
    set_services(make_mock_services())
    yield tmp_path
    set_services(None)
    for name in type(cfg).model_fields:
        setattr(cfg, name, getattr(snapshot, name))


@pytest.fixture()
def client():
    import lilbee.server.auth as auth_mod
    from lilbee.server.app import create_app

    auth_mod.session_manager.disable()
    yield TestClient(create_app())
    auth_mod.session_manager.cleanup()


def _global_dir() -> Path:
    return default_data_dir() / PROFILES_DIRNAME


def _project_dir() -> Path:
    return cfg.data_root / PROFILES_DIRNAME


def _write(folder: Path, stem: str, text: str) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{stem}.toml"
    path.write_text(text, encoding="utf-8")
    return path


def _stored() -> dict:
    path = cfg.data_root / "config.toml"
    return tomllib.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _url(name: str, suffix: str = "") -> str:
    return f"/api/profiles/{quote(name, safe='')}{suffix}"


def test_list_names_every_profile_with_its_credit(client):
    _write(_global_dir(), "court-filings", CREDITED)
    _write(_global_dir(), "broken", "[values]\nchat_model = 'x'\n")
    resp = client.get("/api/profiles")
    assert resp.status_code == 200
    by_name = {p["name"]: p for p in resp.json()["profiles"]}
    court = by_name["Court filings"]
    assert court["folder"] == "global"
    assert court["credit"] == "by Jane Doe (@janedoe), Sam Roe"
    assert court["authors"] == [
        {"name": "Jane Doe", "github": "janedoe"},
        {"name": "Sam Roe", "github": None},
    ]
    assert court["tested_on"] == "4,000 county court filings"
    assert court["values"] == {"chunk_size": 768}
    assert by_name["broken"]["valid"] is False
    assert by_name["broken"]["error"] == "Profiles cannot set chat_model"
    assert {"Default", "Scanned archive"} <= set(by_name)


def test_active_is_default_until_an_apply_then_carries_the_applied_profile(client):
    resp = client.get("/api/profiles/active")
    assert resp.status_code == 200
    assert resp.json()["name"] == "Default"
    assert resp.json()["status"] == "current"
    assert resp.json()["profile"]["folder"] == "builtin"
    _write(_global_dir(), "court-filings", CREDITED)
    assert client.post(_url("court filings", "/apply")).status_code == 200
    active = client.get("/api/profiles/active").json()
    assert (active["name"], active["values"]) == ("Court filings", {"chunk_size": 768})
    assert active["profile"]["credit"] == "by Jane Doe (@janedoe), Sam Roe"
    assert active["profile"]["tested_on"] == "4,000 county court filings"


def test_show_resolves_a_name_loosely_and_404s_an_unknown_one(client):
    _write(_global_dir(), "court-filings", CREDITED)
    resp = client.get(_url("COURT-filings"))
    assert resp.status_code == 200
    assert resp.json()["name"] == "Court filings"
    assert resp.json()["credit"] == "by Jane Doe (@janedoe), Sam Roe"
    missing = client.get(_url("nope"))
    assert missing.status_code == 404
    assert missing.json()["detail"] == "No profile named 'nope'"


def test_diff_lists_changes_with_their_effect_and_apply_records_the_profile(client):
    diff = client.get(_url("scanned-archive", "/diff"))
    assert diff.status_code == 200
    rows = {row["key"]: row for row in diff.json()["changes"]}
    assert rows["layout_detection"]["new"] is True
    assert rows["layout_detection"]["current_source"] == "built_in"
    assert rows["ocr_strategy"]["effect"] == "new_files_only"
    assert diff.json()["untouched_count"] > 0
    applied = client.post(_url("Scanned archive", "/apply"))
    assert applied.status_code == 200
    assert applied.json()["name"] == "Scanned archive"
    assert "ocr_strategy" in applied.json()["new_files_only"]
    assert _stored()["profile"]["name"] == "Scanned archive"
    assert cfg.layout_detection is True


def test_apply_reports_a_reindex_when_a_reindex_setting_changes(client):
    _write(_global_dir(), "court-filings", CREDITED)
    applied = client.post(_url("Court filings", "/apply")).json()
    assert applied["reindex_required"] is True
    assert [(r["key"], r["effect"]) for r in applied["changes"]] == [("chunk_size", "reindex")]


def test_apply_reports_no_reindex_when_the_index_holds_no_chunks(client, index_is_empty):
    _write(_global_dir(), "court-filings", CREDITED)
    applied = client.post(_url("Court filings", "/apply")).json()
    assert applied["reindex_required"] is False
    assert [(r["key"], r["effect"]) for r in applied["changes"]] == [("chunk_size", "reindex")]


def _recording_sync(calls: list[dict[str, Any]]):
    async def _sync(**kwargs: Any) -> SyncResult:
        calls.append(kwargs)
        return SyncResult(added=["filing.pdf"])

    return _sync


def _frames(body: str) -> list[tuple[str, Any]]:
    """Each SSE frame of *body* as (event, data)."""
    frames = []
    for block in body.strip().split("\n\n"):
        event, data = block.split("\n", 1)
        frames.append((event.removeprefix("event: "), json.loads(data.removeprefix("data: "))))
    return frames


def test_apply_with_reindex_applies_then_streams_the_rebuild_to_its_result(client, monkeypatch):
    _write(_global_dir(), "court-filings", CREDITED)
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr("lilbee.data.ingest.sync", _recording_sync(calls))
    resp = client.post(_url("Court filings", "/apply?reindex=true"))
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")
    assert _stored()["profile"]["name"] == "Court filings"
    assert [(c["force_rebuild"], c["started_by"]) for c in calls] == [(True, "lilbee serve")]
    event, done = _frames(resp.text)[-1]
    assert event == "done"
    assert (done["name"], done["reindex_required"]) == ("Court filings", True)
    assert done["rebuild"]["added"] == ["filing.pdf"]


def test_apply_with_reindex_skips_the_rebuild_when_nothing_needs_it(client, monkeypatch):
    _write(_global_dir(), "tight", '[profile]\nname = "Tight"\n[values]\ntop_k = 4\n')
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr("lilbee.data.ingest.sync", _recording_sync(calls))
    resp = client.post(_url("Tight", "/apply?reindex=true"))
    assert calls == []
    [(event, done)] = _frames(resp.text)
    assert (event, done["name"], done["rebuild"]) == ("done", "Tight", None)


def test_apply_without_reindex_only_applies_and_answers_json(client, monkeypatch):
    _write(_global_dir(), "court-filings", CREDITED)
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr("lilbee.data.ingest.sync", _recording_sync(calls))
    resp = client.post(_url("Court filings", "/apply"))
    assert resp.headers["content-type"].startswith("application/json")
    assert resp.json()["reindex_required"] is True
    assert "rebuild" not in resp.json()
    assert calls == []


def test_apply_with_reindex_of_a_missing_profile_answers_404_and_rebuilds_nothing(
    client, monkeypatch
):
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr("lilbee.data.ingest.sync", _recording_sync(calls))
    assert client.post(_url("nope", "/apply?reindex=true")).status_code == 404
    assert calls == []


def test_the_schema_publishes_the_reindex_option_and_the_json_apply_response(client):
    op = client.get("/schema/openapi.json").json()["paths"]["/api/profiles/{name}/apply"]["post"]
    reindex = next(p for p in op["parameters"] if p["name"] == "reindex")
    assert (reindex["in"], reindex["schema"]["default"]) == ("query", False)
    ok = op["responses"]["200"]["content"]["application/json"]["schema"]["$ref"]
    assert ok.endswith("/ProfileApplyResponse")


def test_save_as_writes_the_profile_to_the_target_folder_and_switches_to_it(client):
    cfg.data_root.mkdir(parents=True)
    (cfg.data_root / "config.toml").write_text("chunk_size = 900\n", encoding="utf-8")
    resp = client.post("/api/profiles", json={"name": "Mine", "target": "project"})
    assert resp.status_code == 200
    body = resp.json()
    assert (body["name"], body["folder"], body["absorbed"]) == ("Mine", "project", ["chunk_size"])
    assert Path(body["path"]) == _project_dir() / "mine.toml"
    assert _stored() == {"profile": {"name": "Mine", "values": {"chunk_size": 900}}}
    default_target = client.post("/api/profiles", json={"name": "Other"}).json()
    assert Path(default_target["path"]) == _global_dir() / "other.toml"


def test_update_writes_into_the_named_active_profile_and_refuses_another_name(client):
    path = _write(_global_dir(), "mine", '[profile]\nname = "Mine"\n[values]\n')
    client.post(_url("mine", "/apply"))
    (cfg.data_root / "config.toml").write_text(
        "chunk_size = 700\n" + (cfg.data_root / "config.toml").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    refused = client.put(_url("Scanned archive"))
    assert refused.status_code == 400
    assert refused.json()["detail"] == "Scanned archive is not this project's profile; Mine is"
    resp = client.put(_url("MINE"))
    assert resp.status_code == 200
    assert resp.json()["absorbed"] == ["chunk_size"]
    assert tomllib.loads(path.read_text(encoding="utf-8"))["values"] == {"chunk_size": 700}


def test_discard_drops_your_profile_settings(client):
    cfg.data_root.mkdir(parents=True)
    (cfg.data_root / "config.toml").write_text("chunk_size = 700\n", encoding="utf-8")
    resp = client.post("/api/profiles/discard")
    assert resp.status_code == 200
    assert resp.json() == {"dropped": ["chunk_size"], "reindex_required": True, "warnings": []}
    assert _stored() == {}


def test_discard_of_a_setting_that_needs_no_rebuild_reports_no_reindex(client):
    cfg.data_root.mkdir(parents=True)
    (cfg.data_root / "config.toml").write_text("top_k = 7\n", encoding="utf-8")
    assert client.post("/api/profiles/discard").json() == {
        "dropped": ["top_k"],
        "reindex_required": False,
        "warnings": [],
    }


def test_discard_with_reindex_discards_then_streams_the_rebuild_to_its_result(client, monkeypatch):
    cfg.data_root.mkdir(parents=True)
    (cfg.data_root / "config.toml").write_text("chunk_size = 700\n", encoding="utf-8")
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr("lilbee.data.ingest.sync", _recording_sync(calls))
    resp = client.post("/api/profiles/discard?reindex=true")
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")
    assert _stored() == {}
    assert [(c["force_rebuild"], c["started_by"]) for c in calls] == [(True, "lilbee serve")]
    event, done = _frames(resp.text)[-1]
    assert event == "done"
    assert (done["dropped"], done["reindex_required"]) == (["chunk_size"], True)
    assert done["rebuild"]["added"] == ["filing.pdf"]


def test_discard_with_reindex_skips_the_rebuild_when_nothing_needs_it(client, monkeypatch):
    cfg.data_root.mkdir(parents=True)
    (cfg.data_root / "config.toml").write_text("top_k = 7\n", encoding="utf-8")
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr("lilbee.data.ingest.sync", _recording_sync(calls))
    resp = client.post("/api/profiles/discard?reindex=true")
    assert calls == []
    [(event, done)] = _frames(resp.text)
    assert (event, done["dropped"], done["rebuild"]) == ("done", ["top_k"], None)


def test_discard_without_reindex_only_discards_and_answers_json(client, monkeypatch):
    cfg.data_root.mkdir(parents=True)
    (cfg.data_root / "config.toml").write_text("chunk_size = 700\n", encoding="utf-8")
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr("lilbee.data.ingest.sync", _recording_sync(calls))
    resp = client.post("/api/profiles/discard")
    assert resp.headers["content-type"].startswith("application/json")
    assert "rebuild" not in resp.json()
    assert calls == []


def test_discard_warns_when_it_leaves_ocr_off_with_a_vision_model(client):
    cfg.data_root.mkdir(parents=True)
    (cfg.data_root / "config.toml").write_text(
        "ocr = 'all'\n[profile.values]\nocr = 'off'\n", encoding="utf-8"
    )
    cfg.ocr = OcrMode.ALL
    cfg.vision_model = "org/Test-Vision-GGUF/test-vision-Q4_K_M.gguf"
    resp = client.post("/api/profiles/discard")
    warnings = resp.json()["warnings"]
    assert len(warnings) == 1
    assert "ocr" in warnings[0] and cfg.vision_model in warnings[0]
    assert cfg.ocr is OcrMode.OFF


def test_apply_warns_when_it_leaves_ocr_off_with_a_vision_model(client):
    cfg.vision_model = "org/Test-Vision-GGUF/test-vision-Q4_K_M.gguf"
    applied = client.post(_url("Notes and markdown", "/apply")).json()
    warnings = applied["warnings"]
    assert len(warnings) == 1
    assert "ocr" in warnings[0] and cfg.vision_model in warnings[0]
    assert cfg.ocr is OcrMode.OFF


def test_save_as_and_update_warn_when_they_leave_ocr_off_with_a_vision_model(client):
    cfg.data_root.mkdir(parents=True)
    cfg.vision_model = "org/Test-Vision-GGUF/test-vision-Q4_K_M.gguf"
    (cfg.data_root / "config.toml").write_text("ocr = 'off'\n", encoding="utf-8")
    saved = client.post("/api/profiles", json={"name": "Mine", "target": "project"}).json()
    assert len(saved["warnings"]) == 1
    assert "ocr" in saved["warnings"][0]
    config = cfg.data_root / "config.toml"
    config.write_text("top_k = 3\n" + config.read_text(encoding="utf-8"), encoding="utf-8")
    updated = client.put(_url("Mine")).json()
    assert len(updated["warnings"]) == 1
    assert "ocr" in updated["warnings"][0]


def test_active_lists_your_changes_with_the_value_and_source_they_fall_back_to(client):
    assert client.get("/api/profiles/active").json()["changes"] == []
    cfg.data_root.mkdir(parents=True)
    (cfg.data_root / "config.toml").write_text("chunk_size = 700\n", encoding="utf-8")
    assert client.get("/api/profiles/active").json()["changes"] == [
        {
            "key": "chunk_size",
            "yours": 700,
            "profile_value": 512,
            "profile_source": "built_in",
            "effect": "reindex",
        }
    ]


def test_new_writes_a_template_from_a_profile(client):
    resp = client.post(
        "/api/profiles/new", json={"name": "Short notes", "from_profile": "notes-and-markdown"}
    )
    assert resp.status_code == 200
    written = tomllib.loads(Path(resp.json()["path"]).read_text(encoding="utf-8"))
    assert written["values"] == {"ocr": "off"}
    assert Path(resp.json()["path"]).parent == _global_dir()


def test_duplicate_rename_and_delete(client):
    dup = client.post(_url("Scanned archive", "/duplicate"), json={"new_name": "My scans"})
    assert dup.status_code == 200
    assert Path(dup.json()["path"]) == _global_dir() / "my-scans.toml"
    renamed = client.patch(_url("my scans"), json={"new_name": "Old scans"})
    assert renamed.status_code == 200
    assert Path(renamed.json()["path"]) == _global_dir() / "old-scans.toml"
    assert not (_global_dir() / "my-scans.toml").exists()
    refused = client.delete(_url("Scanned archive"))
    assert refused.status_code == 400
    assert refused.json()["detail"] == (
        "Scanned archive ships with lilbee and cannot be changed; duplicate it instead"
    )
    deleted = client.delete(_url("old scans"))
    assert deleted.status_code == 200
    assert deleted.json()["name"] == "Old scans"
    assert not (_global_dir() / "old-scans.toml").exists()


def test_export_downloads_a_clean_file_named_by_the_slug(client):
    _write(_global_dir(), "Court Filings File", CREDITED)
    resp = client.get(_url("court filings", "/export"))
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("application/toml")
    assert 'filename="court-filings.toml"' in resp.headers["content-disposition"]
    exported = tomllib.loads(resp.text)
    assert exported["profile"]["authors"][0] == {"name": "Jane Doe", "github": "janedoe"}
    assert exported["values"] == {"chunk_size": 768}


def test_import_copies_uploaded_text_into_the_folder_whatever_the_file_name(client, tmp_path):
    resp = client.post(
        "/api/profiles/import",
        json={"content": "[values]\nchunk_size = 640\n", "filename": "../../My Upload.toml"},
    )
    assert resp.status_code == 200
    assert resp.json()["name"] == "my-upload"
    assert Path(resp.json()["path"]) == _global_dir() / "my-upload.toml"
    assert not (tmp_path / "My Upload.toml").exists()
    again = client.post(
        "/api/profiles/import",
        json={"content": "[values]\nchunk_size = 641\n", "filename": "my-upload.toml"},
    )
    assert again.status_code == 409
    assert again.json()["detail"].startswith("A profile named my-upload already exists")
    replaced = client.post(
        "/api/profiles/import",
        json={
            "content": "[values]\nchunk_size = 641\n",
            "filename": "my-upload.toml",
            "overwrite": True,
        },
    )
    assert replaced.status_code == 200


def test_validate_reports_every_problem_without_writing(client):
    resp = client.post(
        "/api/profiles/validate",
        json={"content": "[values]\nchat_model = 'x'\nchunk_size = -1\n", "filename": "bad.toml"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert (body["name"], body["valid"]) == ("bad", False)
    assert body["problems"][0] == "Profiles cannot set chat_model"
    assert body["problems"][1].startswith("Bad value for chunk_size")
    ok = client.post(
        "/api/profiles/validate", json={"content": "[values]\n", "filename": "fine.toml"}
    ).json()
    assert ok == {"name": "fine", "valid": True, "problems": []}
    assert not _global_dir().exists()


def test_validate_applies_the_builtin_evidence_rule_when_asked(client):
    body = {"content": "[values]\ntop_k = 13\n", "filename": "c.toml"}
    assert client.post("/api/profiles/validate", json=body).json()["valid"] is True
    builtin = client.post("/api/profiles/validate", json={**body, "folder": "builtin"})
    assert builtin.json()["problems"] == ["Sets retrieval setting top_k without evidence"]
    community = client.post("/api/profiles/validate", json={**body, "folder": "community"})
    assert community.status_code == 400


@pytest.mark.parametrize(
    ("name", "detail"),
    [
        ("../outside", "Not Found"),
        ("..%2Foutside", "Not Found"),
        ("%2E%2E%2Foutside", "Not Found"),
        ("a/../../outside", "Not Found"),
        ("outside file", "No profile named 'outside file'"),
        ("outside&x", "No profile named 'outside&x'"),
        ("café", "No profile named 'café'"),
    ],
)
def test_a_url_name_never_reaches_a_file_outside_the_profile_folders(
    client, tmp_path, name, detail
):
    outside = _write(tmp_path, "outside", "[values]\nchunk_size = 900\n")
    in_root = _write(cfg.data_root, "outside", "[values]\nchunk_size = 900\n")
    for method, suffix in (("get", ""), ("delete", ""), ("post", "/apply"), ("get", "/export")):
        resp = getattr(client, method)(_url(name, suffix))
        assert (resp.status_code, resp.json()["detail"]) == (404, detail), (method, suffix)
    assert outside.exists() and in_root.exists()
    assert "profile" not in _stored()


@pytest.mark.parametrize("name", ["../outside", "../../outside", "..", "/tmp/outside"])
def test_a_name_with_path_parts_is_only_ever_looked_up(tmp_path, name):
    from litestar.exceptions import NotFoundException

    from lilbee.server.handlers import profiles as handlers

    _project_dir().mkdir(parents=True)
    _global_dir().mkdir(parents=True)
    planted = [
        _write(folder, "outside", "[values]\n")
        for folder in (cfg.data_root, tmp_path, _global_dir().parent, _global_dir().parent.parent)
    ]
    for call in (handlers.delete_profile, handlers.apply_profile, handlers.export_profile):
        with pytest.raises(NotFoundException, match=f"No profile named {name!r}"):
            asyncio.run(call(name))
    assert [path.exists() for path in planted] == [True] * len(planted)
    assert "profile" not in _stored()


def test_an_encoded_name_reaches_the_lookup_decoded(client):
    _write(_global_dir(), "stem", '[profile]\nname = "A_B (x) y"\n[values]\n')
    resp = client.get(_url("A_B (x) y"))
    assert resp.status_code == 200
    assert resp.json()["name"] == "A_B (x) y"
    assert client.get(_url("a-b-x-y")).json()["name"] == "A_B (x) y"


@pytest.mark.parametrize("new_name", ["../escape", "a/b", "..", "x" * 41, ""])
def test_a_bad_new_name_is_refused_and_writes_nothing(client, tmp_path, new_name):
    resp = client.post(_url("Scanned archive", "/duplicate"), json={"new_name": new_name})
    assert resp.status_code == 400
    assert resp.json()["detail"].startswith("Bad name")
    assert not _global_dir().exists()
    assert not (tmp_path / "escape.toml").exists()


def test_a_failed_file_write_is_a_503_with_the_shared_message(client, monkeypatch):
    def fail(*_args, **_kwargs):
        raise PermissionError(13, "Permission denied", "/x/mine.toml")

    monkeypatch.setattr(profiles, "delete", fail)
    resp = client.delete(_url("mine"))
    assert resp.status_code == 503
    assert resp.json()["detail"] == (
        "Could not save the change to mine.toml: Permission denied. "
        "Check the server logs for details."
    )


def test_a_profile_operation_runs_off_the_event_loop(client, monkeypatch):
    seen: list[bool] = []
    real = profiles.list_profiles

    def record(store):
        try:
            asyncio.get_running_loop()
            seen.append(True)
        except RuntimeError:
            seen.append(False)
        return real(store)

    monkeypatch.setattr(profiles, "list_profiles", record)
    assert client.get("/api/profiles").status_code == 200
    assert seen == [False]


def test_every_profile_handler_runs_its_operation_off_the_event_loop(monkeypatch):
    from lilbee.server.handlers import profiles as handlers
    from lilbee.server.models import (
        ProfileDuplicateRequest,
        ProfileImportRequest,
        ProfileNewRequest,
        ProfileSaveRequest,
        ProfileValidateRequest,
    )

    names = [
        "list_profiles",
        "active",
        "show",
        "diff",
        "apply",
        "save_as",
        "update",
        "discard",
        "new",
        "duplicate",
        "rename",
        "delete",
        "export_text",
        "import_text",
        "validate_content",
    ]
    on_loop: dict[str, bool] = {}

    def _recorder(name: str) -> Callable[..., MagicMock]:
        def _record(*_args: object, **_kwargs: object) -> MagicMock:
            try:
                asyncio.get_running_loop()
                on_loop[name] = True
            except RuntimeError:
                on_loop[name] = False
            return MagicMock()

        return _record

    for name in names:
        monkeypatch.setattr(profiles, name, _recorder(name))

    calls: list[Callable[[], Any]] = [
        lambda: handlers.list_profiles(),
        lambda: handlers.active_profile(),
        lambda: handlers.show_profile("x"),
        lambda: handlers.diff_profile("x"),
        lambda: handlers.apply_profile("x"),
        lambda: handlers.save_profile(ProfileSaveRequest(name="x")),
        lambda: handlers.update_profile("x"),
        lambda: handlers.discard_changes(),
        lambda: handlers.new_profile(ProfileNewRequest(name="x")),
        lambda: handlers.duplicate_profile("x", ProfileDuplicateRequest(new_name="y")),
        lambda: handlers.rename_profile("x", "y"),
        lambda: handlers.delete_profile("x"),
        lambda: handlers.export_profile("x"),
        lambda: handlers.import_profile(ProfileImportRequest(content="c", filename="f.toml")),
        lambda: handlers.validate_profile(ProfileValidateRequest(content="c", filename="f.toml")),
    ]
    for call in calls:
        # only the recorded loop state matters; each stub's response conversion
        # raises afterward, which is expected and not the thing under test
        with contextlib.suppress(Exception):
            asyncio.run(call())

    assert set(on_loop) == set(names)
    assert on_loop == dict.fromkeys(names, False)


def test_every_fixed_route_segment_is_a_reserved_profile_name():
    from lilbee.core.profile_files import RESERVED_NAME_KEYS, profile_key

    segments = {
        path.removeprefix("/api/profiles/").split("/")[0]
        for path in _profile_route_paths()
        if path.startswith("/api/profiles/")
    }
    fixed = {segment for segment in segments if not segment.startswith("{")}
    assert fixed >= {"active", "new"}
    assert {profile_key(segment) for segment in fixed} <= RESERVED_NAME_KEYS


def _profile_route_paths() -> list[str]:
    from lilbee.server.app import create_app

    return [route.path for route in create_app().routes]


@pytest.mark.parametrize("name", ["active", "New", "(import)", "validate", "discard", "CON"])
def test_a_reserved_name_is_refused_on_every_http_write(client, name):
    from lilbee.core.profile_files import profile_key

    reason = f"Reserved name: {name} cannot name a profile"
    slug_reason = f"Reserved name: {profile_key(name)} cannot name a profile"
    writes = [
        client.post("/api/profiles", json={"name": name}),
        client.post("/api/profiles/new", json={"name": name}),
        client.post(_url("Scanned archive", "/duplicate"), json={"new_name": name}),
        client.post(
            "/api/profiles/import", json={"content": "[values]\n", "filename": f"{name}.toml"}
        ),
    ]
    assert [(r.status_code, r.json()["detail"]) for r in writes] == [(400, reason)] * 3 + [
        (400, slug_reason)
    ]
    checked = client.post(
        "/api/profiles/validate", json={"content": "[values]\n", "filename": f"{name}.toml"}
    )
    assert checked.json()["problems"] == [reason]
    assert not _global_dir().exists()


@pytest.mark.parametrize("new_name", ["new", "New", "CON", "com1"])
def test_a_reserved_name_is_refused_on_the_rename_route(client, new_name):
    dup = client.post(_url("Scanned archive", "/duplicate"), json={"new_name": "My scans"})
    assert dup.status_code == 200

    renamed = client.patch(_url("my scans"), json={"new_name": new_name})

    assert renamed.status_code == 400
    assert renamed.json()["detail"] == f"Reserved name: {new_name} cannot name a profile"
    assert (_global_dir() / "my-scans.toml").exists()


def test_a_name_clash_is_409_and_bad_input_stays_400(client):
    _write(_global_dir(), "taken", '[profile]\nname = "Taken"\n[values]\n')
    clashes = [
        client.post("/api/profiles/new", json={"name": "Taken"}),
        client.post(_url("Scanned archive", "/duplicate"), json={"new_name": "Taken"}),
        client.post(
            "/api/profiles/import", json={"content": "[values]\n", "filename": "Taken.toml"}
        ),
    ]
    for resp in clashes:
        assert resp.status_code == 409, resp.json()
        detail = resp.json()["detail"]
        assert detail.lower() == "a profile named taken already exists: taken.toml"
    bad_input = client.post("/api/profiles/new", json={"name": "../escape"})
    assert bad_input.status_code == 400
    assert bad_input.json()["detail"].startswith("Bad name")


def test_a_reserved_file_on_disk_is_listed_broken_and_the_fixed_route_still_answers(client):
    _write(_global_dir(), "active", "[values]\nchunk_size = 900\n")
    listed = {p["name"]: p for p in client.get("/api/profiles").json()["profiles"]}
    assert listed["active"]["valid"] is False
    assert listed["active"]["error"] == "Reserved name: active cannot name a profile"
    assert client.get("/api/profiles/active").json()["name"] == "Default"


def _padded(size: int) -> str:
    head = "[values]\n#"
    return head + "x" * (size - len(head) - 1) + "\n"


def test_import_and_validate_refuse_text_over_the_size_cap_and_write_nothing(client):
    from lilbee.core.profile_files import MAX_PROFILE_BYTES

    reason = "The file is over 256 KB, too large for a profile file"
    over = {"content": _padded(MAX_PROFILE_BYTES + 1), "filename": "big.toml"}
    imported = client.post("/api/profiles/import", json=over)
    assert (imported.status_code, imported.json()["detail"]) == (400, reason)
    checked = client.post("/api/profiles/validate", json=over).json()
    assert (checked["valid"], checked["problems"]) == (False, [reason])
    assert not _global_dir().exists()
    at_cap = {"content": _padded(MAX_PROFILE_BYTES), "filename": "fits.toml"}
    assert client.post("/api/profiles/import", json=at_cap).status_code == 200
    assert (_global_dir() / "fits.toml").exists()


@pytest.mark.parametrize("route", ["/api/profiles/import", "/api/profiles/validate"])
def test_a_body_past_the_route_limit_is_a_413_and_writes_nothing(client, route):
    from lilbee.server.routes.profiles import PROFILE_BODY_MAX_BYTES

    content = "#" * PROFILE_BODY_MAX_BYTES
    resp = client.post(route, json={"content": content, "filename": "huge.toml"})
    assert resp.status_code == 413
    assert not _global_dir().exists()


def test_the_route_limit_admits_a_capped_file_in_its_worst_json_encoding(client):
    import json

    from lilbee.core.profile_files import MAX_PROFILE_BYTES

    body = json.dumps({"content": "\x01" * MAX_PROFILE_BYTES, "filename": "c.toml"})
    assert len(body) > 6 * MAX_PROFILE_BYTES
    resp = client.post(
        "/api/profiles/validate", content=body, headers={"content-type": "application/json"}
    )
    assert resp.status_code == 200
    assert resp.json()["valid"] is False


@pytest.mark.parametrize("target", ["project", "global"])
def test_new_duplicate_and_import_write_to_the_target_folder(client, target):
    folder = _project_dir() if target == "project" else _global_dir()
    new = client.post("/api/profiles/new", json={"name": "Fresh", "target": target})
    dup = client.post(
        _url("Scanned archive", "/duplicate"), json={"new_name": "Copy", "target": target}
    )
    imported = client.post(
        "/api/profiles/import",
        json={"content": "[values]\n", "filename": "up.toml", "target": target},
    )
    written = [Path(r.json()["path"]) for r in (new, dup, imported)]
    assert written == [folder / "fresh.toml", folder / "copy.toml", folder / "up.toml"]
    assert [r.json()["folder"] for r in (new, dup, imported)] == [target] * 3
    assert all(path.exists() for path in written)


def test_the_reason_a_profile_file_is_unread_names_no_path(client, monkeypatch):
    path = _write(_global_dir(), "court-filings", CREDITED)
    assert client.post(_url("Court filings", "/apply")).status_code == 200
    refuse_to_open(monkeypatch, path)
    entries = client.get("/api/profiles").json()["profiles"]
    [listed] = [p for p in entries if p["name"] == "court-filings"]
    shown = client.get(_url("court-filings")).json()
    active = client.get("/api/profiles/active").json()
    assert active["status"] == "broken"
    errors = [listed["error"], shown["error"], active["error"], active["profile"]["error"]]
    assert errors == [UNREAD_FOR_CLIENT] * 4

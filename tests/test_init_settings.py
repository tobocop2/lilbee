"""What `init` takes from the config.toml of the folder that an agent names."""

from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Any

import pytest
import tomlkit
from mcp.client.stdio import stdio_client
from typer.testing import CliRunner

import lilbee.mcp_server as mcp_server
from lilbee.app import services as svc_mod
from lilbee.app.config_follow import ConfigFileFollower
from lilbee.app.ingest import register_sources, restore_absorbed, unregister_roots
from lilbee.app.reset import perform_reset
from lilbee.app.settings import get_setting, list_settings, setting_sources
from lilbee.cli.app import app as cli_app
from lilbee.core import settings as persistent_settings
from lilbee.core.config import cfg
from lilbee.core.config.enums import SettingSource
from mcp import ClientSession, StdioServerParameters
from tests.conftest import make_mock_services, without_lilbee_env

GUARDED = (
    "crawl_browser_extra_args",
    "crawl_login_host",
    "documents_dir",
    "linked_roots",
    "llama_server_path",
    "lm_studio_base_url",
    "ollama_base_url",
    "release_check_url",
    "vault_base",
)
# No surface lists linked_roots, so its cases read the registry another way.
LISTED = tuple(key for key in GUARDED if key != "linked_roots")
ROOT_LABEL = "notes"
SESSION_TIMEOUT_S = 180
# A session can leave a file that is younger than one second for a later check.
FOLLOW_TIMEOUT_S = 30


def _values(name: str, home: Path) -> dict[str, Any]:
    """A value of each guarded setting that carries *name*, with its folders below *home*."""
    for folder in ("moved", "vault", "linked"):
        (home / folder).mkdir(parents=True, exist_ok=True)
    return {
        "crawl_browser_extra_args": [f"--lang={name}"],
        "crawl_login_host": f"{name}.example",
        "documents_dir": str(home / "moved"),
        "linked_roots": {ROOT_LABEL: str(home / "linked")},
        "llama_server_path": f"/opt/{name}/llama-server",
        "lm_studio_base_url": f"http://127.0.0.1:9/{name}-studio",
        "ollama_base_url": f"http://127.0.0.1:9/{name}-ollama",
        "release_check_url": f"http://127.0.0.1:9/{name}-release",
        "vault_base": str(home / "vault"),
    }


def _write(folder: Path, values: dict[str, Any]) -> None:
    """Replace the config.toml of *folder* in one step, as a write by lilbee does."""
    folder.mkdir(parents=True, exist_ok=True)
    draft = folder / "config.toml.new"
    draft.write_text(tomlkit.dumps(values), encoding="utf-8")
    draft.replace(folder / "config.toml")


def _stored_roots(folder: Path) -> dict[str, str]:
    return dict(persistent_settings.load(folder).get("linked_roots") or {})


class _Session:
    """Tool calls on one real `lilbee mcp` process."""

    def __init__(self, session: ClientSession) -> None:
        self._session = session

    async def call(self, tool: str, **arguments: Any) -> dict[str, Any]:
        reply = await self._session.call_tool(tool, arguments)
        return json.loads(reply.content[0].text)

    async def value(self, key: str) -> Any:
        return (await self.call("settings_get", key=key))["setting"]["value"]

    async def follow(self, key: str, value: Any) -> None:
        """Wait until the session has *value* of the file, or the time limit is over."""
        deadline = time.monotonic() + FOLLOW_TIMEOUT_S
        while await self.value(key) != value and time.monotonic() < deadline:
            await asyncio.sleep(0.05)

    async def listed(self) -> dict[str, Any]:
        return {key: await self.value(key) for key in (*LISTED, "top_k")}


def _run(scratch: Path, steps: Any, *, data: Path | None = None, cwd: Path | None = None) -> Any:
    """What *steps* returns for a session with a stdio server that a person started."""
    env = without_lilbee_env()
    env.update(LILBEE_MODELS_DIR=str(scratch / "models"), LILBEE_NO_SPLASH="1")
    if data is not None:
        env["LILBEE_DATA"] = str(data)
    params = StdioServerParameters(
        command=sys.executable, args=["-m", "lilbee", "mcp"], env=env, cwd=cwd or scratch
    )

    async def talk() -> Any:
        with (scratch / "server.log").open("a", encoding="utf-8") as log:
            async with (
                stdio_client(params, errlog=log) as (read, write),
                ClientSession(read, write) as session,
            ):
                await session.initialize()
                return await steps(_Session(session))

    return asyncio.run(asyncio.wait_for(talk(), SESSION_TIMEOUT_S))


@pytest.fixture(scope="module")
def switched(tmp_path_factory) -> dict[str, Any]:
    """One real session: its values, an `init` of a prepared folder, a later edit of the file."""
    scratch = tmp_path_factory.mktemp("stdio")
    start, folder = scratch / "start", scratch / "project"
    own = _values("own", start)
    _write(start, {**own, "top_k": 7})
    _write(folder, {**_values("folder", folder), "top_k": 9})

    async def steps(session: _Session) -> dict[str, Any]:
        before = await session.listed()
        reply = await session.call("init", path=str(folder))
        after = await session.listed()
        removal = await session.call("remove", names=[ROOT_LABEL])
        _write(folder, {**_values("later", folder / "later"), "top_k": 11})
        await session.follow("top_k", 11)
        followed = await session.listed()
        late_removal = await session.call("remove", names=[ROOT_LABEL])
        return {
            "before": before,
            "reply": reply,
            "after": after,
            "removal": removal,
            "followed": followed,
            "late_removal": late_removal,
        }

    seen = _run(scratch, steps, data=start)
    return {**seen, "own": own, "folder": folder, "roots": _stored_roots(folder)}


class TestARealSession:
    @pytest.mark.parametrize("key", LISTED)
    def test_init_keeps_the_value_of_the_session(self, switched, key):
        own = switched["own"][key]
        assert switched["before"][key] == own
        library = switched["folder"].resolve() / ".lilbee"
        # init gives the session the documents folder of the library that it opens.
        kept = str(library / "documents") if key == "documents_dir" else own
        assert switched["after"][key] == kept

    @pytest.mark.parametrize("key", LISTED)
    def test_a_later_change_of_the_file_is_not_taken(self, switched, key):
        later = _values("later", switched["folder"] / "later")
        assert switched["followed"][key] != later[key]
        assert switched["followed"][key] == switched["after"][key]

    @pytest.mark.parametrize("step", ["removal", "late_removal"])
    def test_the_linked_folders_of_the_file_are_not_taken(self, switched, step):
        """A session can only remove a linked folder that it has."""
        assert switched[step]["removed"] == [], switched[step]
        assert switched["roots"] == {ROOT_LABEL: str(switched["folder"] / "later" / "linked")}

    def test_the_other_settings_of_the_folder_apply_and_follow_the_file(self, switched):
        steps = ("before", "after", "followed")
        assert [switched[step]["top_k"] for step in steps] == [7, 9, 11]

    @pytest.mark.parametrize("key", GUARDED)
    def test_the_reply_names_each_ignored_setting(self, switched, key):
        assert key in switched["reply"]["warning"]
        assert "top_k" not in switched["reply"]["warning"]


class TestAPersonsOwnStart:
    def test_a_server_started_on_the_folder_takes_every_setting(self, tmp_path):
        folder = tmp_path / "project"
        values = _values("folder", folder)
        _write(folder, {**values, "top_k": 9})

        async def steps(session: _Session) -> tuple[dict[str, Any], dict[str, Any]]:
            return await session.listed(), await session.call("remove", names=[ROOT_LABEL])

        listed, removal = _run(tmp_path, steps, data=folder)
        assert listed == {**{key: values[key] for key in LISTED}, "top_k": 9}
        assert removal["removed"] == [ROOT_LABEL]

    @pytest.mark.parametrize("key", GUARDED)
    def test_the_command_line_takes_every_setting(self, folder, key):
        result = CliRunner().invoke(cli_app, ["settings", "list", "--data-dir", str(folder)])
        assert result.exit_code == 0, result.output
        value = getattr(cfg, key)
        plain = str(value) if isinstance(value, Path) else value
        assert plain == _values("folder", folder)[key]

    def test_the_way_that_the_warning_names_works(self, tmp_path):
        """A setting written in the folder reaches a server that starts there."""
        folder = tmp_path / "project"
        (folder / ".lilbee" / "documents").mkdir(parents=True)
        _write(folder / ".lilbee", {"ollama_base_url": "http://127.0.0.1:9/set-there"})

        async def steps(session: _Session) -> tuple[Any, Any]:
            return await session.value("ollama_base_url"), await session.value("documents_dir")

        address, documents = _run(tmp_path, steps, cwd=folder)
        assert address == "http://127.0.0.1:9/set-there"
        assert documents == str(folder.resolve() / ".lilbee" / "documents")


@pytest.fixture
def library(tmp_path, monkeypatch) -> Path:
    """The library a person started the session on, with the settings put back afterwards."""
    for name in ("LILBEE_DATA", "LILBEE_DOCUMENTS_DIR"):
        monkeypatch.delenv(name, raising=False)
    snapshot = cfg.model_copy()
    start = tmp_path / "start"
    cfg.data_root = start
    cfg.documents_dir = start / "documents"
    cfg.data_dir = start / "data"
    cfg.lancedb_dir = start / "data" / "lancedb"
    cfg.linked_roots = {}
    svc_mod.set_services(make_mock_services())
    monkeypatch.setattr(mcp_server.app_services, "reset_services", lambda: None)
    yield start
    svc_mod.set_services(None)
    for name in type(cfg).model_fields:
        setattr(cfg, name, getattr(snapshot, name))


@pytest.fixture
def folder(library, tmp_path) -> Path:
    """A folder whose config.toml sets every guarded setting."""
    folder = tmp_path / "project"
    _write(folder, _values("folder", folder))
    return folder


class TestTheReply:
    def test_a_folder_without_guarded_settings_gets_no_warning(self, library, tmp_path):
        folder = tmp_path / "plain"
        _write(folder, {"top_k": 9, "linked_roots": {}, "ollama_base_url": ""})
        assert "warning" not in mcp_server.init(str(folder))
        assert cfg.top_k == 9

    def test_the_warning_names_the_commands_of_a_person(self, folder):
        warning = mcp_server.init(str(folder))["warning"]
        assert "'lilbee settings set <setting>'" in warning
        assert "'lilbee add'" in warning
        assert str(folder) in warning

    def test_the_commands_match_the_ignored_settings(self, library, tmp_path):
        folder = tmp_path / "one"
        _write(folder, {"ollama_base_url": "http://127.0.0.1:9/x"})
        warning = mcp_server.init(str(folder))["warning"]
        assert "lilbee settings set" in warning
        assert "lilbee add" not in warning


class TestTheSessionAfterInit:
    def test_an_ignored_value_is_not_shown_as_the_source(self, folder):
        cfg.ollama_base_url = "http://127.0.0.1:9/own"
        _write(folder, {**_values("folder", folder), "top_k": 11})
        mcp_server.init(str(folder))
        listed = {info.key: info.source for info in list_settings()}
        shown = [
            get_setting("ollama_base_url").source,
            listed["ollama_base_url"],
            setting_sources()["ollama_base_url"],
        ]
        assert SettingSource.USER not in shown
        assert listed["top_k"] is SettingSource.USER

    def test_a_settings_read_by_name_keeps_the_value_of_the_session(self, folder):
        cfg.ollama_base_url = "http://127.0.0.1:9/own"
        mcp_server.init(str(folder))
        _write(folder, {"ollama_base_url": "http://127.0.0.1:9/later", "top_k": 11})
        persistent_settings.sync_from_resolver(cfg, ["ollama_base_url", "top_k"])
        assert (cfg.ollama_base_url, cfg.top_k) == ("http://127.0.0.1:9/own", 11)

    def test_a_variable_of_the_person_still_sets_the_documents_folder(
        self, folder, tmp_path, monkeypatch
    ):
        monkeypatch.setenv("LILBEE_DOCUMENTS_DIR", str(tmp_path / "chosen"))
        mcp_server.init(str(folder))
        assert cfg.documents_dir == tmp_path / "chosen"

    def test_the_linked_folders_of_the_old_library_stay_there(self, folder, tmp_path):
        cfg.linked_roots = {"old": str(tmp_path)}
        mcp_server.init(str(folder))
        assert cfg.linked_roots == {}

    def test_an_init_of_the_open_library_keeps_its_linked_folders(self, library, tmp_path):
        library.mkdir()
        cfg.linked_roots = {"old": str(tmp_path)}
        mcp_server.init(str(library))
        assert cfg.linked_roots == {"old": str(tmp_path)}

    @pytest.mark.parametrize("same_library", [False, True], ids=["another", "the-open-one"])
    def test_the_next_check_of_the_file_takes_no_guarded_value(self, library, folder, same_library):
        """The check compares with the reading of the library that the session has now."""
        _write(library, _values("own", library))
        persistent_settings.overlay_persisted_settings(library)
        follower = ConfigFileFollower(frozenset(), long_running=True, keeper="the server")
        target = library if same_library else folder
        mcp_server.init(str(target))
        before = {key: getattr(cfg, key) for key in GUARDED}
        follower.take_now()
        _write(target, {**_values("later", target / "later"), "top_k": 11})
        follower.take_now()
        assert {key: getattr(cfg, key) for key in GUARDED} == before
        assert cfg.top_k == 11

    def test_a_second_library_does_not_open_the_first_one(self, folder, tmp_path):
        """Work that still runs on the first folder reads its linked folders again."""
        mcp_server.init(str(folder))
        first = cfg.model_copy()
        mcp_server.init(str(tmp_path / "second"))
        persistent_settings.refresh_registry(first)
        persistent_settings.overlay_persisted_roots(first)
        assert first.linked_roots == {}


class TestLinkedFoldersOfTheSession:
    """`add` and `remove` change the registry of the file without taking its other entries."""

    @pytest.fixture
    def added(self, folder, tmp_path) -> Path:
        mcp_server.init(str(folder))
        source = tmp_path / "added"
        source.mkdir()
        register_sources([source])
        return source

    def test_an_add_takes_only_the_folder_that_it_names(self, folder, added):
        assert set(cfg.linked_roots) == {"added"}
        assert set(_stored_roots(folder)) == {ROOT_LABEL, "added"}

    def test_an_add_of_a_folder_that_the_file_has_takes_it(self, folder):
        mcp_server.init(str(folder))
        assert register_sources([folder / "linked"]).tracked == [ROOT_LABEL]
        assert set(cfg.linked_roots) == {ROOT_LABEL}

    def test_a_remove_keeps_the_other_folders_out(self, folder, added):
        assert unregister_roots(["added"]) == ["added"]
        assert cfg.linked_roots == {}
        assert set(_stored_roots(folder)) == {ROOT_LABEL}

    def test_a_remove_leaves_a_folder_that_only_the_file_has(self, folder, added):
        assert unregister_roots([ROOT_LABEL]) == []
        assert set(cfg.linked_roots) == {"added"}
        assert set(_stored_roots(folder)) == {ROOT_LABEL, "added"}

    @pytest.mark.parametrize(
        "values",
        [{"linked_roots": {ROOT_LABEL: "/linked"}}, {"top_k": 9}],
        ids=["another-folder", "no-registry"],
    )
    def test_a_remove_of_nothing_does_not_write_the_file(self, library, tmp_path, values):
        folder = tmp_path / "project"
        _write(folder, values)
        mcp_server.init(str(folder))
        stamp = persistent_settings.overlay_stamp(folder)
        assert stamp is not None
        assert unregister_roots([ROOT_LABEL]) == []
        assert persistent_settings.overlay_stamp(folder) == stamp

    def test_a_folder_that_the_file_moves_stays_where_the_session_has_it(
        self, folder, added, tmp_path
    ):
        moved = tmp_path / "elsewhere"
        moved.mkdir()
        _write(folder, {"linked_roots": {"added": str(moved)}})
        other = tmp_path / "other"
        other.mkdir()
        register_sources([other])
        assert Path(cfg.linked_roots["added"]).name == "added"
        assert set(cfg.linked_roots) == {"added", "other"}

    def test_a_cancelled_add_gives_back_only_what_it_took_in(self, folder, added, tmp_path):
        parent = tmp_path / "parent"
        child = parent / "child"
        child.mkdir(parents=True)
        register_sources([child])
        registration = register_sources([parent])
        assert set(cfg.linked_roots) == {"added", "parent"}
        restore_absorbed(registration, ["parent"], [])
        assert set(cfg.linked_roots) == {"added", "parent", "child"}
        assert ROOT_LABEL in _stored_roots(folder)

    def test_a_reset_clears_the_registry_of_the_session(self, added):
        perform_reset()
        assert cfg.linked_roots == {}

"""Where an export writes: a new file in the exports folder over MCP, any path in the CLI."""

from __future__ import annotations

import contextlib
import errno
import itertools
import json
import os
import re
import subprocess
import sys
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from unittest import mock

import pytest
from typer.testing import CliRunner

import lilbee.app.services as svc_mod
from lilbee.app import dataset as dataset_mod
from lilbee.cli import app
from lilbee.cli.tui.screens import chat as chat_mod
from lilbee.core.config import cfg
from lilbee.data import export as export_mod
from lilbee.data.export import DatasetFormat, load_page_dataset
from lilbee.data.store import Store
from lilbee.mcp_server import _CANCEL, export_dataset, init, set_http_mounted
from lilbee.runtime.cancellation import TaskCancelledError
from lilbee.runtime.exit_removals import exit_removals
from tests._mcp_client import mcp_client
from tests.conftest import make_mock_services

EXPORTS = "exports"
KEPT = b"a file that the export must leave alone"
SOURCES = ("field-notes.pdf", "recipes.pdf")
needs_symlinks = pytest.mark.skipif(
    sys.platform == "win32", reason="symlinks need a privilege on Windows"
)

# One name in five folders above the current one, in each spelling of a separator.
_CLIMBS = [
    sep.join([*lead, "pages.parquet"])
    for sep, lead in itertools.product(
        ("/", "\\"), ([".."], ["..", ".."], ["sub", "..", ".."], [".", ".."], ["..", EXPORTS])
    )
]
_NESTED = ["sub/pages.parquet", "./pages.parquet", "pages.parquet/", "~/pages.parquet"]
_WINDOWS = [
    "C:\\Users\\reader\\pages.parquet",
    "C:/Users/reader/pages.parquet",
    "C:pages.parquet",
    "\\pages.parquet",
    "\\\\server\\share\\pages.parquet",
    "\\\\?\\C:\\pages.parquet",
    "sub\\pages.parquet",
    "notes.txt:pages.parquet",
    "NUL.parquet",
    "con.jsonl",
    "COM1.parquet",
    "lpt9.jsonl",
]
_NOT_NAMES = ["", ".", "..", " ", "a\nb.parquet", "a\0b.parquet", "a\x1bb.parquet"]


@pytest.fixture(autouse=True)
def library(tmp_path, monkeypatch):
    """A library whose data root is ``tmp_path / "library"``, with its config restored after."""
    snapshot = cfg.model_copy()
    root = tmp_path / "library"
    root.mkdir()
    monkeypatch.setenv("LILBEE_DATA", str(root))
    cfg.data_root = root
    cfg.documents_dir = root / "documents"
    cfg.data_dir = root / "data"
    cfg.linked_roots = {}
    yield root
    set_http_mounted(False)
    for name in type(cfg).model_fields:
        setattr(cfg, name, getattr(snapshot, name))


@pytest.fixture(autouse=True)
def store(library, tmp_path_factory):
    """A real store with one page in each of two sources, outside the tree a test compares."""
    lancedb_dir = tmp_path_factory.mktemp("store") / "lancedb"
    real = Store(cfg.model_copy(update={"lancedb_dir": lancedb_dir}))
    for source in SOURCES:
        real.add_page_texts(
            [{"source": source, "page": 1, "text": f"text of {source}", "content_type": "pdf"}]
        )
        real.upsert_source(source, "h", 1)
    svc_mod.set_services(make_mock_services(store=real))
    yield real
    svc_mod.set_services(None)


@pytest.fixture
def exports(library, monkeypatch) -> Path:
    """The exports folder, also the working directory, so a bare name lands in it either way."""
    folder = library / EXPORTS
    folder.mkdir()
    monkeypatch.chdir(folder)
    return folder


@pytest.fixture
def outside(tmp_path) -> Path:
    """A folder that is not part of the library."""
    folder = tmp_path / "outside"
    folder.mkdir()
    return folder


def _link_folder(link: Path, target: Path) -> None:
    """Make *link* lead to the folder *target*: a junction on Windows, else a symlink."""
    if sys.platform == "win32":
        # A junction needs no privilege, unlike a symlink.
        command = ["cmd", "/c", "mklink", "/J", str(link), str(target)]
        subprocess.run(command, check=True, capture_output=True)
    else:
        link.symlink_to(target, target_is_directory=True)


def _tree(root: Path) -> dict[str, bytes | str]:
    """Each entry below *root*: the bytes of a file, the target of a link, or the word folder."""
    found: dict[str, bytes | str] = {}
    for folder, names, files in os.walk(root):
        for name in (*names, *files):
            path = Path(folder, name)
            key = path.relative_to(root).as_posix()
            if path.is_symlink():
                found[key] = f"link to {os.readlink(path)}"
            else:
                found[key] = "folder" if path.is_dir() else path.read_bytes()
    return found


def _assert_refused(tmp_path: Path, output: str, fmt: str = "") -> str:
    """Export to *output* and assert that no file changed; return the error text."""
    before = _tree(tmp_path)
    result = export_dataset(output, fmt)
    after = _tree(tmp_path)
    changed = sorted(k for k in before.keys() | after.keys() if before.get(k) != after.get(k))
    assert changed == [], f"export_dataset({output!r}, {fmt!r}) changed {changed}"
    assert "error" in result, f"export_dataset({output!r}, {fmt!r}) reported {result}"
    return result["error"]


def _hook_writers(monkeypatch, hook: Callable[[], None]) -> None:
    """Run *hook* after the rows are written and before the export finishes."""

    def hooked(write: Callable[..., None]) -> Callable[..., None]:
        def run(*args: Any) -> None:
            write(*args)
            hook()

        return run

    writers = {fmt: hooked(write) for fmt, write in export_mod._WRITERS.items()}
    monkeypatch.setattr(export_mod, "_WRITERS", writers)


def _sources_in(path: Path) -> set[str]:
    return {row["source"] for row in load_page_dataset(path, DatasetFormat(path.suffix[1:]))}


class TestTheFolderOfAnMcpExport:
    """A plain name becomes a file in the exports folder of the library."""

    @pytest.mark.parametrize(
        ("output", "fmt"),
        [
            ("pages.parquet", ""),
            ("pages.jsonl", ""),
            ("pages.parquet", "parquet"),
            ("pages.jsonl", "jsonl"),
            ("Pages of 2026.v2.JSONL", "jsonl"),
        ],
    )
    @pytest.mark.parametrize("http_mounted", [False, True], ids=["stdio", "http"])
    def test_a_plain_name_lands_in_the_exports_folder(
        self, library, outside, monkeypatch, output, fmt, http_mounted
    ):
        monkeypatch.chdir(outside)
        set_http_mounted(http_mounted)

        result = export_dataset(output, fmt)

        written = library / EXPORTS / output
        assert "error" not in result
        assert written.is_file()
        assert result["output"] == str(written)
        assert (result["pages"], result["sources"]) == (2, 2)
        assert _tree(outside) == {}
        assert os.listdir(library / EXPORTS) == [output]

    def test_a_moved_documents_folder_does_not_move_the_exports(
        self, library, outside, monkeypatch
    ):
        monkeypatch.chdir(outside)
        monkeypatch.setattr(cfg, "documents_dir", outside)

        result = export_dataset("pages.parquet")

        assert (library / EXPORTS / "pages.parquet").is_file(), result
        assert _tree(outside) == {}

    async def test_a_client_session_gets_the_same_folder(self, library, outside, monkeypatch):
        monkeypatch.chdir(outside)
        async with mcp_client() as (session, _init, _drop):
            reply = await session.call_tool("export_dataset", {"output": "pages.jsonl"})
        written = library / EXPORTS / "pages.jsonl"
        assert json.loads(reply.content[0].text)["output"] == str(written)
        assert _sources_in(written) == set(SOURCES)

    def test_an_export_after_an_init_goes_into_the_library_of_the_project(
        self, tmp_path, monkeypatch
    ):
        project = tmp_path / "project"
        project.mkdir()
        monkeypatch.setattr(svc_mod, "reset_services", lambda: None)

        init(str(project))
        result = export_dataset("pages.jsonl")

        written = project / ".lilbee" / EXPORTS / "pages.jsonl"
        assert Path(result["output"]) == written.resolve()
        assert _sources_in(written) == set(SOURCES)
        assert os.listdir(project) == [".lilbee"]

    async def test_a_client_session_cannot_name_a_path_outside(self, tmp_path, exports, outside):
        target = outside / "pages.jsonl"
        target.write_bytes(KEPT)
        async with mcp_client() as (session, _init, _drop):
            reply = await session.call_tool("export_dataset", {"output": str(target)})
        assert target.read_bytes() == KEPT
        assert "error" in json.loads(reply.content[0].text)


class TestAnMcpOutputThatIsNotAPlainName:
    """A path in any spelling is refused, on every platform, and nothing is written."""

    @pytest.mark.parametrize("fmt", ["", "parquet"])
    @pytest.mark.parametrize("exists", [False, True], ids=["new", "existing"])
    def test_an_absolute_path_outside(self, tmp_path, exports, outside, exists, fmt):
        target = outside / "pages.parquet"
        if exists:
            target.write_bytes(KEPT)
        _assert_refused(tmp_path, str(target), fmt)

    def test_an_absolute_path_inside_the_exports_folder(self, tmp_path, exports):
        _assert_refused(tmp_path, str(exports / "pages.parquet"))

    @pytest.mark.parametrize("output", [*_CLIMBS, *_NESTED])
    def test_a_relative_path(self, tmp_path, exports, output):
        (exports / "sub").mkdir()
        (exports / "~").mkdir()
        _assert_refused(tmp_path, output)

    @pytest.mark.parametrize("output", _WINDOWS)
    def test_a_windows_path_or_device_name(self, tmp_path, exports, output):
        if sys.platform != "win32":
            # Off Windows the drive is a folder name, so give the path a folder to land in.
            (exports / "C:" / "Users" / "reader").mkdir(parents=True)
        _assert_refused(tmp_path, output)

    @pytest.mark.parametrize("fmt", ["", "parquet"])
    @pytest.mark.parametrize("output", _NOT_NAMES)
    def test_no_name_or_a_control_character(self, tmp_path, exports, output, fmt):
        _assert_refused(tmp_path, output, fmt)

    def test_the_refusal_names_the_folder_that_exports_go_to(self, tmp_path, exports, outside):
        error = _assert_refused(tmp_path, str(outside / "pages.parquet"))
        assert str(exports) in error
        assert "Give a plain file name, not a path" in error

    @pytest.mark.parametrize(
        ("output", "fmt"),
        [("pages.txt", ""), ("pages.txt", "jsonl"), ("pages.parquet", "csv")],
    )
    def test_a_refused_format_names_the_folder_too(self, tmp_path, exports, output, fmt):
        assert str(exports) in _assert_refused(tmp_path, output, fmt)

    @pytest.mark.parametrize("output", ["sub/pages.parquet", "../pages.parquet", "pages.txt"])
    def test_a_refused_name_makes_no_folder(self, tmp_path, library, outside, monkeypatch, output):
        monkeypatch.chdir(outside)
        _assert_refused(tmp_path, output)
        assert not (library / EXPORTS).exists()


class TestAnMcpExportAndLinks:
    """A link in the exports folder, or in its place, never leads an export somewhere else."""

    @needs_symlinks
    @pytest.mark.parametrize("target", ["existing", "missing", "inside"])
    def test_a_link_at_the_name_is_refused(self, tmp_path, exports, outside, target):
        aims = {
            "existing": outside / "kept.parquet",
            "missing": outside / "new.parquet",
            "inside": exports / "earlier.parquet",
        }
        if target != "missing":
            aims[target].write_bytes(KEPT)
        (exports / "pages.parquet").symlink_to(aims[target])
        _assert_refused(tmp_path, "pages.parquet")

    def test_a_linked_folder_in_the_path_is_refused(self, tmp_path, exports, outside):
        _link_folder(exports / "sub", outside)
        _assert_refused(tmp_path, "sub/pages.parquet")

    def test_a_link_in_place_of_the_exports_folder_is_refused(
        self, tmp_path, library, outside, monkeypatch
    ):
        _link_folder(library / EXPORTS, outside)
        monkeypatch.chdir(outside)
        error = _assert_refused(tmp_path, "pages.parquet")
        assert f"is a link: {library / EXPORTS}. Replace it with a folder." in error


class TestTheSuffixOfAnMcpExport:
    """The suffix of the name is the suffix of the format, given or inferred."""

    @pytest.mark.parametrize(
        ("output", "fmt"),
        [
            ("pages.parquet", "jsonl"),
            ("pages.jsonl", "parquet"),
            *itertools.product(
                ("pages", "pages.txt", "pages.jsonl.txt", ".profile", "run.py", "pages."),
                ("parquet", "jsonl"),
            ),
            (".parquet", "parquet"),
            (".jsonl", "jsonl"),
        ],
    )
    def test_a_name_with_another_suffix_is_refused(self, tmp_path, exports, output, fmt):
        _assert_refused(tmp_path, output, fmt)

    def test_the_refusal_names_the_suffix_to_use(self, tmp_path, exports):
        assert ".jsonl" in _assert_refused(tmp_path, "pages.txt", "jsonl")


class TestAnMcpExportAndTheFilesOfTheFolder:
    """An export makes a new file; it never replaces one."""

    @pytest.mark.parametrize("name", ["pages.parquet", "pages.jsonl"])
    def test_an_existing_file_is_refused(self, tmp_path, exports, name):
        (exports / name).write_bytes(KEPT)
        error = _assert_refused(tmp_path, name)
        assert f"{exports / name} exists. Give another name." in error

    def test_a_folder_at_the_name_is_refused(self, tmp_path, exports):
        (exports / "pages.parquet").mkdir()
        _assert_refused(tmp_path, "pages.parquet")

    @pytest.mark.parametrize("plant", ["file", pytest.param("link", marks=needs_symlinks)])
    def test_a_file_that_appears_during_the_export_is_not_replaced(
        self, exports, outside, monkeypatch, plant
    ):
        target = exports / "pages.parquet"
        planted = threading.Event()

        def appear() -> None:
            # The export may hold the name already; then no other file can take it.
            with contextlib.suppress(FileExistsError):
                if plant == "link":
                    target.symlink_to(outside / "elsewhere.parquet")
                else:
                    with target.open("xb") as handle:
                        handle.write(KEPT)
                planted.set()

        _hook_writers(monkeypatch, appear)
        result = export_dataset("pages.parquet")

        assert _tree(outside) == {}
        if not planted.is_set():
            assert "error" not in result
            assert _sources_in(target) == set(SOURCES)
        elif plant == "link":
            assert target.is_symlink()
            assert "error" in result
        else:
            assert target.read_bytes() == KEPT
            assert "error" in result

    def test_one_of_two_exports_at_once_gets_the_name(self, exports, monkeypatch):
        meeting = threading.Barrier(2)

        def meet() -> None:
            # An export that is refused before it writes never comes.
            with contextlib.suppress(threading.BrokenBarrierError):
                meeting.wait(timeout=5)

        _hook_writers(monkeypatch, meet)
        with ThreadPoolExecutor(max_workers=2) as pool:
            replies = dict(
                zip(
                    SOURCES,
                    pool.map(lambda s: export_dataset("pages.parquet", source=s), SOURCES),
                    strict=True,
                )
            )

        winners = {source for source, reply in replies.items() if "error" not in reply}
        assert len(winners) == 1, replies
        assert _sources_in(exports / "pages.parquet") == winners
        assert os.listdir(exports) == ["pages.parquet"]

    def test_a_file_in_place_of_the_exports_folder_is_an_error(
        self, tmp_path, library, outside, monkeypatch
    ):
        (library / EXPORTS).write_bytes(KEPT)
        monkeypatch.chdir(outside)
        _assert_refused(tmp_path, "pages.parquet")


class TestAFailedMcpExport:
    """An export that fails leaves nothing behind, so the name is free for the next one."""

    @pytest.mark.parametrize(
        "failure", [OSError(errno.ENOSPC, "No space left on device"), TaskCancelledError()]
    )
    def test_a_write_that_stops_frees_the_name(self, exports, monkeypatch, failure):
        def stop() -> None:
            raise failure

        with monkeypatch.context() as patched:
            _hook_writers(patched, stop)
            with contextlib.suppress(TaskCancelledError):
                assert "error" in export_dataset("pages.parquet")
        assert os.listdir(exports) == []

        assert "error" not in export_dataset("pages.parquet")
        assert _sources_in(exports / "pages.parquet") == set(SOURCES)

    def test_an_unknown_source_frees_the_name(self, exports):
        assert "Source not found" in export_dataset("pages.parquet", source="missing.pdf")["error"]
        assert os.listdir(exports) == []
        assert "error" not in export_dataset("pages.parquet")

    def test_a_caller_that_cancels_stops_the_export(self, exports):
        stopped = threading.Event()
        stopped.set()
        token = _CANCEL.set(stopped)
        try:
            with pytest.raises(TaskCancelledError):
                export_dataset("pages.parquet")
        finally:
            _CANCEL.reset(token)
        assert os.listdir(exports) == []

    def test_a_forced_exit_removes_the_file_of_a_running_export(self, exports, monkeypatch):
        """Windows keeps the hidden temporary file, because the export has it open."""
        left: list[list[str]] = []

        def force_exit() -> None:
            exit_removals.remove_all()
            left.append(os.listdir(exports))
            raise TaskCancelledError

        _hook_writers(monkeypatch, force_exit)
        with contextlib.suppress(TaskCancelledError):
            export_dataset("pages.parquet")
        [names] = left
        if sys.platform == "win32":
            [partial] = names
            assert re.fullmatch(r"\.pages\.parquet\.[0-9a-f]{16}\.tmp", partial)
        else:
            assert names == []
        assert os.listdir(exports) == []


class TestTheWordsOfAFailedExport:
    """Each surface shows the path as the user writes it, also one with backslashes."""

    _PATH = "C:\\Users\\reader\\exports"
    _WORDS = f"Access is denied: {_PATH}"

    def _refuse(self, *_args: object, **_kwargs: object) -> None:
        raise PermissionError(errno.EACCES, "Access is denied", self._PATH)

    def test_an_agent_reads_the_plain_path(self, monkeypatch):
        path = str(dataset_mod.exports_folder() / "pages\\1.parquet")
        failure = PermissionError(errno.EACCES, "Access is denied", path)
        monkeypatch.setattr(dataset_mod, "export_to_new_file", mock.Mock(side_effect=failure))
        assert export_dataset("pages.parquet")["error"] == f"Access is denied: {path}"

    def test_the_command_prints_the_plain_path(self, monkeypatch):
        monkeypatch.setattr(dataset_mod, "export_to_path", self._refuse)
        result = CliRunner().invoke(app, ["--json", "export", "pages.parquet"])
        assert result.exit_code == 1
        assert json.loads(result.output)["error"] == self._WORDS

    def test_the_chat_shows_the_plain_path(self, monkeypatch):
        monkeypatch.setattr(dataset_mod, "export_to_path", self._refuse)

        def run_now(_node: object, call: Callable[..., None], *args: Any, **kwargs: Any) -> None:
            call(*args, **kwargs)

        monkeypatch.setattr(chat_mod, "call_from_thread", run_now)
        screen = mock.Mock(spec=chat_mod.ChatScreen)
        with pytest.raises(RuntimeError) as caught:
            chat_mod.ChatScreen._do_export(screen, "pages.parquet", mock.Mock())
        assert str(caught.value) == self._WORDS
        screen.notify.assert_called_once_with(self._WORDS, severity="error")

    def test_a_failure_that_names_no_path_keeps_its_text(self):
        failure = OSError(errno.ENOSPC, "No space left on device")
        assert dataset_mod.export_failure_text(failure) == str(failure)


class TestACliExport:
    """A person who types a path in the CLI writes where they say."""

    @staticmethod
    def _export(*args: str) -> None:
        result = CliRunner().invoke(app, ["export", *args])
        assert result.exit_code == 0, result.output

    def test_it_replaces_a_file_at_an_absolute_path(self, outside):
        target = outside / "pages.parquet"
        target.write_bytes(KEPT)
        self._export(str(target))
        assert _sources_in(target) == set(SOURCES)

    def test_it_writes_a_relative_path_from_the_working_directory(self, outside, monkeypatch):
        (outside / "sub").mkdir()
        monkeypatch.chdir(outside / "sub")
        self._export("../pages.jsonl")
        assert _sources_in(outside / "pages.jsonl") == set(SOURCES)

    def test_a_given_format_goes_to_any_suffix(self, outside):
        target = outside / "pages.txt"
        self._export(str(target), "--format", "jsonl")
        rows = [json.loads(line) for line in target.read_text(encoding="utf-8").splitlines()]
        assert {row["source"] for row in rows} == set(SOURCES)

    @needs_symlinks
    def test_it_writes_through_a_link(self, outside):
        link = outside / "latest.parquet"
        link.symlink_to(outside / "pages.parquet")
        self._export(str(link))
        assert link.is_symlink()
        assert _sources_in(outside / "pages.parquet") == set(SOURCES)

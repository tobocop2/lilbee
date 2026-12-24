"""The member rules of an engine pack archive, in both of its formats."""

from __future__ import annotations

import os
import sys
import tarfile
from pathlib import Path

import pytest

from lilbee.providers.fleet import engine_archive
from lilbee.providers.fleet.engine_store import (
    LOCK_DIR,
    EngineStore,
    PinLock,
    UnsafeArchiveError,
)
from tests._archives import Form, Kind, Member, make_pack, pack_json, program, write_archive

BOTH = [Form.TAR, Form.ZIP]


def _pin(sha: str) -> PinLock:
    return PinLock("fx", "1", "cpu", {}, ("MIT",), sha, "server")


def _refused(tmp_path: Path, form: Form, extra: Member, match: str) -> None:
    """A good pack plus *extra* is refused with *match* and leaves nothing behind."""
    path = tmp_path / f"fx.{form.value}"
    sha = make_pack(path, extra=[extra], form=form)
    store = EngineStore(tmp_path / "engines")
    with pytest.raises(UnsafeArchiveError, match=match):
        store.install_from_archive(_pin(sha), path)
    assert store.installed() == []
    assert [p.name for p in store.root.glob("*") if p.name != LOCK_DIR] == []


@pytest.mark.parametrize("form", BOTH)
@pytest.mark.parametrize("mode", [0o644, 0o755], ids=oct)
def test_a_symbolic_link_member_is_refused(tmp_path: Path, form: Form, mode: int) -> None:
    link = Member("bin/link", mode=mode, kind=Kind.SYMLINK, link="server")
    _refused(tmp_path, form, link, r"holds 'bin/link', which is not a regular file")


def test_a_hard_link_member_is_refused(tmp_path: Path) -> None:
    # A zip has no way to state a hard link.
    link = Member("bin/link", kind=Kind.HARDLINK, link="bin/server")
    _refused(tmp_path, Form.TAR, link, r"holds 'bin/link', which is not a regular file")


@pytest.mark.parametrize("form", BOTH)
def test_a_device_member_is_refused(tmp_path: Path, form: Form) -> None:
    device = Member("bin/device", kind=Kind.DEVICE)
    _refused(tmp_path, form, device, r"holds 'bin/device', which is not a regular file")


@pytest.mark.parametrize("form", BOTH)
def test_a_directory_member_is_refused(tmp_path: Path, form: Form) -> None:
    folder = Member("lib", mode=0o755, kind=Kind.DIRECTORY)
    _refused(tmp_path, form, folder, r"holds 'lib', which is not a regular file")


@pytest.mark.parametrize("form", BOTH)
@pytest.mark.parametrize(
    "name",
    ["/abs/file", "C:/file", "C:file", "../file", "lib/../../file", "lib\\file", "./file", "a//b",
     "."],
    ids=["absolute", "drive", "drive-relative", "dotdot", "inner-dotdot", "backslash", "dot",
         "double-slash", "dot-only"],
)  # fmt: skip
def test_a_member_name_that_is_no_plain_relative_path_is_refused(
    tmp_path: Path, form: Form, name: str
) -> None:
    _refused(tmp_path, form, Member(name, "x"), "points outside the engine directory")


def test_a_zip_member_name_with_a_nul_is_refused(tmp_path: Path) -> None:
    # A tar header ends a name at its first NUL, so only a zip can store one.
    _refused(tmp_path, Form.ZIP, Member("lib/a\0b", "x"), "points outside the engine directory")


@pytest.mark.parametrize("form", BOTH)
def test_a_repeated_member_name_is_refused(tmp_path: Path, form: Form) -> None:
    text = (
        r"repeats entry names: 'bin/server' \(2 entries\)\. "
        r"lilbee cannot tell which copy to install\.$"
    )
    _refused(tmp_path, form, program("bin/server"), text)


@pytest.mark.parametrize("form", BOTH)
@pytest.mark.parametrize("mode", [0o777, 0o600, 0o664, 0o4755], ids=oct)
def test_a_mode_other_than_755_or_644_is_refused(tmp_path: Path, form: Form, mode: int) -> None:
    member = Member("lib/file", "x", mode)
    _refused(tmp_path, form, member, rf"holds 'lib/file' with the mode {mode:o}, which is not")


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX execute bits")
@pytest.mark.parametrize("form", BOTH)
def test_an_install_makes_only_the_programs_executable(tmp_path: Path, form: Form) -> None:
    path = tmp_path / f"fx.{form.value}"
    sha = make_pack(path, extra=[program("bin/helper"), Member("lib/data", "x")], form=form)
    build = EngineStore(tmp_path / "engines").install_from_archive(_pin(sha), path)
    assert os.access(build / "bin" / "server", os.X_OK)
    assert os.access(build / "bin" / "helper", os.X_OK)
    assert not os.access(build / "lib" / "data", os.X_OK)
    assert not os.access(build / "pack.json", os.X_OK)


@pytest.mark.parametrize("form", BOTH)
def test_the_members_of_an_archive_state_their_name_kind_mode_and_bytes(
    tmp_path: Path, form: Form
) -> None:
    path = tmp_path / f"fx.{form.value}"
    write_archive(
        path, [program("bin/server", "run"), Member("d", kind=Kind.DIRECTORY), pack_json()], form
    )
    server, folder, _ = [
        (m.name, m.regular, m.mode, m.read() if m.regular else b"")
        for m in engine_archive.members(path)
    ]
    assert server == ("bin/server", True, 0o755, b"run")
    assert folder == ("d", False, 0o644, b"")


def test_a_tar_member_with_no_content_reads_as_empty(tmp_path: Path) -> None:
    path = tmp_path / "fx.tar.gz"
    write_archive(path, [Member("d", kind=Kind.DIRECTORY)])
    assert [m.read() for m in engine_archive.members(path)] == [b""]


@pytest.mark.parametrize("content", [b"not an archive", b"\x1f\x8bnot gzip"], ids=["zip", "gzip"])
def test_a_file_that_is_no_archive_raises_a_listed_error(tmp_path: Path, content: bytes) -> None:
    path = tmp_path / "fx.bin"
    path.write_bytes(content)
    with pytest.raises(engine_archive.UNREADABLE_ARCHIVE):
        list(engine_archive.members(path))


@pytest.mark.skipif(not hasattr(tarfile, "data_filter"), reason="no extraction filter")
def test_an_unpack_does_not_write_outside_its_folder(tmp_path: Path) -> None:
    path = tmp_path / "fx.tar.gz"
    write_archive(path, [Member("../outside", "x")])
    with pytest.raises(tarfile.TarError):
        engine_archive.unpack(path, tmp_path / "out")
    assert not (tmp_path / "outside").exists()


@pytest.mark.skipif(sys.version_info >= (3, 14), reason="3.14 has the filter by default")
def test_a_python_without_the_extraction_filter_still_unpacks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "fx.tar.gz"
    make_pack(path)
    monkeypatch.delattr(tarfile, "data_filter", raising=False)
    monkeypatch.setattr(
        tarfile.TarFile, "extraction_filter", staticmethod(lambda member, _: member), raising=False
    )
    engine_archive.unpack(path, tmp_path / "out")
    assert (tmp_path / "out" / "bin" / "server").is_file()


def test_a_plain_tar_that_starts_with_the_gzip_bytes_is_unreadable(tmp_path: Path) -> None:
    # The first header of a tar is the name of its first member.
    path = tmp_path / "fx.tar.gz"
    with tarfile.open(path, "w", format=tarfile.GNU_FORMAT) as tar:
        tar.addfile(tarfile.TarInfo("\x1f\udc8b"))
    assert path.read_bytes().startswith(b"\x1f\x8b")
    with pytest.raises(engine_archive.UNREADABLE_ARCHIVE):
        list(engine_archive.members(path))

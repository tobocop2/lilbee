"""The floor check fails a pack whose files import a glibc or libstdc++ symbol above the wheel tag.

``objdump`` is a stand-in that answers ``-T`` and ``-h`` for each file name from a recorded
answer, so most tests need no ELF files. One test runs the real objdump.
"""

from __future__ import annotations

import dataclasses
import os
import pathlib
import shutil
import stat
import subprocess
import sys

import pytest

pytestmark = pytest.mark.skipif(
    sys.platform == "win32", reason="the script under test is POSIX shell, Linux-only in CI"
)

_SCRIPT = pathlib.Path(__file__).resolve().parents[1] / "tools/wheel-build/check_glibc_floor.sh"
_TOOLS = ("bash", "env", "basename", "cat", "find", "grep", "sed", "sort", "tail")
_ELF = b"\x7fELF" + bytes(12)
_TEXT = b"plain text\n"
_NOT_ROOT = pytest.mark.skipif(
    sys.platform != "win32" and os.geteuid() == 0, reason="root reads files without permission"
)


@dataclasses.dataclass(frozen=True)
class _File:
    """One file of the pack and what the stand-in objdump answers for it."""

    imports: str = ""
    status: int = 0
    sections: str | None = ""
    content: bytes = _ELF


def _undefined(*versions: str) -> str:
    """The objdump -T lines of a file that imports one symbol per version tag."""
    return "".join(
        f"0000000000000000      DF *UND*  0000000000000000  {tag}  sym{i}\n"
        for i, tag in enumerate(versions)
    )


def _section_table(*names: str) -> str:
    """The objdump -h lines for the named sections."""
    return "".join(
        f"  {i} {name}  00000010  0000000000000000  0000000000000000  00000040  2**3\n"
        for i, name in enumerate(names)
    )


def _refuses(
    status: int = 1,
    message: str = "file format not recognized",
    sections: str | None = None,
    **kwargs,
) -> _File:
    """A file for which the stand-in objdump -T exits with a status and a message.

    Like the real objdump, the stand-in refuses -h too unless the test gives a section table.
    """
    return _File(status=status, imports=message, sections=sections, **kwargs)


def _stand_in(files: dict[str, _File]) -> str:
    """The stand-in objdump: -T and -h answer for each file name from its record."""
    cases = []
    for name, spec in files.items():
        base = pathlib.PurePosixPath(name).name
        if spec.status:
            answer = f"echo '{spec.imports}' >&2; exit {spec.status}"
        else:
            answer = f"cat <<'DUMP'\n{spec.imports}DUMP"
        cases.append(f"  -T:{base}) {answer} ;;")
        if spec.sections is None:
            cases.append(f"  -h:{base}) echo 'objdump: file truncated' >&2; exit 1 ;;")
        else:
            cases.append(f"  -h:{base}) cat <<'DUMP'\n{spec.sections}DUMP\n  ;;")
    header = '#!/usr/bin/env bash\ncase "$1:$(basename "${!#}")" in\n'
    return header + "\n".join(cases) + "\n  *) ;;\nesac\n"


def _run(
    tmp_path: pathlib.Path,
    files: dict[str, _File | str],
    env: dict[str, str] | None = None,
    *,
    objdump: str = "stand-in",
    unreadable: tuple[str, ...] = (),
) -> subprocess.CompletedProcess[str]:
    """Run the script on a pack of the files; objdump is the stand-in, the real one or absent."""
    pack = tmp_path / "pack"
    pack.mkdir()
    stubs = tmp_path / "stubs"
    stubs.mkdir()
    records = {n: _File(imports=f) if isinstance(f, str) else f for n, f in files.items()}
    for name, spec in records.items():
        (pack / name).parent.mkdir(parents=True, exist_ok=True)
        (pack / name).write_bytes(spec.content)
    if objdump == "stand-in":
        stand_in = stubs / "objdump"
        stand_in.write_text(_stand_in(records), encoding="utf-8")
        stand_in.chmod(stand_in.stat().st_mode | stat.S_IEXEC)
    elif objdump == "real":
        real = shutil.which("objdump")
        assert real
        (stubs / "objdump").symlink_to(real)
    for tool in _TOOLS:
        found = shutil.which(tool)
        assert found, f"{tool} not on PATH"
        (stubs / tool).symlink_to(found)
    for name in unreadable:
        (pack / name).chmod(0)
    bash = shutil.which("bash")
    assert bash
    try:
        return subprocess.run(
            [bash, str(_SCRIPT), str(pack)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            env={"PATH": str(stubs), **(env or {})},
            check=False,
        )
    finally:
        for name in unreadable:
            (pack / name).chmod(0o755)


def test_passes_files_at_the_floor(tmp_path):
    """glibc 2.34 and libstdc++ 3.4.29 are the limits themselves, so they pass."""
    result = _run(
        tmp_path,
        {"libggml.so": _undefined("GLIBC_2.17", "GLIBC_2.34", "GLIBCXX_3.4.29", "GLIBCXX_3.4.9")},
    )
    assert result.returncode == 0, result.stderr
    assert "libggml.so: glibc 2.34, libstdc++ 3.4.29" in result.stdout
    assert "floor: 1 files checked" in result.stdout


def test_fails_on_a_glibc_symbol_above_the_floor(tmp_path):
    """The comparison is numeric: 2.4 is below 2.34 and 2.38 is above it."""
    packs = {
        "libok.so": _undefined("GLIBC_2.4"),
        "libhipblaslt.so": _undefined("GLIBC_2.34", "GLIBC_2.38"),
    }
    result = _run(tmp_path, packs)
    assert result.returncode == 1
    assert "FLOOR libhipblaslt.so needs glibc 2.38, above 2.34" in result.stderr
    assert "libok.so needs" not in result.stderr


def test_fails_on_a_libstdcxx_symbol_above_the_floor(tmp_path):
    """3.4.30 is one release above what RHEL 9 ships."""
    result = _run(tmp_path, {"libggml-hip.so": _undefined("GLIBCXX_3.4.30", "GLIBC_2.17")})
    assert result.returncode == 1
    assert "FLOOR libggml-hip.so needs libstdc++ 3.4.30, above 3.4.29" in result.stderr
    assert "glibc" not in result.stderr


def test_reports_every_file_that_fails(tmp_path):
    """One run names all offenders, so one CI run is enough to see them."""
    result = _run(
        tmp_path,
        {"liba.so": _undefined("GLIBC_2.35"), "libb.so": _undefined("GLIBCXX_3.4.31")},
    )
    assert result.returncode == 1
    assert "FLOOR liba.so" in result.stderr
    assert "FLOOR libb.so" in result.stderr


def test_limits_come_from_the_environment(tmp_path):
    """MAX_GLIBC moves the glibc limit for a pack built for another tag."""
    result = _run(tmp_path, {"liba.so": _undefined("GLIBC_2.38")}, env={"MAX_GLIBC": "2.38"})
    assert result.returncode == 0, result.stderr


def test_fails_when_nothing_has_dynamic_imports(tmp_path):
    """A directory that holds no dynamic file would otherwise pass without checking anything."""
    result = _run(tmp_path, {"data.bin": _refuses(content=_TEXT)})
    assert result.returncode == 1
    assert "no dynamic file found" in result.stderr


@pytest.mark.parametrize(
    "message",
    ["file format not recognized", "File format not recognized", "Dateiformat nicht erkannt", ""],
)
def test_a_text_file_that_objdump_refuses_is_skipped(tmp_path, message):
    """A data file is skipped whatever the words of the refusal are, as the base skips it."""
    files = {"table.dat": _refuses(message=message, content=_TEXT)}
    result = _run(tmp_path, {**files, "liba.so": _undefined("GLIBC_2.17")})
    assert result.returncode == 0, result.stderr
    assert "floor: 1 files checked" in result.stdout
    assert result.stderr == ""


def test_an_empty_file_is_skipped(tmp_path):
    """An empty file has no bytes to be the start of an ELF file."""
    files = {"empty.bin": _refuses(content=b""), "liba.so": _undefined("GLIBC_2.17")}
    result = _run(tmp_path, files)
    assert result.returncode == 0, result.stderr
    assert "floor: 1 files checked" in result.stdout


@pytest.mark.parametrize("status", [2, 139])
def test_fails_when_objdump_crashes_on_a_text_file(tmp_path, status):
    """A status of 2 or more is a crash or a signal, never the verdict on the file."""
    files = {
        "libcrash.so": _refuses(status=status, content=_TEXT),
        "libok.so": _undefined("GLIBC_2.17"),
    }
    result = _run(tmp_path, files)
    assert result.returncode == 1
    assert f"FLOOR libcrash.so: objdump exited {status}" in result.stderr
    assert "libok.so" not in result.stderr


@pytest.mark.parametrize("status", [1, 2, 139])
def test_fails_when_objdump_cannot_read_a_file_with_the_elf_magic(tmp_path, status):
    """An ELF file that objdump cannot read fails, and the other files are still judged."""
    files = {
        "libbroken.so": _refuses(status=status),
        "libok.so": _undefined("GLIBC_2.17"),
        "libhigh.so": _undefined("GLIBC_2.38"),
    }
    result = _run(tmp_path, files)
    assert result.returncode == 1
    broken = "objdump exited" if status > 1 else "ELF file that objdump cannot read"
    assert f"FLOOR libbroken.so: {broken}" in result.stderr
    assert "FLOOR libhigh.so needs glibc 2.38, above 2.34" in result.stderr
    assert "libok.so" not in result.stderr


@pytest.mark.parametrize("content", [b"\x7f", b"\x7fE", b"\x7fEL", b"\x7fELF", b"\x7fELFxyz"])
def test_fails_on_a_cut_short_elf_file(tmp_path, content):
    """A file that keeps the start of the ELF magic and cannot be read is damaged, not data."""
    files = {"libcut.so": _refuses(content=content)}
    result = _run(tmp_path, {**files, "libok.so": _undefined("GLIBC_2.17")})
    assert result.returncode == 1
    assert "FLOOR libcut.so: ELF file that objdump cannot read" in result.stderr


@pytest.mark.parametrize("content", [b"\x7f\x0a", b"\x7f\x45\x0a"])
def test_a_newline_in_the_first_four_bytes_is_not_elf(tmp_path, content):
    """A newline byte is data, so a file that breaks the magic with one is skipped."""
    files = {"table.dat": _refuses(content=content)}
    result = _run(tmp_path, {**files, "liba.so": _undefined("GLIBC_2.17")})
    assert result.returncode == 0, result.stderr
    assert "floor: 1 files checked" in result.stdout
    assert result.stderr == ""


def test_four_bytes_decide_the_elf_identity(tmp_path):
    """One magic byte and three other bytes make data, not a cut-short ELF file."""
    files = {"table.dat": _refuses(content=b"\x7fXYZ")}
    result = _run(tmp_path, {**files, "liba.so": _undefined("GLIBC_2.17")})
    assert result.returncode == 0, result.stderr
    assert "floor: 1 files checked" in result.stdout
    assert result.stderr == ""


def test_an_object_with_no_dynamic_symbols_is_skipped(tmp_path):
    """A static executable or a relocatable object has no imports to check."""
    static = _refuses(sections=_section_table(".text", ".data"))
    result = _run(tmp_path, {"static.elf": static, "liba.so": _undefined("GLIBC_2.17")})
    assert result.returncode == 0, result.stderr
    assert "floor: 1 files checked" in result.stdout


def test_fails_when_the_dynamic_symbol_table_cannot_be_read(tmp_path):
    """A file with a .dynsym section that objdump refuses to read fails."""
    broken = _refuses(sections=_section_table(".text", ".dynsym"))
    result = _run(tmp_path, {"libsym.so": broken, "libok.so": _undefined("GLIBC_2.17")})
    assert result.returncode == 1
    assert "FLOOR libsym.so: dynamic symbol table that objdump cannot read" in result.stderr


def test_fails_when_objdump_is_missing(tmp_path):
    """Without objdump no file is read, so the check fails instead of passing empty."""
    result = _run(tmp_path, {"liba.so": _undefined("GLIBC_2.17")}, objdump="absent")
    assert result.returncode == 1
    assert "FLOOR: objdump is not on PATH" in result.stderr


@_NOT_ROOT
def test_fails_on_a_file_that_cannot_be_read(tmp_path):
    """A file with no read permission is reported, not skipped as having no imports."""
    files = {"liblocked.so": _undefined("GLIBC_2.17"), "libok.so": _undefined("GLIBC_2.17")}
    result = _run(tmp_path, files, unreadable=("liblocked.so",))
    assert result.returncode == 1
    assert "FLOOR liblocked.so: cannot be read" in result.stderr
    assert "floor: 1 files checked" in result.stdout


@_NOT_ROOT
def test_fails_on_a_directory_that_cannot_be_read(tmp_path):
    """A pack directory that find cannot enter hides its files, so the run fails."""
    files = {"sub/libhigh.so": _undefined("GLIBC_2.38"), "libok.so": _undefined("GLIBC_2.17")}
    result = _run(tmp_path, files, unreadable=("sub",))
    assert result.returncode == 1
    assert "find could not read every directory" in result.stderr


@pytest.mark.skipif(
    sys.platform != "linux" or shutil.which("objdump") is None, reason="needs GNU objdump on Linux"
)
def test_fails_on_a_truncated_copy_of_a_real_executable(tmp_path):
    """The real objdump refuses a cut-short ELF file with exit status 1, and the check fails it."""
    real = pathlib.Path(shutil.which("objdump") or "")
    content = real.read_bytes()
    result = _run(
        tmp_path,
        {"libcut.so": _File(content=content[: len(content) // 2])},
        objdump="real",
    )
    assert result.returncode == 1
    assert "FLOOR libcut.so: ELF file that objdump cannot read" in result.stderr

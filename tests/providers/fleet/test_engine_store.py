"""Tests for the side by side engine store: layout, record, lock, stage, listing."""

from __future__ import annotations

import codecs
import errno
import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import textwrap
import threading
import time
import zipfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from typing import Any
from unittest import mock

import pytest

from lilbee.catalog import download
from lilbee.core import file_replace
from lilbee.core.client_text import client_text
from lilbee.core.security import FileLockUnavailableError, file_lock
from lilbee.providers.base import ProviderError
from lilbee.providers.fleet import build_use, engine_archive, engine_store
from lilbee.providers.fleet.build_use import BuildHolds, builds_run_by
from lilbee.providers.fleet.engine_store import (
    LOCK_DIR,
    PARTIAL_DIR,
    RECORD_NAME,
    ChecksumError,
    EngineConflictError,
    EngineStore,
    LicenceRefusedError,
    PinLock,
    UnsafeArchiveError,
    licence_permitted,
    partial_folder,
)
from lilbee.providers.fleet.engines.choice import PinError, pin_lock
from lilbee.providers.fleet.host_caps import Feature, HostArch, HostCaps, HostOS
from tests._archives import Kind, Member, make_pack, pack_json, program, write_archive
from tests._unreadable import POSIX_DENIES_READS


def make_fx(path: Path, licence: str | None = "MIT", body: str = "#!/bin/sh\n") -> str:
    """A pack of the engine fx: a server, a data file and its pack.json; return its sha256."""
    return make_pack(path, licence=licence, body=body, extra=[Member("data.txt", "x")])


def pin(
    sha: str,
    version: str = "1",
    licences: tuple[str, ...] = ("MIT",),
    libraries: tuple[str, ...] = (),
) -> PinLock:
    return PinLock("fx", version, "cpu", {}, licences, sha, "server", libraries)


@pytest.fixture
def wheel(tmp_path: Path) -> tuple[Path, str]:
    path = tmp_path / "fx.tar.gz"
    return path, make_fx(path)


@pytest.fixture
def store(tmp_path: Path) -> EngineStore:
    return EngineStore(tmp_path / "engines")


def assert_no_build_or_copy(root: Path) -> None:
    """The engines folder holds no build, no private wheel copy and no lock file of one."""
    assert [p.name for p in root.glob("*") if p.name != LOCK_DIR] == []
    assert list((root / LOCK_DIR).glob(".download-*")) == []


def names(directory: Path) -> list[str]:
    return sorted(p.name for p in directory.iterdir())


def test_install_names_directory_and_lists_it(store: EngineStore, wheel: tuple[Path, str]) -> None:
    path, sha = wheel
    build = store.install_from_archive(pin(sha), path)
    assert build == store.root / "fx" / "1-cpu"
    server = build / "bin" / "server"
    assert server.read_text(encoding="utf-8") == "#!/bin/sh\n"
    [found] = store.installed()
    assert (found.engine, found.version, found.backend, found.path) == ("fx", "1", "cpu", build)
    assert found.sha256 == sha
    assert found.licences == ("MIT",)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX execute bits")
def test_unpack_keeps_only_the_execute_bit_the_wheel_sets(
    store: EngineStore, wheel: tuple[Path, str]
) -> None:
    path, sha = wheel
    build = store.install_from_archive(pin(sha), path)
    assert os.access(build / "bin" / "server", os.X_OK)
    assert not os.access(build / "data.txt", os.X_OK)


def test_builds_of_one_engine_list_side_by_side(
    store: EngineStore, wheel: tuple[Path, str]
) -> None:
    path, sha = wheel
    store.install_from_archive(pin(sha, "1"), path)
    store.install_from_archive(pin(sha, "2"), path)
    other = PinLock("fx", "1", "cu125", {}, ("MIT",), sha, "server")
    store.install_from_archive(other, path)
    assert [(e.version, e.backend) for e in store.installed()] == [
        ("1", "cpu"),
        ("1", "cu125"),
        ("2", "cpu"),
    ]


def test_listing_an_empty_or_missing_root_is_empty(store: EngineStore) -> None:
    assert store.installed() == []
    store.root.mkdir()
    assert store.installed() == []


def test_second_install_returns_the_build_without_unpacking(
    store: EngineStore, wheel: tuple[Path, str]
) -> None:
    path, sha = wheel
    first = store.install_from_archive(pin(sha), path)
    with mock.patch.object(engine_store.engine_archive, "unpack") as unpack:
        second = store.install_from_archive(pin(sha), path)
    assert second == first
    unpack.assert_not_called()


_CHILDREN = 3

_CHILD = textwrap.dedent(
    """
    import os, sys, time
    from pathlib import Path
    from lilbee.core.security import FileLockUnavailableError
    from lilbee.providers.fleet import engine_store as es

    root, wheel, sha, marks, children = sys.argv[1:]
    marks, children, me = Path(marks), int(children), os.getpid()
    real_unpack, real_check = es.engine_archive.unpack, es._require_pinned
    real_lock, real_complete = es.file_lock, es.EngineStore.complete_build
    lock_path = Path(root) / es.LOCK_DIR / "fx"

    def mark(kind):
        (marks / f"{kind}-{me}").write_text("x")

    def others(kind):
        return {p.name.split("-")[1] for p in marks.glob(f"{kind}-*")} - {str(me)}

    # With the product lock present this is always true, because the first installer holds
    # it. It only tells a lock that does nothing apart: then the waiters pass the lock, and
    # the first installer waits for their "checked" marks instead of the "lockwait" marks.
    def lock_is_held_elsewhere():
        try:
            with real_lock(lock_path, 0):
                return False
        except FileLockUnavailableError:
            return True

    def check(*args):
        mark("tried")
        return real_check(*args)

    def file_lock(path, timeout):
        mark("lockwait")
        return real_lock(path, timeout)

    def complete_build(self, lock):
        found = real_complete(self, lock)
        mark("checked")
        return found

    def unpack(w, s):
        mark("unpack")
        try:
            os.close(os.open(marks / "holder", os.O_CREAT | os.O_EXCL))
        except FileExistsError:
            real_unpack(w, s)
            return
        deadline = time.time() + 30
        while time.time() < deadline:
            if len(others("tried")) == children - 1:
                # "checked": read the store; with the lock held that cannot happen before
                # the first installer finishes. "lockwait": written just
                # before the lock call, so that installer is about to block, not yet blocked.
                free = others("checked")
                blocked = others("lockwait") - free
                settled = len(free | blocked) == children - 1
                if settled and (not blocked or lock_is_held_elsewhere()):
                    break
            time.sleep(0.01)
        else:
            raise TimeoutError("the other installers never reached the install")
        real_unpack(w, s)

    es.engine_archive.unpack, es._require_pinned, es.file_lock = unpack, check, file_lock
    es.EngineStore.complete_build = complete_build
    pin = es.PinLock("fx", "1", "cpu", {}, ("MIT",), sha, "server")
    es.EngineStore(Path(root)).install_from_archive(pin, Path(wheel))
    """
)


def test_installer_processes_unpack_the_build_once_and_leave_no_stage(
    store: EngineStore, wheel: tuple[Path, str], tmp_path: Path
) -> None:
    # The first installer waits inside its unpack until each other installer has read the
    # store or is about to block on the held lock, so the overlap does not depend on speed.
    path, sha = wheel
    script = tmp_path / "child.py"
    script.write_text(_CHILD, encoding="utf-8")
    marks = tmp_path / "marks"
    marks.mkdir()
    args = [sys.executable, str(script), str(store.root), str(path), sha, str(marks)]
    procs = [subprocess.Popen([*args, str(_CHILDREN)]) for _ in range(_CHILDREN)]
    assert [c.wait(timeout=120) for c in procs] == [0] * _CHILDREN
    assert len(list(marks.glob("tried-*"))) == _CHILDREN
    assert len(list(marks.glob("unpack-*"))) == 1
    assert names(store.root / "fx") == ["1-cpu"]
    assert len(store.installed()) == 1


def test_one_lock_file_per_engine_outside_the_engine_directory(
    store: EngineStore, wheel: tuple[Path, str]
) -> None:
    path, sha = wheel
    taken: list[Path] = []
    real = engine_store.file_lock

    def spy(lock_path: Path, timeout: float):  # type: ignore[no-untyped-def]
        taken.append(lock_path)
        return real(lock_path, timeout)

    with mock.patch.object(engine_store, "file_lock", spy):
        store.install_from_archive(pin(sha), path)
    assert [p.parent for p in taken] == [store.root / ".locks"] * 2
    assert taken[0].name.startswith(".download-")
    assert taken[1] == store.root / ".locks" / "fx"
    assert names(store.root / "fx") == ["1-cpu"]


def test_lock_is_taken_around_the_unpack(store: EngineStore, wheel: tuple[Path, str]) -> None:
    path, sha = wheel
    held: list[bool] = []
    real = engine_store.file_lock

    def spy(lock_path: Path, timeout: float):  # type: ignore[no-untyped-def]
        held.append(lock_path.name == "fx")
        return real(lock_path, timeout)

    with mock.patch.object(engine_store, "file_lock", spy):
        store.install_from_archive(pin(sha), path)
    assert held == [False, True]


def test_install_gives_up_when_another_process_holds_the_engine_lock(
    store: EngineStore, wheel: tuple[Path, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    path, sha = wheel
    monkeypatch.setattr(engine_store, "_LOCK_TIMEOUT_S", 0.2)
    refusals: list[FileLockUnavailableError] = []

    def attempt() -> None:
        with pytest.raises(FileLockUnavailableError) as caught:
            store.install_from_archive(pin(sha), path)
        refusals.append(caught.value)

    worker = threading.Thread(target=attempt)
    with file_lock(store.root / LOCK_DIR / "fx", 30):
        worker.start()
        worker.join(timeout=10)
        gave_up = not worker.is_alive()
    worker.join(timeout=10)
    assert gave_up
    assert [str(r) for r in refusals] == [
        "another lilbee process held the lock on fx for 0.2 seconds"
    ]
    assert not (store.root / "fx").exists()


def test_install_takes_the_engine_lock_file_in_the_lock_folder(
    store: EngineStore, wheel: tuple[Path, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    # The lock file is read while the lock is held: on Windows, filelock deletes it on release.
    held: list[tuple[Path, bool]] = []

    @contextmanager
    def watched_lock(path: Path, timeout_s: float) -> Iterator[None]:
        with file_lock(path, timeout_s):
            held.append((path, (store.root / LOCK_DIR / "fx.lock").is_file()))
            yield

    monkeypatch.setattr(engine_store, "file_lock", watched_lock)
    path, sha = wheel
    store.install_from_archive(pin(sha), path)
    assert (store.root / LOCK_DIR / "fx", True) in held


@pytest.mark.parametrize(
    ("licence", "good", "expect"),
    [
        ("MIT", True, "installed"),
        ("Apache-2.0", True, "installed"),
        ("BSD-3-Clause", True, "installed"),
        ("MIT OR BSD-2-Clause", True, "installed"),
        ("GPL-3.0-only", True, "refused"),
        ("AGPL-3.0-or-later", True, "refused"),
        ("MIT OR GPL-2.0-only", True, "refused"),
        (None, True, "refused"),
        ("MIT", False, "refused"),
        ("GPL-3.0-only", False, "refused"),
    ],
)
def test_gate_refuses_and_leaves_nothing(
    tmp_path: Path, licence: str | None, good: bool, expect: str
) -> None:
    path = tmp_path / "w.tar.gz"
    sha = make_fx(path, licence)
    store = EngineStore(tmp_path / "engines")
    # The pin lists the licence of its pack, as a pack list row does.
    lock = pin(sha if good else "0" * 64, licences=(licence if expect == "installed" else "MIT",))
    if expect == "installed":
        store.install_from_archive(lock, path)
        assert len(store.installed()) == 1
        return
    permitted = licence == "MIT"
    refusal = ChecksumError if permitted and not good else (ChecksumError, LicenceRefusedError)
    with pytest.raises(refusal) as caught:
        store.install_from_archive(lock, path)
    if permitted and not good:
        assert f"Copy {path.name} again from https://" in str(caught.value)
    assert_no_build_or_copy(store.root)


def test_an_upper_case_pin_accepts_the_lower_case_digest_of_the_same_file() -> None:
    digest = hashlib.sha256(b"wheel").hexdigest()

    engine_store.require_pinned_digest("engine x", digest, digest.upper(), None, "there")
    with pytest.raises(ChecksumError):
        engine_store.require_pinned_digest("engine x", digest, "0" * 64, None, "there")


def test_checksum_error_for_a_copied_wheel_names_the_file_and_says_to_copy_it_again(
    store: EngineStore, wheel: tuple[Path, str]
) -> None:
    path = wheel[0]
    want = (
        f"The file {path} for engine fx 1 (cpu) does not match its pin, so lilbee did not "
        f"install it. Copy {path.name} again from "
        "https://github.com/tobocop2/lilbee-engine-packs/releases and run the install again."
    )
    with pytest.raises(ChecksumError) as caught:
        store.install_from_archive(pin("0" * 64), path)
    assert str(caught.value) == want


def test_lock_licence_outside_the_list_is_refused_before_the_wheel_is_read(
    store: EngineStore, tmp_path: Path
) -> None:
    with pytest.raises(LicenceRefusedError, match=r"licence 'GPL-3\.0-only'"):
        store.install_from_archive(
            pin("0" * 64, licences=("GPL-3.0-only",)), tmp_path / "absent.tar.gz"
        )


def test_lock_without_licences_is_refused(store: EngineStore, tmp_path: Path) -> None:
    with pytest.raises(LicenceRefusedError, match="lists no licence"):
        store.install_from_archive(pin("0" * 64, licences=()), tmp_path / "absent.tar.gz")


def test_a_pack_without_pack_json_is_refused(store: EngineStore, tmp_path: Path) -> None:
    path = tmp_path / "bare.tar.gz"
    sha = write_archive(path, [Member("a/b", "x")])
    with pytest.raises(LicenceRefusedError, match="declares the licence ''"):
        store.install_from_archive(pin(sha), path)


@pytest.mark.parametrize(
    ("expression", "ok"),
    [
        ("MIT", True),
        (" MIT ", True),
        ("MIT AND Apache-2.0", True),
        ("MIT AND PSF-2.0", True),
        ("PSF-2.0", True),
        ("GPL-3.0-only", False),
        ("PSF-2.0 AND GPL-3.0-only", False),
        ("PSF-2.0 OR GPL-3.0-only", False),
        ("", False),
        ("MIT OR GPL", False),
    ],
)
def test_licence_permitted(expression: str, ok: bool) -> None:
    assert licence_permitted(expression) is ok


_CUDA_EXPRESSION = "MIT AND LicenseRef-NVIDIA-CUDA-EULA AND BSD-3-Clause"


_NVIDIA = frozenset({"NOTICE-NVIDIA-CUDA"})
_NONE: frozenset[str] = frozenset()
_EVERY_NOTICE = frozenset(rule.file for rule in engine_store.NOTICE_RULES.values())
_VC_TEXT = (
    "Redist.txt and the Distributable Code terms.\n"
    "These files are licensed under the Microsoft terms below, "
    "not under the other terms of this wheel.\n"
)
_OPENSSL_TEXT = (
    "This product includes software developed by the OpenSSL Project for use in the "
    "OpenSSL Toolkit (http://www.openssl.org/) and cryptographic software written by "
    "Eric Young (eay@cryptsoft.com).\n"
)


@pytest.mark.parametrize(
    ("expression", "notices", "ok"),
    [
        ("LicenseRef-NVIDIA-CUDA-EULA", _NVIDIA, True),
        (_CUDA_EXPRESSION, _NVIDIA, True),
        ("LicenseRef-NVIDIA-CUDA-EULA", _NONE, False),
        (_CUDA_EXPRESSION, _NONE, False),
        ("LicenseRef-NVIDIA-Other", _NVIDIA, False),
        ("LicenseRef-NVIDIA-CUDA-EULA-2", _NVIDIA, False),
        ("GPL-3.0-only AND LicenseRef-NVIDIA-CUDA-EULA", _NVIDIA, False),
        ("MIT", _NONE, True),
        ("LicenseRef-NVIDIA-CUDA-EULA", frozenset({"NOTICE-MICROSOFT-VC-RUNTIME"}), False),
    ],
)
def test_the_nvidia_cuda_term_passes_only_with_its_notice(
    expression: str, notices: frozenset[str], ok: bool
) -> None:
    assert licence_permitted(expression, notices) is ok


@pytest.mark.parametrize(
    "term",
    [
        "ISC",
        "Zlib",
        "0BSD",
        "MIT-0",
        "Unlicense",
        "CC0-1.0",
        "Unicode-3.0",
        "CNRI-Python",
        "CDLA-Permissive-2.0",
        "Apache-2.0 WITH LLVM-exception",
        "NCSA",
        "BSL-1.0",
        "TCL",
        "bzip2-1.0.6",
        "X11",
        "blessing",
        "Python-2.0",
        "BSD-2-Clause",
        "curl",
        "libpng-2.0",
        "IJG",
    ],
)
def test_each_term_of_the_licence_plan_passes(term: str) -> None:
    assert licence_permitted(term) is True
    assert licence_permitted(f"MIT AND {term}") is True


@pytest.mark.parametrize(
    "term",
    [
        "GPL-2.0-only",
        "GPL-3.0-or-later",
        "AGPL-3.0-only",
        "LGPL-2.1-or-later",
        "LGPL-3.0-only",
        "GPL-2.0-only WITH Classpath-exception-2.0",
        "GPL-3.0-only WITH LLVM-exception",
        "LicenseRef-Unknown",
        "(MIT AND ISC)",
    ],
)
def test_copyleft_and_unknown_terms_fail_even_with_every_notice(term: str) -> None:
    assert _EVERY_NOTICE
    assert licence_permitted(term, _EVERY_NOTICE) is False
    assert licence_permitted(f"MIT AND {term}", _EVERY_NOTICE) is False


def test_mpl_passes_only_with_its_source_pointer() -> None:
    assert licence_permitted("MPL-2.0") is False
    assert licence_permitted("MIT AND MPL-2.0", _NVIDIA) is False
    assert licence_permitted("MIT AND MPL-2.0", frozenset({"SOURCE-MPL-2.0"})) is True


def test_the_vc_runtime_passes_only_with_its_notice() -> None:
    term = "LicenseRef-Microsoft-VC-Runtime"
    assert licence_permitted(term) is False
    assert licence_permitted(term, _NVIDIA) is False
    assert licence_permitted(term, frozenset({"NOTICE-MICROSOFT-VC-RUNTIME"})) is True


def test_openssl_passes_only_with_its_notice() -> None:
    assert licence_permitted("OpenSSL") is False
    assert licence_permitted("OpenSSL", _NVIDIA) is False
    assert licence_permitted("MIT AND OpenSSL", frozenset({"NOTICE-OpenSSL"})) is True


@pytest.mark.parametrize(
    "term", ["LicenseRef-Intel-OpenVINO", "LicenseRef-Intel-OpenVINO-Distribution"]
)
def test_the_openvino_runtime_is_not_on_the_list(term: str) -> None:
    assert licence_permitted(term, _EVERY_NOTICE) is False


_CRATE_URL = "https://static.crates.io/crates/option-ext/option-ext-0.2.0.crate"
_CHECKSUM = "04744f49eae99ab78e0d5c0b603ab218f515ea8cfe5a456d7629ad883a3b6e7d"
_OTHER_URL = "https://static.crates.io/crates/dtoa-short/dtoa-short-0.3.5.crate"
_OTHER_CHECKSUM = "cd1511a7b6a56299bd043a9c167a6d2bfb37bf84a6dfceaba651168adfb43c87"


@pytest.mark.parametrize(
    ("text", "ok"),
    [
        (f"{_CRATE_URL} {_CHECKSUM}\n", True),
        (f"{_CRATE_URL}\t{_CHECKSUM}\n\n{_OTHER_URL}  {_OTHER_CHECKSUM}\n", True),
        # the value is checked against the committed list, not only its form
        (f"{_CRATE_URL} {'0' * 64}\n", False),
        (f"{_CRATE_URL} {_OTHER_CHECKSUM}\n", False),
        # every line must pass
        (f"{_CRATE_URL} {_CHECKSUM}\n{_OTHER_URL} {'0' * 64}\n", False),
        (f"{_CRATE_URL} {_CHECKSUM}\nMozilla Public License text\n", False),
        # a version the list does not hold
        (f"https://static.crates.io/crates/option-ext/option-ext-0.2.1.crate {_CHECKSUM}\n", False),
        # text before the URL
        (f"x{_CRATE_URL} {_CHECKSUM}\n", False),
        (f"https://evil.example/{_CRATE_URL} {_CHECKSUM}\n", False),
        (f"see {_CRATE_URL} {_CHECKSUM}\n", False),
        ("https://github.com/mozilla/option-ext\n", False),
        (f"{_CRATE_URL}\n", False),
        (f"{_CRATE_URL} {_CHECKSUM[:-1]}\n", False),
        (f"{_CRATE_URL} {'G' * 64}\n", False),
        (f"{_CRATE_URL} {_CHECKSUM.upper()}\n", False),
        (f"https://crates.io/crates/option-ext/option-ext-0.2.0.crate {_CHECKSUM}\n", False),
        (f"https://static.crates.io/crates/option-ext/other-0.2.0.crate {_CHECKSUM}\n", False),
        (f"https://static.crates.io/crates/option-ext/option-ext-0.2.0.zip {_CHECKSUM}\n", False),
        (f"{_CRATE_URL.replace('https', 'http')} {_CHECKSUM}\n", False),
        # text after the checksum
        (f"{_CRATE_URL} {_CHECKSUM} extra\n", False),
        (f"{_CRATE_URL} {_CHECKSUM}a\n", False),
        ("", False),
        ("\n\n", False),
    ],
)
def test_the_mpl_source_pointer_names_the_crate_download_and_its_checksum(
    text: str, ok: bool
) -> None:
    assert bool(engine_store._verified_notices([("SOURCE-MPL-2.0", text)])) is ok


_SDIST_URL = "https://files.pythonhosted.org/packages/source/t/tqdm/tqdm-4.70.1.tar.gz"
_SDIST_CHECKSUM = "cefd0eca11b2a37a3aee776544d4f4ae913f02688135b5556b8788dfa474afc4"


@pytest.mark.parametrize(
    ("text", "ok"),
    [
        (f"{_SDIST_URL} {_SDIST_CHECKSUM}\n", True),
        # a Python tree and a Rust tree in one pack
        (f"{_SDIST_URL} {_SDIST_CHECKSUM}\n{_CRATE_URL}\t{_CHECKSUM}\n", True),
        (f"{_SDIST_URL} {'0' * 64}\n", False),
        (f"{_SDIST_URL} {_CHECKSUM}\n", False),
        (f"{_SDIST_URL.replace('4.70.1', '4.70.2')} {_SDIST_CHECKSUM}\n", False),
        (f"{_SDIST_URL.replace('/t/tqdm/', '/q/tqdm/')} {_SDIST_CHECKSUM}\n", False),
        (f"{_SDIST_URL.replace('/t/tqdm/tqdm-', '/t/tqdm/other-')} {_SDIST_CHECKSUM}\n", False),
        (f"{_SDIST_URL.replace('.tar.gz', '.zip')} {_SDIST_CHECKSUM}\n", False),
        (f"{_SDIST_URL.replace('https', 'http')} {_SDIST_CHECKSUM}\n", False),
        (
            f"{_SDIST_URL.replace('files.pythonhosted.org', 'evil.example')} {_SDIST_CHECKSUM}\n",
            False,
        ),
        (f"see {_SDIST_URL} {_SDIST_CHECKSUM}\n", False),
        (f"{_SDIST_URL} {_SDIST_CHECKSUM}\nMozilla Public License text\n", False),
        # text after the checksum
        (f"{_SDIST_URL} {_SDIST_CHECKSUM} extra\n", False),
        (f"{_SDIST_URL} {_SDIST_CHECKSUM}a\n", False),
        # no space between the URL and the checksum
        (f"{_SDIST_URL}{_SDIST_CHECKSUM}\n", False),
        # another character in place of a dot of the host
        (
            f"{_SDIST_URL.replace('files.pythonhosted', 'files-pythonhosted')} {_SDIST_CHECKSUM}\n",
            False,
        ),
        (
            f"{_SDIST_URL.replace('pythonhosted.org', 'pythonhosted-org')} {_SDIST_CHECKSUM}\n",
            False,
        ),
    ],
)
def test_the_mpl_source_pointer_names_a_pypi_source_archive_and_its_checksum(
    text: str, ok: bool
) -> None:
    assert bool(engine_store._verified_notices([("SOURCE-MPL-2.0", text)])) is ok


def test_a_pypi_package_name_with_a_dot_or_a_dash_is_a_listed_source() -> None:
    digest = "ab" * 32
    url = "https://files.pythonhosted.org/packages/source/z/zope.i-n/zope.i-n-1.2.tar.gz"
    listed = {("zope.i-n", "1.2"): digest}
    with mock.patch.object(engine_store, "MPL_PYPI_CHECKSUMS", listed):
        assert bool(engine_store._verified_notices([("SOURCE-MPL-2.0", f"{url} {digest}\n")]))


@pytest.mark.parametrize(
    ("name", "text", "ok"),
    [
        ("NOTICE-NVIDIA-CUDA", "notice", True),
        ("NOTICE-NVIDIA-CUDA", "  \n", False),
        ("NOTICE-MICROSOFT-VC-RUNTIME", _VC_TEXT, True),
        ("NOTICE-MICROSOFT-VC-RUNTIME", "Redist.txt only", False),
        ("NOTICE-OpenSSL", _OPENSSL_TEXT, True),
        ("NOTICE-OpenSSL", "software developed by the OpenSSL Project", False),
        ("NOTICE-OpenSSL", "cryptographic software written by Eric Young", False),
        ("NOTICE-libgomp", "libgomp is linked.\nGCC RUNTIME LIBRARY EXCEPTION\n", True),
        ("NOTICE-libgomp", "GCC RUNTIME LIBRARY EXCEPTION", False),
        ("NOTICE-libgomp", "libgomp is linked.", False),
        ("NOTICE-Other", "notice", False),
    ],
)
def test_a_notice_file_must_hold_the_text_its_term_needs(name: str, text: str, ok: bool) -> None:
    assert bool(engine_store._verified_notices([(name, text)])) is ok


def _cuda_pack(
    path: Path,
    *,
    notice: bool,
    licence: str = _CUDA_EXPRESSION,
    tool: str = "server",
    notice_path: str = "licenses/NOTICE-NVIDIA-CUDA",
    notice_text: str | bytes = "notice",
    extras: tuple[tuple[str, str | bytes], ...] = (),
) -> str:
    members = [program(f"bin/{tool}"), pack_json(licence)]
    if notice:
        members.append(Member(notice_path, notice_text))
    members += [Member(name, text) for name, text in extras]
    return write_archive(path, members)


def test_a_cuda_wheel_with_its_notice_installs(store: EngineStore, tmp_path: Path) -> None:
    path = tmp_path / "c.tar.gz"
    sha = _cuda_pack(path, notice=True)
    store.install_from_archive(pin(sha, licences=(_CUDA_EXPRESSION,)), path)
    assert len(store.installed()) == 1


def test_a_cuda_wheel_without_its_notice_is_refused(store: EngineStore, tmp_path: Path) -> None:
    path = tmp_path / "c.tar.gz"
    sha = _cuda_pack(path, notice=False)
    with pytest.raises(LicenceRefusedError, match="LicenseRef-NVIDIA-CUDA-EULA"):
        store.install_from_archive(pin(sha), path)


def test_a_cuda_notice_outside_the_licenses_folder_is_refused(
    store: EngineStore, tmp_path: Path
) -> None:
    path = tmp_path / "c.tar.gz"
    sha = _cuda_pack(path, notice=True, notice_path="p/licenses/NOTICE-NVIDIA-CUDA")
    with pytest.raises(LicenceRefusedError, match="LicenseRef-NVIDIA-CUDA-EULA"):
        store.install_from_archive(pin(sha), path)


def test_a_cuda_wheel_notice_with_a_stray_byte_still_installs(
    store: EngineStore, tmp_path: Path
) -> None:
    path = tmp_path / "c.tar.gz"
    sha = _cuda_pack(path, notice=True, notice_text=b"notice \xff")
    store.install_from_archive(pin(sha, licences=(_CUDA_EXPRESSION,)), path)
    assert len(store.installed()) == 1


_VC_EXPRESSION = "MIT AND Apache-2.0 WITH LLVM-exception AND LicenseRef-Microsoft-VC-Runtime"
_VC_NOTICE = "licenses/NOTICE-MICROSOFT-VC-RUNTIME"
_MPL_NOTICE = "licenses/SOURCE-MPL-2.0"


def test_a_vc_runtime_wheel_with_its_notice_installs(store: EngineStore, tmp_path: Path) -> None:
    path = tmp_path / "v.tar.gz"
    sha = _cuda_pack(
        path, notice=True, licence=_VC_EXPRESSION, notice_path=_VC_NOTICE, notice_text=_VC_TEXT
    )
    store.install_from_archive(pin(sha, licences=(_VC_EXPRESSION,)), path)
    assert len(store.installed()) == 1


def test_a_vc_runtime_wheel_with_the_nvidia_notice_is_refused(
    store: EngineStore, tmp_path: Path
) -> None:
    path = tmp_path / "v.tar.gz"
    sha = _cuda_pack(path, notice=True, licence=_VC_EXPRESSION)
    with pytest.raises(LicenceRefusedError, match="LicenseRef-Microsoft-VC-Runtime"):
        store.install_from_archive(pin(sha), path)


def test_a_vc_runtime_notice_without_the_scope_sentence_is_refused(
    store: EngineStore, tmp_path: Path
) -> None:
    path = tmp_path / "v.tar.gz"
    sha = _cuda_pack(
        path,
        notice=True,
        licence=_VC_EXPRESSION,
        notice_path=_VC_NOTICE,
        notice_text="Redist.txt only",
    )
    with pytest.raises(LicenceRefusedError, match="LicenseRef-Microsoft-VC-Runtime"):
        store.install_from_archive(pin(sha), path)


def test_an_mpl_wheel_needs_its_source_pointer(store: EngineStore, tmp_path: Path) -> None:
    pointer = f"{_CRATE_URL} {_CHECKSUM}\n"
    for name, notice, text in (
        ("none", False, ""),
        ("repository", True, "https://github.com/mozilla/option-ext\n"),
    ):
        refused = tmp_path / f"{name}.tar.gz"
        sha = _cuda_pack(
            refused,
            notice=notice,
            licence="MIT AND MPL-2.0",
            notice_path=_MPL_NOTICE,
            notice_text=text,
        )
        with pytest.raises(LicenceRefusedError, match=r"MPL-2\.0"):
            store.install_from_archive(pin(sha), refused)
    accepted = tmp_path / "a.tar.gz"
    sha = _cuda_pack(
        accepted,
        notice=True,
        licence="MIT AND MPL-2.0",
        notice_path=_MPL_NOTICE,
        notice_text=pointer,
    )
    store.install_from_archive(pin(sha, licences=("MIT AND MPL-2.0",)), accepted)
    assert len(store.installed()) == 1


def test_an_openssl_wheel_needs_its_notice(store: EngineStore, tmp_path: Path) -> None:
    refused = tmp_path / "r.tar.gz"
    sha = _cuda_pack(refused, notice=False, licence="MIT AND OpenSSL")
    with pytest.raises(LicenceRefusedError, match="OpenSSL"):
        store.install_from_archive(pin(sha), refused)
    accepted = tmp_path / "a.tar.gz"
    sha = _cuda_pack(
        accepted,
        notice=True,
        licence="MIT AND OpenSSL",
        notice_path="licenses/NOTICE-OpenSSL",
        notice_text=_OPENSSL_TEXT,
    )
    store.install_from_archive(pin(sha, licences=("MIT AND OpenSSL",)), accepted)
    assert len(store.installed()) == 1


def test_a_wheel_with_two_notices_passes_both_terms(store: EngineStore, tmp_path: Path) -> None:
    path = tmp_path / "b.tar.gz"
    licence = f"{_CUDA_EXPRESSION} AND LicenseRef-Microsoft-VC-Runtime"
    sha = _cuda_pack(path, notice=True, licence=licence, extras=((_VC_NOTICE, _VC_TEXT),))
    store.install_from_archive(pin(sha, licences=(licence,)), path)
    assert len(store.installed()) == 1


def test_a_wheel_with_an_unknown_licence_is_refused_even_with_the_notice(
    store: EngineStore, tmp_path: Path
) -> None:
    path = tmp_path / "c.tar.gz"
    sha = _cuda_pack(path, notice=True, licence="MIT AND LicenseRef-Mystery")
    with pytest.raises(LicenceRefusedError, match="LicenseRef-Mystery"):
        store.install_from_archive(pin(sha), path)


def test_a_cuda_wheel_with_a_nested_notice_is_refused(store: EngineStore, tmp_path: Path) -> None:
    path = tmp_path / "c.tar.gz"
    sha = _cuda_pack(
        path, notice=True, notice_path="p/vendor/p-1.dist-info/licenses/NOTICE-NVIDIA-CUDA"
    )
    with pytest.raises(LicenceRefusedError, match="LicenseRef-NVIDIA-CUDA-EULA"):
        store.install_from_archive(pin(sha), path)


def test_a_cuda_wheel_with_an_empty_notice_is_refused(store: EngineStore, tmp_path: Path) -> None:
    path = tmp_path / "c.tar.gz"
    sha = _cuda_pack(path, notice=True, notice_text="")
    with pytest.raises(LicenceRefusedError, match="LicenseRef-NVIDIA-CUDA-EULA"):
        store.install_from_archive(pin(sha), path)


def test_the_mistral_cuda_pin_record_installs_a_cuda_pack(
    store: EngineStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from lilbee.catalog import runnable
    from lilbee.providers.fleet.engines import mistral

    linux_host = HostCaps(
        os=HostOS.LINUX,
        arch=HostArch.X86_64,
        avx2=Feature(present=False),
        neon=Feature(present=False),
        gpus=(),
        nvidia_driver_cuda=None,
        nvidia_reason="",
        nvidia_known=True,
    )
    monkeypatch.setattr(runnable, "session_host", lambda: linux_host)
    monkeypatch.setattr(
        mistral.MistralAdapter,
        "pick_build",
        lambda self, host: mistral.BuildPick("cuda-sm89", ""),
    )
    monkeypatch.setattr(mistral, "pack_platforms", lambda *args: {})
    monkeypatch.setattr(mistral, "pack_digest", lambda *args: None)
    record = mistral.MistralAdapter().pin_record()
    assert record["licenses"][0].endswith(" AND LicenseRef-NVIDIA-CUDA-EULA")
    path = tmp_path / "m.tar.gz"
    sha = _cuda_pack(path, notice=True, tool=str(record["tool"]))
    # The pack of this cell is not published, so the pin lists the licence of the fixture.
    lock = pin_lock({**record, "sha256": sha, "licenses": [_CUDA_EXPRESSION]})
    store.install_from_archive(lock, path)
    assert len(store.installed()) == 1


def test_a_pin_may_state_the_nvidia_term_without_a_notice() -> None:
    engine_store._check_licences(pin("0" * 64, licences=(_CUDA_EXPRESSION,)))


def test_a_pin_with_another_nvidia_term_is_refused() -> None:
    with pytest.raises(LicenceRefusedError, match="LicenseRef-NVIDIA-Other"):
        engine_store._check_licences(pin("0" * 64, licences=("MIT AND LicenseRef-NVIDIA-Other",)))


def test_a_pin_may_state_a_vendor_term_and_mpl_without_a_notice() -> None:
    engine_store._check_licences(pin("0" * 64, licences=(_VC_EXPRESSION + " AND MPL-2.0",)))


def test_a_pin_with_a_copyleft_term_is_refused() -> None:
    with pytest.raises(LicenceRefusedError, match=r"LGPL-2\.1-only"):
        engine_store._check_licences(pin("0" * 64, licences=("MIT AND LGPL-2.1-only",)))


_GPL_TEXT = "GNU GENERAL PUBLIC LICENSE\nVersion 3, 29 June 2007\n"
_LGPL_TEXT = "GNU LESSER GENERAL PUBLIC LICENSE\nVersion 2.1, February 1999\n"
_LICENSES = "licenses/"
_CUDA_NOTICE = Path(__file__).parent / "fixtures" / "NOTICE-NVIDIA-CUDA"
_WRAPPED_GPL = "GNU General\nPublic   License\n\n  Version 3, 29 June 2007\n"
_WRAPPED_LGPL = "gnu lesser\r\ngeneral public license\r\nversion 2.1\r\n"
_UTF16_GPL = codecs.BOM_UTF16_LE + _GPL_TEXT.encode("utf-16-le")
_MIT_TEXT = "MIT License\nPermission is hereby granted\n"
# NUL padding makes the bytes look like UTF-16 without a mark, but the title is UTF-8.
_NUL_PADDED_GPL = b"\x00\x01" * 1000 + _GPL_TEXT.encode()


@pytest.mark.parametrize(
    ("member", "text", "named"),
    [
        ("p/docs/gpl-3.0.txt", _GPL_TEXT, "gpl-3.0.txt"),
        ("p/docs/lgpl-2.1.txt", _LGPL_TEXT, "lgpl-2.1.txt"),
        ("p/LICENSES.txt", _GPL_TEXT, "LICENSES.txt"),
        ("p/THIRD-PARTY-LICENSES.txt", _LGPL_TEXT, "THIRD-PARTY-LICENSES.txt"),
        ("p/COPYING.GPLv2", "x", "COPYING.GPLv2"),
        ("p/LICENSE.GPLv3", "x", "LICENSE.GPLv3"),
        ("p/doc/gpl-notes.txt", "x", "gpl-notes.txt"),
        ("p/COPYRIGHT.txt", _GPL_TEXT, "COPYRIGHT.txt"),
        ("p/COPYING", _WRAPPED_GPL, "COPYING"),
        ("p/COPYING", _WRAPPED_LGPL, "COPYING"),
        ("p/COPYING", _GPL_TEXT.lower(), "COPYING"),
        ("p/COPYING", _UTF16_GPL, "COPYING"),
        ("p/COPYING", _UTF16_GPL + b"x", "COPYING"),
        ("p/COPYING", codecs.BOM_UTF16_BE + _GPL_TEXT.encode("utf-16-be"), "COPYING"),
        ("p/lib/libhistory.so.8", "ELF", "libhistory"),
        ("p/lib/libgmp.a", "ar archive", "libgmp"),
        ("p/lib/libreadline.a", "ar archive", "libreadline"),
        ("p/lib/libhistory.a", "ar archive", "libhistory"),
        (_LICENSES + "COPYING.LESSER", "any text", "COPYING.LESSER"),
        (_LICENSES + "LICENSE-AGPL-3.0", "any text", "LICENSE-AGPL-3.0"),
        (_LICENSES + "LICENSE.GPL", "any text", "LICENSE.GPL"),
        (_LICENSES + "COPYING", _GPL_TEXT, "COPYING"),
        (_LICENSES + "THIRD-PARTY/gmp/LICENSE", _LGPL_TEXT, "LICENSE"),
        (_LICENSES + "THIRD-PARTY/gmp/terms.txt", _LGPL_TEXT, "terms.txt"),
        ("p/COPYING", "GNU AFFERO GENERAL PUBLIC LICENSE\nVersion 3\n", "p/COPYING"),
        ("p/LICENSE", "GNU LIBRARY GENERAL PUBLIC LICENSE\nVersion 2\n", "p/LICENSE"),
        ("p/NOTICE.txt", _GPL_TEXT, "p/NOTICE.txt"),
        ("p.libs/libquadmath-96973f99.so.0.0.0", "ELF", "libquadmath"),
        ("p/lib/libgmp.so.10", "ELF", "libgmp"),
        ("p/lib/libmpfr.6.dylib", "Mach-O", "libmpfr"),
        ("p/bin/readline.dll", "PE", "readline.dll"),
        ("p/lib/gmp-COPYING", _GPL_TEXT, "gmp-COPYING"),
        ("p/lib/readline-LICENSE", _GPL_TEXT, "readline-LICENSE"),
        ("p/lib/mpfr.COPYING.LESSER", "any text", "mpfr.COPYING.LESSER"),
        ("p/lib/libgmp-COPYING.txt", _LGPL_TEXT, "libgmp-COPYING.txt"),
        ("p/lib/history-gpl.txt", "any text", "history-gpl.txt"),
        ("p/COPYING", _GPL_TEXT.encode("utf-16-le"), "COPYING"),
        ("p/COPYING", _GPL_TEXT.encode("utf-16-be"), "COPYING"),
        ("p/COPYING", codecs.BOM_UTF32_LE + _GPL_TEXT.encode("utf-32-le"), "COPYING"),
        ("p/COPYING", codecs.BOM_UTF32_BE + _GPL_TEXT.encode("utf-32-be"), "COPYING"),
        ("p/COPYING", "GNU GENERAL\xa0PUBLIC LICENSE\nVersion 3".encode("latin-1"), "COPYING"),
        ("p/COPYING", "GNU GENERAL\xa0PUBLIC LICENSE\nVersion 3".encode(), "COPYING"),
        ("p/gpl/README", _GPL_TEXT, "README"),
        ("p/docs/GPL-3.0/terms.txt", _GPL_TEXT, "terms.txt"),
        pytest.param(
            "p/notice-model.bin", _NUL_PADDED_GPL, "notice-model.bin", id="nul-padded-utf8-title"
        ),
    ],
)
def test_a_wheel_that_carries_a_copyleft_file_is_refused_whatever_it_declares(
    store: EngineStore, tmp_path: Path, member: str, text: str | bytes, named: str
) -> None:
    path = tmp_path / "g.tar.gz"
    sha = _cuda_pack(path, notice=False, licence="MIT", extras=((member, text),))
    with pytest.raises(LicenceRefusedError, match=rf"GPL.*{re.escape(named)}"):
        store.install_from_archive(pin(sha), path)
    assert store.installed() == []


@pytest.mark.parametrize(
    ("member", "text"),
    [
        (_LICENSES + "LICENSE", "MIT License\nPermission is hereby granted\n"),
        (
            _LICENSES + "THIRD-PARTY/x/COPYING",
            "BSD 3-Clause, not the GNU general public license",
        ),
        ("p/lib/libquadmathx.so", "ELF"),
        ("p/lib/libgmpish.so", "ELF"),
        ("p/doc/copying.txt.gz", "binary"),
        ("p/doc/readline.txt", "a text file"),
        ("p/doc/history.txt", "a text file"),
        ("p/lib/libgmp.abc", "not an archive"),
        (_LICENSES + "LICENSE-bgpl.txt", "MIT License\nPermission is hereby granted\n"),
        (_LICENSES + "NOTICE-V3", "version 3 of the GNU General Public License applies"),
        (
            _LICENSES + "NOTICE-OTHER",
            "It names the GNU General Public License (GPL) and the GNU Lesser General "
            "Public License (LGPL), with source on request.",
        ),
        ("p/doc/terms.txt", _LGPL_TEXT),
        ("p/LICENSE-gplus", _MIT_TEXT),
        ("p/gplus.LICENSE", _MIT_TEXT),
        ("p/gplus.py", "print('hello')"),
        ("p/gplearn/gplearn.py", "print('hello')"),
        ("p/COPYRIGHT-agplot", _MIT_TEXT),
        ("p/gplus-1.0/LICENSE", _MIT_TEXT),
        ("p/gplus-1.0/terms.txt", _LGPL_TEXT),
        ("p/gpl/LICENSE", _MIT_TEXT),
        ("p/gpl/data.bin", "no title in it"),
        ("p/COPYING", _MIT_TEXT.encode("utf-16-le")),
        ("p/COPYING", "no title\xa0here".encode("latin-1")),
    ],
)
def test_a_wheel_with_permissive_licence_files_still_installs(
    store: EngineStore, tmp_path: Path, member: str, text: str | bytes
) -> None:
    path = tmp_path / "ok.tar.gz"
    sha = _cuda_pack(path, notice=False, licence="MIT", extras=((member, text),))
    store.install_from_archive(pin(sha), path)
    assert len(store.installed()) == 1


@pytest.mark.parametrize(
    ("data", "expected"),
    [
        (b"", [""]),
        (b"a", ["a"]),
        (b"ab", ["ab"]),
        (b"a\x00b\x00c\x00", ["a\x00b\x00c\x00", "abc"]),
        (b"\x00a\x00b\x00c", ["\x00a\x00b\x00c", "abc"]),
        (b"a\x00\x00b\x00c", ["a\x00\x00b\x00c"]),
        (b"a\x00b\x00c", ["a\x00b\x00c", "ab\ufffd"]),
        (b"\x00a\x00b\x00", ["\x00a\x00b\x00", "ab\ufffd"]),
        (b"a\x00b\x01", ["a\x00b\x01"]),
        (b"a\x00\x00\x00", ["a\x00\x00\x00"]),
        (b"\x00\x00\x00a", ["\x00\x00\x00a"]),
        (b"\x00a\x01b", ["\x00a\x01b"]),
        (b"\xe9t\xe9", ["\xe9t\xe9"]),
    ],
)
def test_licence_texts_lists_every_decoding_of_the_bytes(data: bytes, expected: list[str]) -> None:
    assert engine_store._licence_texts(data) == expected


@pytest.mark.parametrize("encoding", ["utf-32-le", "utf-32-be", "utf-16-le", "utf-16-be"])
@pytest.mark.parametrize("tail", [b"", b"x"])
def test_licence_texts_reads_a_wide_file_by_its_mark(encoding: str, tail: bytes) -> None:
    mark = {
        "utf-32-le": codecs.BOM_UTF32_LE,
        "utf-32-be": codecs.BOM_UTF32_BE,
        "utf-16-le": codecs.BOM_UTF16_LE,
        "utf-16-be": codecs.BOM_UTF16_BE,
    }[encoding]
    data = mark + "ab".encode(encoding) + tail
    expected = "ab" if not tail else "ab\ufffd"
    assert engine_store._licence_texts(data) == [data.decode("latin-1"), expected]


def test_the_real_nvidia_cuda_notice_names_the_gpl_and_still_installs(
    store: EngineStore, tmp_path: Path
) -> None:
    notice = _CUDA_NOTICE.read_bytes()
    assert b"GNU General Public License" in notice
    assert b"GNU Lesser General Public License" in notice
    path = tmp_path / "c.tar.gz"
    sha = _cuda_pack(path, notice=True, notice_text=notice)
    store.install_from_archive(pin(sha, licences=(_CUDA_EXPRESSION,)), path)
    assert len(store.installed()) == 1


def test_a_pack_with_two_entries_of_one_notice_is_refused(
    store: EngineStore, tmp_path: Path
) -> None:
    path = tmp_path / "d.tar.gz"
    notice = _LICENSES + "NOTICE-OpenSSL"
    sha = _cuda_pack(
        path,
        notice=True,
        licence="MIT AND OpenSSL",
        notice_path=notice,
        notice_text=_OPENSSL_TEXT,
        extras=((notice, ""),),
    )
    with pytest.raises(UnsafeArchiveError, match=r"'licenses/NOTICE-OpenSSL' \(2 entries\)"):
        store.install_from_archive(pin(sha), path)
    assert store.installed() == []


def test_the_repeated_name_refusal_names_every_repeated_entry_with_its_count(
    store: EngineStore, tmp_path: Path
) -> None:
    # zzz is written first (3 copies) and aaa second (2 copies): the text lists aaa first.
    path = tmp_path / "d.tar.gz"
    repeats = [Member("zzz.txt", "x")] * 3 + [Member("aaa.txt", "x")] * 2
    sha = make_pack(path, extra=repeats)
    with pytest.raises(
        UnsafeArchiveError,
        match=r"'aaa\.txt' \(2 entries\), 'zzz\.txt' \(3 entries\)\.",
    ):
        store.install_from_archive(pin(sha), path)
    assert store.installed() == []


_BUNDLED_PACK_JSON = "python/lib/site-packages/q/pack.json"


def _pack_with_documents(path: Path, documents: tuple[tuple[str, str], ...]) -> str:
    """A pack with a usable server and the (name, text) *documents*, in their order."""
    members = [program("bin/server"), *(Member(name, text) for name, text in documents)]
    return write_archive(path, members)


def _stated(licence: str) -> str:
    return json.dumps({"schema": 1, "license": licence})


def test_the_licence_of_a_bundled_package_does_not_stand_for_the_pack(
    store: EngineStore, tmp_path: Path
) -> None:
    path = tmp_path / "b.tar.gz"
    documents = ((_BUNDLED_PACK_JSON, _stated("MIT")), ("pack.json", _stated("GPL-3.0-only")))
    sha = _pack_with_documents(path, documents)
    with pytest.raises(LicenceRefusedError, match=r"'GPL-3\.0-only'"):
        store.install_from_archive(pin(sha), path)
    assert store.installed() == []


def test_a_bundled_package_under_a_refused_licence_leaves_the_pack_licence_to_decide(
    store: EngineStore, tmp_path: Path
) -> None:
    path = tmp_path / "b.tar.gz"
    documents = ((_BUNDLED_PACK_JSON, _stated("GPL-3.0-only")), ("pack.json", _stated("MIT")))
    store.install_from_archive(pin(_pack_with_documents(path, documents)), path)
    assert len(store.installed()) == 1


def test_a_bundled_pack_json_alone_declares_no_licence(store: EngineStore, tmp_path: Path) -> None:
    path = tmp_path / "t.tar.gz"
    sha = _pack_with_documents(path, ((_BUNDLED_PACK_JSON, _stated("MIT")),))
    with pytest.raises(LicenceRefusedError, match="declares the licence ''"):
        store.install_from_archive(pin(sha), path)
    assert store.installed() == []


@pytest.mark.parametrize("text", ["[]", '"MIT"', '{"license": 5}', '{"schema": 1}'])
def test_a_pack_json_that_states_no_licence_text_is_refused(
    store: EngineStore, tmp_path: Path, text: str
) -> None:
    path = tmp_path / "t.tar.gz"
    sha = _pack_with_documents(path, (("pack.json", text),))
    with pytest.raises(LicenceRefusedError, match="declares the licence ''"):
        store.install_from_archive(pin(sha), path)
    assert store.installed() == []


@pytest.mark.parametrize("content", ["{", b"\xff\xfe"], ids=["cut-short", "non-utf8"])
def test_a_pack_json_that_is_not_json_is_refused(
    store: EngineStore, tmp_path: Path, content: str | bytes
) -> None:
    path = tmp_path / "t.tar.gz"
    sha = write_archive(path, [program("bin/server"), Member("pack.json", content)])
    with pytest.raises(LicenceRefusedError, match=r"holds a pack\.json that is not JSON"):
        store.install_from_archive(pin(sha), path)
    assert store.installed() == []


@pytest.mark.parametrize(
    "term",
    [
        "MPL-2.0",
        "OpenSSL",
        "LicenseRef-Microsoft-VC-Runtime",
        "LicenseRef-Intel-Simplified-Software-License",
        "LicenseRef-libgomp-exception",
        "LicenseRef-libgit2-linking-exception",
        "LicenseRef-ittnotify-GPL-2.0-option",
    ],
)
def test_a_pin_names_a_notice_term_and_the_archive_is_the_gate(
    store: EngineStore, tmp_path: Path, term: str
) -> None:
    path = tmp_path / "n.tar.gz"
    sha = _cuda_pack(path, notice=False, licence=f"MIT AND {term}")
    lock = pin(sha, licences=(f"MIT AND {term}",))
    engine_store._check_licences(lock)
    with pytest.raises(LicenceRefusedError, match=re.escape(term)):
        store.install_from_archive(lock, path)
    with pytest.raises(LicenceRefusedError, match=re.escape(term)):
        store.ensure(lock, lambda _lock, _scratch: path)
    assert store.installed() == []


def test_the_windows_pack_scripts_write_the_notice_the_check_reads() -> None:
    name = engine_store.NOTICE_RULES["LicenseRef-Microsoft-VC-Runtime"].file
    tools = Path(__file__).parents[3] / "tools" / "wheel-build"
    # pack_llama.sh writes the notice and check_llama_pack.sh checks it.
    # For mistral.rs one script does each.
    texts = {
        "pack_llama.sh": ((tools / "pack_llama.sh").read_text(encoding="utf-8"), 1),
        "check_llama_pack.sh": (
            (tools / "check_llama_pack.sh").read_text(encoding="utf-8"),
            1,
        ),
        "pack_mistralrs.sh": ((tools / "pack_mistralrs.sh").read_text(encoding="utf-8"), 1),
        "check_mistralrs_pack.sh": (
            (tools / "check_mistralrs_pack.sh").read_text(encoding="utf-8"),
            1,
        ),
    }
    for place, (text, uses) in texts.items():
        assert text.count(name) == uses, place
        assert text.lower().count(name.lower()) == uses, place


@pytest.mark.parametrize("bad", ["../x", "a/b", ".hidden", "", "a b"])
def test_pin_names_cannot_leave_the_engine_directory(bad: str) -> None:
    with pytest.raises(ValueError, match="cannot name an engine directory"):
        PinLock(bad, "1", "cpu", {}, ("MIT",), "a", "server")
    with pytest.raises(ValueError, match="cannot name an engine directory"):
        PinLock("fx", bad, "cpu", {}, ("MIT",), "a", "server")


# Crash steps. A raise runs the cleanup; a kill does not, so each step is tested both ways.


def test_failure_while_unpacking_leaves_nothing_listed(
    store: EngineStore, wheel: tuple[Path, str]
) -> None:
    path, sha = wheel
    with (
        mock.patch.object(engine_store.engine_archive, "unpack", side_effect=OSError("disk")),
        pytest.raises(OSError, match="disk"),
    ):
        store.install_from_archive(pin(sha), path)
    assert store.installed() == []
    assert not (store.root / "fx").exists()


def test_failure_before_the_record_leaves_nothing_listed(
    store: EngineStore, wheel: tuple[Path, str]
) -> None:
    path, sha = wheel
    with (
        mock.patch.object(EngineStore, "_write_record", side_effect=OSError("disk")),
        pytest.raises(OSError, match="disk"),
    ):
        store.install_from_archive(pin(sha), path)
    assert store.installed() == []
    assert not (store.root / "fx").exists()


def test_failure_at_the_rename_leaves_nothing_listed(
    store: EngineStore, wheel: tuple[Path, str]
) -> None:
    path, sha = wheel
    with (
        mock.patch.object(file_replace.os, "replace", side_effect=PermissionError("held")),
        pytest.raises(PermissionError, match="held"),
    ):
        store.install_from_archive(pin(sha), path)
    assert store.installed() == []
    assert not (store.root / "fx").exists()


def test_killed_after_unpack_is_not_listed_and_a_retry_installs(
    store: EngineStore, wheel: tuple[Path, str]
) -> None:
    path, sha = wheel
    stage = store.root / "fx" / ".stage-dead"
    (stage / "bin").mkdir(parents=True)
    assert store.installed() == []
    store.install_from_archive(pin(sha), path)
    assert [e.version for e in store.installed()] == ["1"]


def test_killed_after_the_record_is_not_listed(store: EngineStore, wheel: tuple[Path, str]) -> None:
    _, sha = wheel
    stage = store.root / "fx" / ".stage-dead"
    stage.mkdir(parents=True)
    EngineStore._write_record(stage, pin(sha))
    assert (stage / RECORD_NAME).is_file()
    assert store.installed() == []


def test_build_directory_without_a_record_is_not_listed_and_is_replaced(
    store: EngineStore, wheel: tuple[Path, str]
) -> None:
    path, sha = wheel
    leftover = store.root / "fx" / "1-cpu"
    leftover.mkdir(parents=True)
    (leftover / "partial.bin").write_text("x", encoding="utf-8")
    assert store.installed() == []
    store.install_from_archive(pin(sha), path)
    assert [e.version for e in store.installed()] == ["1"]
    assert not (leftover / "partial.bin").exists()


@pytest.mark.parametrize(
    "content",
    [
        '{"engine": "fx"',
        "[]",
        '{"engine": "fx"}',
        '{"engine":"fx","version":"1","backend":"cpu",'
        '"sha256":"a","licences":5,"installed_at":"t","binary":null}',
    ],
)
def test_unreadable_record_is_not_listed(store: EngineStore, content: str) -> None:
    build = store.root / "fx" / "1-cpu"
    build.mkdir(parents=True)
    (build / RECORD_NAME).write_text(content, encoding="utf-8")
    assert store.installed() == []


def test_record_that_disagrees_with_its_directory_is_not_listed(store: EngineStore) -> None:
    build = store.root / "fx" / "9-cpu"
    build.mkdir(parents=True)
    record = {
        "engine": "fx",
        "version": "1",
        "backend": "cpu",
        "sha256": "a",
        "licences": ["MIT"],
        "installed_at": "t",
        "binary": None,
    }
    (build / RECORD_NAME).write_text(json.dumps(record), encoding="utf-8")
    assert store.installed() == []


def test_hidden_directories_and_loose_files_are_not_listed(
    store: EngineStore, wheel: tuple[Path, str]
) -> None:
    path, sha = wheel
    store.install_from_archive(pin(sha), path)
    (store.root / "packs").mkdir()
    (store.root / "note.txt").write_text("x", encoding="utf-8")
    (store.root / "fx" / "stray.txt").write_text("x", encoding="utf-8")
    (store.root / "fx" / ".trash-1").mkdir()
    assert [e.version for e in store.installed()] == ["1"]


def evil_pack(path: Path, entry: str) -> str:
    """The fx pack with one more member named *entry*; return its sha256."""
    return make_pack(path, extra=[Member("data.txt", "x"), Member(entry, "x")])


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX modes")
@pytest.mark.parametrize("form", ["relative", "absolute"])
def test_wheel_entry_outside_the_stage_is_refused_and_touches_nothing(
    store: EngineStore, tmp_path: Path, form: str
) -> None:
    victim = store.root / "fx" / "victim"
    victim.parent.mkdir(parents=True)
    victim.write_text("keep", encoding="utf-8")
    victim.chmod(0o644)
    entry = "../victim" if form == "relative" else str(victim)
    path = tmp_path / "evil.tar.gz"
    sha = evil_pack(path, entry)
    with pytest.raises(UnsafeArchiveError, match="points outside the engine directory"):
        store.install_from_archive(pin(sha), path)
    assert stat.S_IMODE(victim.stat().st_mode) == 0o644
    assert names(store.root / "fx") == ["victim"]


@pytest.mark.parametrize("entry", ["a/../../x", "\\x", "C:/x", "a\\..\\..\\x"])
def test_other_escaping_entry_forms_are_refused(
    store: EngineStore, tmp_path: Path, entry: str
) -> None:
    path = tmp_path / "evil.tar.gz"
    sha = evil_pack(path, entry)
    with pytest.raises(UnsafeArchiveError):
        store.install_from_archive(pin(sha), path)
    assert_no_build_or_copy(store.root)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX execute bits")
def test_build_whose_binary_lost_its_execute_bit_is_not_installed_and_is_replaced(
    store: EngineStore, wheel: tuple[Path, str]
) -> None:
    path, sha = wheel
    build = store.install_from_archive(pin(sha), path)
    binary = build / "bin" / "server"
    binary.chmod(0o644)
    assert store.installed() == []
    store.install_from_archive(pin(sha), path)
    assert os.access(binary, os.X_OK)
    assert len(store.installed()) == 1


def test_build_whose_binary_is_gone_is_not_installed_and_is_replaced(
    store: EngineStore, wheel: tuple[Path, str]
) -> None:
    path, sha = wheel
    build = store.install_from_archive(pin(sha), path)
    binary = build / "bin" / "server"
    assert store.installed()[0].binary == binary
    binary.unlink()
    assert store.installed() == []
    store.install_from_archive(pin(sha), path)
    assert binary.is_file()
    assert len(store.installed()) == 1


def test_a_pack_without_a_bin_tool_is_refused(store: EngineStore, tmp_path: Path) -> None:
    path = tmp_path / "lib.tar.gz"
    sha = write_archive(path, [Member("data.txt", "x"), pack_json()])
    with pytest.raises(UnsafeArchiveError, match="has no server in its bin directory"):
        store.install_from_archive(pin(sha), path)
    assert store.installed() == []


def test_an_install_of_the_pin_replaces_a_build_from_another_wheel(
    store: EngineStore, wheel: tuple[Path, str], tmp_path: Path
) -> None:
    path, sha = wheel
    store.install_from_archive(pin(sha), path)
    other = tmp_path / "other.tar.gz"
    other_sha = evil_pack(other, "extra.txt")
    with pytest.raises(EngineConflictError, match="Run lilbee engine install fx"):
        store.complete_build(pin(other_sha))
    store.install_from_archive(pin(other_sha), other)
    assert [b.sha256 for b in store.installed()] == [other_sha]
    assert (store.root / "fx" / "1-cpu" / "extra.txt").is_file()
    assert names(store.root / "fx") == ["1-cpu"]


@pytest.mark.parametrize("by_hand", [False, True])
def test_ensure_replaces_a_build_from_another_wheel(
    store: EngineStore, wheel: tuple[Path, str], tmp_path: Path, by_hand: bool
) -> None:
    path, sha = wheel
    store.install_from_archive(pin(sha), path)
    other = tmp_path / "other.tar.gz"
    lock = pin(evil_pack(other, "extra.txt"))
    if by_hand:
        store.pack_path(lock).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(other, store.pack_path(lock))

    build = store.ensure(lock, lambda _lock, _held: other)

    assert (build / "extra.txt").is_file()
    assert store.complete_build(lock) == build


class _Stopped(BaseException):
    """Stands for a process that stops in the middle of a swap."""


def _rebuilt_pack(store: EngineStore, wheel: tuple[Path, str], tmp_path: Path) -> tuple[Path, str]:
    """Install the build of *wheel*, then make a second wheel of the same version."""
    path, sha = wheel
    store.install_from_archive(pin(sha), path)
    other = tmp_path / "other.tar.gz"
    return other, evil_pack(other, "extra.txt")


def _fail_the_new_build(monkeypatch: pytest.MonkeyPatch, fault: BaseException) -> None:
    """Make the rename of the stage folder onto the final name raise *fault*."""
    real = engine_store.replace_past_sharing_refusal

    def replace_unless_stage(source: Path, target: Path) -> None:
        if source.name.startswith(engine_store.STAGE_PREFIX):
            raise fault
        real(source, target)

    monkeypatch.setattr(engine_store, "replace_past_sharing_refusal", replace_unless_stage)


def test_a_replace_that_cannot_rename_the_new_build_keeps_the_old_one(
    store: EngineStore,
    wheel: tuple[Path, str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    other, other_sha = _rebuilt_pack(store, wheel, tmp_path)
    _fail_the_new_build(monkeypatch, PermissionError("held"))

    with pytest.raises(PermissionError, match="held"):
        store.install_from_archive(pin(other_sha), other)

    assert [b.sha256 for b in store.installed()] == [wheel[1]]
    assert names(store.root / "fx") == ["1-cpu"]


def test_a_replace_that_cannot_delete_the_old_build_installs_the_new_one(
    store: EngineStore,
    wheel: tuple[Path, str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    other, other_sha = _rebuilt_pack(store, wheel, tmp_path)
    real = engine_store.delete_tree

    def delete_unless_old(path: Path) -> bool:
        if path.name.startswith(".trash-"):
            raise OSError("cannot delete")
        return real(path)

    with monkeypatch.context() as patched:
        patched.setattr(engine_store, "delete_tree", delete_unless_old)
        store.install_from_archive(pin(other_sha), other)

    assert [b.sha256 for b in store.installed()] == [other_sha]
    [left] = [name for name in names(store.root / "fx") if name != "1-cpu"]
    assert [p.name for p in store.sweep()] == [left]
    assert [b.sha256 for b in store.installed()] == [other_sha]


def test_the_next_start_restores_a_build_whose_replace_stopped(
    store: EngineStore,
    wheel: tuple[Path, str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    other, other_sha = _rebuilt_pack(store, wheel, tmp_path)
    with monkeypatch.context() as patched:
        _fail_the_new_build(patched, _Stopped())
        with pytest.raises(_Stopped):
            store.install_from_archive(pin(other_sha), other)
    assert store.installed() == []
    (store.root / "fx" / ".stage-left").mkdir()

    with caplog.at_level("WARNING"):
        gone = store.sweep()

    assert caplog.messages == []
    assert [p.name for p in gone] == [".stage-left"]
    assert [b.sha256 for b in store.installed()] == [wheel[1]]
    assert names(store.root / "fx") == ["1-cpu"]


def test_a_replace_that_cannot_move_the_old_build_keeps_it(
    store: EngineStore,
    wheel: tuple[Path, str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    other, other_sha = _rebuilt_pack(store, wheel, tmp_path)
    monkeypatch.setattr(Path, "rename", mock.Mock(side_effect=PermissionError("refused")))

    with pytest.raises(engine_store.ReadOnlyFolderError):
        store.install_from_archive(pin(other_sha), other)

    assert [b.sha256 for b in store.installed()] == [wheel[1]]


def _in_use_refusal(retry: str) -> str:
    text = f"Engine fx 1 (cpu) is in use. Stop the engine with 'lilbee engine stop' and {retry}."
    return f"^{re.escape(text)}$"


def _lose_the_rename_to_a_launch(monkeypatch: pytest.MonkeyPatch) -> None:
    """Refuse each rename as Windows does for a launch that opens the build after the probe."""
    launched: list[bool] = []

    def refuse(_source: Path, _target: Path) -> None:
        launched.append(True)
        raise PermissionError("open")

    monkeypatch.setattr(Path, "rename", refuse)
    monkeypatch.setattr(engine_store, "build_in_use", lambda _build: bool(launched))


def test_a_replace_whose_rename_meets_a_launch_says_to_install_again(
    store: EngineStore,
    wheel: tuple[Path, str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    other, other_sha = _rebuilt_pack(store, wheel, tmp_path)
    _lose_the_rename_to_a_launch(monkeypatch)

    refusal = _in_use_refusal("install it again")
    with pytest.raises(engine_store.EngineInUseError, match=refusal):
        store.install_from_archive(pin(other_sha), other)


def test_a_remove_whose_rename_meets_a_launch_says_to_remove_again(
    store: EngineStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    installed_store(store, tmp_path)
    _lose_the_rename_to_a_launch(monkeypatch)

    with pytest.raises(engine_store.EngineInUseError, match=_in_use_refusal("remove it again")):
        store.remove("fx", "1", "cpu", in_use=lambda *_name: False)


def test_a_replace_of_a_build_a_launch_takes_after_the_check_says_to_install_again(
    store: EngineStore,
    wheel: tuple[Path, str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    other, other_sha = _rebuilt_pack(store, wheel, tmp_path)
    taken: list[BuildHolds] = []
    check = _launch_after_the_check(store.root / "fx" / "1-cpu", taken)
    monkeypatch.setattr(engine_store, "launch_uses_engine", check)
    refusal = _in_use_refusal("install it again")
    try:
        with pytest.raises(engine_store.EngineInUseError, match=refusal):
            store.install_from_archive(pin(other_sha), other)
    finally:
        for holds in taken:
            holds.close()

    assert [b.sha256 for b in store.installed()] == [wheel[1]]


def test_an_install_replaces_a_file_in_the_place_of_a_build(
    store: EngineStore, wheel: tuple[Path, str]
) -> None:
    path, sha = wheel
    (store.root / "fx").mkdir(parents=True)
    (store.root / "fx" / "1-cpu").write_text("not a build", encoding="utf-8")

    store.install_from_archive(pin(sha), path)

    assert [b.sha256 for b in store.installed()] == [sha]
    assert names(store.root / "fx") == ["1-cpu"]


def _refuse_unlink_of(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    """Make each delete of a file called *name* fail, as an immutable file does."""
    real = os.unlink

    def unlink(path: str | os.PathLike[str], *, dir_fd: int | None = None) -> None:
        if Path(path).name == name:
            raise PermissionError(errno.EPERM, "Operation not permitted", str(path))
        real(path, dir_fd=dir_fd)

    monkeypatch.setattr(os, "unlink", unlink)


def test_a_file_that_cannot_be_deleted_in_a_build_slot_says_to_make_the_folder_writable(
    store: EngineStore, wheel: tuple[Path, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    path, sha = wheel
    (store.root / "fx").mkdir(parents=True)
    (store.root / "fx" / "1-cpu").write_text("not a build", encoding="utf-8")
    _refuse_unlink_of(monkeypatch, "1-cpu")

    with pytest.raises(engine_store.ReadOnlyFolderError, match="Make it writable"):
        store.install_from_archive(pin(sha), path)


def test_a_half_deleted_old_build_does_not_come_back_after_a_remove(
    store: EngineStore,
    wheel: tuple[Path, str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    other, other_sha = _rebuilt_pack(store, wheel, tmp_path)
    _refuse_unlink_of(monkeypatch, "data.txt")
    store.install_from_archive(pin(other_sha), other)
    store.remove("fx", "1", "cpu", in_use=lambda *_name: False)

    store.sweep()

    assert store.installed() == []
    assert store.damaged() == []
    assert "1-cpu" not in names(store.root / "fx")


@pytest.mark.parametrize("gone", [RECORD_NAME, "bin/server"])
def test_the_next_start_does_not_restore_a_set_aside_build_with_a_part_gone(
    store: EngineStore,
    wheel: tuple[Path, str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    gone: str,
) -> None:
    other, other_sha = _rebuilt_pack(store, wheel, tmp_path)
    with monkeypatch.context() as patched:
        _fail_the_new_build(patched, _Stopped())
        with pytest.raises(_Stopped):
            store.install_from_archive(pin(other_sha), other)
    [aside] = [p for p in (store.root / "fx").iterdir() if p.name.startswith(".old-")]
    (aside / gone).unlink()

    store.sweep()

    assert names(store.root / "fx") == []


@POSIX_DENIES_READS
def test_the_next_start_restores_a_set_aside_build_it_cannot_read(
    store: EngineStore,
    wheel: tuple[Path, str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    other, other_sha = _rebuilt_pack(store, wheel, tmp_path)
    with monkeypatch.context() as patched:
        _fail_the_new_build(patched, _Stopped())
        with pytest.raises(_Stopped):
            store.install_from_archive(pin(other_sha), other)
    [aside] = [p for p in (store.root / "fx").iterdir() if p.name.startswith(".old-")]

    record = aside / RECORD_NAME
    record.chmod(0o000)
    try:
        store.sweep()
        assert names(store.root / "fx") == ["1-cpu"]
    finally:
        (store.root / "fx" / "1-cpu" / RECORD_NAME).chmod(0o644)


def test_the_next_start_restores_a_set_aside_build_whose_record_read_is_refused(
    store: EngineStore,
    wheel: tuple[Path, str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    other, other_sha = _rebuilt_pack(store, wheel, tmp_path)
    with monkeypatch.context() as patched:
        _fail_the_new_build(patched, _Stopped())
        with pytest.raises(_Stopped):
            store.install_from_archive(pin(other_sha), other)
    [aside] = [p for p in (store.root / "fx").iterdir() if p.name.startswith(".old-")]

    record = aside / RECORD_NAME
    real = Path.read_text
    refused: list[Path] = []

    def read_text(path: Path, *args: Any, **kwargs: Any) -> str:
        if path == record:
            refused.append(path)
            raise PermissionError(errno.EACCES, "Permission denied", str(path))
        return real(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read_text)
    store.sweep()

    assert refused == [record]
    assert names(store.root / "fx") == ["1-cpu"]


_LIBRARY = "bin/liba.so"


def _stop_in_the_delete_of_the_old_build(monkeypatch: pytest.MonkeyPatch) -> None:
    """Delete the library of the old build, then stop the process."""
    real = engine_store.delete_tree

    def delete(path: Path) -> bool:
        if not path.name.startswith((".old-", ".trash-")):
            return real(path)
        (path / _LIBRARY).unlink()
        raise _Stopped()

    monkeypatch.setattr(engine_store, "delete_tree", delete)


@pytest.fixture
def two_packs(store: EngineStore, tmp_path: Path) -> tuple[Path, str]:
    """Install a build with a library, then make a second pack of the same version."""
    old = tmp_path / "old.tar.gz"
    store.install_from_archive(pin(make_pack(old, extra=[program(_LIBRARY, "old")])), old)
    new = tmp_path / "new.tar.gz"
    return new, make_pack(new, extra=[program(_LIBRARY, "new")])


def test_a_replace_that_stops_in_its_delete_leaves_no_build_to_restore(
    store: EngineStore, two_packs: tuple[Path, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    path, sha = two_packs
    with monkeypatch.context() as patched:
        _stop_in_the_delete_of_the_old_build(patched)
        with pytest.raises(_Stopped):
            store.install_from_archive(pin(sha), path)

    store.remove("fx", "1", "cpu", in_use=lambda *_name: False)
    store.sweep()

    assert names(store.root / "fx") == []


def test_a_start_that_stops_in_the_delete_of_an_old_build_leaves_no_build_to_restore(
    store: EngineStore,
    two_packs: tuple[Path, str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path, sha = two_packs
    old = tmp_path / "old-build"
    shutil.copytree(store.root / "fx" / "1-cpu", old)
    store.install_from_archive(pin(sha), path)
    old.rename(store.root / "fx" / ".old-0123abcd-1-cpu")
    with monkeypatch.context() as patched:
        _stop_in_the_delete_of_the_old_build(patched)
        with pytest.raises(_Stopped):
            store.sweep()

    store.remove("fx", "1", "cpu", in_use=lambda *_name: False)
    store.sweep()

    assert names(store.root / "fx") == []


def test_an_old_build_that_cannot_take_a_trash_name_stays_whole(
    store: EngineStore,
    two_packs: tuple[Path, str],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    path, sha = two_packs
    real = Path.rename

    def rename(source: Path, target: Path) -> Path:
        if Path(target).name.startswith(".trash-"):
            raise PermissionError("held")
        return real(source, target)

    monkeypatch.setattr(Path, "rename", rename)
    with caplog.at_level("WARNING"):
        store.install_from_archive(pin(sha), path)
        swept = store.sweep()

    [aside] = [p for p in (store.root / "fx").iterdir() if p.name.startswith(".old-")]
    assert swept == []
    assert (aside / _LIBRARY).read_text(encoding="utf-8") == "old"
    assert [b.sha256 for b in store.installed()] == [sha]
    stays = f"lilbee cannot delete {aside}. Correct its permissions; the next start removes it."
    assert caplog.messages == [stays, stays]


def test_a_remove_discards_the_set_aside_builds_of_its_slot_only(
    store: EngineStore,
    two_packs: tuple[Path, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path, sha = two_packs
    real = Path.rename

    def rename(source: Path, target: Path) -> Path:
        if Path(target).name.startswith(".trash-"):
            raise PermissionError("held")
        return real(source, target)

    with monkeypatch.context() as patched:
        patched.setattr(Path, "rename", rename)
        store.install_from_archive(pin(sha), path)
    other_slot = store.root / "fx" / ".old-0123abcd-2-cpu"
    other_slot.mkdir()

    store.remove("fx", "1", "cpu", in_use=lambda *_name: False)

    assert names(store.root / "fx") == [other_slot.name]
    store.sweep()
    assert store.installed() == []


_STRAY_ASIDES = [
    ".old-x",
    ".old-",
    ".old-0123abcd-",
    pytest.param(
        ".old-0123abcd-.",
        marks=pytest.mark.skipif(sys.platform == "win32", reason="Windows drops the last dot"),
    ),
]


@pytest.mark.parametrize("stray", _STRAY_ASIDES)
def test_a_remove_leaves_a_folder_whose_name_gives_no_build(
    store: EngineStore, tmp_path: Path, stray: str
) -> None:
    installed_store(store, tmp_path)
    (store.root / "fx" / stray).mkdir()

    store.remove("fx", "1", "cpu", in_use=lambda *_name: False)

    assert names(store.root / "fx") == [stray]


@pytest.mark.parametrize("stray", _STRAY_ASIDES)
def test_a_start_leaves_a_folder_whose_name_gives_no_build(
    store: EngineStore, tmp_path: Path, stray: str
) -> None:
    installed_store(store, tmp_path)
    (store.root / "fx" / stray).mkdir()
    (store.root / "fx" / ".stage-left").mkdir()

    gone = store.sweep()

    assert [path.name for path in gone] == [".stage-left"]
    assert names(store.root / "fx") == [stray, "1-cpu"]


def test_a_start_keeps_a_build_with_a_name_longer_than_a_set_aside_mark(
    store: EngineStore, tmp_path: Path
) -> None:
    installed_store(store, tmp_path, ("20261226.1234",))

    assert store.sweep() == []

    assert [build.version for build in store.installed()] == ["20261226.1234"]


def test_a_remove_names_the_build_of_a_set_aside_folder_in_use(
    store: EngineStore, tmp_path: Path
) -> None:
    installed_store(store, tmp_path)
    aside = store.root / "fx" / ".old-0123abcd-1-cpu"
    shutil.copytree(store.root / "fx" / "1-cpu", aside)
    holds = BuildHolds([aside])
    try:
        with pytest.raises(engine_store.EngineInUseError, match=_in_use_refusal("remove it again")):
            store.remove("fx", "1", "cpu", in_use=lambda *_name: False)
    finally:
        holds.close()
    assert names(store.root / "fx") == [aside.name, "1-cpu"]


def test_a_remove_whose_rename_of_a_set_aside_folder_meets_a_launch_names_its_build(
    store: EngineStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    installed_store(store, tmp_path)
    aside = store.root / "fx" / ".old-0123abcd-1-cpu"
    shutil.copytree(store.root / "fx" / "1-cpu", aside)
    _lose_the_rename_to_a_launch(monkeypatch)

    with pytest.raises(engine_store.EngineInUseError, match=_in_use_refusal("remove it again")):
        store.remove("fx", "1", "cpu", in_use=lambda *_name: False)


@pytest.mark.parametrize("copies", [1, 2])
def test_a_remove_deletes_a_build_that_a_stopped_replace_left_only_aside(
    store: EngineStore, tmp_path: Path, copies: int
) -> None:
    installed_store(store, tmp_path)
    build = store.root / "fx" / "1-cpu"
    for mark in ("0123abcd", "4567cdef")[:copies]:
        shutil.copytree(build, store.root / "fx" / f".old-{mark}-1-cpu")
    shutil.rmtree(build)

    store.remove("fx", "1", "cpu", in_use=lambda *_name: False)

    assert names(store.root / "fx") == []
    store.sweep()
    assert store.installed() == []


def test_a_remove_of_a_set_aside_folder_with_no_record_says_not_installed(
    store: EngineStore,
) -> None:
    aside = store.root / "fx" / ".old-0123abcd-1-cpu"
    aside.mkdir(parents=True)

    with pytest.raises(engine_store.EngineNotInstalledError, match="is not installed"):
        store.remove("fx", "1", "cpu", in_use=lambda *_name: False)

    store.sweep()
    assert store.installed() == []
    assert not aside.exists()


@pytest.mark.skipif(sys.platform == "win32", reason="symlinks need privileges on Windows")
def test_a_remove_through_an_engine_folder_link_keeps_the_folders_of_its_target(
    store: EngineStore, tmp_path: Path
) -> None:
    outside = tmp_path / "keep"
    (outside / "1-cpu").mkdir(parents=True)
    (outside / ".old-0123abcd-1-cpu").mkdir()
    store.root.mkdir()
    (store.root / "fx").symlink_to(outside, target_is_directory=True)

    store.remove("fx", "1", "cpu", in_use=lambda *_name: False)

    assert not os.path.lexists(store.root / "fx")
    assert names(outside) == [".old-0123abcd-1-cpu", "1-cpu"]


def rewrite_record(build: Path, binary: str) -> None:
    record = json.loads((build / RECORD_NAME).read_text(encoding="utf-8"))
    record["binary"] = binary
    (build / RECORD_NAME).write_text(json.dumps(record), encoding="utf-8")


@pytest.mark.parametrize("form", ["relative", "absolute", "symlink"])
def test_recorded_binary_outside_the_build_is_not_installed(
    store: EngineStore, wheel: tuple[Path, str], tmp_path: Path, form: str
) -> None:
    if form == "symlink" and sys.platform == "win32":
        pytest.skip("symlinks need privileges on Windows")
    path, sha = wheel
    build = store.install_from_archive(pin(sha), path)
    outside = tmp_path / "outside_file"
    outside.write_text("x", encoding="utf-8")
    outside.chmod(0o755)
    if form == "symlink":
        (build / "link").symlink_to(outside)
    recorded = {"relative": "../../../outside_file", "absolute": str(outside), "symlink": "link"}
    rewrite_record(build, recorded[form])
    assert store.installed() == []


@pytest.mark.skipif(sys.platform == "win32", reason="symlinks need privileges on Windows")
def test_a_binary_that_is_a_symlink_loop_is_a_damaged_build(
    store: EngineStore, tmp_path: Path
) -> None:
    sha = installed_store(store, tmp_path, ("1", "2"))
    binary = store.root / "fx" / "1-cpu" / "bin" / "server"
    binary.unlink()
    binary.symlink_to(binary.with_name("other"))
    binary.with_name("other").symlink_to(binary)
    assert [b.version for b in store.installed()] == ["2"]
    assert store.complete_build(pin(sha)) is None
    assert [p.name for *_, p in store.build_dirs()] == ["1-cpu", "2-cpu"]
    gone = store.prune(keep={("fx", "2", "cpu")}, in_use=lambda *_: False)
    assert [p.name for p in gone] == ["1-cpu"]
    assert names(store.root / "fx") == ["2-cpu"]


@pytest.mark.skipif(sys.platform == "win32", reason="symlinks need privileges on Windows")
def test_a_binary_that_links_to_a_file_inside_the_build_is_usable(
    store: EngineStore, tmp_path: Path
) -> None:
    installed_store(store, tmp_path)
    binary = store.root / "fx" / "1-cpu" / "bin" / "server"
    binary.rename(binary.with_name("real"))
    binary.symlink_to("real")
    assert [b.version for b in store.installed()] == ["1"]


def test_a_pack_whose_tool_is_a_symlink_is_refused(store: EngineStore, tmp_path: Path) -> None:
    path = tmp_path / "link.tar.gz"
    link = Member("bin/server", kind=Kind.SYMLINK, link="/bin/sh")
    sha = write_archive(path, [link, pack_json()])
    with pytest.raises(UnsafeArchiveError, match="which is not a regular file"):
        store.install_from_archive(pin(sha), path)
    assert_no_build_or_copy(store.root)


# --- removal, prune, sweep ---------------------------------------------------------------


def installed_store(store: EngineStore, tmp_path: Path, versions: tuple[str, ...] = ("1",)) -> str:
    path = tmp_path / "fx.tar.gz"
    sha = make_fx(path)
    for version in versions:
        store.install_from_archive(pin(sha, version=version), path)
    return sha


def test_remove_refuses_a_build_in_use_and_keeps_it(store: EngineStore, tmp_path: Path) -> None:
    installed_store(store, tmp_path)
    with pytest.raises(engine_store.EngineInUseError, match="lilbee engine stop"):
        store.remove("fx", "1", "cpu", in_use=lambda *_: True)
    assert (store.root / "fx" / "1-cpu" / RECORD_NAME).is_file()


def _damage_build(store: EngineStore, tmp_path: Path) -> Path:
    installed_store(store, tmp_path)
    build = store.root / "fx" / "1-cpu"
    (build / RECORD_NAME).unlink()
    (build / "survivor.txt").write_text("held", encoding="utf-8")
    return build


@pytest.mark.parametrize("route", ["wheel", "fetch"])
def test_install_refuses_to_replace_a_damaged_build_while_a_launch_holds_it(
    route: str, store: EngineStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    build = _damage_build(store, tmp_path)
    path = tmp_path / "fx.tar.gz"
    lock = pin(hashlib.sha256(path.read_bytes()).hexdigest())
    seen: list[tuple[Path, str, str, str]] = []
    monkeypatch.setattr(
        engine_store, "launch_uses_engine", lambda *build_name: seen.append(build_name) or True
    )
    install = {
        "wheel": lambda: store.install_from_archive(lock, path),
        "fetch": lambda: store.ensure(lock, lambda _pin, _scratch: path),
    }[route]
    with pytest.raises(engine_store.EngineInUseError, match="lilbee engine stop"):
        install()
    assert seen == [(store.root, "fx", "1", "cpu")]
    assert (build / "survivor.txt").is_file()


def test_install_reads_no_hold_when_the_build_is_absent(
    store: EngineStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "fx.tar.gz"
    sha = make_fx(path)
    monkeypatch.setattr(engine_store, "launch_uses_engine", lambda *_: True)
    store.install_from_archive(pin(sha), path)
    assert len(store.installed()) == 1


def test_remove_deletes_an_idle_build(store: EngineStore, tmp_path: Path) -> None:
    installed_store(store, tmp_path)
    seen: list[tuple[str, str, str]] = []
    store.remove("fx", "1", "cpu", in_use=lambda e, v, b: seen.append((e, v, b)) or False)
    assert seen == [("fx", "1", "cpu")]
    assert names(store.root / "fx") == []
    assert store.installed() == []


def test_remove_leaves_a_locked_folder_in_trash_and_the_sweep_takes_it(
    store: EngineStore, tmp_path: Path
) -> None:
    installed_store(store, tmp_path)
    with mock.patch.object(engine_store.shutil, "rmtree"):
        store.remove("fx", "1", "cpu", in_use=lambda *_: False)
    left = names(store.root / "fx")
    assert len(left) == 1
    assert left[0].startswith(".trash-")
    assert store.installed() == []
    assert [p.name for p in store.sweep()] == left
    assert names(store.root / "fx") == []


@POSIX_DENIES_READS
def test_remove_names_the_trash_that_stays_after_the_retry(
    store: EngineStore, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    installed_store(store, tmp_path)
    locked = store.root / "fx" / "1-cpu" / "locked"
    (locked / "inner").mkdir(parents=True)
    locked.chmod(0)
    with caplog.at_level("WARNING"):
        store.remove("fx", "1", "cpu", in_use=lambda *_: False)
    left = names(store.root / "fx")
    trash = store.root / "fx" / left[0]
    (trash / "locked").chmod(0o755)
    assert left[0].startswith(".trash-")
    assert caplog.messages == [
        f"lilbee cannot delete {trash}. Correct its permissions; the next start removes it."
    ]
    assert store.installed() == []
    assert [p.name for p in store.sweep()] == left


def test_remove_refuses_the_bundled_engine(store: EngineStore) -> None:
    with pytest.raises(engine_store.BundledEngineError, match="inside the executable"):
        store.remove("llama.cpp", "bundled", "bundled", in_use=lambda *_: False)


def test_remove_reports_a_build_that_is_not_installed(store: EngineStore) -> None:
    with pytest.raises(engine_store.EngineNotInstalledError, match="fx 7"):
        store.remove("fx", "7", "cpu", in_use=lambda *_: False)


@pytest.mark.parametrize("bad", ["../x", "a/b", "", ".hidden", "a b"])
def test_remove_refuses_a_name_that_could_leave_the_root(
    store: EngineStore, tmp_path: Path, bad: str
) -> None:
    victim = tmp_path / "engines" / "x"
    victim.mkdir(parents=True)
    with pytest.raises(engine_store.StorePathError):
        store.remove(bad, "1", "cpu", in_use=lambda *_: False)
    with pytest.raises(engine_store.StorePathError):
        store.remove("fx", bad, "cpu", in_use=lambda *_: False)
    assert victim.is_dir()


def test_remove_unlinks_a_build_folder_link_out_of_the_root_and_keeps_its_target(
    store: EngineStore, tmp_path: Path
) -> None:
    outside = tmp_path / "keep"
    outside.mkdir()
    (outside / "file.txt").write_text("data", encoding="utf-8")
    (store.root / "fx").mkdir(parents=True)
    (store.root / "fx" / "1-cpu").symlink_to(outside, target_is_directory=True)
    store.remove("fx", "1", "cpu", in_use=lambda *_: False)
    assert names(store.root / "fx") == []
    assert names(outside) == ["file.txt"]
    assert (outside / "file.txt").read_text(encoding="utf-8") == "data"


def test_prune_keeps_the_release_pin_and_the_pin_in_use(store: EngineStore, tmp_path: Path) -> None:
    installed_store(store, tmp_path, ("1", "2", "3"))
    gone = store.prune(keep={("fx", "3", "cpu")}, in_use=lambda e, v, b: v == "2")
    assert [p.name for p in gone] == ["1-cpu"]
    assert [b.version for b in store.installed()] == ["2", "3"]


def test_prune_skips_a_build_it_cannot_delete(store: EngineStore, tmp_path: Path) -> None:
    installed_store(store, tmp_path, ("1",))
    with mock.patch.object(EngineStore, "remove", side_effect=OSError("busy")):
        assert store.prune(keep={("fx", "9", "cpu")}, in_use=lambda *_: False) == []
    assert [b.version for b in store.installed()] == ["1"]


_HOLD = textwrap.dedent(
    """
    import sys
    from pathlib import Path
    from lilbee.core.security import file_lock

    with file_lock(Path(sys.argv[1]), 30):
        print("held", flush=True)
        sys.stdin.readline()
    """
)


def hold_lock(tmp_path: Path, lock_path: Path) -> subprocess.Popen[str]:
    script = tmp_path / "hold.py"
    script.write_text(_HOLD, encoding="utf-8")
    child = subprocess.Popen(
        [sys.executable, str(script), str(lock_path)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    )
    assert child.stdout is not None
    assert child.stdout.readline().strip() == "held"
    return child


def release(child: subprocess.Popen[str]) -> None:
    assert child.stdin is not None
    child.stdin.write("\n")
    child.stdin.flush()
    child.wait(timeout=30)


def test_sweep_removes_leftovers_that_no_install_holds_however_new(
    store: EngineStore, tmp_path: Path
) -> None:
    installed_store(store, tmp_path)
    for leftover in (".stage-aa", ".trash-bb"):
        (store.root / "fx" / leftover).mkdir()
        (store.root / "fx" / leftover / "f").write_text("x", encoding="utf-8")
    (store.root / ".download-cc").mkdir()
    (store.root / "packs").mkdir()
    (store.root / "packs" / "fx-1-cpu.tar.gz").write_text("pack", encoding="utf-8")
    gone = store.sweep()
    assert sorted(p.name for p in gone) == [".download-cc", ".stage-aa", ".trash-bb"]
    assert names(store.root / "fx") == ["1-cpu"]
    assert (store.root / "packs" / "fx-1-cpu.tar.gz").is_file()
    assert len(store.installed()) == 1


def test_sweep_keeps_the_stage_of_an_install_that_holds_the_engine_lock(
    store: EngineStore, tmp_path: Path
) -> None:
    (store.root / "fx" / ".stage-live").mkdir(parents=True)
    (store.root / "other" / ".stage-dead").mkdir(parents=True)
    child = hold_lock(tmp_path, store.root / ".locks" / "fx")
    try:
        gone = store.sweep()
        assert [p.name for p in gone] == [".stage-dead"]
        assert (store.root / "fx" / ".stage-live").is_dir()
    finally:
        release(child)
    assert [p.name for p in store.sweep()] == [".stage-live"]


def test_sweep_keeps_the_download_folder_of_a_live_install(
    store: EngineStore, tmp_path: Path
) -> None:
    (store.root / ".download-live").mkdir(parents=True)
    (store.root / ".download-live" / "part").write_text("x", encoding="utf-8")
    child = hold_lock(tmp_path, store.root / ".locks" / ".download-live")
    try:
        assert store.sweep() == []
        assert (store.root / ".download-live" / "part").is_file()
    finally:
        release(child)
    assert [p.name for p in store.sweep()] == [".download-live"]
    assert not (store.root / ".locks" / ".download-live.lock").exists()


def test_sweep_ignores_a_root_that_does_not_exist(store: EngineStore) -> None:
    assert store.sweep() == []


def test_sweep_unlinks_a_stage_link_out_of_the_root_and_keeps_its_target(
    store: EngineStore, tmp_path: Path
) -> None:
    outside = tmp_path / "keep"
    outside.mkdir()
    (outside / "file.txt").write_text("data", encoding="utf-8")
    (store.root / "fx").mkdir(parents=True)
    (store.root / "fx" / ".stage-link").symlink_to(outside, target_is_directory=True)
    assert store.sweep() == [store.root / "fx" / ".stage-link"]
    assert names(store.root / "fx") == []
    assert (outside / "file.txt").read_text(encoding="utf-8") == "data"


def test_sweep_unlinks_a_download_link_out_of_the_root_and_keeps_its_target(
    store: EngineStore, tmp_path: Path
) -> None:
    outside = tmp_path / "keep"
    outside.mkdir()
    (outside / "file.txt").write_text("data", encoding="utf-8")
    store.root.mkdir()
    (store.root / ".download-link").symlink_to(outside, target_is_directory=True)
    assert store.sweep() == [store.root / ".download-link"]
    assert not os.path.lexists(store.root / ".download-link")
    assert (outside / "file.txt").read_text(encoding="utf-8") == "data"


def test_sweep_does_not_follow_an_engine_link_out_of_the_root(
    store: EngineStore, tmp_path: Path
) -> None:
    outside = tmp_path / "keep"
    (outside / ".stage-x").mkdir(parents=True)
    (outside / ".stage-x" / "file.txt").write_text("data", encoding="utf-8")
    (outside / ".trash-y").mkdir()
    store.root.mkdir()
    (store.root / "fx").symlink_to(outside, target_is_directory=True)
    assert store.sweep() == []
    assert (outside / ".stage-x" / "file.txt").read_text(encoding="utf-8") == "data"
    assert (outside / ".trash-y").is_dir()


def test_sweep_unlinks_the_leftover_links_and_clears_the_leftover_folders(
    store: EngineStore, tmp_path: Path
) -> None:
    outside = tmp_path / "keep"
    outside.mkdir()
    (outside / "file.txt").write_text("data", encoding="utf-8")
    engine = store.root / "fx"
    (engine / ".stage-real").mkdir(parents=True)
    (engine / ".trash-real").mkdir()
    (engine / ".stage-link").symlink_to(outside, target_is_directory=True)
    (engine / ".trash-link").symlink_to(outside, target_is_directory=True)
    gone = store.sweep()
    assert sorted(p.name for p in gone) == [
        ".stage-link",
        ".stage-real",
        ".trash-link",
        ".trash-real",
    ]
    assert names(engine) == []
    assert names(outside) == ["file.txt"]
    assert (outside / "file.txt").read_text(encoding="utf-8") == "data"


def test_prune_refuses_an_empty_keep_set(store: EngineStore, tmp_path: Path) -> None:
    installed_store(store, tmp_path, ("1", "2"))
    with pytest.raises(ValueError, match="at least one build to keep"):
        store.prune(keep=set(), in_use=lambda *_: False)
    assert [b.version for b in store.installed()] == ["1", "2"]


def test_ensure_holds_a_download_lock_while_it_fetches(
    store: EngineStore, wheel: tuple[Path, str]
) -> None:
    path, sha = wheel
    during: list[list[Path]] = []
    lock_files: list[list[str]] = []

    def fetch(lock: PinLock, dest: Path) -> Path:
        dest.mkdir(parents=True)
        during.append(store.sweep())
        lock_files.append(sorted(p.name for p in (store.root / ".locks").iterdir()))
        return path

    store.ensure(pin(sha), fetch)
    assert during == [[]]
    assert names(store.root) == [".locks", ".partial", "fx"]
    assert lock_files == [[f"partial-{sha[:16]}.lock"]]
    assert list((store.root / PARTIAL_DIR / "fx-cpu").iterdir()) == []


def test_sweep_engines_ignores_a_relative_models_dir(tmp_path: Path, monkeypatch) -> None:
    (tmp_path / "engines" / "fx" / ".stage-x").mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    assert engine_store.sweep_engines(Path("models")) == []
    assert (tmp_path / "engines" / "fx" / ".stage-x").is_dir()


def test_sweep_engines_sweeps_the_folder_beside_the_models(tmp_path: Path) -> None:
    (tmp_path / "engines" / "fx" / ".stage-x").mkdir(parents=True)
    gone = engine_store.sweep_engines(tmp_path / "models")
    assert [p.name for p in gone] == [".stage-x"]


def test_sweep_engines_is_a_no_op_with_nothing_installed(tmp_path: Path) -> None:
    assert engine_store.sweep_engines(tmp_path / "models") == []
    assert names(tmp_path) == []


def test_a_build_is_in_use_while_a_process_holds_its_in_use_file(tmp_path: Path) -> None:
    build = tmp_path / "engines" / "fx" / "2-cpu"
    build.mkdir(parents=True)
    assert engine_store.launch_uses_engine(tmp_path / "engines", "fx", "2", "cpu") is False
    holds = BuildHolds([build])
    try:
        assert engine_store.launch_uses_engine(tmp_path / "engines", "fx", "2", "cpu") is True
        assert engine_store.launch_uses_engine(tmp_path / "engines", "fx", "1", "cpu") is False
        assert engine_store.launch_uses_engine(tmp_path / "engines", "fx", "2", "cuda") is False
    finally:
        holds.close()
    assert engine_store.launch_uses_engine(tmp_path / "engines", "fx", "2", "cpu") is False


def test_a_detached_engine_keeps_its_build_in_use_after_the_launcher_closes_its_copy(
    tmp_path: Path,
) -> None:
    """The case of two config roots: the launcher is gone and the engine still runs."""
    build = tmp_path / "engines" / "fx" / "2-cpu"
    build.mkdir(parents=True)
    holds = BuildHolds([build])
    engine = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"], **holds.spawn_kwargs
    )
    holds.close()
    try:
        assert engine_store.launch_uses_engine(tmp_path / "engines", "fx", "2", "cpu") is True
    finally:
        engine.kill()
        engine.wait()
    assert engine_store.launch_uses_engine(tmp_path / "engines", "fx", "2", "cpu") is False


def test_builds_run_by_names_each_store_build_once(tmp_path: Path) -> None:
    root = tmp_path / "engines"
    outside = tmp_path / "other" / "fx" / "1-cpu" / "bin" / "srv"
    builds = builds_run_by(
        root,
        [
            root / "fx" / "2-cpu" / "bin" / "srv",
            root / "fx" / "2-cpu" / "bin" / "tool",
            root / "fx" / "2-cpu-old" / "srv",
            root / "fx" / "2-cpu",
            root / "fx" / "3-cpu" / ".." / "4-cpu" / "srv",
            outside,
        ],
    )
    assert builds == [root / "fx" / "2-cpu", root / "fx" / "2-cpu-old", root / "fx" / "4-cpu"]


def test_holds_for_no_build_hand_nothing_to_the_child() -> None:
    holds = BuildHolds([])
    assert holds.spawn_kwargs == {}
    holds.close()


def test_a_build_slot_that_is_a_file_is_not_in_use(tmp_path: Path) -> None:
    slot = tmp_path / "fx" / "2-cpu"
    slot.parent.mkdir()
    slot.write_text("damage", encoding="utf-8")
    assert engine_store.build_in_use(slot) is False


def test_a_hold_the_system_refuses_raises_and_closes_the_holds_it_took(tmp_path: Path) -> None:
    taken, refused = tmp_path / "fx" / "1-cpu", tmp_path / "fx" / "2-cpu"
    taken.mkdir(parents=True)
    refused.mkdir()
    first = build_use._hold(taken / build_use.IN_USE_NAME)
    with (
        mock.patch.object(build_use, "_hold", side_effect=[first, OSError("no")]),
        pytest.raises(OSError, match="no"),
    ):
        BuildHolds([taken, refused])
    assert engine_store.build_in_use(taken) is False


def test_a_launch_of_a_removed_build_names_the_engine_and_closes_the_holds_it_took(
    tmp_path: Path,
) -> None:
    taken = tmp_path / "fx" / "1-cpu"
    taken.mkdir(parents=True)
    with pytest.raises(ProviderError, match=r"^Engine fx 2 \(cpu\) is being removed\."):
        BuildHolds([taken, tmp_path / "fx" / "2-cpu"])
    assert engine_store.build_in_use(taken) is False


@pytest.mark.skipif(sys.platform == "win32", reason="Windows refuses the rename instead")
def test_a_launch_while_a_remove_holds_the_build_names_the_engine(tmp_path: Path) -> None:
    build = tmp_path / "fx" / "2-cpu"
    build.mkdir(parents=True)
    with (
        build_use.removing(build),
        pytest.raises(ProviderError, match=r"^Engine fx 2 \(cpu\) is being removed\.") as raised,
    ):
        BuildHolds([build])
    assert client_text(raised.value) == str(raised.value)
    assert engine_store.build_in_use(build) is False


def test_a_remove_cannot_hold_a_build_an_engine_holds(tmp_path: Path) -> None:
    build = tmp_path / "fx" / "2-cpu"
    build.mkdir(parents=True)
    holds = BuildHolds([build])
    try:
        with pytest.raises(build_use.BuildInUseError), build_use.removing(build):
            pass
    finally:
        holds.close()


def test_a_launch_of_a_removed_router_build_names_it_with_no_backend(tmp_path: Path) -> None:
    (tmp_path / "router").mkdir()
    with pytest.raises(ProviderError, match=r"^Engine router v272 is being removed\."):
        BuildHolds([tmp_path / "router" / "v272"])


def test_install_makes_the_in_use_file_of_the_build(store: EngineStore, tmp_path: Path) -> None:
    installed_store(store, tmp_path)
    assert (store.root / "fx" / "1-cpu" / build_use.IN_USE_NAME).is_file()


def test_remove_deletes_an_older_build_with_no_in_use_file(
    store: EngineStore, tmp_path: Path
) -> None:
    installed_store(store, tmp_path)
    (store.root / "fx" / "1-cpu" / build_use.IN_USE_NAME).unlink()
    store.remove("fx", "1", "cpu", in_use=lambda *_name: False)
    assert names(store.root / "fx") == []


@pytest.mark.skipif(
    sys.platform == "win32" or os.geteuid() == 0, reason="folder modes do not bind this user"
)
def test_remove_of_an_older_read_only_build_names_the_folder_and_writes_nothing(
    store: EngineStore, tmp_path: Path
) -> None:
    installed_store(store, tmp_path)
    build = store.root / "fx" / "1-cpu"
    (build / build_use.IN_USE_NAME).unlink()
    for folder in (build, build.parent):
        folder.chmod(0o555)
    try:
        with pytest.raises(engine_store.ReadOnlyFolderError):
            store.remove("fx", "1", "cpu", in_use=lambda *_name: False)
    finally:
        for folder in (build.parent, build):
            folder.chmod(0o755)
    assert (build / RECORD_NAME).is_file()
    assert not (build / build_use.IN_USE_NAME).exists()


def test_a_remove_whose_rename_meets_a_launch_names_the_engine(
    store: EngineStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Windows refuses the rename while a launch holds the file it opened after the probe.
    installed_store(store, tmp_path)
    monkeypatch.setattr(Path, "rename", mock.Mock(side_effect=PermissionError("open")))
    monkeypatch.setattr(engine_store, "build_in_use", lambda _build: True)
    with pytest.raises(engine_store.EngineInUseError, match=r"^Engine fx 1 \(cpu\) is in use\."):
        store.remove("fx", "1", "cpu", in_use=lambda *_name: False)


def test_a_remove_whose_rename_is_refused_with_no_launch_names_the_folder(
    store: EngineStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A refusal from the system on every platform, without folder modes, which Windows lacks.
    installed_store(store, tmp_path)
    monkeypatch.setattr(Path, "rename", mock.Mock(side_effect=PermissionError("refused")))
    monkeypatch.setattr(engine_store, "build_in_use", lambda _build: False)
    with pytest.raises(
        engine_store.ReadOnlyFolderError,
        match=r"^lilbee cannot change the engine folder .*fx\. Make it writable",
    ):
        store.remove("fx", "1", "cpu", in_use=lambda *_name: False)
    assert (store.root / "fx" / "1-cpu" / RECORD_NAME).is_file()


def _refuse_the_engines_folder(store: EngineStore, monkeypatch: pytest.MonkeyPatch) -> None:
    """Make each read of the engines folder fail as a denied read does, on every platform."""
    real = engine_store._entries

    def entries(folder: Path, engine: str) -> list[os.DirEntry[str]]:
        if Path(folder) == store.root:
            raise engine_store.EngineFolderError(folder, engine, PermissionError(13, "denied"))
        return real(folder, engine)

    monkeypatch.setattr(engine_store, "_entries", entries)


def test_an_unreadable_engines_folder_is_listed_as_damage_with_its_fix(
    store: EngineStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    _refuse_the_engines_folder(store, monkeypatch)
    (damage,) = store.damaged()
    assert damage.folder == store.root
    assert str(damage) == (
        f"lilbee cannot read the engines folder {store.root}. Correct its "
        "permissions and run the command again."
    )


def test_a_sweep_of_an_unreadable_engines_folder_removes_nothing_and_warns(
    store: EngineStore, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    _refuse_the_engines_folder(store, monkeypatch)
    with caplog.at_level("WARNING", logger=engine_store.__name__):
        assert store.sweep() == []
    (record,) = caplog.records
    assert record.getMessage().startswith(f"The engine sweep cannot clear {store.root}: ")


def test_a_build_whose_read_fails_raises_from_the_complete_build_check(
    store: EngineStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sha = installed_store(store, tmp_path)
    lock = pin(sha)
    fault = engine_store.EngineFolderError(store.build_dir(lock), "fx", OSError(5, "I/O error"))
    monkeypatch.setattr(engine_store, "_builds", lambda _engine: [(store.build_dir(lock), fault)])
    with pytest.raises(engine_store.EngineFolderError) as raised:
        store.complete_build(lock)
    assert raised.value is fault


def test_a_folder_that_stays_in_a_read_only_parent_names_the_parent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    # The delete leaves the folder and the parent refuses writes, as folder modes or a
    # Windows ACL make it; the simulation runs on every platform.
    folder = tmp_path / "parent" / "build"
    folder.mkdir(parents=True)
    monkeypatch.setattr(engine_store.shutil, "rmtree", lambda *_args, **_kwargs: None)
    with monkeypatch.context() as patch, caplog.at_level("WARNING", logger=engine_store.__name__):
        patch.setattr(engine_store.os, "access", lambda *_args: False)
        assert engine_store.delete_tree(folder) is False
    assert [r.getMessage() for r in caplog.records] == [
        f"The folder {folder.parent} is read-only, so {folder} stays. "
        "Make it writable; the next start removes it."
    ]


def test_a_remove_of_a_missing_build_raises_the_file_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError), build_use.removing(tmp_path / "gone"):
        pass


def _launch_after_the_check(build: Path, taken: list[BuildHolds]) -> Callable[..., bool]:
    """An in-use check that answers free, then a launch takes the build at once."""

    def check(*_name: object) -> bool:
        taken.append(BuildHolds([build]))
        return False

    return check


def test_remove_keeps_a_build_a_launch_takes_after_the_check(
    store: EngineStore, tmp_path: Path
) -> None:
    installed_store(store, tmp_path)
    build = store.root / "fx" / "1-cpu"
    taken: list[BuildHolds] = []
    try:
        with pytest.raises(engine_store.EngineInUseError, match=r"Engine fx 1 \(cpu\) is in use"):
            store.remove("fx", "1", "cpu", in_use=_launch_after_the_check(build, taken))
    finally:
        for holds in taken:
            holds.close()
    assert (build / RECORD_NAME).is_file()


def test_install_keeps_a_damaged_build_a_launch_takes_after_the_check(
    store: EngineStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    build = _damage_build(store, tmp_path)
    path = tmp_path / "fx.tar.gz"
    lock = pin(hashlib.sha256(path.read_bytes()).hexdigest())
    taken: list[BuildHolds] = []
    monkeypatch.setattr(engine_store, "launch_uses_engine", _launch_after_the_check(build, taken))
    try:
        with pytest.raises(engine_store.EngineInUseError, match=r"Engine fx 1 \(cpu\) is in use"):
            store.install_from_archive(lock, path)
    finally:
        for holds in taken:
            holds.close()
    assert (build / "survivor.txt").is_file()


@pytest.mark.skipif(sys.platform == "win32", reason="flock is POSIX")
def test_a_lock_the_system_refuses_closes_the_file_and_raises(tmp_path: Path) -> None:
    build = tmp_path / "fx" / "2-cpu"
    build.mkdir(parents=True)
    with (
        mock.patch("fcntl.flock", side_effect=OSError("no locks here")),
        pytest.raises(OSError, match="no locks here"),
    ):
        BuildHolds([build])
    assert engine_store.build_in_use(build) is False


def test_remove_keeps_the_running_build_and_deletes_another_of_the_engine(
    store: EngineStore, tmp_path: Path
) -> None:
    installed_store(store, tmp_path, ("1", "2"))
    in_use = partial(engine_store.launch_uses_engine, store.root)
    holds = BuildHolds([store.root / "fx" / "2-cpu"])
    try:
        store.remove("fx", "1", "cpu", in_use=in_use)
        with pytest.raises(engine_store.EngineInUseError, match="is in use"):
            store.remove("fx", "2", "cpu", in_use=in_use)
    finally:
        holds.close()
    assert names(store.root / "fx") == ["2-cpu"]


def test_prune_engines_keeps_the_running_build_and_removes_the_stale_one(
    tmp_path: Path, monkeypatch
) -> None:
    store = EngineStore(engine_store.engines_root(tmp_path / "models"))
    installed_store(store, tmp_path, ("1", "2", "3"))
    monkeypatch.setattr(
        "lilbee.providers.fleet.engines.choice.release_pins", lambda _b, _s: {("fx", "3", "cpu")}
    )
    holds = BuildHolds([store.root / "fx" / "2-cpu"])
    try:
        gone = engine_store.prune_engines(tmp_path / "models")
    finally:
        holds.close()
    assert [p.name for p in gone] == ["1-cpu"]
    assert names(store.root / "fx") == ["2-cpu", "3-cpu"]


@POSIX_DENIES_READS
def test_sweep_never_raises_when_the_root_cannot_be_read(
    store: EngineStore, caplog: pytest.LogCaptureFixture
) -> None:
    (store.root / "fx" / ".trash-a").mkdir(parents=True)
    store.root.chmod(0)
    try:
        with caplog.at_level("WARNING"):
            assert store.sweep() == []
    finally:
        store.root.chmod(0o755)
    assert (store.root / "fx" / ".trash-a").is_dir()
    assert [str(store.root) in m and "permissions" in m for m in caplog.messages] == [True]


def test_prune_also_clears_a_damaged_build(store: EngineStore, tmp_path: Path) -> None:
    installed_store(store, tmp_path, ("1", "2"))
    (store.root / "fx" / "1-cpu" / RECORD_NAME).unlink()
    (store.root / "fx" / "stray-file").write_text("x", encoding="utf-8")
    (store.root / "packs").mkdir()
    (store.root / "packs" / "fx-1-cpu.tar.gz").write_text("pack", encoding="utf-8")
    gone = store.prune(keep={("fx", "2", "cpu")}, in_use=lambda *_: False)
    assert [p.name for p in gone] == ["1-cpu"]
    assert names(store.root / "fx") == ["2-cpu", "stray-file"]
    assert (store.root / "packs" / "fx-1-cpu.tar.gz").is_file()


def test_prune_with_no_root_removes_nothing(store: EngineStore) -> None:
    assert store.prune(keep={("fx", "1", "cpu")}, in_use=lambda *_: False) == []


def helper_pack(path: Path, members: dict[str, Kind]) -> str:
    """A pack holding each name of *members* under ``bin/`` as that kind of member."""
    tools = [
        Member(f"bin/{name}", "#!/bin/sh\n", 0o755, kind, "other" if kind is Kind.SYMLINK else "")
        for name, kind in members.items()
    ]
    return write_archive(path, [*tools, pack_json()])


def test_the_record_names_the_server_when_a_helper_sorts_first(
    store: EngineStore, tmp_path: Path
) -> None:
    path = tmp_path / "h.tar.gz"
    sha = helper_pack(path, {"gguf-parser": Kind.FILE, "server": Kind.FILE})
    store.install_from_archive(pin(sha), path)
    [found] = store.installed()
    assert found.binary == store.root / "fx" / "1-cpu" / "bin" / "server"


def test_a_wheel_without_the_server_is_refused_beside_a_helper(
    store: EngineStore, tmp_path: Path
) -> None:
    path = tmp_path / "h.tar.gz"
    sha = helper_pack(path, {"gguf-parser": Kind.FILE, "server.txt": Kind.FILE})
    with pytest.raises(UnsafeArchiveError, match="has no server in its bin directory"):
        store.install_from_archive(pin(sha), path)
    assert store.installed() == []


def test_a_linked_server_is_refused_beside_a_regular_helper(
    store: EngineStore, tmp_path: Path
) -> None:
    path = tmp_path / "h.tar.gz"
    sha = helper_pack(path, {"gguf-parser": Kind.FILE, "server": Kind.SYMLINK})
    with pytest.raises(UnsafeArchiveError, match="which is not a regular file"):
        store.install_from_archive(pin(sha), path)
    assert_no_build_or_copy(store.root)


def test_a_pin_with_no_tool_is_refused_when_read() -> None:
    record = {
        "engine": "fx",
        "version": "1",
        "backend": "cpu",
        "platforms": {},
        "licenses": ["MIT"],
        "sha256": "a" * 64,
    }
    with pytest.raises(PinError, match="tool"):
        pin_lock(record)


def test_a_pin_lock_cannot_be_built_without_a_tool() -> None:
    with pytest.raises(TypeError, match="tool"):
        PinLock("fx", "1", "cpu", {}, ("MIT",), "a" * 64)  # type: ignore[call-arg]


def _ggml_pack(path: Path, *, mode: int = 0o755, files: tuple[str, ...] = ()) -> str:
    """A pack whose server has *mode*; *files* sit in bin, or in the folder they name."""
    others = [Member(name if "/" in name else f"bin/{name}", "x") for name in files]
    return write_archive(path, [program("bin/server", mode=mode), *others, pack_json()])


def test_a_wheel_with_a_runnable_server_and_its_pinned_library_installs(
    store: EngineStore, tmp_path: Path
) -> None:
    path = tmp_path / "g.tar.gz"
    sha = _ggml_pack(path, files=("libcore.so.0.9.5", "libextra.so"))
    store.install_from_archive(pin(sha, libraries=("core",)), path)
    assert [found.binary for found in store.installed()] == [
        store.root / "fx" / "1-cpu" / "bin" / "server"
    ]


def test_a_server_without_the_execute_bit_is_refused(store: EngineStore, tmp_path: Path) -> None:
    path = tmp_path / "g.tar.gz"
    sha = _ggml_pack(path, mode=0o644, files=("libggml-base.so.0",))
    with pytest.raises(UnsafeArchiveError, match="without the execute bit"):
        store.install_from_archive(pin(sha), path)
    assert store.installed() == []


def test_a_wheel_without_a_pinned_library_is_refused_by_name(
    store: EngineStore, tmp_path: Path
) -> None:
    path = tmp_path / "g.tar.gz"
    sha = _ggml_pack(path, files=("libextra.so", "libcore-extra.so"))
    with pytest.raises(UnsafeArchiveError, match=r"no library file for 'core'\."):
        store.install_from_archive(pin(sha, libraries=("core",)), path)
    assert store.installed() == []


def test_a_library_outside_bin_counts_for_the_pinned_library(
    store: EngineStore, tmp_path: Path
) -> None:
    path = tmp_path / "g.tar.gz"
    sha = _ggml_pack(path, files=("lib/libcore.so.1",))
    store.install_from_archive(pin(sha, libraries=("core",)), path)
    assert len(store.installed()) == 1


def test_a_wheel_with_no_pinned_libraries_installs_without_any(
    store: EngineStore, tmp_path: Path
) -> None:
    path = tmp_path / "g.tar.gz"
    sha = _ggml_pack(path)
    store.install_from_archive(pin(sha), path)
    assert len(store.installed()) == 1


# --- the tool is a regular file directly under bin/ ---------------------------------------


def make_lib_pack(path: Path) -> str:
    """A pack with bin/lib/libx.so.1 beside bin/server, as a cuda pack lays it out."""
    lib = Member("bin/lib/libx.so.1", "lib")
    return make_pack(path, extra=[lib])


def test_zip_route_records_bin_server_beside_a_bin_lib_folder(
    store: EngineStore, tmp_path: Path
) -> None:
    path = tmp_path / "pack.zip"
    sha = make_lib_pack(path)
    build = store.install_from_archive(pin(sha), path)
    assert [b.binary for b in store.installed()] == [build / "bin" / "server"]


class _PinnedAdapter:
    """A stand-in adapter that is not bundled and pins one build."""

    bundled = False

    def __init__(self, version: str, backend: object) -> None:
        self._pin = {
            "engine": "fx",
            "version": version,
            "backend": backend,
            "sha256": "0" * 64,
            "tool": "server",
            "licenses": ["MIT"],
            "platforms": {},
        }

    def pin_record(self) -> dict[str, object]:
        return self._pin


def _pruned_models(tmp_path: Path, monkeypatch, adapter: object, versions: tuple[str, ...]) -> Path:
    """A models folder with an engines folder beside it holding fx builds of *versions*."""
    from lilbee.providers.fleet.engines import choice
    from lilbee.providers.fleet.engines.base import EngineName

    monkeypatch.setitem(choice.ADAPTERS, EngineName.MISTRAL, adapter)
    monkeypatch.setenv("LILBEE_ENGINE_DIR", str(tmp_path / "slot"))
    monkeypatch.setenv("LILBEE_DATA", str(tmp_path / "data"))
    for var in ("XDG_DATA_HOME", "XDG_CONFIG_HOME", "XDG_CACHE_HOME", "XDG_STATE_HOME"):
        monkeypatch.setenv(var, str(tmp_path / "xdg"))
    sha = installed_store(EngineStore(tmp_path / "engines"), tmp_path, versions)
    if isinstance(adapter, _PinnedAdapter):
        adapter._pin["sha256"] = sha
    return tmp_path / "models"


def _versions(tmp_path: Path) -> list[str]:
    return [b.version for b in EngineStore(tmp_path / "engines").installed()]


def test_prune_engines_removes_a_build_no_release_pins(tmp_path: Path, monkeypatch) -> None:
    models = _pruned_models(tmp_path, monkeypatch, _PinnedAdapter("3", "cpu"), ("1", "3"))
    gone = engine_store.prune_engines(models)
    assert [p.name for p in gone] == ["1-cpu"]
    assert _versions(tmp_path) == ["3"]


def test_prune_engines_keeps_a_build_a_live_process_uses(tmp_path: Path, monkeypatch) -> None:
    models = _pruned_models(tmp_path, monkeypatch, _PinnedAdapter("3", "cpu"), ("1", "3"))
    stale = next(
        path
        for _, version, _, path in EngineStore(tmp_path / "engines").build_dirs()
        if version == "1"
    )
    holds = BuildHolds([stale])
    try:
        assert engine_store.prune_engines(models) == []
    finally:
        holds.close()
    assert _versions(tmp_path) == ["1", "3"]


def test_prune_engines_keeps_every_build_of_an_engine_whose_pin_names_no_backend(
    tmp_path: Path, monkeypatch
) -> None:
    models = _pruned_models(tmp_path, monkeypatch, _PinnedAdapter("3", None), ("1", "3"))
    assert engine_store.prune_engines(models) == []
    assert _versions(tmp_path) == ["1", "3"]


def test_prune_engines_removes_nothing_when_no_adapter_needs_a_build(
    tmp_path: Path, monkeypatch
) -> None:
    from lilbee.providers.fleet.engines import choice

    models = _pruned_models(tmp_path, monkeypatch, _PinnedAdapter("3", "cpu"), ("1",))
    monkeypatch.setattr(choice, "ADAPTERS", {})
    assert engine_store.prune_engines(models) == []
    assert _versions(tmp_path) == ["1"]


def test_prune_engines_ignores_a_relative_models_dir(tmp_path: Path, monkeypatch) -> None:
    _pruned_models(tmp_path, monkeypatch, _PinnedAdapter("3", "cpu"), ("1",))
    monkeypatch.chdir(tmp_path)
    assert engine_store.prune_engines(Path("models")) == []
    assert _versions(tmp_path) == ["1"]


def test_prune_engines_reads_no_pin_with_nothing_installed(tmp_path: Path, monkeypatch) -> None:
    from lilbee.providers.fleet.engines import choice

    probe = mock.Mock(side_effect=AssertionError("pin read"))
    monkeypatch.setattr(choice, "ADAPTERS", {"x": mock.Mock(bundled=False, pin_record=probe)})
    assert engine_store.prune_engines(tmp_path / "models") == []
    probe.assert_not_called()


def test_prune_keeps_a_build_an_installer_holds_locked(store: EngineStore, tmp_path: Path) -> None:
    installed_store(store, tmp_path, ("1",))
    with mock.patch.object(engine_store, "file_lock", side_effect=FileLockUnavailableError("held")):
        assert store.prune(keep={("fx", "9", "cpu")}, in_use=lambda *_: False) == []
    assert [b.version for b in store.installed()] == ["1"]


def test_prune_engines_sweeps_nothing_itself(tmp_path: Path, monkeypatch) -> None:
    models = _pruned_models(tmp_path, monkeypatch, _PinnedAdapter("1", "cpu"), ("1",))
    (tmp_path / "engines" / "fx" / ".stage-x").mkdir()
    assert engine_store.prune_engines(models) == []
    assert (tmp_path / "engines" / "fx" / ".stage-x").is_dir()


def test_every_shipped_pin_names_a_build_or_no_backend() -> None:
    from lilbee.providers.fleet.engines.choice import ADAPTERS

    pinned = [a.pin_record() for a in ADAPTERS.values() if not a.bundled]
    assert pinned
    for record in pinned:
        assert isinstance(record["engine"], str) and record["engine"]
        assert isinstance(record["version"], str) and record["version"]
        assert record["backend"] is None or isinstance(record["backend"], str)


def test_the_startup_hook_sweeps_a_stage_and_prunes_a_stale_build(
    tmp_path: Path, monkeypatch
) -> None:
    from typer.testing import CliRunner

    from lilbee.cli.app import app
    from lilbee.core.config import cfg

    models = _pruned_models(tmp_path, monkeypatch, _PinnedAdapter("3", "cpu"), ("1", "3"))
    (tmp_path / "engines" / "fx" / ".stage-x").mkdir()
    monkeypatch.setattr(cfg, "models_dir", models)
    CliRunner().invoke(app, ["version"])
    assert not (tmp_path / "engines" / "fx" / ".stage-x").exists()
    assert _versions(tmp_path) == ["3"]


def test_prune_engines_keeps_every_installed_backend_of_the_current_pin(
    tmp_path: Path, monkeypatch
) -> None:
    models = _pruned_models(tmp_path, monkeypatch, _PinnedAdapter("3", "cpu"), ("1", "3"))
    store = EngineStore(tmp_path / "engines")
    wheel_path = tmp_path / "fx.tar.gz"
    sha = make_fx(wheel_path)
    store.install_from_archive(PinLock("fx", "3", "cuda", {}, ("MIT",), sha, "server"), wheel_path)
    gone = engine_store.prune_engines(models)
    assert [p.name for p in gone] == ["1-cpu"]
    assert sorted(p.name for p in (tmp_path / "engines" / "fx").iterdir()) == ["3-cpu", "3-cuda"]


_HYPHEN_BACKEND = "cuda128-sm89"


def _install_hyphen_backend(tmp_path: Path, version: str = "3") -> Path:
    """Install an fx build whose backend holds a hyphen; return the build directory."""
    path = tmp_path / "fx.tar.gz"
    if not path.is_file():
        make_fx(path)
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    lock = PinLock("fx", version, _HYPHEN_BACKEND, {}, ("MIT",), sha, "server")
    return EngineStore(tmp_path / "engines").install_from_archive(lock, path)


def test_prune_engines_keeps_the_current_pin_when_its_backend_holds_a_hyphen(
    tmp_path: Path, monkeypatch
) -> None:
    adapter = _PinnedAdapter("3", _HYPHEN_BACKEND)
    models = _pruned_models(tmp_path, monkeypatch, adapter, ("1",))
    assert engine_store.prune_engines(models) == []
    build = _install_hyphen_backend(tmp_path)
    assert [p.name for p in engine_store.prune_engines(models)] == ["1-cpu"]
    assert build.is_dir()
    assert [(b.version, b.backend) for b in EngineStore(tmp_path / "engines").installed()] == [
        ("3", _HYPHEN_BACKEND)
    ]


def test_a_cli_start_keeps_an_install_whose_backend_holds_a_hyphen(
    tmp_path: Path, monkeypatch
) -> None:
    from typer.testing import CliRunner

    from lilbee.cli.app import app
    from lilbee.core.config import cfg

    models = _pruned_models(tmp_path, monkeypatch, _PinnedAdapter("3", _HYPHEN_BACKEND), ("1", "3"))
    build = _install_hyphen_backend(tmp_path)
    monkeypatch.setattr(cfg, "models_dir", models)
    stale = tmp_path / "engines" / "fx" / "1-cpu"
    CliRunner().invoke(app, ["version"])
    assert (build / RECORD_NAME).is_file()
    assert (tmp_path / "engines" / "fx" / "3-cpu").is_dir()
    assert not stale.exists()


def test_build_dirs_report_the_record_of_a_complete_build(
    store: EngineStore, tmp_path: Path
) -> None:
    build = _install_hyphen_backend(tmp_path)
    assert store.build_dirs() == [("fx", "3", _HYPHEN_BACKEND, build)]


def test_build_dirs_report_a_hyphenated_version_from_its_record(
    store: EngineStore, tmp_path: Path
) -> None:
    path = tmp_path / "fx-rc.tar.gz"
    lock = PinLock("fx", "1-rc1", "cpu", {}, ("MIT",), make_fx(path), "server")
    build = store.install_from_archive(lock, path)
    assert store.build_dirs() == [("fx", "1-rc1", "cpu", build)]


def test_build_dirs_list_a_damaged_build_once_for_each_hyphen(store: EngineStore) -> None:
    damaged = store.root / "fx" / f"3-{_HYPHEN_BACKEND}"
    damaged.mkdir(parents=True)
    for unreadable in ("-cpu", "3-", "3"):
        (store.root / "fx" / unreadable).mkdir()
    assert store.build_dirs() == [
        ("fx", "3", _HYPHEN_BACKEND, damaged),
        ("fx", "3-cuda128", "sm89", damaged),
    ]


def test_prune_keeps_a_damaged_build_when_a_launch_uses_any_reading(store: EngineStore) -> None:
    damaged = store.root / "fx" / f"1-{_HYPHEN_BACKEND}"
    damaged.mkdir(parents=True)
    gone = store.prune(
        keep={("fx", "9", "cpu")},
        in_use=lambda engine, version, backend: (version, backend) == ("1-cuda128", "sm89"),
    )
    assert gone == []
    assert damaged.is_dir()


@pytest.mark.parametrize(
    ("version", "backend"),
    [
        ("git-0123456789ab", "cpu"),
        ("1.0.0-rc1", "cpu"),
        ("1.0.0-rc1", _HYPHEN_BACKEND),
    ],
)
def test_prune_engines_keeps_every_build_beside_a_pinned_build_with_no_record(
    tmp_path: Path, monkeypatch, version: str, backend: str
) -> None:
    models = _pruned_models(tmp_path, monkeypatch, _PinnedAdapter(version, backend), ("1",))
    pinned = tmp_path / "engines" / "fx" / f"{version}-{backend}"
    pinned.mkdir()
    stale = tmp_path / "engines" / "fx" / f"0.1-{_HYPHEN_BACKEND}"
    stale.mkdir()
    assert engine_store.prune_engines(models) == []
    assert pinned.is_dir()
    assert stale.is_dir()


@pytest.mark.parametrize(("pin_version", "stale"), [("3", "3-1-cpu"), ("1.0.0", "1.0.0-rc1-cpu")])
def test_prune_engines_keeps_a_stale_build_with_no_record_that_starts_with_the_pinned_version(
    tmp_path: Path, monkeypatch, pin_version: str, stale: str
) -> None:
    adapter = _PinnedAdapter(pin_version, "cpu")
    models = _pruned_models(tmp_path, monkeypatch, adapter, ("1", pin_version))
    ambiguous = tmp_path / "engines" / "fx" / stale
    ambiguous.mkdir()
    assert [p.name for p in engine_store.prune_engines(models)] == ["1-cpu"]
    assert ambiguous.is_dir()


def test_prune_goes_on_after_a_build_it_must_keep(store: EngineStore, tmp_path: Path) -> None:
    installed_store(store, tmp_path, ("1", "2"))
    gone = store.prune(keep={("fx", "9", "cpu")}, in_use=lambda e, v, b: v == "1")
    assert [p.name for p in gone] == ["2-cpu"]
    assert (store.root / "fx" / "1-cpu").is_dir()


def test_build_dirs_skip_hidden_stage_and_trash_folders(store: EngineStore) -> None:
    for hidden in (".stage-1", ".trash-1"):
        (store.root / "fx" / hidden).mkdir(parents=True)
    assert store.build_dirs() == []


def test_build_dirs_skip_a_file_beside_the_builds(store: EngineStore) -> None:
    (store.root / "fx").mkdir(parents=True)
    (store.root / "fx" / "0-note").write_text("x", encoding="utf-8")
    build = store.root / "fx" / "5-cpu"
    build.mkdir()
    assert store.build_dirs() == [("fx", "5", "cpu", build)]


def test_build_dirs_list_every_complete_build_of_an_engine(
    store: EngineStore, tmp_path: Path
) -> None:
    installed_store(store, tmp_path, ("1", "2"))
    assert [(v, b, p.name) for _, v, b, p in store.build_dirs()] == [
        ("1", "cpu", "1-cpu"),
        ("2", "cpu", "2-cpu"),
    ]


def test_build_dirs_read_a_one_letter_backend(store: EngineStore) -> None:
    build = store.root / "fx" / "3-x"
    build.mkdir(parents=True)
    assert store.build_dirs() == [("fx", "3", "x", build)]


def test_prune_does_not_wait_for_an_install_lock(store: EngineStore, tmp_path: Path) -> None:
    installed_store(store, tmp_path, ("1",))
    seen: list[float] = []
    real = engine_store.file_lock

    def spy(path, timeout):
        seen.append(timeout)
        return real(path, timeout)

    with mock.patch.object(engine_store, "file_lock", spy):
        store.prune(keep={("fx", "9", "cpu")}, in_use=lambda *_: False)
    assert seen == [0.0]


def test_prune_engines_survives_an_unreadable_engines_root(tmp_path: Path, monkeypatch) -> None:
    models = _pruned_models(tmp_path, monkeypatch, _PinnedAdapter("3", "cpu"), ("1",))
    with mock.patch.object(EngineStore, "build_dirs", side_effect=PermissionError("denied")):
        assert engine_store.prune_engines(models) == []
    assert _versions(tmp_path) == ["1"]


def test_prune_leaves_a_folder_named_bundled_alone(store: EngineStore, tmp_path: Path) -> None:
    (store.root / "fx" / "1-bundled").mkdir(parents=True)
    assert store.prune({("fx", "9", "cpu")}, in_use=lambda *_: False) == []
    assert (store.root / "fx" / "1-bundled").is_dir()


def test_prune_engines_never_prunes_a_build_of_a_bundled_adapter(
    tmp_path: Path, monkeypatch
) -> None:
    from lilbee.providers.fleet.engines import choice
    from lilbee.providers.fleet.engines.base import EngineName

    models = _pruned_models(tmp_path, monkeypatch, _PinnedAdapter("3", "cpu"), ("1",))
    shipped = mock.Mock(bundled=True)
    shipped.name = "fx"
    monkeypatch.setitem(choice.ADAPTERS, EngineName.MISTRAL, shipped)
    other = _PinnedAdapter("9", "cpu")
    other._pin["engine"] = "other"
    wheel = tmp_path / "fx.tar.gz"
    sha = other._pin["sha256"] = hashlib.sha256(wheel.read_bytes()).hexdigest()
    lock = PinLock("other", "9", "cpu", {}, ("MIT",), sha, "server")
    EngineStore(tmp_path / "engines").install_from_archive(lock, wheel)
    monkeypatch.setitem(choice.ADAPTERS, EngineName.LLAMA, other)
    (tmp_path / "engines" / "other" / "1-cpu").mkdir(parents=True)
    gone = engine_store.prune_engines(models)
    assert [p.parent.name for p in gone] == ["other"]
    assert _versions(tmp_path) == ["1", "9"]


@pytest.mark.parametrize("backend", ["cpu", None])
def test_prune_engines_keeps_the_old_build_until_the_pin_is_installed(
    tmp_path: Path, monkeypatch, backend: str | None
) -> None:
    models = _pruned_models(tmp_path, monkeypatch, _PinnedAdapter("3", backend), ("1",))
    assert engine_store.prune_engines(models) == []
    assert _versions(tmp_path) == ["1"]


def test_prune_engines_lets_a_probe_error_reach_the_caller(tmp_path: Path, monkeypatch) -> None:
    class Probing(_PinnedAdapter):
        def pin_record(self) -> dict[str, object]:
            raise OSError("host probe failed")

    models = _pruned_models(tmp_path, monkeypatch, Probing("3", "cpu"), ("1",))
    with pytest.raises(OSError, match="host probe failed"):
        engine_store.prune_engines(models)
    assert _versions(tmp_path) == ["1"]


def test_prune_engines_lets_an_error_other_than_oserror_reach_the_caller(
    tmp_path: Path, monkeypatch
) -> None:
    models = _pruned_models(tmp_path, monkeypatch, _PinnedAdapter("3", "cpu"), ("1",))
    with (
        mock.patch.object(EngineStore, "prune", side_effect=RuntimeError("bug")),
        pytest.raises(RuntimeError, match="bug"),
    ):
        engine_store.prune_engines(models)


def test_prune_engines_survives_an_oserror_while_pruning(
    tmp_path: Path, monkeypatch, caplog: pytest.LogCaptureFixture
) -> None:
    models = _pruned_models(tmp_path, monkeypatch, _PinnedAdapter("3", "cpu"), ("1",))
    with (
        mock.patch.object(EngineStore, "prune", side_effect=PermissionError("denied")),
        caplog.at_level("WARNING"),
    ):
        assert engine_store.prune_engines(models) == []
    assert str(tmp_path / "engines") in caplog.text
    assert _versions(tmp_path) == ["1"]


def test_the_install_record_names_the_build_and_the_time_of_the_install_in_utc(
    store: EngineStore, wheel: tuple[Path, str]
) -> None:
    path, sha = wheel
    build = store.install_from_archive(pin(sha), path)
    record = json.loads((build / RECORD_NAME).read_text(encoding="utf-8"))
    assert set(record) == {
        "engine",
        "version",
        "backend",
        "sha256",
        "licences",
        "installed_at",
        "binary",
    }
    assert record["installed_at"].endswith("+00:00")
    assert [e.installed_at for e in store.installed()] == [record["installed_at"]]


def _on_first_open_rewrite(monkeypatch: pytest.MonkeyPatch, path: Path, other: bytes) -> list[Path]:
    """Overwrite *path* with *other* in place after the first archive opens; list every open."""
    opened: list[Path] = []

    class RewritingZipFile(zipfile.ZipFile):
        def __init__(self, file: Path, *args: Any, **kwargs: Any) -> None:
            super().__init__(file, *args, **kwargs)
            if not opened:
                path.write_bytes(other)
            opened.append(Path(file))

    monkeypatch.setattr(zipfile, "ZipFile", RewritingZipFile)
    return opened


def test_a_pack_rewritten_after_the_check_installs_the_checked_bytes(
    store: EngineStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path, other = tmp_path / "fx.zip", tmp_path / "other.zip"
    sha = make_fx(path)
    make_fx(other, body="#!/bin/sh\necho swapped\n")
    opened = _on_first_open_rewrite(monkeypatch, path, other.read_bytes())
    build = store.install_from_archive(pin(sha), path)
    assert path.read_bytes() == other.read_bytes()
    server = build / "bin" / "server"
    assert server.read_text(encoding="utf-8") == "#!/bin/sh\n"
    assert len(opened) == 2
    assert path not in opened
    assert all(p.is_relative_to(store.root) for p in opened)


@pytest.mark.parametrize(
    ("licence", "good_digest", "failure"),
    [("MIT", False, ChecksumError), ("GPL-3.0-only", True, LicenceRefusedError)],
    ids=["wrong-digest", "licence"],
)
def test_the_private_copy_is_gone_after_a_failed_install(
    store: EngineStore,
    tmp_path: Path,
    licence: str,
    good_digest: bool,
    failure: type[Exception],
) -> None:
    path = tmp_path / "w.tar.gz"
    sha = make_fx(path, licence)
    with pytest.raises(failure):
        store.install_from_archive(pin(sha if good_digest else "0" * 64), path)
    assert_no_build_or_copy(store.root)


class _ReadSpy:
    """Wrap a read handle and record the size asked by each read."""

    def __init__(self, handle: Any, reads: list[int]) -> None:
        self._handle = handle
        self._reads = reads

    def __enter__(self) -> _ReadSpy:
        return self

    def __exit__(self, *exc: object) -> None:
        self._handle.close()

    def read(self, size: int = -1) -> bytes:
        self._reads.append(size)
        data: bytes = self._handle.read(size)
        return data


def test_the_wheel_is_copied_one_mebibyte_at_a_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "big.tar.gz"
    payload = b"x" * (5 * 1024 * 1024 // 2)
    source.write_bytes(payload)
    reads: list[int] = []
    real_open = Path.open

    def spy_open(self: Path, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        handle = real_open(self, mode, *args, **kwargs)
        return _ReadSpy(handle, reads) if self == source else handle

    monkeypatch.setattr(Path, "open", spy_open)
    target = tmp_path / "copy.tar.gz"
    digest = engine_store.copy_with_digest(source, target)
    assert reads == [1024 * 1024] * 4
    assert target.read_bytes() == payload
    assert digest == hashlib.sha256(payload).hexdigest()


def test_the_public_unpack_refuses_what_the_install_refuses(tmp_path: Path) -> None:
    good, bad = tmp_path / "good.tar.gz", tmp_path / "bad.tar.gz"
    lock = pin(make_fx(good))
    assert engine_store.unpack_pack(lock, good, tmp_path / "good", None) == "bin/server"
    make_fx(bad, licence="GPL-3.0-only")
    with pytest.raises(LicenceRefusedError, match=re.escape("GPL-3.0-only")):
        engine_store.unpack_pack(lock, bad, tmp_path / "bad", None)


_GPL2_TEXT = "GNU GENERAL PUBLIC LICENSE\nVersion 2, June 1991\n"
_LIBGIT2_TEXT = (
    " libgit2 is Copyright (C) the libgit2 contributors,\n unless otherwise stated.\n"
    "\t\t\tLINKING EXCEPTION\n the authors give you unlimited permission to link the compiled\n"
    " version of this library into combinations with other programs.\n" + _GPL2_TEXT
)
_IPP_TEXT = (
    "Intel Simplified Software License (Version October 2022)\n"
    "* Redistributions must reproduce the above copyright notice and these terms of use.\n"
)
_COPYLEFT_NOTICES = [
    ("LicenseRef-libgit2-linking-exception", "NOTICE-libgit2", _LIBGIT2_TEXT),
    ("LicenseRef-ittnotify-GPL-2.0-option", "NOTICE-ittnotify-GPL-2.0", _GPL2_TEXT),
]


@pytest.mark.parametrize(("term", "notice", "text"), _COPYLEFT_NOTICES)
def test_a_gpl_text_that_a_notice_rule_names_installs_with_its_term(
    store: EngineStore, tmp_path: Path, term: str, notice: str, text: str
) -> None:
    path = tmp_path / "k.tar.gz"
    sha = _cuda_pack(
        path, notice=True, licence=f"MIT AND {term}", notice_path=_LICENSES + notice,
        notice_text=text,
    )  # fmt: skip
    store.install_from_archive(pin(sha, licences=(f"MIT AND {term}",)), path)
    assert len(store.installed()) == 1


@pytest.mark.parametrize(("term", "notice", "text"), _COPYLEFT_NOTICES)
def test_the_same_gpl_text_under_another_name_is_refused(
    store: EngineStore, tmp_path: Path, term: str, notice: str, text: str
) -> None:
    path = tmp_path / "k.tar.gz"
    other = _LICENSES + "THIRD-PARTY/" + notice
    sha = _cuda_pack(
        path, notice=True, licence=f"MIT AND {term}", notice_path=_LICENSES + notice,
        notice_text=text, extras=((other, text),),
    )  # fmt: skip
    with pytest.raises(LicenceRefusedError, match=re.escape(notice)):
        store.install_from_archive(pin(sha), path)
    assert store.installed() == []


@pytest.mark.parametrize("folder", ["p", "p-1.dist-info.bak", "dist-info-p"])
@pytest.mark.parametrize(("term", "notice", "text"), _COPYLEFT_NOTICES)
def test_a_copyleft_notice_outside_the_licenses_folder_is_refused(
    store: EngineStore, tmp_path: Path, folder: str, term: str, notice: str, text: str
) -> None:
    path = tmp_path / "k.tar.gz"
    misplaced = f"{folder}/licenses/{notice}"
    sha = _cuda_pack(
        path, notice=True, licence=f"MIT AND {term}", notice_path=misplaced, notice_text=text
    )
    with pytest.raises(LicenceRefusedError, match=f"carries a GPL.*{re.escape(misplaced)}"):
        store.install_from_archive(pin(sha, licences=(f"MIT AND {term}",)), path)
    assert store.installed() == []


@pytest.mark.parametrize(
    ("notice", "text"),
    [
        ("NOTICE-libgit2", _GPL2_TEXT),
        ("NOTICE-libgit2", _LIBGIT2_TEXT.replace("LINKING EXCEPTION", "")),
        ("NOTICE-ittnotify-GPL-2.0", _GPL_TEXT),
        ("NOTICE-ittnotify-GPL-2.0", "MIT License\n" + _GPL2_TEXT),
    ],
)
def test_a_notice_name_with_the_wrong_gpl_text_is_refused(
    store: EngineStore, tmp_path: Path, notice: str, text: str
) -> None:
    path = tmp_path / "k.tar.gz"
    sha = _cuda_pack(
        path, notice=True, licence="MIT", notice_path=_LICENSES + notice, notice_text=text
    )
    with pytest.raises(LicenceRefusedError, match=rf"GPL.*{re.escape(notice)}"):
        store.install_from_archive(pin(sha), path)
    assert store.installed() == []


@pytest.mark.parametrize(
    ("term", "notice", "text"),
    [
        ("LicenseRef-libgit2-linking-exception", "NOTICE-libgit2", _GPL2_TEXT),
        ("LicenseRef-ittnotify-GPL-2.0-option", "NOTICE-ittnotify-GPL-2.0", _GPL_TEXT),
        ("LicenseRef-ittnotify-GPL-2.0-option", "NOTICE-ittnotify-GPL-2.0", "MIT License\n"),
    ],
)
def test_a_declared_term_with_the_wrong_notice_text_is_refused(
    store: EngineStore, tmp_path: Path, term: str, notice: str, text: str
) -> None:
    path = tmp_path / "k.tar.gz"
    sha = _cuda_pack(
        path, notice=True, licence=f"MIT AND {term}", notice_path=_LICENSES + notice,
        notice_text=text,
    )  # fmt: skip
    with pytest.raises(LicenceRefusedError, match="not on the permissive list"):
        store.install_from_archive(pin(sha), path)
    assert store.installed() == []


def test_the_intel_ipp_term_passes_with_its_notice_and_fails_with_another_text(
    store: EngineStore, tmp_path: Path
) -> None:
    term = "LicenseRef-Intel-Simplified-Software-License"
    notice = _LICENSES + "NOTICE-INTEL-IPP"
    good = tmp_path / "good.tar.gz"
    sha = _cuda_pack(
        good, notice=True, licence=f"MIT AND {term}", notice_path=notice, notice_text=_IPP_TEXT
    )
    store.install_from_archive(pin(sha, licences=(f"MIT AND {term}",)), good)
    assert len(store.installed()) == 1
    bad = tmp_path / "bad.tar.gz"
    sha = _cuda_pack(
        bad, notice=True, licence=f"MIT AND {term}", notice_path=notice, notice_text="MIT"
    )
    with pytest.raises(LicenceRefusedError, match=re.escape(term)):
        store.install_from_archive(pin(sha, version="2"), bad)


_LIBGOMP_TEXT = (
    "libgomp, the OpenMP runtime of GCC, is linked into llama-server.\n\n"
    "GCC RUNTIME LIBRARY EXCEPTION\n\nVersion 3.1, 31 March 2009\n\n"
    'This GCC Runtime Library Exception ("Exception") is an additional permission under\n'
    'section 7 of the GNU General Public License, version 3 ("GPLv3").\n'
)


def test_the_libgomp_term_passes_with_the_exception_text_and_fails_without_it(
    store: EngineStore, tmp_path: Path
) -> None:
    term = "LicenseRef-libgomp-exception"
    notice = _LICENSES + "NOTICE-libgomp"
    good = tmp_path / "good.tar.gz"
    sha = _cuda_pack(
        good, notice=True, licence=f"MIT AND {term}", notice_path=notice, notice_text=_LIBGOMP_TEXT
    )
    store.install_from_archive(pin(sha, licences=(f"MIT AND {term}",)), good)
    assert len(store.installed()) == 1
    bad = tmp_path / "bad.tar.gz"
    sha = _cuda_pack(
        bad, notice=True, licence=f"MIT AND {term}", notice_path=notice, notice_text="MIT"
    )
    with pytest.raises(LicenceRefusedError, match=re.escape(term)):
        store.install_from_archive(pin(sha, version="2"), bad)


@pytest.mark.parametrize(("term", "notice", "text"), _COPYLEFT_NOTICES)
def test_the_right_gpl_text_is_refused_when_the_wheel_does_not_declare_its_term(
    store: EngineStore, tmp_path: Path, term: str, notice: str, text: str
) -> None:
    path = tmp_path / "k.tar.gz"
    sha = _cuda_pack(
        path, notice=True, licence="MIT", notice_path=_LICENSES + notice, notice_text=text
    )
    with pytest.raises(LicenceRefusedError, match=rf"GPL.*{re.escape(notice)}"):
        store.install_from_archive(pin(sha), path)
    assert store.installed() == []


def _keep_partial(store: EngineStore, name: str, age_days: float) -> Path:
    held = store.root / PARTIAL_DIR / "fx-cpu" / name
    held.mkdir(parents=True)
    part = held / "fx.whl"
    part.write_bytes(b"x")
    old = time.time() - age_days * 24 * 3600
    for path in (part, held):
        os.utime(path, (old, old))
    return held


def test_sweep_keeps_a_partial_download_of_a_live_install(
    store: EngineStore, tmp_path: Path
) -> None:
    held = _keep_partial(store, "a" * 16, age_days=31)
    child = hold_lock(tmp_path, store.root / LOCK_DIR / f"partial-{'a' * 16}")
    try:
        assert store.sweep() == []
        assert (held / "fx.whl").is_file()
    finally:
        release(child)
    assert store.sweep() == [held]
    assert not (store.root / LOCK_DIR / f"partial-{'a' * 16}.lock").exists()


def test_sweep_removes_only_the_partial_downloads_older_than_thirty_days(
    store: EngineStore,
) -> None:
    old = _keep_partial(store, "a" * 16, age_days=31)
    recent = _keep_partial(store, "b" * 16, age_days=29)
    assert store.sweep() == [old]
    assert recent.is_dir()


def test_sweep_keeps_an_empty_partial_folder_made_just_now(store: EngineStore) -> None:
    held = store.root / PARTIAL_DIR / "fx-cpu" / ("a" * 16)
    held.mkdir(parents=True)
    assert store.sweep() == []
    assert held.is_dir()


def test_sweep_keeps_an_old_folder_with_one_new_file_inside(store: EngineStore) -> None:
    held = _keep_partial(store, "a" * 16, age_days=31)
    (held / "newer.part").write_bytes(b"y")
    old = time.time() - 31 * 24 * 3600
    os.utime(held, (old, old))
    assert store.sweep() == []
    assert (held / "newer.part").is_file()


def test_sweep_reads_the_age_again_under_the_lock(
    store: EngineStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    held = _keep_partial(store, "a" * 16, age_days=31)
    take = engine_store.file_lock

    @contextmanager
    def written_while_waiting(path: Path, timeout_s: float) -> Iterator[None]:
        with take(path, timeout_s):
            (held / "fx.whl").write_bytes(b"xx")
            yield

    monkeypatch.setattr(engine_store, "file_lock", written_while_waiting)
    assert store.sweep() == []
    assert (held / "fx.whl").read_bytes() == b"xx"


def test_a_new_pack_keeps_the_folder_of_another_pack_that_an_install_holds(
    store: EngineStore, tmp_path: Path
) -> None:
    live = _keep_partial(store, "b" * 16, age_days=0)
    child = hold_lock(tmp_path, store.root / LOCK_DIR / f"partial-{'b' * 16}")
    try:
        with partial_folder(store.root, "fx-cpu", "a" * 64):
            assert (live / "fx.whl").is_file()
    finally:
        release(child)
    with partial_folder(store.root, "fx-cpu", "a" * 64):
        assert not live.exists()
    assert not (store.root / LOCK_DIR / f"partial-{'b' * 16}.lock").exists()


def test_a_wait_for_a_pack_that_another_install_downloads_names_the_pack(
    store: EngineStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(engine_store, "_LOCK_TIMEOUT_S", 0.0)
    child = hold_lock(tmp_path, store.root / LOCK_DIR / f"partial-{'a' * 16}")
    try:
        with (
            pytest.raises(FileLockUnavailableError, match=r"fx-cpu pack.*install again") as raised,
            partial_folder(store.root, "fx-cpu", "a" * 64),
        ):
            pass
    finally:
        release(child)
    assert "partial-" not in str(raised.value)


def test_a_new_pack_skips_an_older_folder_that_vanishes_before_its_lock(
    store: EngineStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    gone = _keep_partial(store, "b" * 16, age_days=0)
    take = engine_store.file_lock

    @contextmanager
    def vanishing(path: Path, timeout_s: float) -> Iterator[None]:
        if path.name == f"partial-{'b' * 16}":
            shutil.rmtree(gone)
        with take(path, timeout_s):
            yield

    monkeypatch.setattr(engine_store, "file_lock", vanishing)
    with partial_folder(store.root, "fx-cpu", "a" * 64) as held:
        assert held.name == "a" * 16
    assert not gone.exists()


@pytest.mark.parametrize(
    ("entry", "expected"),
    [
        ("licenses/NOTICE-NVIDIA-CUDA", "NOTICE-NVIDIA-CUDA"),
        ("p/licenses/NOTICE-NVIDIA-CUDA", None),
        ("licenses.bak/NOTICE-NVIDIA-CUDA", None),
        ("p-1.dist-info/licenses/NOTICE-NVIDIA-CUDA", None),
        ("licenses/sub/NOTICE-NVIDIA-CUDA", None),
        ("licenses/NOTICE-UNKNOWN", None),
        ("NOTICE-NVIDIA-CUDA", None),
    ],
)
def test_a_notice_name_comes_only_from_the_licenses_folder_of_the_pack(
    entry: str, expected: str | None
) -> None:
    assert engine_store._notice_name(entry) == expected


def test_a_windows_server_installs_without_the_execute_bit(
    store: EngineStore, tmp_path: Path
) -> None:
    path = tmp_path / "w.tar.gz"
    sha = write_archive(path, [program("bin/server.exe", mode=0o644), pack_json()])
    assert engine_store.unpack_pack(pin(sha), path, tmp_path / "out", None) == "bin/server.exe"
    build = store.install_from_archive(pin(sha), path)
    assert (build / "bin" / "server.exe").is_file()


def test_a_server_with_two_faults_is_refused_with_both(store: EngineStore, tmp_path: Path) -> None:
    path = tmp_path / "g.tar.gz"
    sha = _ggml_pack(path, mode=0o644)
    with pytest.raises(UnsafeArchiveError) as caught:
        store.install_from_archive(pin(sha, libraries=("core",)), path)
    assert str(caught.value) == (
        "The pack for engine fx 1 holds 'bin/server' without the execute bit; "
        "has no library file for 'core'."
    )


def test_ensure_with_a_complete_build_does_not_read_a_copied_pack(
    store: EngineStore, wheel: tuple[Path, str]
) -> None:
    path, sha = wheel
    lock = pin(sha)
    build = store.install_from_archive(lock, path)
    store.pack_path(lock).parent.mkdir(parents=True, exist_ok=True)
    store.pack_path(lock).write_bytes(b"another pack")
    fetch = mock.Mock()
    assert store.ensure(lock, fetch) == build
    fetch.assert_not_called()


def test_a_failed_unpack_leaves_no_engine_folder(
    store: EngineStore, wheel: tuple[Path, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def full(*_args: object) -> str:
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(engine_store, "unpack_pack", full)

    with pytest.raises(OSError, match="No space left"):
        store.install_from_archive(pin(wheel[1]), wheel[0])

    assert_no_build_or_copy(store.root)


@pytest.mark.parametrize("name", ["fx.tar.gz", "fx.zip"])
def test_an_install_without_room_for_the_unpacked_files_is_refused_first(
    store: EngineStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    path = tmp_path / name
    sha = make_fx(path)
    monkeypatch.setattr(download, "_free_bytes", lambda _path: 1)
    unpacked: list[object] = []
    monkeypatch.setattr(engine_archive, "unpack", lambda *args: unpacked.append(args))

    with pytest.raises(engine_store.EngineDiskError) as refused:
        store.install_from_archive(pin(sha), path)

    assert str(refused.value).startswith("Not enough disk space for engine fx 1 (cpu): needs ")
    assert unpacked == []
    assert_no_build_or_copy(store.root)


def _old_partial(store: EngineStore) -> Path:
    """The kept download of an older pack in the slot of the next install."""
    held = store.root / PARTIAL_DIR / "fx-cpu" / "0123456789abcdef"
    held.mkdir(parents=True)
    (held / "fx.tar.gz").write_bytes(b"old")
    return held


def _act_install(store: EngineStore, wheel: tuple[Path, str]) -> None:
    path, sha = wheel
    assert store.install_from_archive(pin(sha), path).is_dir()


def _act_download(store: EngineStore, wheel: tuple[Path, str]) -> None:
    path, sha = wheel
    old = _old_partial(store)
    assert store.ensure(pin(sha), lambda _lock, _held: path).is_dir()
    assert not old.exists()


def _act_sweep(store: EngineStore, wheel: tuple[Path, str]) -> None:
    (store.root / ".download-held").mkdir(parents=True)
    assert [p.name for p in store.sweep()] == [".download-held"]


@pytest.mark.parametrize("act", [_act_install, _act_download, _act_sweep])
def test_on_windows_the_store_leaves_a_lock_file_to_its_release(
    act: Callable[[EngineStore, tuple[Path, str]], None],
    store: EngineStore,
    wheel: tuple[Path, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Windows refuses to remove a file that another process has open."""
    real = Path.unlink

    def unlink(path: Path, missing_ok: bool = False) -> None:
        if path.suffix == ".lock":
            raise PermissionError(errno.EACCES, "in use by another process", str(path))
        real(path, missing_ok=missing_ok)

    windows = mock.Mock(platform="win32", version_info=sys.version_info)
    monkeypatch.setattr(engine_store, "sys", windows)
    monkeypatch.setattr(Path, "unlink", unlink)
    act(store, wheel)


@pytest.mark.skipif(sys.platform != "win32", reason="POSIX removes an open file")
def test_an_open_lock_file_of_an_old_download_does_not_fail_the_install(
    store: EngineStore, wheel: tuple[Path, str]
) -> None:
    old = _old_partial(store)
    held_open = Path(f"{engine_store._partial_lock(store.root, old)}.lock")
    held_open.parent.mkdir(parents=True, exist_ok=True)
    with held_open.open("w", encoding="utf-8"):
        path, sha = wheel
        assert store.ensure(pin(sha), lambda _lock, _held: path).is_dir()
    assert not old.exists()


def test_removing_a_lock_file_that_is_gone_does_nothing(tmp_path: Path) -> None:
    engine_store._unlink_lock_file(tmp_path / "fx")

    assert list(tmp_path.iterdir()) == []

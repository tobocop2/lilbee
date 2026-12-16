"""An engine pack installs and is removed under the longest default data folder on Windows."""

from __future__ import annotations

import hashlib
import re
import stat
import zipfile
from collections.abc import Callable
from pathlib import Path, PureWindowsPath

import pytest

from lilbee.providers.fleet import engine_store
from lilbee.providers.fleet.engine_store import STAGE_PREFIX, EngineStore, PinLock, scratch_name
from lilbee.providers.fleet.engines.base import EngineName

# The engines folder of a service that runs as SYSTEM: the longest default data folder on Windows.
WINDOWS_ENGINES = PureWindowsPath(
    "C:/Windows/system32/config/systemprofile/AppData/Local/lilbee/engines"
)
# Windows refuses a path of 260 characters or more, with its end mark, unless the host opts in.
WINDOWS_PATH_LIMIT = 260
PACKAGE = "lilbee_engine_mistral_rs"
# The deepest member of every mistral.rs 0.9.5-2 wheel: the deepgemm licence, 148 characters.
DEEPEST_MEMBER_CHARS = 148
LONG_NOTICE = (
    f"{PACKAGE}-0.9.5.dist-info/licenses/THIRD-PARTY/vendored/"
    "mistral.rs__mistralrs-quant__third_party__deepgemm_sm90__LICENSE-BSD-3-CLAUSE"
)
ENTRIES = (f"{PACKAGE}/bin/server", f"{PACKAGE}-0.9.5.dist-info/METADATA", LONG_NOTICE)
# The wheel on disk carries a short notice, so the files stay under the limit in any runner
# temp folder. The limit is checked on the real member, by its path under the engines folder.
SHORT_NOTICE = f"{PACKAGE}-0.9.5.dist-info/licenses/NOTICE"


@pytest.fixture
def short_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A folder with a short path for the wheel and the install."""
    return tmp_path_factory.mktemp("p")


@pytest.fixture
def pack(short_dir: Path) -> Path:
    """A wheel with an executable, an MIT licence and a short notice."""
    wheel = short_dir / "pack.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        tool = zipfile.ZipInfo(ENTRIES[0])
        tool.external_attr = (stat.S_IFREG | 0o755) << 16
        archive.writestr(tool, "#!/bin/sh\n")
        archive.writestr(ENTRIES[1], "License-Expression: MIT\n")
        archive.writestr(SHORT_NOTICE, "Apache-2.0 notice\n")
    return wheel


@pytest.fixture
def lock(pack: Path) -> PinLock:
    """The pin of the wheel: its real digest, so the install accepts the file."""
    digest = hashlib.sha256(pack.read_bytes()).hexdigest()
    return PinLock(EngineName.MISTRAL.value, "0.9.5", "cpu", {}, ("MIT",), digest, "server")


def _record_last_argument(monkeypatch: pytest.MonkeyPatch, name: str) -> list[Path]:
    """Spy on the function *name* of the store; the call goes on and its folder is recorded."""
    seen: list[Path] = []
    real: Callable[..., object] = getattr(engine_store, name)

    def spy(*args: Path, **kwargs: object) -> object:
        seen.append(args[-1])
        return real(*args, **kwargs)

    monkeypatch.setattr(engine_store, name, spy)
    return seen


def _longest_on_windows(root: Path, folder: Path) -> int:
    """The longest pack path under *folder*, if *root* were the Windows engines folder."""
    folder_on_windows = WINDOWS_ENGINES / PureWindowsPath(*folder.relative_to(root).parts)
    return max(len(str(folder_on_windows / PureWindowsPath(*Path(e).parts))) for e in ENTRIES)


def test_the_stage_of_an_install_keeps_every_pack_path_under_the_windows_limit(
    short_dir: Path, pack: Path, lock: PinLock, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = short_dir / "e"
    assert len(LONG_NOTICE) == DEEPEST_MEMBER_CHARS
    stages = _record_last_argument(monkeypatch, "_unpack")
    final = EngineStore(root).install_from_wheel(lock, pack)
    assert len(stages) == 1
    assert _longest_on_windows(root, stages[0]) < WINDOWS_PATH_LIMIT
    assert (final / SHORT_NOTICE).read_text(encoding="utf-8") == "Apache-2.0 notice\n"


def test_the_trash_of_a_removed_build_keeps_every_pack_path_under_the_windows_limit(
    short_dir: Path, pack: Path, lock: PinLock, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = short_dir / "e"
    store = EngineStore(root)
    final = store.install_from_wheel(lock, pack)
    deleted = _record_last_argument(monkeypatch, "delete_tree")
    store.remove(lock.engine, lock.version, lock.backend, lambda *_: False)
    assert len(deleted) == 1
    assert deleted[0].name.startswith(".trash-")
    assert _longest_on_windows(root, deleted[0]) < WINDOWS_PATH_LIMIT
    assert not final.exists()


def test_a_stage_left_by_a_crashed_install_is_swept(
    short_dir: Path, pack: Path, lock: PinLock, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = short_dir / "e"
    stages = _record_last_argument(monkeypatch, "_unpack")

    def crash(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("the process was killed")

    monkeypatch.setattr(EngineStore, "_swap_in", crash)
    monkeypatch.setattr(engine_store, "_clean_up", lambda _folder: None)
    store = EngineStore(root)
    with pytest.raises(RuntimeError, match="the process was killed"):
        store.install_from_wheel(lock, pack)
    assert len(stages) == 1
    assert stages[0].is_dir()
    assert stages[0] in store.sweep()
    assert not stages[0].exists()


def test_a_scratch_name_is_its_prefix_and_eight_hex_digits() -> None:
    for prefix in (STAGE_PREFIX, ".trash-"):
        assert re.fullmatch(re.escape(prefix) + "[0-9a-f]{8}", scratch_name(prefix))


def test_a_scratch_name_differs_on_every_call() -> None:
    names = {scratch_name(STAGE_PREFIX) for _ in range(64)}
    assert len(names) == 64

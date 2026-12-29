"""A removal keeps the projector that a running download of the repository needs."""

from __future__ import annotations

import hashlib
import subprocess
import sys
import textwrap
import threading
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, ExitStack, contextmanager
from pathlib import Path

import pytest

from lilbee.catalog import download, download_process
from lilbee.catalog.models import CatalogModel
from lilbee.catalog.transfers import note_transfer
from lilbee.catalog.types import ModelTask
from lilbee.core.config import cfg
from lilbee.modelhub import registry as registry_module
from lilbee.modelhub.cache_delete import DeletionPlan
from lilbee.modelhub.registry import ModelRegistry
from tests.test_model_remove_safety import (
    _MMPROJ,
    _Q4,
    _REPO,
    _REV,
    _copy,
    _download,
    _record,
    _repo_dir,
    _weights,
)


def _shared_file(root: Path, filename: str, content: bytes) -> Path:
    return _download(root, filename, content)


def _linked_file(root: Path, filename: str, content: bytes) -> Path:
    """One blob of the repo and the snapshot link to it, as huggingface_hub 1.x writes."""
    blob = _repo_dir(root) / "blobs" / hashlib.sha256(content).hexdigest()
    blob.parent.mkdir(parents=True, exist_ok=True)
    blob.write_bytes(content)
    link = _repo_dir(root) / "snapshots" / _REV / filename
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(Path("..") / ".." / "blobs" / blob.name)
    note_transfer(root, link)
    return link


def _plain_file(root: Path, filename: str, content: bytes) -> Path:
    path = _copy(root, filename, content)
    note_transfer(root, path)
    return path


_LAYOUTS = [_shared_file, _linked_file, _plain_file]
_Seed = Callable[[Path, str, bytes], Path]


def _vision_model(root: Path, seed: _Seed) -> tuple[str, Path]:
    """One installed quant and the projector of its repository."""
    weights = seed(root, _Q4, _weights("q4"))
    projector = seed(root, _MMPROJ, _weights("mm"))
    ModelRegistry(root).install(_REPO, _Q4, weights, _record(_REPO, _Q4))
    return f"{_REPO}/{_Q4}", projector


def _entry() -> CatalogModel:
    """The catalog row of a second quant of the repository."""
    return CatalogModel(
        hf_repo=_REPO,
        gguf_filename="model-Q8_0.gguf",
        size_gb=1.0,
        min_ram_gb=1.0,
        description="",
        featured=False,
        downloads=0,
        task=ModelTask.VISION,
    )


@contextmanager
def _other_process(program: str, *args: str) -> Iterator[None]:
    """Run *program* in another interpreter; it prints a line once it holds its lock."""
    child = subprocess.Popen(
        [sys.executable, "-c", textwrap.dedent(program), *args],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    )
    try:
        assert child.stdout is not None
        assert child.stdout.readline().strip() == "held"
        yield
    finally:
        child.communicate("done\n", timeout=60)


_HUB_LOCK = """
    import sys
    from filelock import FileLock
    with FileLock(sys.argv[1]):
        print("held", flush=True)
        sys.stdin.readline()
"""
_PULL = """
    import sys
    from pathlib import Path
    from lilbee.catalog.download import _pull_lock
    with _pull_lock(Path(sys.argv[1]), sys.argv[2]):
        print("held", flush=True)
        sys.stdin.readline()
"""


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    models = tmp_path / "models"
    models.mkdir()
    monkeypatch.setattr(cfg, "models_dir", models)
    return models


@pytest.mark.parametrize("seed", _LAYOUTS)
def test_the_projector_stays_while_another_process_transfers_a_file(
    root: Path, seed: _Seed
) -> None:
    ref, projector = _vision_model(root, seed)
    lock = root / ".locks" / _repo_dir(root).name / "0123.lock"
    lock.parent.mkdir(parents=True)

    with _other_process(_HUB_LOCK, str(lock)):
        ModelRegistry(root).remove(ref)

    assert projector.read_bytes() == _weights("mm")


@pytest.mark.parametrize("seed", _LAYOUTS)
def test_the_projector_stays_while_another_process_pulls(root: Path, seed: _Seed) -> None:
    ref, projector = _vision_model(root, seed)

    with _other_process(_PULL, str(root), _REPO):
        ModelRegistry(root).remove(ref)

    assert projector.read_bytes() == _weights("mm")


@pytest.mark.parametrize("seed", _LAYOUTS)
def test_the_projector_goes_once_no_download_runs(root: Path, seed: _Seed) -> None:
    ref, projector = _vision_model(root, seed)
    with download._pull_lock(root, _REPO):
        pass

    ModelRegistry(root).remove(ref)

    assert not projector.exists()
    assert list(root.rglob("lilbee-pull-*")) == []


@pytest.mark.parametrize("seed", _LAYOUTS)
def test_a_pull_covers_the_time_between_its_transfers(
    root: Path, seed: _Seed, monkeypatch: pytest.MonkeyPatch
) -> None:
    ref, projector = _vision_model(root, seed)
    seen: list[bool] = []

    def transfer(*_args: object, **_kwargs: object) -> Path:
        ModelRegistry(root).remove(ref)
        seen.append(projector.is_file())
        return projector

    def register(*_args: object) -> None:
        seen.append(download.repo_is_downloading(_repo_dir(root)))

    monkeypatch.setattr(download_process, "download_in_subprocess", transfer)

    download.download_model(_entry(), None, on_complete=register)

    assert seen == [True, True]
    assert not download.repo_is_downloading(_repo_dir(root))


_Q8 = "model-Q8_0.gguf"


def _finish_at_the_download_check(
    monkeypatch: pytest.MonkeyPatch, finish: Callable[[], None]
) -> None:
    """Run *finish* once, just before a removal learns whether a download runs."""
    check = registry_module.repo_is_downloading
    pending = [finish]

    def finish_then_check(repo_dir: Path) -> bool:
        while pending:
            pending.pop()()
        return check(repo_dir)

    monkeypatch.setattr(registry_module, "repo_is_downloading", finish_then_check)


@pytest.mark.parametrize("seed", _LAYOUTS)
def test_the_projector_stays_when_another_pull_finishes_during_a_removal(
    root: Path, seed: _Seed, monkeypatch: pytest.MonkeyPatch
) -> None:
    ref, projector = _vision_model(root, seed)

    with ExitStack() as running:
        running.enter_context(download._pull_lock(root, _REPO))

        def finish() -> None:
            weights = seed(root, _Q8, _weights("q8"))
            ModelRegistry(root).install(_REPO, _Q8, weights, _record(_REPO, _Q8))
            running.close()

        _finish_at_the_download_check(monkeypatch, finish)
        ModelRegistry(root).remove(ref)

    assert ModelRegistry(root).is_installed(f"{_REPO}/{_Q8}")
    assert projector.read_bytes() == _weights("mm")


@pytest.mark.parametrize("seed", _LAYOUTS)
def test_the_projector_stays_when_a_pull_starts_just_before_the_guard(
    root: Path, seed: _Seed, monkeypatch: pytest.MonkeyPatch
) -> None:
    ref, projector = _vision_model(root, seed)
    guard = registry_module.removal_guard

    with ExitStack() as running:

        def pull_then_guard(models_dir: Path, repo_folder: str) -> AbstractContextManager[None]:
            running.enter_context(download._pull_lock(root, _REPO))
            return guard(models_dir, repo_folder)

        monkeypatch.setattr(registry_module, "removal_guard", pull_then_guard)
        assert ModelRegistry(root).remove(ref) is not None

    assert projector.read_bytes() == _weights("mm")


def test_a_removal_that_another_removal_beat_finds_nothing(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ref, _ = _vision_model(root, _shared_file)
    _finish_at_the_download_check(
        monkeypatch, lambda: next(root.glob("manifests/*/*.json")).unlink()
    )

    assert ModelRegistry(root).remove(ref) is None


def test_removing_a_model_that_is_not_installed_makes_no_folder(root: Path) -> None:
    assert ModelRegistry(root).remove(f"{_REPO}/{_Q4}") is None
    assert list(root.iterdir()) == []


def test_a_pull_cannot_start_while_a_removal_deletes(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ref, _ = _vision_model(root, _shared_file)
    order: list[str] = []
    execute = DeletionPlan.execute

    def pull() -> None:
        with download._pull_lock(root, _REPO):
            order.append("pull")

    puller = threading.Thread(target=pull)

    def delete(plan: DeletionPlan, ref: str) -> int:
        puller.start()
        puller.join(timeout=1)
        order.append("delete")
        return execute(plan, ref)

    monkeypatch.setattr(DeletionPlan, "execute", delete)

    ModelRegistry(root).remove(ref)
    puller.join(timeout=60)

    assert order == ["delete", "pull"]


def test_a_projector_fetch_counts_as_a_download(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[bool] = []
    projector = download.PlannedFile("mmproj.gguf", size=1, blob=None, held=None)

    def transfer(*_args: object) -> list[Path]:
        seen.append(download.repo_is_downloading(_repo_dir(root)))
        return [root / projector.name]

    monkeypatch.setattr(download, "_projector_file", lambda *_args: projector)
    monkeypatch.setattr(download, "_transfer", transfer)

    assert download.download_mmproj(_entry()) == root / projector.name
    assert seen == [True]


def test_a_download_runs_where_no_lock_folder_can_be_made(root: Path) -> None:
    (root / ".locks").write_bytes(b"not a folder")

    with download._pull_lock(root, _REPO):
        assert not download.repo_is_downloading(_repo_dir(root))

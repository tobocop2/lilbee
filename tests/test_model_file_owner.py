"""A removal deletes only the files whose bytes a download of lilbee received."""

from __future__ import annotations

import hashlib
import types
from pathlib import Path
from unittest import mock

import pytest
from huggingface_hub import constants as hub_constants
from huggingface_hub import file_download, hf_hub_download
from huggingface_hub.utils import XetFileData

from lilbee.app.models import ensure_vision_projector
from lilbee.app.services import set_services
from lilbee.catalog import download
from lilbee.catalog.models import CatalogModel
from lilbee.catalog.transfers import note_transfer
from lilbee.catalog.types import ModelSource, ModelTask
from lilbee.core.config import cfg
from lilbee.modelhub.model_manager.core import ModelManager
from lilbee.modelhub.registry import ModelRegistry
from tests.conftest import make_hf_client, make_mock_services

REPO = "org/model-GGUF"
MAIN, PINNED = "a" * 40, "b" * 40
MODEL, PROJECTOR = "model-Q4_K_M.gguf", "mmproj-model-f16.gguf"
CONTENT = {MODEL: b"GGUF model", PROJECTOR: b"GGUF projector"}
ENTRY = CatalogModel(
    hf_repo=REPO,
    gguf_filename=MODEL,
    size_gb=0.0,
    min_ram_gb=0.0,
    description="",
    featured=False,
    downloads=0,
    task=ModelTask.VISION,
)


@pytest.fixture(autouse=True)
def hub(tmp_path):
    """The Hub: metadata by name, and a transfer that opens the caller's progress bar."""
    state = types.SimpleNamespace(faults={}, xet=False)

    def metadata(**kwargs):
        name, data = kwargs["filename"], CONTENT[kwargs["filename"]]
        rev = kwargs["revision"] if kwargs["revision"] != "main" else MAIN
        digest = hashlib.sha256(data).hexdigest()
        xet = XetFileData(hashlib.sha256(b"xet" + data).hexdigest(), name) if state.xet else None
        return (f"http://hub/{name}", digest, rev, len(data), xet, None)

    def transfer(url, temp_file, *, tqdm_class=None, **kwargs):
        if tqdm_class is not None:
            tqdm_class(total=1)
        name = url.rpartition("/")[2]
        if name in state.faults:
            raise state.faults.pop(name)
        temp_file.write(CONTENT[name])

    def xet_transfer(*, incomplete_path, xet_file_data, tqdm_class=None, **kwargs):
        with incomplete_path.open("wb") as temp_file:
            transfer(f"/{xet_file_data.refresh_route}", temp_file, tqdm_class=tqdm_class)

    previous = cfg.models_dir
    cfg.models_dir = tmp_path / "models"
    cfg.models_dir.mkdir()
    with (
        mock.patch.object(file_download, "_get_metadata_or_catch_error", metadata),
        mock.patch.object(file_download, "http_get", transfer),
        mock.patch.object(file_download, "xet_get", xet_transfer),
        mock.patch.object(download.time, "sleep"),
    ):
        yield state
    cfg.models_dir = previous


def other_program(name: str, revision: str | None = None) -> Path:
    return Path(hf_hub_download(REPO, name, cache_dir=cfg.models_dir, revision=revision))


def pull(on_retry=None) -> None:
    """`lilbee model pull` of a model whose plan was made before any file was there."""
    model, projector = (
        download.PlannedFile(name, len(data), None, None) for name, data in CONTENT.items()
    )
    plan = download.PullPlan(REPO, (model,), projector)
    manager = ModelManager(cfg.models_dir, cfg, hf_client=make_hf_client(cfg))
    with (
        mock.patch.object(download, "plan_pull", return_value=plan),
        mock.patch("lilbee.catalog.resolve_pull_target", return_value=ENTRY),
        mock.patch.object(ModelManager, "_hub_entry", return_value=ENTRY),
        mock.patch.object(ModelManager, "_resolved_entry", return_value=ENTRY),
    ):
        manager.pull(f"{REPO}/{MODEL}", ModelSource.NATIVE, on_retry=on_retry)


def remove():
    return ModelRegistry(cfg.models_dir).remove(f"{REPO}/{MODEL}")


def repo_dir() -> Path:
    return cfg.models_dir.resolve() / "models--org--model-GGUF"


def snapshot_path(name: str) -> str:
    """The full path a removal names for a file of the main revision."""
    return str(repo_dir() / "snapshots" / MAIN / name)


def linked_paths(name: str) -> tuple[str, str]:
    """The repo blob of *name* and the snapshot link to it, both named by a removal."""
    digest = hashlib.sha256(CONTENT[name]).hexdigest()
    return str(repo_dir() / "blobs" / digest), snapshot_path(name)


def bytes_left() -> set[bytes]:
    snapshots = cfg.models_dir.glob("models--*/blobs/*")
    return {p.read_bytes() for p in snapshots if p.is_file()}


both = pytest.mark.parametrize("name", [MODEL, PROJECTOR])


def test_a_pulled_model_and_its_projector_go():
    pull()
    removed = remove()
    assert removed.kept_files == ()
    assert removed.freed_bytes == sum(map(len, CONTENT.values()))
    assert bytes_left() == set()


@both
def test_a_file_another_program_downloaded_first_stays_and_is_named(name):
    theirs = other_program(name)
    pull()
    removed = remove()
    assert theirs.read_bytes() == CONTENT[name]
    assert removed.kept_files == linked_paths(name)
    assert bytes_left() == {CONTENT[name]}


@both
def test_a_pinned_entry_keeps_the_bytes_that_lilbee_downloaded(name):
    pull()
    theirs = other_program(name, PINNED)
    remove()
    assert theirs.read_bytes() == CONTENT[name]
    assert bytes_left() == {CONTENT[name]}


@both
def test_a_retry_that_finds_the_file_of_another_program_leaves_it(name, hub):
    hub.faults[name] = ConnectionResetError("reset")
    theirs: list[Path] = []
    pull(on_retry=lambda *_: theirs.append(other_program(name)))
    removed = remove()
    assert [path.read_bytes() for path in theirs] == [CONTENT[name]]
    assert removed.kept_files == linked_paths(name)


@both
def test_an_entry_another_program_made_anew_stays(name):
    pull()
    entry = cfg.models_dir / "models--org--model-GGUF" / "snapshots" / MAIN / name
    entry.resolve().unlink()
    entry.unlink()
    theirs = other_program(name)
    remove()
    assert theirs.read_bytes() == CONTENT[name]


@pytest.fixture(params=["models", "disk"])
def linked_models(request, tmp_path):
    """A models folder behind a link: the folder itself, or a folder above it."""
    real = tmp_path / "real"
    (real / "disk" / "models").mkdir(parents=True)
    link = tmp_path / "linked"
    link.symlink_to(real / "disk" / "models" if request.param == "models" else real / "disk")
    cfg.models_dir = link if request.param == "models" else link / "models"


def model_bytes() -> int:
    """The size of every plain file that holds model data, in any folder of the cache."""
    files = (p for p in cfg.models_dir.rglob("*") if p.is_file() and not p.is_symlink())
    return sum(p.stat().st_size for p in files if p.read_bytes() in CONTENT.values())


@pytest.mark.usefixtures("linked_models")
@pytest.mark.parametrize("layout", ["store", "inrepo", "copy"])
def test_a_models_folder_behind_a_link_takes_a_pull_and_a_removal(hub, layout):
    hub.xet = layout == "store"
    links = layout != "copy"
    with (
        # The shared store needs Xet, which lilbee turns off by default on Windows.
        mock.patch.object(hub_constants, "HF_HUB_DISABLE_XET", False),
        mock.patch.object(file_download, "are_symlinks_supported", return_value=links),
    ):
        pull()
    assert any((cfg.models_dir / "blobs").glob("*/*")) == (layout == "store")
    size = model_bytes()
    assert size >= sum(map(len, CONTENT.values()))
    removed = remove()
    assert removed.kept_files == ()
    assert removed.freed_bytes == size
    assert model_bytes() == 0
    assert not (cfg.models_dir / "manifests" / "org--model-GGUF").exists()


@both
@pytest.mark.usefixtures("linked_models")
def test_a_file_of_another_program_stays_behind_a_link_too(name):
    theirs = other_program(name)
    pull()
    assert remove().kept_files == linked_paths(name)
    assert theirs.read_bytes() == CONTENT[name]


@both
@pytest.mark.usefixtures("linked_models")
def test_an_absolute_link_behind_a_linked_models_folder_frees_its_bytes(name):
    pull()
    entry = cfg.models_dir / "models--org--model-GGUF" / "snapshots" / MAIN / name
    blob = entry.resolve()
    entry.unlink()
    entry.symlink_to(blob)
    note_transfer(cfg.models_dir, entry)
    assert remove().kept_files == ()
    assert bytes_left() == set()


def refetch() -> None:
    """The repair that a pull runs when the projector of an installed model is gone."""
    set_services(make_mock_services())
    with (
        mock.patch("lilbee.app.models._vision_projector_missing", side_effect=[True, False]),
        mock.patch("lilbee.catalog.resolve_pull_target", return_value=ENTRY),
        mock.patch.object(download, "_resolve_mmproj_filename", return_value=PROJECTOR),
    ):
        ensure_vision_projector(f"{REPO}/{MODEL}", warn_unreadable=True)
    set_services(None)


@pytest.mark.parametrize("theirs_first", [False, True])
def test_a_projector_fetched_again_goes_unless_another_program_brought_it(theirs_first):
    pull()
    entry = cfg.models_dir / "models--org--model-GGUF" / "snapshots" / MAIN / PROJECTOR
    entry.resolve().unlink()
    entry.unlink()
    if theirs_first:
        other_program(PROJECTOR)
    refetch()
    assert remove().kept_files == (linked_paths(PROJECTOR) if theirs_first else ())
    assert bytes_left() == ({CONTENT[PROJECTOR]} if theirs_first else set())


@both
def test_without_links_only_the_files_of_lilbee_go(name):
    with mock.patch.object(file_download, "are_symlinks_supported", return_value=False):
        theirs = other_program(name)
        pull()
    removed = remove()
    left = {p for p in cfg.models_dir.rglob("*.gguf") if p.is_file()}
    assert left == {theirs}
    assert removed.kept_files == (snapshot_path(name),)
    assert bytes_left() == set()


def test_a_model_found_in_the_cache_stays():
    theirs = other_program(MODEL)
    ModelRegistry(cfg.models_dir).resolve(f"{REPO}/{MODEL}")
    removed = remove()
    assert theirs.read_bytes() == CONTENT[MODEL]
    assert removed.kept_files == linked_paths(MODEL)


def test_bytes_of_another_program_that_lost_their_link_stay_and_are_named():
    theirs = other_program(MODEL)
    ModelRegistry(cfg.models_dir).resolve(f"{REPO}/{MODEL}")
    theirs.unlink()
    removed = remove()
    digest = hashlib.sha256(CONTENT[MODEL]).hexdigest()
    assert bytes_left() == {CONTENT[MODEL]}
    assert removed.kept_files == (str(repo_dir() / "blobs" / digest),)
    assert removed.freed_bytes == 0

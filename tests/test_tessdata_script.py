"""The fetch of the Tesseract language file that CI caches between runs."""

import os
import shutil
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

import pytest
from scripts import tessdata

from tests.conftest import fill_run_tessdata, run_cache

# Nothing listens here, so a download that starts fails at once.
_NO_NETWORK = "http://127.0.0.1:9"


@pytest.fixture
def clean_env(monkeypatch):
    """Undo the environment changes of a fetch, and block every download."""
    for name in ("XBERG_CACHE_DIR", "XBERG_TESSDATA_SYSTEM_PATHS", "TESSDATA_PREFIX"):
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)
    for name in ("NO_PROXY", "no_proxy", "ALL_PROXY", "all_proxy", "HTTP_PROXY", "http_proxy"):
        monkeypatch.delenv(name, raising=False)
    for name in ("HTTPS_PROXY", "https_proxy"):
        monkeypatch.setenv(name, _NO_NETWORK)
    return monkeypatch


@pytest.fixture
def filled_folder(tessdata_ready, tmp_path_factory, tmp_path) -> Path:
    """A folder that holds the real language file, as a restored CI cache does."""
    folder = tmp_path / "restored"
    target = tessdata.language_file(folder)
    target.parent.mkdir(parents=True)
    shutil.copy2(tessdata.language_file(run_cache(tmp_path_factory) / "xberg-cache"), target)
    return folder


def test_version_names_the_library_that_pins_the_file(capsys):
    tessdata.main(["version"])
    assert capsys.readouterr().out == f"version={version('xberg')}\n"


def test_fetch_uses_a_restored_file_without_a_download(filled_folder, clean_env):
    before = tessdata.language_file(filled_folder).read_bytes()
    tessdata.main(["fetch", str(filled_folder)])
    assert tessdata.language_file(filled_folder).read_bytes() == before


def test_fetch_keeps_nothing_but_the_language_file(filled_folder, clean_env):
    # A new process, as in CI: the library picks its result cache folder once per process.
    subprocess.run([sys.executable, tessdata.__file__, "fetch", str(filled_folder)], check=True)
    kept = [path for path in filled_folder.rglob("*") if path.is_file()]
    assert kept == [tessdata.language_file(filled_folder)]


def test_fetch_without_the_file_and_without_network_names_the_file(clean_env, tmp_path):
    with pytest.raises(SystemExit, match="language file 'eng' is not usable"):
        tessdata.main(["fetch", str(tmp_path / "empty")])
    assert not tessdata.language_file(tmp_path / "empty").exists()


def test_fetch_takes_no_file_from_elsewhere_on_the_machine(filled_folder, clean_env, tmp_path):
    clean_env.setenv("TESSDATA_PREFIX", str(tessdata.language_file(filled_folder).parent))
    with pytest.raises(SystemExit, match="language file 'eng' is not usable"):
        tessdata.main(["fetch", str(tmp_path / "empty")])


def test_fetch_fails_when_the_call_leaves_the_folder_empty(clean_env, tmp_path):
    system_paths = []
    clean_env.setattr(
        tessdata,
        "ocr_english",
        lambda: system_paths.append(os.environ["XBERG_TESSDATA_SYSTEM_PATHS"]),
    )
    with pytest.raises(SystemExit, match="language file 'eng' is missing"):
        tessdata.main(["fetch", str(tmp_path / "empty")])
    # Off, so that a Tesseract of the machine cannot stand in for the download.
    assert system_paths == ["0"]


def test_the_run_takes_the_file_from_the_named_folder(filled_folder, clean_env, tmp_path):
    clean_env.setenv(tessdata.TEST_CACHE_ENV, str(filled_folder))
    clean_env.setenv("XBERG_TESSDATA_SYSTEM_PATHS", "0")
    shared = tmp_path / "run"
    shared.mkdir()

    folder = fill_run_tessdata(shared)

    source = tessdata.language_file(filled_folder).read_bytes()
    assert (folder / "eng.traineddata").read_bytes() == source
    assert folder.is_relative_to(shared)

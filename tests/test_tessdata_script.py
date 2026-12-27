"""The fetch of the Tesseract language file that CI caches between runs."""

import os
import subprocess
import sys
from importlib.metadata import version

import pytest
from scripts import tessdata

from tests.conftest import fill_run_tessdata

# Nothing listens here, so a download that starts fails at once.
_NO_NETWORK = "http://127.0.0.1:9"
# Stands for the language file where no test loads it, so no machine needs the real one.
_STAND_IN = b"stand-in language file"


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


def test_version_names_the_library_that_pins_the_file(capsys):
    tessdata.main(["version"])
    assert capsys.readouterr().out == f"version={version('xberg')}\n"


def test_fetch_points_the_call_at_the_folder_and_nowhere_else(clean_env, tmp_path):
    folder = tmp_path / "cache"
    seen = []

    def library() -> None:
        names = ("XBERG_CACHE_DIR", "XBERG_TESSDATA_SYSTEM_PATHS", "TESSDATA_PREFIX")
        seen.append(tuple(os.environ.get(name) for name in names))
        tessdata.language_file(folder).parent.mkdir(parents=True)
        tessdata.language_file(folder).write_bytes(_STAND_IN)

    clean_env.setenv("TESSDATA_PREFIX", str(tmp_path / "elsewhere"))
    clean_env.setattr(tessdata, "ocr_english", library)

    tessdata.main(["fetch", str(folder)])

    # The cache folder is the only place left, so a Tesseract of the machine cannot stand in.
    assert seen == [(str(folder.resolve()), "0", None)]


def test_the_call_reads_english_and_stores_no_result():
    configs = []
    tessdata.ocr_english(lambda *args, config, **kwargs: configs.append(config))
    [config] = configs
    assert (config.ocr.backend, config.ocr.language) == ("tesseract", ["eng"])
    assert config.force_ocr
    # A stored result would be saved in the CI cache beside the language file.
    assert not config.use_cache


def test_fetch_without_the_file_and_without_network_names_the_file(clean_env, tmp_path):
    with pytest.raises(SystemExit, match="language file 'eng' is not usable"):
        tessdata.main(["fetch", str(tmp_path / "empty")])
    assert not tessdata.language_file(tmp_path / "empty").exists()


def test_fetch_fails_when_the_call_leaves_the_folder_empty(clean_env, tmp_path):
    clean_env.setattr(tessdata, "ocr_english", lambda: None)
    with pytest.raises(SystemExit, match="language file 'eng' is missing"):
        tessdata.main(["fetch", str(tmp_path / "empty")])


def test_the_script_runs_as_a_command():
    result = subprocess.run(
        [sys.executable, tessdata.__file__, "version"],
        check=True,
        capture_output=True,
        encoding="utf-8",
    )
    assert result.stdout.strip() == f"version={version('xberg')}"


def test_the_run_takes_the_file_from_the_named_folder(clean_env, tmp_path):
    restored = tmp_path / "restored"
    tessdata.language_file(restored).parent.mkdir(parents=True)
    tessdata.language_file(restored).write_bytes(_STAND_IN)
    calls = []
    clean_env.setattr(
        tessdata, "ocr_english", lambda extract: calls.append(os.environ["XBERG_CACHE_DIR"])
    )
    clean_env.setenv(tessdata.TEST_CACHE_ENV, str(restored))
    shared = tmp_path / "run"
    shared.mkdir()

    folder = fill_run_tessdata(shared)

    assert (folder / "eng.traineddata").read_bytes() == _STAND_IN
    assert folder.is_relative_to(shared)
    # The library reads the folder that was filled.
    assert calls == [str(folder.parent)]

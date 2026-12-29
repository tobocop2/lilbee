"""The suite's library, engine slot, cache and Hugging Face folder are temporary."""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest
from huggingface_hub import constants as hf_constants

from lilbee.core import settings
from lilbee.core.config import Config
from lilbee.core.system import canonical_data_root, default_data_dir
from lilbee.providers import gguf_meta
from lilbee.runtime.engine_lock import machine_engine_dir
from tests._suite_data_root import FALLBACK_HF_HOME, SUITE_DATA_ROOT
from tests.conftest import child_pythonpath

_PROBE_KEY = "suite_data_root_probe"


def _real_root() -> Path:
    return canonical_data_root(default_data_dir())


def _assert_temporary(root: Path) -> None:
    root = canonical_data_root(root)
    assert root.is_relative_to(canonical_data_root(tempfile.gettempdir())), root
    assert not root.is_relative_to(_real_root()), root


def test_the_library_the_environment_names_is_temporary():
    _assert_temporary(Path(os.environ["LILBEE_DATA"]))


def test_a_config_a_test_builds_uses_a_temporary_library():
    _assert_temporary(Config().data_root)


def test_the_machine_engine_slot_is_temporary():
    _assert_temporary(machine_engine_dir())


def test_the_gguf_metadata_cache_is_temporary():
    # The key feeds the digest; the model file never exists.
    cache_file = gguf_meta._disk_cache_file(("/models/qwen.gguf", 0, 0))
    assert cache_file is not None
    assert cache_file.is_relative_to(Path(SUITE_DATA_ROOT.name)), cache_file


def test_the_agent_harnesses_fetch_is_switched_off():
    assert hf_constants.HF_HUB_OFFLINE is True


@pytest.mark.parametrize(
    "name",
    ["HF_HOME", "HF_HUB_CACHE", "HF_ASSETS_CACHE", "HF_XET_CACHE", "HF_TOKEN_PATH"],
)
def test_the_hugging_face_folder_is_temporary(name):
    path = Path(getattr(hf_constants, name))
    assert path.is_relative_to(Path(SUITE_DATA_ROOT.name)), path


_SETUP_PROBE = """
import tests._suite_data_root as suite
from huggingface_hub import constants, get_token

print(suite.SUITE_DATA_ROOT.name)
print(constants.ENDPOINT)
print(get_token())
for name in ("HF_HOME", "HF_HUB_CACHE", "HF_ASSETS_CACHE", "HF_XET_CACHE", "HF_TOKEN_PATH"):
    print(getattr(constants, name))
"""


@pytest.mark.parametrize(
    "variable",
    [
        "HF_HOME",
        "HF_HUB_CACHE",
        "HUGGINGFACE_HUB_CACHE",
        "HF_ASSETS_CACHE",
        "HUGGINGFACE_ASSETS_CACHE",
        "HF_XET_CACHE",
        "HF_TOKEN_PATH",
        "HUGGINGFACE_CO_STAGING",
    ],
)
def test_the_run_setup_overrides_an_inherited_hugging_face_variable(tmp_path, variable):
    (tmp_path / "token").write_text("hf_saved", encoding="utf-8")
    values = {"HF_TOKEN_PATH": str(tmp_path / "token"), "HUGGINGFACE_CO_STAGING": "1"}
    env = {
        name: value
        for name, value in os.environ.items()
        if name not in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_ENDPOINT")
    }
    env[variable] = values.get(variable, str(tmp_path))
    env["PYTHONPATH"] = child_pythonpath(Path(__file__).parents[1])
    done = subprocess.run(
        [sys.executable, "-c", _SETUP_PROBE],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
    )
    assert done.returncode == 0, done.stderr
    root, endpoint, token, *paths = done.stdout.splitlines()
    assert endpoint == "https://huggingface.co"
    assert token == "None"
    assert [path for path in paths if not Path(path).is_relative_to(Path(root))] == []


def test_a_child_that_needs_the_agent_registry_does_not_ask_the_hub():
    probe = (
        "from huggingface_hub import constants\n"
        "from huggingface_hub.utils import _detect_agent\n"
        "constants.HF_HUB_OFFLINE = False\n"
        "_detect_agent._fetch_registry = lambda: exit('the Hub was asked')\n"
        "print(constants.HF_HOME)\n"
        "print(_detect_agent._load_registry())\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True, encoding="utf-8"
    )
    assert done.returncode == 0, done.stderr
    home, registry = done.stdout.splitlines()
    assert Path(home).is_relative_to(Path(SUITE_DATA_ROOT.name)), home
    assert registry == "{'standardEnvVars': [], 'harnesses': {}}"


def test_a_child_without_hf_home_falls_back_to_the_watched_folder():
    env = {name: value for name, value in os.environ.items() if name != "HF_HOME"}
    probe = "from huggingface_hub import constants; print(constants.HF_HOME)"
    done = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True, encoding="utf-8", env=env
    )
    assert done.returncode == 0, done.stderr
    assert Path(done.stdout.strip()) == FALLBACK_HF_HOME


_WRITES_THERE = """
import os
from pathlib import Path


def test_it():
    Path(os.environ["XDG_CACHE_HOME"], "huggingface", "hub").mkdir(parents=True)
"""


@pytest.mark.parametrize("workers", ["0", "2"])
@pytest.mark.parametrize(
    ("body", "code"),
    [(_WRITES_THERE, 1), ("def test_it():\n    pass\n", 0)],
    ids=["writes-there", "leaves-it-alone"],
)
def test_a_run_fails_only_when_a_test_writes_into_the_watched_folder(tmp_path, workers, body, code):
    (tmp_path / "conftest.py").write_text(
        "from tests.conftest import pytest_sessionfinish  # noqa: F401\n", encoding="utf-8"
    )
    (tmp_path / "test_inner.py").write_text(body, encoding="utf-8")
    (tmp_path / "pytest.ini").write_text("[pytest]\n", encoding="utf-8")
    env = {
        name: value
        for name, value in os.environ.items()
        if not name.startswith(("PYTEST_", "COVERAGE_", "COV_CORE_"))
    }
    env["TEST_XDG_CACHE_HOME"] = str(tmp_path / "watched")
    env["PYTHONPATH"] = child_pythonpath(Path(__file__).parents[1])
    done = subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-n", workers, str(tmp_path)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
    )
    assert done.returncode == code, done.stdout + done.stderr
    assert ("wrote into" in done.stderr) is bool(code), done.stderr


def test_a_setting_saved_to_the_default_library_leaves_the_real_config_alone():
    real_config = _real_root() / "config.toml"
    before = real_config.stat().st_mtime_ns if real_config.exists() else None
    restored = Config().data_root
    # Checked before the save, so a run that fails here never writes the real file.
    _assert_temporary(restored)

    settings.update_values(restored, {_PROBE_KEY: "saved"})
    try:
        assert settings.load(restored).get(_PROBE_KEY) == "saved"
    finally:
        settings.delete_value(restored, _PROBE_KEY)

    assert (real_config.stat().st_mtime_ns if real_config.exists() else None) == before

"""Point the run's library, engine slot, cache and Hugging Face folder at a temporary one.

Every test restores ``cfg`` to the root built here, and a thread that outlives
its test writes there. It must run before lilbee builds ``cfg`` and before
huggingface_hub reads its constants, which both happen at import.
"""

import os
import sys
import tempfile
from pathlib import Path

if {"lilbee.core.config", "huggingface_hub"} & sys.modules.keys():
    raise ImportError("import tests._suite_data_root before lilbee and huggingface_hub")

SUITE_DATA_ROOT = tempfile.TemporaryDirectory(prefix="lilbee-tests-", ignore_cleanup_errors=True)
os.environ["LILBEE_DATA"] = SUITE_DATA_ROOT.name
os.environ.pop("LILBEE_DATA_ROOT", None)
os.environ["LILBEE_ENGINE_DIR"] = os.path.join(SUITE_DATA_ROOT.name, "engine-slot")
# Each of these moves one part of the Hugging Face folder away from HF_HOME.
_HF_FOLDER_VARIABLES = (
    "HF_HUB_CACHE",
    "HUGGINGFACE_HUB_CACHE",
    "HF_ASSETS_CACHE",
    "HUGGINGFACE_ASSETS_CACHE",
    "HF_XET_CACHE",
    "HF_TOKEN_PATH",
    "HUGGINGFACE_CO_STAGING",
)


HF_HOME = Path(SUITE_DATA_ROOT.name) / "huggingface"
# A process without HF_HOME uses XDG_CACHE_HOME/huggingface. The run owns that folder
# and fails if anything is there at its end. An xdist worker inherits the controller's.
os.environ["XDG_CACHE_HOME"] = os.environ.setdefault(
    "TEST_XDG_CACHE_HOME", os.path.join(SUITE_DATA_ROOT.name, ".cache")
)
FALLBACK_HF_HOME = Path(os.environ["XDG_CACHE_HOME"]) / "huggingface"
for _name in _HF_FOLDER_VARIABLES:
    os.environ.pop(_name, None)
os.environ["HF_HOME"] = str(HF_HOME)
# huggingface_hub asks the configured Hub for its agent registry when this file is
# missing or a day old, and it stores and reuses whatever a stand-in Hub answers.
HF_HOME.mkdir()
(HF_HOME / ".agent_harnesses.json").write_text(
    '{"standardEnvVars": [], "harnesses": {}}', encoding="utf-8"
)
os.environ["HF_HUB_OFFLINE"] = "1"

# Imported after the environment above: lilbee's package init imports
# huggingface_hub's constants, which read it.
import lilbee.core.system  # noqa: E402

platform_default_cache_dir = lilbee.core.system.default_cache_dir
_RUN_CACHE_DIR = Path(SUITE_DATA_ROOT.name) / "cache"


def _run_cache_dir() -> Path:
    """The run's stand-in for the platform cache directory."""
    return _RUN_CACHE_DIR


# lilbee has no variable of its own that moves its cache location alone, so the run
# patches the one function that gives it; the platform original above stays
# importable for the tests that check its formula.
lilbee.core.system.default_cache_dir = _run_cache_dir

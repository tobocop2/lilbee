"""Checks of the engine for the plain pip install smoke: ``no-wheel`` before, ``pack`` after."""

from __future__ import annotations

import sys
from importlib.metadata import distributions

_ENGINE_DIST_PREFIX = "lilbee-engine"


def engine_distributions() -> list[str]:
    """The installed distributions that carry an engine."""
    names = (str(dist.metadata["Name"]).lower().replace("_", "-") for dist in distributions())
    return sorted(name for name in names if name.startswith(_ENGINE_DIST_PREFIX))


def no_engine_wheel() -> str:
    """Why the install holds an engine wheel, or an empty string when it holds none."""
    found = engine_distributions()
    if not found:
        return ""
    return f"an engine distribution is already installed: {', '.join(found)}"


def engine_from_pack() -> str:
    """Why a launch would not use the installed pack, or an empty string when it would."""
    from lilbee.core.config import cfg
    from lilbee.providers.fleet.binary import EngineSource, llama_server_source
    from lilbee.providers.fleet.engine_store import engines_root

    root = engines_root(cfg.models_dir).resolve()
    found = llama_server_source()
    if found is None:
        return f"no llama-server is installed under {root}"
    source, path = found
    if source is not EngineSource.PACK or not path.resolve().is_relative_to(root):
        return f"the engine is {path} from source '{source.value}', not a pack under {root}"
    print(f"engine from the first-use pack: {path}")
    return ""


_CHECKS = {"no-wheel": no_engine_wheel, "pack": engine_from_pack}


def main(argv: list[str]) -> int:
    failure = _CHECKS[argv[0]]()
    if failure:
        print(f"FAIL: {failure}", file=sys.stderr)
    return 1 if failure else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

"""Builds an executable that stands in for lilbee, for the tests of the driver and the cells.

It shares no constant with cells.py: its texts, rows and refs are its own.
"""

from __future__ import annotations

import json
import shlex
import sys
from pathlib import Path
from typing import Any

from lilbee.app import engine_service
from tests.e2e.driver import Install, Target
from tests.e2e.scenarios import Scenario

FAKE = Path(__file__).parent / "fake_lilbee.py"
KEYWORDS = {
    "lighthouse-log.pdf": ["marlowe"],
    "orchard-ledger.docx": ["pellam"],
    "heron-sign.png": ["heron"],
}
CARDS = {"cuda": [{"label": "CUDA0"}], "metal": [{"label": "MTL0"}], "vulkan": [{"label": "V0"}]}
# The format qualifier that a ref needs for an engine that loads no GGUF file.
QUALIFIERS = {"mlx": "#mlx", "ovms": "#openvino"}


def _ref(engine: str, repo: str) -> str:
    return repo + QUALIFIERS.get(engine, "")


def _picker_rows(scenario: Scenario) -> tuple[list[str], list[str]]:
    """The engine rows the picker lists for the chat model, and the rows its cursor stops on.

    The product's own listing is the source. The cursor skips a row that is not selectable.
    """
    ref = _ref(scenario.engines["chat"], scenario.models["chat"])
    options = [o for o in engine_service.engine_options(ref) if o.name != "auto"]
    return [o.name for o in options], [o.name for o in options if o.selectable]


def fake_install(folder: Path, scenario: Scenario | None = None, **extra: Any) -> Install:
    """A script in `folder` that runs fake_lilbee.py with a sidecar of the scenario's facts.

    `extra` adds keys to the sidecar; `ignore_choices` makes the fake ignore engine choices.
    """
    listed, stops = _picker_rows(scenario) if scenario else ([], [])
    sidecar = {
        "gpus": CARDS.get(scenario.device or "", []) if scenario else [],
        "models": [_ref(scenario.engines[r], m) for r, m in scenario.models.items()]
        if scenario
        else [],
        "keywords": KEYWORDS,
        "picker_rows": listed,
        "picker_order": stops,
        **extra,
    }
    sidecar_file = folder / "sidecar.json"
    sidecar_file.write_text(json.dumps(sidecar), encoding="utf-8")
    if sys.platform == "win32":
        # Windows cannot run a shebang script; it runs a .cmd file by its path.
        script = folder / "lilbee.cmd"
        script.write_text(
            "@echo off\r\n"
            f'set "FAKE_LILBEE_SIDECAR={sidecar_file}"\r\n'
            f'"{sys.executable}" "{FAKE}" %*\r\n',
            encoding="utf-8",
        )
        return Install(Target.SOURCE, script)
    script = folder / "lilbee"
    script.write_text(
        "#!/bin/sh\n"
        f"FAKE_LILBEE_SIDECAR={shlex.quote(str(sidecar_file))} "
        f'exec {shlex.quote(sys.executable)} {shlex.quote(str(FAKE))} "$@"\n',
        encoding="utf-8",
    )
    script.chmod(0o755)
    return Install(Target.SOURCE, script)

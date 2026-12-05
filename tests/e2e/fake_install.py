"""Builds an executable that stands in for lilbee, for the tests of the driver and the cells."""

from __future__ import annotations

import json
import shlex
import sys
from pathlib import Path
from typing import Any

from tests.e2e.cells import CORPUS, ENGINE_PICKER_ORDER
from tests.e2e.driver import Install, Target
from tests.e2e.scenarios import Scenario

FAKE = Path(__file__).parent / "fake_lilbee.py"
KEYWORDS = {
    CORPUS[0].name: ["marlowe"],
    CORPUS[1].name: ["pellam"],
    CORPUS[2].name: ["heron"],
}


def fake_install(folder: Path, scenario: Scenario | None = None, **extra: Any) -> Install:
    """A script in `folder` that runs fake_lilbee.py with a sidecar of the scenario's facts.

    `extra` adds keys to the sidecar; `ignore_choices` makes the fake ignore engine choices.
    """
    panel = scenario.expect.get("panel", []) if scenario else []
    sidecar = {
        "devices": {row["role"]: row["device"] for row in panel},
        "models": list(scenario.models.values()) if scenario else [],
        "keywords": KEYWORDS,
        "picker_order": list(ENGINE_PICKER_ORDER),
        **extra,
    }
    sidecar_file = folder / "sidecar.json"
    sidecar_file.write_text(json.dumps(sidecar), encoding="utf-8")
    script = folder / "lilbee"
    script.write_text(
        "#!/bin/sh\n"
        f"FAKE_LILBEE_SIDECAR={shlex.quote(str(sidecar_file))} "
        f'exec {shlex.quote(sys.executable)} {shlex.quote(str(FAKE))} "$@"\n',
        encoding="utf-8",
    )
    script.chmod(0o755)
    return Install(Target.SOURCE, script)

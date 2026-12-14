"""Print the engine rows of the picker for a model as JSON, with no test fixtures in play."""

from __future__ import annotations

import json
import sys
from typing import Any

from lilbee.app import engine_service
from lilbee.providers.fleet.engines.choice import AUTO


def rows(ref: str) -> list[list[Any]]:
    """One `[name, selectable]` pair for each engine row that the picker lists after auto."""
    return [
        [option.name, option.selectable]
        for option in engine_service.engine_options(ref)
        if option.name != AUTO
    ]


def main(ref: str) -> None:
    """Write the rows of the picker for `ref` as JSON."""
    sys.stdout.write(json.dumps(rows(ref)))


if __name__ == "__main__":
    main(sys.argv[1])

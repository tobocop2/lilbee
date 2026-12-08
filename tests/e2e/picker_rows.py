"""Print the engine rows of the picker for a model as JSON, with no test fixtures in play."""

from __future__ import annotations

import json
import sys

from lilbee.app import engine_service
from lilbee.providers.fleet.engines.choice import AUTO


def main(ref: str) -> None:
    """Write one `[name, selectable]` pair for each engine row that the picker lists after auto."""
    rows = [
        [option.name, option.selectable]
        for option in engine_service.engine_options(ref)
        if option.name != AUTO
    ]
    sys.stdout.write(json.dumps(rows))


if __name__ == "__main__":
    main(sys.argv[1])

"""Compare two pin files of accept_chat_window.py: usage pinscmp.py <committed.json> <recorded.json>.

Prints one PINS-CMP line; exits 1 when a key both files hold has a different value.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def main() -> int:
    committed = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    recorded = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
    shared = sorted(set(committed) & set(recorded))
    differ = [key for key in shared if committed[key] != recorded[key]]
    gone = sorted(set(committed) - set(recorded))
    new = sorted(set(recorded) - set(committed))
    print(
        f"PINS-CMP committed={len(committed)} recorded={len(recorded)} shared={len(shared)} "
        f"differ={len(differ)} gone={len(gone)} new={len(new)}"
    )
    for key in differ[:20]:
        print(f"PINS-DIFF {key} committed={committed[key]} recorded={recorded[key]}")
    for key in gone[:20]:
        print(f"PINS-GONE {key}")
    return 1 if differ or gone or not shared else 0


if __name__ == "__main__":
    sys.exit(main())

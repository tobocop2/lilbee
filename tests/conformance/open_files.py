"""Print the files that one process holds open, as a JSON list: open_files.py <pid>."""

from __future__ import annotations

import json
import sys

import psutil


def main() -> None:
    try:
        files = [f.path for f in psutil.Process(int(sys.argv[1])).open_files()]
    except psutil.NoSuchProcess:
        files = []  # A process that ended holds no file.
    print(json.dumps(files), flush=True)
    # On Windows a normal exit can block after the lookup; a kill cannot.
    psutil.Process().kill()


if __name__ == "__main__":
    main()

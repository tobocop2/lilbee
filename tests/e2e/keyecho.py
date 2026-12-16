"""A stand-in program for the terminal tests: it reports its terminal and each key it reads."""

from __future__ import annotations

import os
import shutil
import sys

QUIT_KEY = "Q"
NEWLINE = "\r\n"


def say(text: str) -> None:
    sys.stdout.write(text + NEWLINE)
    sys.stdout.flush()


def keys_windows() -> list[str]:
    import msvcrt

    return [msvcrt.getwch()]


def keys_posix() -> list[str]:
    import codecs

    decoder = codecs.getincrementaldecoder("utf-8")()
    data = os.read(0, 1024)
    return list(decoder.decode(data)) if data else []


def main() -> None:
    columns, rows = shutil.get_terminal_size()
    read_keys = keys_windows
    if sys.platform != "win32":
        import tty

        tty.setraw(0)
        read_keys = keys_posix
    names = sorted(os.environ)
    say(f"ready size={columns}x{rows} tty={sys.stdin.isatty() and sys.stdout.isatty()}")
    say(f"env no_color={'NO_COLOR' in names} term={os.environ.get('TERM')}")
    say(f"scenario={os.environ.get('E2E_SCENARIO_VAR')}   ")
    while True:
        for key in read_keys():
            say(f"key U+{ord(key):04X}")
            if key == QUIT_KEY:
                return


if __name__ == "__main__":
    main()

"""No interrupt at any point of a warm leaves it held, with the interrupt's error kept."""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

SWEEP = Path(__file__).parent / "_warm_keep_sweep.py"


@pytest.mark.skipif(
    sys.version_info[:2] != (3, 12),
    reason="the sweep counts the points where CPython 3.12 checks for a signal",
)
def test_a_kept_interrupt_at_every_point_of_a_warm_leaves_no_warm_held() -> None:
    """The sweep runs in its own process: it traces every call, which a test run must not do."""
    env = {key: value for key, value in os.environ.items() if not key.startswith("COV_CORE")}
    result = subprocess.run(
        [sys.executable, str(SWEEP)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=900,
        env=env,
        check=False,
        stdin=subprocess.DEVNULL,
    )
    rows = re.findall(r"^ROW (\S+) points=(\d+) red=(\d+)$", result.stdout, flags=re.M)
    assert len(rows) == 6, result.stdout + result.stderr
    assert all(int(points) > 0 for _name, points, _red in rows), result.stdout
    assert "RED" not in result.stdout, result.stdout
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize(
    ("filename", "watched"),
    [
        ("/src/lilbee/providers/fleet/provider.py", True),
        (r"C:\src\lilbee\providers\fleet\provider.py", True),
        (r"C:\src\lilbee\providers\warm_progress.py", True),
        (r"C:\Python312\Lib\contextlib.py", True),
        (r"C:\src\lilbee\providers\fleet\other.py", False),
        ("/src/lilbee/providers/fleet/provider.pyc", False),
    ],
)
def test_the_sweep_watches_a_module_whichever_separator_its_path_uses(
    filename: str, watched: bool
) -> None:
    from tests._warm_keep_sweep import is_watched

    assert is_watched(filename) is watched

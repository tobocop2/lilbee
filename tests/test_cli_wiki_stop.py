"""A SIGTERM during ``lilbee wiki build`` leaves a finished page."""

from __future__ import annotations

import signal
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import clean_env
from tests._signals import child_preexec

posix_only = pytest.mark.skipif(sys.platform == "win32", reason="POSIX signal delivery")
_CEILING_S = 90

# A build of one page through the real page persistence. The page file write waits for
# the stop and then takes a second.
_ENTRY = """\
import os
import sys
import time
from unittest import mock

import lilbee.wiki
import lilbee.wiki.page
import lilbee.wiki.persistence as persistence
from lilbee.wiki.shared import PageTarget


def mark(text):
    os.write(1, f"\\n{text}\\n".encode())


def slow_write_page(wiki_root, subdir, slug, *args, **kwargs):
    mark("WRITING")
    time.sleep(1.0)
    return wiki_root / subdir / f"{slug}.md"


def build(config, on_progress, cancel):
    store = mock.MagicMock()
    store.replace_citations_for_wiki.side_effect = lambda *args: mark("CITATIONS WRITTEN")
    store.replace_chunks.side_effect = lambda *args: mark("PAGE INDEXED")
    root = config.data_root / "wiki"
    target = PageTarget(root, "entities", "bee", "wiki/entities/bee.md", "entity", "bee")
    persistence.persist_and_finalize("body", target, [], [], store, config)
    raise SystemExit(3)


lilbee.wiki.run_full_build = build
lilbee.wiki.page.write_page = slow_write_page
lilbee.wiki.page.wiki_page_rows = lambda *args: []
persistence.update_wiki_index = lambda config: None
persistence.append_wiki_log = lambda *args: mark("LOGGED")
sys.argv = ["lilbee", *sys.argv[1:]]
from lilbee.runtime.launcher import main

main()
"""


@posix_only
def test_a_sigterm_during_a_wiki_build_ends_after_the_whole_page(tmp_path: Path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    child = subprocess.Popen(
        [sys.executable, "-u", "-c", _ENTRY, "wiki", "build", "--data-dir", str(data)],
        env={**clean_env(data), "HF_HUB_OFFLINE": "1", "LILBEE_WIKI": "true"},
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        encoding="utf-8",
        preexec_fn=child_preexec(),
    )
    assert child.stdout is not None
    try:
        seen = []
        for line in iter(child.stdout.readline, ""):
            seen.append(line)
            if line.strip() == "WRITING":
                break
        child.send_signal(signal.SIGTERM)
        rest, _ = child.communicate(timeout=_CEILING_S)
    finally:
        child.kill()
    output = "".join(seen) + rest
    for step in ("CITATIONS WRITTEN", "PAGE INDEXED", "LOGGED"):
        assert step in output, output
    assert child.returncode == 128 + signal.SIGTERM, output

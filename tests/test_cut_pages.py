"""The collection of cut pages belongs to the read that opened it."""

from __future__ import annotations

import threading

from lilbee.providers.cut_pages import collect_cut_pages, note_cut_page


def test_two_reads_at_once_keep_their_own_pages() -> None:
    both_open = threading.Barrier(2, timeout=30)
    kept: dict[str, list[str]] = {"first": [], "second": []}

    def read(name: str) -> None:
        with collect_cut_pages(kept[name]):
            both_open.wait()
            note_cut_page(name)
            # Neither read closes its collection until both have recorded.
            both_open.wait()

    threads = [threading.Thread(target=read, args=(name,)) for name in kept]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)

    assert kept == {"first": ["first"], "second": ["second"]}

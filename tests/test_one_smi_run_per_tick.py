"""A GPU stats tick starts one nvidia-smi child, not one for the stats and one for the cards."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from lilbee.providers.fleet import devices, gpu_stats
from lilbee.providers.fleet.gpu_backends import nvidia as nvidia_mod
from lilbee.providers.fleet.pci import PciAddress
from tests._nvidia_smi import answers_by_column, card

_TICK_S = 1.0
_A1 = PciAddress.parse("0000:01:00.0")
_A2 = PciAddress.parse("0000:02:00.0")
_A3 = PciAddress.parse("0000:03:00.0")


class _Host:
    """Cards behind a counting runner and a clock the test advances."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.cards = [card("0000:01:00.0"), card("0000:02:00.0")]
        self.fail_card_queries = 0
        self.fail_everything = False
        self.fail_stats = False
        self.runs: list[list[str]] = []
        self.now = 100.0

        def counting(tool: str, args: list[str], *rest: object) -> tuple[str, int | None]:
            self.runs.append(list(args))
            if self.fail_everything:
                return "", None
            if self.fail_stats and not self.is_card_query(args):
                return "", None
            if self.is_card_query(args) and self.fail_card_queries > 0:
                self.fail_card_queries -= 1
                return "", None
            return answers_by_column(*self.cards)(tool, args, *rest)

        monkeypatch.setattr(nvidia_mod, "run_tool", counting)
        monkeypatch.setattr(nvidia_mod.time, "monotonic", lambda: self.now)

    @staticmethod
    def is_card_query(args: list[str]) -> bool:
        return any("uuid" in a for a in args)

    def card_queries(self) -> int:
        return sum(1 for args in self.runs if self.is_card_query(args))

    def tick(self) -> dict[int, gpu_stats.GpuStat]:
        """One stats tick one second after the last; returns its stats."""
        self.now += _TICK_S
        fleet = [
            SimpleNamespace(index=i, backend="CUDA", name="RTX 3090", free_bytes=0, total_bytes=8)
            for i in (0, 1)
        ]
        return gpu_stats.probe_gpu_stats(fleet)

    def addresses(self) -> dict[int, PciAddress]:
        """The address map one second after the last read."""
        self.now += _TICK_S
        return devices.cuda_addresses()


@pytest.fixture
def host(monkeypatch: pytest.MonkeyPatch) -> _Host:
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    return _Host(monkeypatch)


def _utils(stats: dict[int, gpu_stats.GpuStat]) -> list[int | None]:
    return [s.utilization_pct for s in stats.values()]


def test_a_warm_tick_starts_one_nvidia_smi_child(host: _Host) -> None:
    assert _utils(host.tick()) == [40, 40]

    host.runs.clear()

    assert _utils(host.tick()) == [40, 40]
    assert len(host.runs) == 1


def test_a_failed_card_query_is_asked_again_on_the_next_tick(host: _Host) -> None:
    host.fail_card_queries = 1

    assert _utils(host.tick()) == [None, None]
    assert _utils(host.tick()) == [40, 40]

    host.runs.clear()

    assert _utils(host.tick()) == [40, 40]
    assert len(host.runs) == 1


def test_a_card_that_joins_the_host_is_read_on_the_next_tick(host: _Host) -> None:
    assert host.addresses() == {0: _A1, 1: _A2}

    host.cards.append(card("0000:03:00.0"))

    assert host.addresses() == {0: _A1, 1: _A2, 2: _A3}


def test_a_card_that_leaves_the_host_drops_out_of_the_map(host: _Host) -> None:
    assert host.addresses() == {0: _A1, 1: _A2}

    host.cards.pop()

    assert host.addresses() == {0: _A1}


def test_a_new_mask_builds_the_map_again(host: _Host, monkeypatch: pytest.MonkeyPatch) -> None:
    assert host.addresses() == {0: _A1, 1: _A2}
    before = host.card_queries()

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")

    assert host.addresses() == {0: _A2}
    assert host.card_queries() == before + 1


def test_a_host_that_prints_no_address_asks_for_the_cards_every_time(host: _Host) -> None:
    host.fail_everything = True

    assert host.addresses() == {}
    assert host.addresses() == {}
    assert host.card_queries() == 2


def test_a_card_that_does_not_read_in_the_card_query_keeps_the_query_running(host: _Host) -> None:
    unread = card("0000:02:00.0")
    unread["memory.free"] = "[N/A]"
    host.cards = [card("0000:01:00.0"), unread]

    assert host.addresses() == {0: _A1}
    before = host.card_queries()

    assert host.addresses() == {0: _A1}
    assert host.card_queries() == before + 1


def test_a_map_under_a_mask_is_kept_for_the_next_call(
    host: _Host, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    assert host.addresses() == {0: _A2}
    before = host.card_queries()

    assert host.addresses() == {0: _A2}
    assert host.card_queries() == before


def test_a_failed_card_query_under_a_mask_is_asked_again(
    host: _Host, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    host.fail_card_queries = 1

    assert host.addresses() == {}
    assert host.addresses() == {0: _A2}


def test_a_map_is_not_kept_when_the_stats_probe_prints_nothing(host: _Host) -> None:
    host.fail_stats = True

    assert host.addresses() == {0: _A1, 1: _A2}
    before = host.card_queries()

    assert host.addresses() == {0: _A1, 1: _A2}
    assert host.card_queries() == before + 1


def test_a_new_memo_builds_once_and_holds_the_map_for_the_same_key() -> None:
    memo = nvidia_mod._KeyedMemo()
    builds: list[int] = []

    def build() -> dict[int, PciAddress]:
        builds.append(1)
        return {0: _A1}

    key = (frozenset({_A1}), None)

    assert memo.get(key, build) == {0: _A1}
    assert memo.get(key, build) == {0: _A1}
    assert len(builds) == 1

"""A GPU stats tick starts one nvidia-smi child, not one for the stats and one for the cards."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from lilbee.providers.fleet import gpu_stats
from lilbee.providers.fleet.gpu_backends import nvidia as nvidia_mod
from tests._nvidia_smi import answers_by_column, card

_TICK_S = 1.0


class _Host:
    """Two cards behind a counting runner and a clock the test advances."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        answer = answers_by_column(card("0000:01:00.0"), card("0000:02:00.0"))
        self.runs: list[list[str]] = []
        self.now = 100.0

        def counting(tool: str, args: list[str], *rest: object) -> tuple[str, int | None]:
            self.runs.append(list(args))
            return answer(tool, args, *rest)

        monkeypatch.setattr(nvidia_mod, "run_tool", counting)
        monkeypatch.setattr(nvidia_mod.time, "monotonic", lambda: self.now)

    def tick(self) -> dict[int, gpu_stats.GpuStat]:
        """One stats tick one second after the last; returns its stats."""
        self.now += _TICK_S
        fleet = [
            SimpleNamespace(index=i, backend="CUDA", name="RTX 3090", free_bytes=0, total_bytes=8)
            for i in (0, 1)
        ]
        return gpu_stats.probe_gpu_stats(fleet)


@pytest.fixture
def host(monkeypatch: pytest.MonkeyPatch) -> _Host:
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    return _Host(monkeypatch)


def test_a_warm_tick_starts_one_nvidia_smi_child(host: _Host) -> None:
    first = host.tick()
    assert [s.utilization_pct for s in first.values()] == [40, 40]

    host.runs.clear()
    second = host.tick()

    assert [s.utilization_pct for s in second.values()] == [40, 40]
    assert len(host.runs) == 1

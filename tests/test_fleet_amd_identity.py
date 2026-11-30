"""An AMD reading joins an engine device by bus address, never by the tool's card number."""

from __future__ import annotations

import json

import pytest

from lilbee.providers.fleet import devices
from lilbee.providers.fleet.devices import FleetDevice
from lilbee.providers.fleet.gpu_backends import amd as amd_mod
from lilbee.providers.fleet.gpu_stats import (
    GpuStat,
    _merged_stats,
    probe_gpu_stats,
    probe_throttle_signal,
)
from lilbee.providers.fleet.pci import PciAddress

GIB = 1024**3
_XTX = PciAddress(0, 3, 0, 0)
_6600 = PciAddress(0, 7, 0, 0)
_IGPU = PciAddress(0, 0xC, 0, 0)


def _row(util: int, temp: int, bus: str, series: str) -> dict[str, str]:
    return {
        "GPU use (%)": str(util),
        "Temperature (Sensor edge) (C)": str(temp),
        "PCI Bus": bus,
        "Card Series": series,
    }


# rocm-smi lists the iGPU between the two cards; the engine does not see it.
_ROCM = json.dumps(
    {
        "card0": _row(70, 66, "0000:07:00.0", "Navi 23 [Radeon RX 6600]"),
        "card1": _row(5, 40, "0000:0c:00.0", "Raphael"),
        "card2": _row(20, 50, "0000:03:00.0", "Navi 31 [Radeon RX 7900 XTX]"),
    }
)
_AMD_LIST = json.dumps(
    [
        {"gpu": 0, "bdf": "0000:07:00.0"},
        {"gpu": 1, "bdf": "0000:0c:00.0"},
        {"gpu": 2, "bdf": "0000:03:00.0"},
    ]
)
_AMD_METRIC = json.dumps(
    [
        {"gpu": i, "gfx_activity": u, "temperature_c": t}
        for i, (u, t) in enumerate([(70, 66), (5, 40), (20, 50)])
    ]
)


_AMD_STATIC = json.dumps(
    [
        {"gpu": 0, "asic": {"market_name": "AMD Radeon RX 6600"}},
        {"gpu": 1, "asic": {"market_name": "Raphael"}},
        {"gpu": 2, "asic": {"market_name": "AMD Radeon RX 7900 XTX"}},
    ]
)


@pytest.fixture
def tools(monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    """The text each tool prints, by tool name and first argument."""
    answers = {"rocm-smi": _ROCM}

    def run(tool: str, args: list[str], _timeout: float) -> str:
        return answers.get(tool if tool == "rocm-smi" else f"{tool} {args[0]}", "")

    monkeypatch.setattr(amd_mod, "run_smi", run)
    for var in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
        monkeypatch.delenv(var, raising=False)
    return answers


def _fleet(*names: str, backend: str = "ROCm") -> list[FleetDevice]:
    return [FleetDevice(backend, i, n, 8 * GIB, 8 * GIB) for i, n in enumerate(names)]


_XTX_AND_6600 = ("AMD Radeon RX 7900 XTX", "AMD Radeon RX 6600")


def _merged(devs: list[FleetDevice]) -> list[GpuStat]:
    """Every device sampled, as the throttle does; the panel's one-device rule is not asked."""
    return list(_merged_stats(devs, devs).values())


def _loads(devs: list[FleetDevice]) -> list[tuple[int | None, int | None]]:
    return [(s.utilization_pct, s.temperature_c) for s in probe_gpu_stats(devs).values()]


class TestTheReadingFollowsTheAddress:
    def test_an_igpu_in_the_tool_list_does_not_shift_the_cards(self, tools) -> None:
        assert _loads(_fleet(*_XTX_AND_6600)) == [(20, 50), (70, 66)]

    def test_the_stat_carries_the_address_of_its_card(self, tools) -> None:
        stats = probe_gpu_stats(_fleet(*_XTX_AND_6600))
        assert [s.pci for s in stats.values()] == [_XTX, _6600]

    def test_a_mask_does_not_change_the_card_a_name_selects(self, tools, monkeypatch) -> None:
        monkeypatch.setenv("HIP_VISIBLE_DEVICES", "0")
        assert _loads(_fleet("AMD Radeon RX 6600")) == [(70, 66)]

    def test_the_throttle_signal_reads_the_engines_cards_only(self, tools) -> None:
        signal = probe_throttle_signal(_fleet(*_XTX_AND_6600))
        assert (signal.load_pct, signal.temperature_c) == (45.0, 66.0)

    def test_a_vulkan_listed_card_joins_the_same_way(self, tools) -> None:
        devs = _fleet(*_XTX_AND_6600, backend="Vulkan")
        assert [s.utilization_pct for s in _merged(devs)] == [20, 70]

    def test_a_card_with_no_matching_name_takes_no_sample(self, tools) -> None:
        assert _loads(_fleet("AMD Radeon RX 7900 XTX", "AMD Radeon RX 6600 XT")) == [
            (20, 50),
            (None, None),
        ]

    def test_two_engine_devices_with_one_name_take_no_sample(self, tools) -> None:
        assert _loads(_fleet("AMD Radeon RX 6600", "AMD Radeon RX 6600")) == [
            (None, None),
            (None, None),
        ]

    def test_a_lone_engine_device_reads_the_lone_card_whatever_the_names(self, tools) -> None:
        tools["rocm-smi"] = json.dumps({"card0": _row(33, 44, "0000:07:00.0", "Navi 23")})
        assert _loads(_fleet("AMD Radeon Graphics")) == [(33, 44)]

    def test_a_lone_engine_device_beside_an_igpu_needs_its_name(self, tools) -> None:
        assert _loads(_fleet("AMD Radeon Graphics")) == [(None, None)]


class TestAmdSmiNamesItsCardsByAddressToo:
    @pytest.fixture(autouse=True)
    def _only_amd_smi(self, tools) -> None:
        tools.clear()
        tools["amd-smi list"] = _AMD_LIST
        tools["amd-smi metric"] = _AMD_METRIC
        tools["amd-smi static"] = _AMD_STATIC

    def test_an_igpu_in_the_tool_list_does_not_shift_the_cards(self) -> None:
        assert _loads(_fleet(*_XTX_AND_6600)) == [(20, 50), (70, 66)]

    @pytest.mark.parametrize(
        "static",
        [
            "not json",
            json.dumps([{"gpu": 2, "asic": "none"}, {"gpu": 0, "asic": {"market_name": 7}}]),
        ],
        ids=["no-answer", "no-name"],
    )
    def test_two_cards_with_no_names_take_no_sample(self, tools, static: str) -> None:
        tools["amd-smi static"] = static
        assert _loads(_fleet(*_XTX_AND_6600)) == [(None, None), (None, None)]

    def test_the_card_list_carries_the_bdf_of_each_card(self) -> None:
        assert [c.sample.pci for c in amd_mod.cards()] == [_6600, _IGPU, _XTX]

    def test_a_sole_engine_device_reads_the_sole_card(self, tools) -> None:
        tools["amd-smi list"] = json.dumps([{"gpu": 0, "bdf": "0000:07:00.0"}])
        assert _loads(_fleet("AMD Radeon RX 6600")) == [(70, 66)]

    def test_a_card_with_no_bdf_is_left_out(self, tools) -> None:
        tools["amd-smi list"] = json.dumps([{"gpu": 0}, {"gpu": 2, "bdf": "0000:03:00.0"}])
        assert [c.sample.pci for c in amd_mod.cards()] == [_XTX]

    def test_no_bdf_list_leaves_no_card(self, tools) -> None:
        tools["amd-smi list"] = "not json"
        assert amd_mod.cards() == []


def test_a_tool_answer_that_is_no_card_map_names_no_card(tools) -> None:
    tools["rocm-smi"] = json.dumps([_row(1, 2, "0000:07:00.0", "Navi 23")])
    assert amd_mod.cards() == []


class TestEachEngineDeviceTakesTheAddressOfItsCard:
    def test_the_probe_attaches_the_address_by_name(self, tools) -> None:
        found = devices.attach_pci(_fleet(*_XTX_AND_6600))
        assert [d.pci for d in found] == [_XTX, _6600]

    def test_a_hip_device_is_attached_too(self, tools) -> None:
        found = devices.attach_pci(_fleet(*_XTX_AND_6600, backend="HIP"))
        assert [d.pci for d in found] == [_XTX, _6600]

    def test_a_device_whose_name_matches_no_card_keeps_none(self, tools) -> None:
        assert [d.pci for d in devices.attach_pci(_fleet("AMD Radeon Pro W7800"))] == [None]

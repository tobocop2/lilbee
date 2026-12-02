"""An AMD reading joins an engine device by card name and card count, never by card number."""

from __future__ import annotations

import json

import pytest

from lilbee.providers.fleet import devices
from lilbee.providers.fleet import gpu_stats as stats_mod
from lilbee.providers.fleet.devices import FleetDevice
from lilbee.providers.fleet.gpu_backends import amd as amd_mod
from lilbee.providers.fleet.gpu_stats import probe_gpu_stats, probe_throttle_signal
from lilbee.providers.fleet.pci import PciAddress

GIB = 1024**3
_XTX = PciAddress(0, 3, 0, 0)
_6600 = PciAddress(0, 7, 0, 0)
_IGPU = PciAddress(0, 0xC, 0, 0)

_XTX_NAME = "AMD Radeon RX 7900 XTX"
_6600_NAME = "AMD Radeon RX 6600"
_XTX_AND_6600 = (_XTX_NAME, _6600_NAME)
_TIMEOUT = 5.0


def _row(
    util: int, temp: int, bus: str | None, series: str | None, key: str = "Card Series"
) -> dict[str, str]:
    row = {"GPU use (%)": str(util), "Temperature (Sensor edge) (C)": str(temp)}
    if bus is not None:
        row["PCI Bus"] = bus
    if series is not None:
        row[key] = series
    return row


def _cards(*rows: dict[str, str]) -> str:
    return json.dumps({f"card{i}": row for i, row in enumerate(rows)})


# rocm-smi lists the iGPU between the two cards; the engine does not see it.
_ROCM = _cards(
    _row(70, 66, "0000:07:00.0", _6600_NAME),
    _row(5, 40, "0000:0c:00.0", "Raphael"),
    _row(20, 50, "0000:03:00.0", _XTX_NAME),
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
        {"gpu": 0, "asic": {"market_name": _6600_NAME}},
        {"gpu": 1, "asic": {"market_name": "Raphael"}},
        {"gpu": 2, "asic": {"market_name": _XTX_NAME}},
    ]
)

# What each amd-smi call must carry to get its answer, by the call's first argument.
_AMD_SMI_FLAGS = {
    "metric": {"--usage", "--temperature", "--json"},
    "list": {"--json"},
    "static": {"--asic", "--json"},
}


@pytest.fixture
def tools(monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    """The text each tool prints, by tool name and first argument.

    The fake answers as the real tools do: rocm-smi prints a field only when its flag is
    given, and amd-smi answers a call only when it carries the call's flags and a time limit.
    """
    answers = {"rocm-smi": _ROCM}

    def run(tool: str, args: list[str], timeout: float) -> str:
        assert timeout == _TIMEOUT
        if tool == "rocm-smi":
            return _rocm_answer(answers.get("rocm-smi", ""), args)
        if not _AMD_SMI_FLAGS[args[0]] <= set(args):
            return ""
        return answers.get(f"{tool} {args[0]}", "")

    monkeypatch.setattr(amd_mod, "run_smi", run)
    for var in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
        monkeypatch.delenv(var, raising=False)
    return answers


def _rocm_answer(text: str, args: list[str]) -> str:
    """*text* with the fields whose flag is missing from *args* taken out."""
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return text
    if not isinstance(data, dict):
        return text
    dropped = set()
    if "--showbus" not in args:
        dropped.add("PCI Bus")
    if "--showproductname" not in args:
        dropped |= {"Card Series", "Card series"}
    return json.dumps(
        {k: {f: v for f, v in row.items() if f not in dropped} for k, row in data.items()}
    )


def _without(args: tuple[str, ...], flag: str) -> tuple[str, ...]:
    assert flag in args
    return tuple(a for a in args if a != flag)


def _fleet(*names: str, backend: str = "ROCm") -> list[FleetDevice]:
    return [FleetDevice(backend, i, n, 8 * GIB, 8 * GIB) for i, n in enumerate(names)]


def _loads(devs: list[FleetDevice]) -> list[tuple[int | None, int | None]]:
    return [(s.utilization_pct, s.temperature_c) for s in probe_gpu_stats(devs).values()]


def _throttle(devs: list[FleetDevice]) -> tuple[float | None, float | None]:
    signal = probe_throttle_signal(devs)
    return signal.load_pct, signal.temperature_c


_NONE_TWICE = [(None, None), (None, None)]


class TestTheReadingFollowsTheCardName:
    def test_an_igpu_in_the_tool_list_does_not_shift_the_cards(self, tools) -> None:
        assert _loads(_fleet(*_XTX_AND_6600)) == [(20, 50), (70, 66)]

    def test_the_stat_carries_the_address_of_its_card(self, tools) -> None:
        stats = probe_gpu_stats(_fleet(*_XTX_AND_6600))
        assert [s.pci for s in stats.values()] == [_XTX, _6600]

    def test_a_mask_does_not_change_the_card_a_name_selects(self, tools, monkeypatch) -> None:
        monkeypatch.setenv("HIP_VISIBLE_DEVICES", "0")
        assert _loads(_fleet(_6600_NAME)) == [(70, 66)]

    def test_a_lone_vulkan_listed_card_joins_the_same_way(self, tools) -> None:
        assert _loads(_fleet(_XTX_NAME, backend="Vulkan")) == [(20, 50)]

    def test_two_vulkan_listed_cards_read_nothing(self, tools) -> None:
        """A Vulkan device beside another device joins by the loader's address, not a card name."""
        assert _loads(_fleet(*_XTX_AND_6600, backend="Vulkan")) == _NONE_TWICE

    def test_the_throttle_counts_two_vulkan_listed_cards(self, tools) -> None:
        assert _throttle(_fleet(*_XTX_AND_6600, backend="Vulkan")) == (45.0, 66.0)

    def test_a_card_with_no_matching_name_takes_no_sample(self, tools) -> None:
        assert _loads(_fleet(_XTX_NAME, "AMD Radeon RX 6600 XT")) == [(20, 50), (None, None)]

    def test_two_engine_devices_with_one_name_take_no_sample(self, tools) -> None:
        assert _loads(_fleet(_6600_NAME, _6600_NAME)) == _NONE_TWICE

    def test_a_lone_engine_device_reads_the_lone_card_whatever_the_names(self, tools) -> None:
        tools["rocm-smi"] = _cards(_row(33, 44, "0000:07:00.0", "Navi 23"))
        assert _loads(_fleet("AMD Radeon Graphics")) == [(33, 44)]

    def test_a_lone_engine_device_beside_an_igpu_needs_its_name(self, tools) -> None:
        assert _loads(_fleet("AMD Radeon Graphics")) == [(None, None)]

    def test_a_card_with_no_bus_still_joins_by_its_name(self, tools) -> None:
        tools["rocm-smi"] = _cards(
            _row(70, 66, None, _6600_NAME), _row(20, 50, "0000:03:00.0", _XTX_NAME)
        )
        assert _loads(_fleet(*_XTX_AND_6600)) == [(20, 50), (70, 66)]

    def test_a_lone_device_with_no_bus_never_reads_an_igpu_that_has_one(self, tools) -> None:
        tools["rocm-smi"] = _cards(
            _row(70, 66, None, _6600_NAME), _row(5, 40, "0000:0c:00.0", "Raphael")
        )
        assert _loads(_fleet(_6600_NAME)) == [(70, 66)]

    def test_a_lone_device_matching_neither_of_two_cards_reads_none(self, tools) -> None:
        tools["rocm-smi"] = _cards(_row(70, 66, None, None), _row(5, 40, "0000:0c:00.0", None))
        assert _loads(_fleet("gfx1100")) == [(None, None)]

    def test_a_card_with_no_product_name_joins_by_the_count(self, tools) -> None:
        tools["rocm-smi"] = _cards(
            _row(70, 66, "0000:07:00.0", None), _row(20, 50, None, _XTX_NAME)
        )
        assert _loads(_fleet(*_XTX_AND_6600)) == [(20, 50), (70, 66)]

    def test_the_name_key_spelled_card_series_joins_too(self, tools) -> None:
        key = "Card series"
        tools["rocm-smi"] = _cards(
            _row(70, 66, "0000:07:00.0", _6600_NAME, key), _row(20, 50, None, _XTX_NAME, key)
        )
        assert _loads(_fleet(*_XTX_AND_6600)) == [(20, 50), (70, 66)]

    def test_a_chip_name_joins_the_market_name(self, tools) -> None:
        tools["rocm-smi"] = _cards(
            _row(70, 66, None, "Navi 23 [Radeon RX 6600]"),
            _row(20, 50, None, "Navi 31 [Radeon RX 7900 XTX]"),
        )
        assert _loads(_fleet(*_XTX_AND_6600)) == [(20, 50), (70, 66)]

    def test_a_model_list_name_joins_by_a_later_alternative(self, tools) -> None:
        tools["rocm-smi"] = _cards(
            _row(5, 40, None, "Raphael [Radeon 610M]"),
            _row(70, 66, None, "Navi 23 [Radeon RX 6600/6600 XT/6600M]"),
            _row(20, 50, None, "Navi 31 [Radeon RX 7900 XT/7900 XTX/7900 GRE/7900M]"),
        )
        assert _loads(_fleet(*_XTX_AND_6600)) == [(20, 50), (70, 66)]

    def test_a_later_alternative_must_end_the_name_word_for_word(self, tools) -> None:
        # "900 XTX" ends the engine name in letters, but not on a word edge. Three cards are
        # listed for two devices, so the count rule cannot pair the card by default.
        tools["rocm-smi"] = _cards(
            _row(20, 50, None, "Navi 31 [Radeon RX 7900 XT/900 XTX]"),
            _row(70, 66, None, _6600_NAME),
            _row(5, 40, None, "Raphael"),
        )
        assert _loads(_fleet(*_XTX_AND_6600)) == [(None, None), (70, 66)]

    def test_one_device_over_two_cards_of_its_name_reads_none(self, tools) -> None:
        tools["rocm-smi"] = _cards(
            _row(70, 66, "0000:07:00.0", _XTX_NAME), _row(20, 50, "0000:03:00.0", _XTX_NAME)
        )
        assert _loads(_fleet(_XTX_NAME)) == [(None, None)]
        assert _throttle(_fleet(_XTX_NAME)) == (None, None)

    def test_the_one_card_left_pairs_with_the_one_device_left(self, tools) -> None:
        tools["rocm-smi"] = _cards(_row(70, 66, None, _6600_NAME), _row(20, 50, None, _XTX_NAME))
        assert _loads(_fleet(_XTX_NAME + " (gfx1100)", _6600_NAME)) == [(20, 50), (70, 66)]

    def test_a_name_that_is_a_prefix_of_another_card_pairs_by_the_count(self, tools) -> None:
        tools["rocm-smi"] = _cards(
            _row(70, 66, None, _6600_NAME + " XT"), _row(20, 50, None, _XTX_NAME)
        )
        assert _loads(_fleet(_6600_NAME, _XTX_NAME)) == [(70, 66), (20, 50)]

    def test_identical_cards_with_no_address_on_the_engine_side_take_no_sample(self, tools) -> None:
        tools["rocm-smi"] = _cards(
            _row(70, 66, "0000:07:00.0", _XTX_NAME), _row(20, 50, "0000:03:00.0", _XTX_NAME)
        )
        assert _loads(_fleet(_XTX_NAME, _XTX_NAME)) == _NONE_TWICE

    def test_a_tool_answer_that_is_no_card_map_names_no_card(self, tools) -> None:
        tools["rocm-smi"] = json.dumps([_row(1, 2, "0000:07:00.0", "Navi 23")])
        assert amd_mod.cards() == []


class TestTheToolIsAskedForTheBusAndTheName:
    def test_a_bus_that_is_not_an_address_leaves_the_card_without_one(self, tools) -> None:
        tools["rocm-smi"] = _cards(_row(70, 66, "N/A", _6600_NAME), _row(20, 50, "x", _XTX_NAME))
        assert [(c.name, c.sample.pci) for c in amd_mod.cards()] == [
            (_6600_NAME, None),
            (_XTX_NAME, None),
        ]

    def test_a_bdf_that_is_not_an_address_leaves_the_card_without_one(self, tools) -> None:
        tools.clear()
        tools["amd-smi list"] = json.dumps([{"gpu": 0, "bdf": "N/A"}, {"gpu": 1, "bdf": 7}])
        tools["amd-smi metric"] = _AMD_METRIC
        assert [c.sample.pci for c in amd_mod.cards()] == [None, None, None]

    def test_the_card_list_carries_the_bus_and_the_name_of_each_card(self, tools) -> None:
        assert [(c.name, c.sample.pci) for c in amd_mod.cards()] == [
            (_6600_NAME, _6600),
            ("Raphael", _IGPU),
            (_XTX_NAME, _XTX),
        ]

    def test_a_card_with_no_name_key_has_the_empty_name(self, tools) -> None:
        tools["rocm-smi"] = _cards(_row(70, 66, "0000:07:00.0", None))
        assert [(c.name, c.sample.pci) for c in amd_mod.cards()] == [("", _6600)]

    def test_without_the_bus_flag_no_card_carries_an_address(self, tools, monkeypatch) -> None:
        args = _without(amd_mod._ROCM_SMI_ARGS, "--showbus")
        monkeypatch.setattr(amd_mod, "_ROCM_SMI_ARGS", args)
        assert [c.sample.pci for c in amd_mod.cards()] == [None, None, None]

    def test_without_the_name_flag_two_cards_take_no_sample(self, tools, monkeypatch) -> None:
        args = _without(amd_mod._ROCM_SMI_ARGS, "--showproductname")
        monkeypatch.setattr(amd_mod, "_ROCM_SMI_ARGS", args)
        assert _loads(_fleet(*_XTX_AND_6600)) == _NONE_TWICE


class TestThrottleReadsTheSetOfCards:
    """The mean load and the top temperature need no card for a device, only the set of cards."""

    def test_the_throttle_signal_reads_the_engines_cards_only(self, tools) -> None:
        assert _throttle(_fleet(*_XTX_AND_6600)) == (45.0, 66.0)

    def test_identical_cards_give_the_mean_though_no_card_has_a_device(self, tools) -> None:
        tools["rocm-smi"] = _cards(
            _row(70, 66, "0000:07:00.0", _XTX_NAME), _row(20, 50, "0000:03:00.0", _XTX_NAME)
        )
        assert _throttle(_fleet(_XTX_NAME, _XTX_NAME)) == (45.0, 66.0)

    def test_a_listed_igpu_with_identical_cards_leaves_the_set_unknown(self, tools) -> None:
        tools["rocm-smi"] = _cards(
            _row(70, 66, "0000:07:00.0", _XTX_NAME),
            _row(5, 40, "0000:0c:00.0", "Raphael"),
            _row(20, 50, None, _XTX_NAME),
        )
        assert _throttle(_fleet(_XTX_NAME, _XTX_NAME)) == (None, None)

    def test_a_device_with_no_bus_reads_its_own_card_not_the_igpu(self, tools) -> None:
        tools["rocm-smi"] = _cards(
            _row(70, 66, None, _6600_NAME), _row(5, 40, "0000:0c:00.0", "Raphael")
        )
        assert _throttle(_fleet(_6600_NAME)) == (70.0, 66.0)

    def test_a_masked_device_reads_its_own_card(self, tools, monkeypatch) -> None:
        tools["rocm-smi"] = _cards(_row(20, 50, None, _XTX_NAME), _row(70, 66, None, _6600_NAME))
        monkeypatch.setenv("HIP_VISIBLE_DEVICES", "1")
        assert _throttle(_fleet(_6600_NAME)) == (70.0, 66.0)

    def test_eight_identical_cards_on_one_address_still_give_the_mean(self, tools) -> None:
        name = "AMD Instinct MI300X"
        tools["rocm-smi"] = _cards(*[_row(10 * i, 40 + i, "0000:0a:00.0", name) for i in range(8)])
        assert _throttle(_fleet(*[name] * 8)) == (35.0, 47.0)

    def test_identical_amd_smi_cards_give_the_mean(self, tools) -> None:
        tools.clear()
        tools["amd-smi metric"] = json.dumps(
            [
                {"gpu": 0, "gfx_activity": 70, "temperature_c": 66},
                {"gpu": 1, "gfx_activity": 20, "temperature_c": 50},
            ]
        )
        tools["amd-smi static"] = json.dumps(
            [{"gpu": i, "asic": {"market_name": _XTX_NAME}} for i in range(2)]
        )
        assert _throttle(_fleet(_XTX_NAME, _XTX_NAME)) == (45.0, 66.0)


class TestAmdSmiNamesItsCards:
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
        assert _loads(_fleet(*_XTX_AND_6600)) == _NONE_TWICE

    def test_the_card_list_carries_the_bdf_of_each_card(self) -> None:
        assert [c.sample.pci for c in amd_mod.cards()] == [_6600, _IGPU, _XTX]

    def test_a_sole_engine_device_reads_the_sole_card(self, tools) -> None:
        tools["amd-smi list"] = json.dumps([{"gpu": 0, "bdf": "0000:07:00.0"}])
        tools["amd-smi metric"] = json.dumps([{"gpu": 0, "gfx_activity": 70, "temperature_c": 66}])
        assert _loads(_fleet(_6600_NAME)) == [(70, 66)]

    def test_a_card_with_no_bdf_is_still_a_card(self, tools) -> None:
        tools["amd-smi list"] = json.dumps([{"gpu": 0}, {"gpu": 2, "bdf": "0000:03:00.0"}])
        assert [c.sample.pci for c in amd_mod.cards()] == [None, None, _XTX]

    def test_no_bdf_list_still_joins_by_name(self, tools) -> None:
        tools["amd-smi list"] = "not json"
        assert _loads(_fleet(*_XTX_AND_6600)) == [(20, 50), (70, 66)]

    def test_no_bdf_list_gives_no_address(self, tools) -> None:
        tools["amd-smi list"] = "not json"
        assert [d.pci for d in devices.attach_pci(_fleet(*_XTX_AND_6600))] == [None, None]

    def test_a_card_whose_asic_is_no_dict_has_no_name(self, tools) -> None:
        tools["amd-smi static"] = json.dumps(
            [{"gpu": 0, "asic": "N/A"}, {"gpu": 1, "asic": ["x"]}, {"gpu": 2, "asic": 5}]
        )
        assert [c.name for c in amd_mod.cards()] == ["", "", ""]

    def test_a_missing_tool_gives_no_card(self, tools) -> None:
        tools.clear()
        assert amd_mod.cards() == []

    def test_the_list_call_carries_its_flag(self, monkeypatch) -> None:
        monkeypatch.setattr(
            amd_mod, "_AMD_SMI_LIST_ARGS", _without(amd_mod._AMD_SMI_LIST_ARGS, "--json")
        )
        assert [c.sample.pci for c in amd_mod.cards()] == [None, None, None]

    def test_the_static_call_carries_its_flag(self, monkeypatch) -> None:
        monkeypatch.setattr(
            amd_mod, "_AMD_SMI_STATIC_ARGS", _without(amd_mod._AMD_SMI_STATIC_ARGS, "--asic")
        )
        assert [c.name for c in amd_mod.cards()] == ["", "", ""]

    def test_the_metric_call_carries_its_flags(self, monkeypatch) -> None:
        monkeypatch.setattr(amd_mod, "_AMD_SMI_ARGS", _without(amd_mod._AMD_SMI_ARGS, "--usage"))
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

    def test_identical_cards_get_no_address(self, tools) -> None:
        tools["rocm-smi"] = _cards(
            _row(70, 66, "0000:07:00.0", _XTX_NAME), _row(20, 50, "0000:03:00.0", _XTX_NAME)
        )
        assert [d.pci for d in devices.attach_pci(_fleet(_XTX_NAME, _XTX_NAME))] == [None, None]

    def test_a_host_with_no_cuda_device_runs_no_nvidia_tool(self, tools, monkeypatch) -> None:
        def refuse() -> dict[int, PciAddress]:
            raise AssertionError("the NVIDIA tool ran on a host with no CUDA device")

        monkeypatch.setattr(devices, "cuda_addresses", refuse)
        found = devices.attach_pci(_fleet(*_XTX_AND_6600))
        assert [d.pci for d in found] == [_XTX, _6600]

    def test_a_host_with_no_amd_device_runs_no_amd_tool(self, tools, monkeypatch) -> None:
        def refuse(*_args: object) -> str:
            raise AssertionError("an AMD tool ran on a host with no AMD device")

        monkeypatch.setattr(amd_mod, "run_smi", refuse)
        found = devices.attach_pci(_fleet("Apple M2", backend="Metal"))
        assert [d.pci for d in found] == [None]


class TestARowThatIsNotAskedForDoesNotStopTheRest:
    def test_rocm_smi_skips_a_key_with_no_number_and_a_card_not_asked_for(self) -> None:
        raw = json.dumps(
            {
                "system": {"GPU use (%)": "9"},
                "card0": {"GPU use (%)": "10"},
                "card1": {"GPU use (%)": "70"},
            }
        )
        assert list(amd_mod._parse_rocm_smi(raw, frozenset({1}))) == [1]

    def test_amd_smi_skips_a_row_with_no_index_and_a_card_not_asked_for(self) -> None:
        raw = json.dumps(
            [
                {"gpu": "x", "gfx_activity": 9},
                {"gpu": 0, "gfx_activity": 10},
                {"gpu": 1, "gfx_activity": 70},
            ]
        )
        assert list(amd_mod._parse_amd_smi(raw, frozenset({1}))) == [1]


_IGPU_NAME = "AMD Radeon Graphics"
_VEGA_NAME = "AMD Radeon RX Vega"
_VEGA_MOBILE_NAME = "AMD Radeon RX Vega (mobile / OEM)"
_VEGA = PciAddress(0, 0xA, 0, 0)
_XTX_ROW = _row(20, 50, "0000:03:00.0", _XTX_NAME)
_IGPU_ROW = _row(5, 40, "0000:0c:00.0", _IGPU_NAME)
_XTX_READING = [(20, 50)]
_NO_READING = [(None, None)]
_SUFFIXED_XTX = [
    f"{_XTX_NAME} (RADV NAVI31)",
    f"{_XTX_NAME} (RADV GFX1100)",
    f"{_XTX_NAME} (RADV NAVI31 (LLVM 17.0.6))",
    f"{_XTX_NAME} (RADV NAVI31 (LLVM 9.0.1))",
]
_NO_MARKET_NAME = ["AMD Unknown (RADV NAVI31)", "AMD RADV NAVI31 (ACO)", "Unknown AMD GPU"]


@pytest.fixture
def loader(monkeypatch: pytest.MonkeyPatch) -> dict[str, PciAddress]:
    """The bus address the Vulkan loader gives each adapter, by its printed name."""
    found: dict[str, PciAddress] = {}
    monkeypatch.setattr(stats_mod, "vulkan_addresses", lambda: found)
    return found


def _vulkan(*names: str) -> list[FleetDevice]:
    return _fleet(*names, backend="Vulkan")


class TestALoneVulkanDeviceWithADriverSuffixReadsItsCard:
    @pytest.mark.parametrize("printed", _SUFFIXED_XTX)
    def test_the_name_without_its_suffix_joins_beside_an_igpu(
        self, tools, loader, printed: str
    ) -> None:
        tools["rocm-smi"] = _cards(_XTX_ROW, _IGPU_ROW)
        assert _loads(_vulkan(printed)) == _XTX_READING

    @pytest.mark.parametrize("printed", _SUFFIXED_XTX)
    def test_the_address_joins_when_the_loader_gives_one(self, tools, loader, printed: str) -> None:
        tools["rocm-smi"] = _cards(_IGPU_ROW, _XTX_ROW)
        loader[printed] = _XTX
        assert _loads(_vulkan(printed)) == _XTX_READING

    @pytest.mark.parametrize("printed", _NO_MARKET_NAME)
    def test_the_address_reads_a_name_with_no_market_name(
        self, tools, loader, printed: str
    ) -> None:
        tools["rocm-smi"] = _cards(_IGPU_ROW, _XTX_ROW)
        loader[printed] = _XTX
        assert _loads(_vulkan(printed)) == _XTX_READING

    @pytest.mark.parametrize("printed", _NO_MARKET_NAME)
    def test_a_name_with_no_market_name_and_no_address_reads_nothing(
        self, tools, loader, printed: str
    ) -> None:
        tools["rocm-smi"] = _cards(_XTX_ROW, _IGPU_ROW)
        assert _loads(_vulkan(printed)) == _NO_READING

    def test_a_plain_name_joins_as_before(self, tools, loader) -> None:
        tools["rocm-smi"] = _cards(_XTX_ROW, _IGPU_ROW)
        assert _loads(_vulkan(_XTX_NAME)) == _XTX_READING

    def test_the_stat_carries_the_address_of_the_card_it_read(self, tools, loader) -> None:
        tools["rocm-smi"] = _cards(_IGPU_ROW, _XTX_ROW)
        loader["Unknown AMD GPU"] = _XTX
        assert [s.pci for s in probe_gpu_stats(_vulkan("Unknown AMD GPU")).values()] == [_XTX]

    def test_the_throttle_reads_the_card_of_the_lone_device(self, tools, loader) -> None:
        tools["rocm-smi"] = _cards(_XTX_ROW, _IGPU_ROW)
        assert _throttle(_vulkan(_SUFFIXED_XTX[2])) == (20.0, 50.0)

    def test_the_throttle_reads_the_card_the_address_names(self, tools, loader) -> None:
        tools["rocm-smi"] = _cards(_XTX_ROW, _IGPU_ROW)
        loader["Unknown AMD GPU"] = _XTX
        assert _throttle(_vulkan("Unknown AMD GPU")) == (20.0, 50.0)


class TestTheAddressIsReadBeforeTheName:
    def test_the_address_beats_a_name_that_names_another_card(self, tools, loader) -> None:
        loader[_XTX_NAME] = _6600
        assert _loads(_vulkan(_XTX_NAME)) == [(70, 66)]

    def test_the_igpu_device_reads_the_igpu_by_its_address(self, tools, loader) -> None:
        tools["rocm-smi"] = _cards(_XTX_ROW, _IGPU_ROW)
        name = f"{_IGPU_NAME} (RADV RAPHAEL_MENDOCINO)"
        loader[name] = _IGPU
        assert _loads(_vulkan(name)) == [(5, 40)]

    def test_the_igpu_device_reads_the_igpu_by_its_name_with_no_address(
        self, tools, loader
    ) -> None:
        tools["rocm-smi"] = _cards(_XTX_ROW, _IGPU_ROW)
        assert _loads(_vulkan(f"{_IGPU_NAME} (RADV RAPHAEL_MENDOCINO)")) == [(5, 40)]

    def test_an_address_on_two_cards_falls_back_to_the_name(self, tools, loader) -> None:
        tools["rocm-smi"] = _cards(
            _row(20, 50, "0000:03:00.0", _XTX_NAME), _row(70, 66, "0000:03:00.0", _6600_NAME)
        )
        name = f"{_6600_NAME} (RADV NAVI23)"
        loader[name] = _XTX
        assert _loads(_vulkan(name)) == [(70, 66)]

    def test_an_address_no_card_prints_falls_back_to_the_name(self, tools, loader) -> None:
        tools["rocm-smi"] = _cards(_XTX_ROW, _IGPU_ROW)
        name = f"{_XTX_NAME} (RADV NAVI31)"
        loader[name] = _6600
        assert _loads(_vulkan(name)) == _XTX_READING

    def test_an_address_no_card_prints_and_no_name_reads_nothing(self, tools, loader) -> None:
        tools["rocm-smi"] = _cards(_XTX_ROW, _IGPU_ROW)
        loader["Unknown AMD GPU"] = _6600
        assert _loads(_vulkan("Unknown AMD GPU")) == _NO_READING

    def test_cards_that_print_no_address_join_by_the_name(self, tools, loader) -> None:
        tools["rocm-smi"] = _cards(_row(20, 50, None, _XTX_NAME), _row(5, 40, None, _IGPU_NAME))
        loader[f"{_XTX_NAME} (RADV NAVI31)"] = _XTX
        assert _loads(_vulkan(f"{_XTX_NAME} (RADV NAVI31)")) == _XTX_READING


class TestOnlyTheMesaSuffixIsRemovedFromAName:
    def test_a_plain_vega_with_the_suffix_reads_the_plain_vega(self, tools, loader) -> None:
        tools["rocm-smi"] = _cards(
            _row(11, 41, "0000:0a:00.0", _VEGA_NAME),
            _row(22, 42, "0000:0b:00.0", _VEGA_MOBILE_NAME),
            _row(5, 40, "0000:0c:00.0", _IGPU_NAME),
        )
        assert _loads(_vulkan(f"{_VEGA_NAME} (RADV VEGA10)")) == [(11, 41)]

    def test_a_mobile_vega_with_no_row_of_its_own_reads_nothing(self, tools, loader) -> None:
        tools["rocm-smi"] = _cards(
            _row(11, 41, "0000:0a:00.0", _VEGA_NAME), _row(5, 40, "0000:0c:00.0", _IGPU_NAME)
        )
        assert _loads(_vulkan(f"{_VEGA_MOBILE_NAME} (RADV VEGA10)")) == _NO_READING

    @pytest.mark.parametrize(
        "printed",
        [
            f"{_XTX_NAME} (rev 1)",
            f"{_XTX_NAME} (radv navi31)",
            f"{_XTX_NAME} (RADV NAVI31) (rev 1)",
            f"{_XTX_NAME} (RADV NAVI31) Edition",
            f"{_XTX_NAME} (Intel Arc)",
            f"{_XTX_NAME} (RADV navi31)",
        ],
    )
    def test_any_other_parenthesis_stays_in_the_name(self, tools, loader, printed: str) -> None:
        tools["rocm-smi"] = _cards(_XTX_ROW, _IGPU_ROW)
        assert _loads(_vulkan(printed)) == _NO_READING

    def test_a_name_that_two_cards_carry_reads_nothing(self, tools, loader) -> None:
        tools["rocm-smi"] = _cards(
            _row(20, 50, "0000:03:00.0", _XTX_NAME), _row(70, 66, "0000:07:00.0", _XTX_NAME)
        )
        assert _loads(_vulkan(f"{_XTX_NAME} (RADV NAVI31)")) == _NO_READING

    def test_a_name_with_two_suffix_groups_loses_only_the_last(self, tools, loader) -> None:
        tools["rocm-smi"] = _cards(_XTX_ROW, _IGPU_ROW)
        assert _loads(_vulkan(f"{_XTX_NAME} (RADV NAVI31) (RADV NAVI31)")) == _NO_READING


class TestTwoVulkanDevices:
    def test_two_devices_with_addresses_each_read_nothing(self, tools, loader) -> None:
        names = [f"{_XTX_NAME} (RADV NAVI31)", f"{_6600_NAME} (RADV NAVI23)"]
        loader[names[0]], loader[names[1]] = _XTX, _6600
        assert _loads(_vulkan(*names)) == _NONE_TWICE

    def test_the_throttle_over_two_devices_is_the_mean_of_their_cards(self, tools, loader) -> None:
        names = [f"{_XTX_NAME} (RADV NAVI31)", f"{_6600_NAME} (RADV NAVI23)"]
        loader[names[0]], loader[names[1]] = _XTX, _6600
        assert _throttle(_vulkan(*names)) == (45.0, 66.0)


class TestAnAddressIsAskedForOnlyWhenAVulkanDeviceJoins:
    def test_a_rocm_device_never_asks_the_loader(self, tools, monkeypatch) -> None:
        def refuse() -> dict[str, PciAddress]:
            raise AssertionError("the loader was asked")

        monkeypatch.setattr(stats_mod, "vulkan_addresses", refuse)
        assert _loads(_fleet(*_XTX_AND_6600)) == [(20, 50), (70, 66)]


class TestTheKeyGivesOneCardToOneDevice:
    def test_two_devices_that_claim_one_address_take_no_card_by_it(self, tools, loader) -> None:
        tools["rocm-smi"] = _cards(_XTX_ROW, _row(70, 66, "0000:07:00.0", _6600_NAME))
        twins = _vulkan(_XTX_NAME, _XTX_NAME)
        claims = {0: _XTX, 1: _XTX}
        assert amd_mod.match_cards(twins, amd_mod.cards(), claims) == {}

    def test_the_set_of_cards_of_twin_claims_is_the_set_the_tool_lists(self, tools, loader) -> None:
        tools["rocm-smi"] = _cards(_XTX_ROW, _row(70, 66, "0000:07:00.0", _6600_NAME))
        twins = _vulkan(_XTX_NAME, _XTX_NAME)
        got = amd_mod.set_cards(twins, amd_mod.cards(), {0: _XTX, 1: _XTX})
        assert {i: c.sample.utilization_pct for i, c in got.items()} == {0: 20, 1: 70}

    def test_the_throttle_over_twin_claims_reads_both_cards(self, tools, loader) -> None:
        tools["rocm-smi"] = _cards(_XTX_ROW, _row(70, 66, "0000:07:00.0", _6600_NAME))
        loader[_XTX_NAME] = _XTX
        assert _throttle(_vulkan(_XTX_NAME, _XTX_NAME)) == (45.0, 66.0)

    def test_a_row_the_key_took_is_not_claimed_again_by_name(self, tools, loader) -> None:
        keyed, by_name = _vulkan("Unknown AMD GPU", _XTX_NAME)
        got = amd_mod.match_cards([keyed, by_name], amd_mod.cards(), {keyed.index: _XTX})
        assert {i: c.sample.pci for i, c in got.items()} == {keyed.index: _XTX}


_PLACEHOLDER_PAIRS = [
    ("AMD Unknown (RADV NAVI31)", "Unknown"),
    ("AMD Unknown (RADV NAVI31)", "AMD Unknown"),
    ("AMD Unknown (RADV NAVI31 (LLVM 17.0.6))", "Unknown"),
    ("Unknown AMD GPU", "Unknown AMD GPU"),
]
_PLACEHOLDER_IDS = ["radv", "radv-amd-row", "radv-llvm", "pal"]
_RAPHAEL = "Raphael"


def _placeholder_rows(label: str, labelled: str) -> list[dict[str, str]]:
    """The rows of the iGPU, the XTX and the 6600, the one named *labelled* printed as *label*."""
    cards = {
        _RAPHAEL: (5, 40, "0000:0c:00.0"),
        _XTX_NAME: (20, 50, "0000:03:00.0"),
        _6600_NAME: (70, 66, "0000:07:00.0"),
    }
    return [
        _row(u, t, bus, label if name == labelled else name) for name, (u, t, bus) in cards.items()
    ]


@pytest.mark.parametrize(("printed", "label"), _PLACEHOLDER_PAIRS, ids=_PLACEHOLDER_IDS)
class TestAPlaceholderDeviceNameTakesNoRowByName:
    def test_the_row_of_another_card_is_not_read(self, tools, loader, printed, label) -> None:
        tools["rocm-smi"] = _cards(*_placeholder_rows(label, _RAPHAEL)[:2])
        assert _loads(_vulkan(printed)) == _NO_READING

    def test_the_row_of_another_card_among_three_is_not_read(
        self, tools, loader, printed, label
    ) -> None:
        tools["rocm-smi"] = _cards(*_placeholder_rows(label, _RAPHAEL))
        assert _loads(_vulkan(printed)) == _NO_READING

    def test_the_throttle_does_not_read_the_row_of_another_card(
        self, tools, loader, printed, label
    ) -> None:
        tools["rocm-smi"] = _cards(*_placeholder_rows(label, _RAPHAEL)[:2])
        assert _throttle(_vulkan(printed)) == (None, None)

    def test_a_row_with_the_same_key_as_the_own_card_is_not_read(
        self, tools, loader, printed, label
    ) -> None:
        tools["rocm-smi"] = _cards(*_placeholder_rows(label, _XTX_NAME)[:2])
        assert _loads(_vulkan(printed)) == _NO_READING

    def test_the_address_still_reads_the_card_it_names(self, tools, loader, printed, label) -> None:
        tools["rocm-smi"] = _cards(*_placeholder_rows(label, _RAPHAEL)[:2])
        loader[printed] = _XTX
        assert _loads(_vulkan(printed)) == _XTX_READING

    def test_the_throttle_reads_by_the_address(self, tools, loader, printed, label) -> None:
        tools["rocm-smi"] = _cards(*_placeholder_rows(label, _RAPHAEL)[:2])
        loader[printed] = _XTX
        assert _throttle(_vulkan(printed)) == (20.0, 50.0)

    def test_the_one_row_left_pairs_with_the_one_device(
        self, tools, loader, printed, label
    ) -> None:
        tools["rocm-smi"] = _cards(_row(20, 50, "0000:03:00.0", label))
        assert _loads(_vulkan(printed)) == _XTX_READING

    def test_a_rocm_device_attaches_no_bus_of_another_card(
        self, tools, loader, printed, label
    ) -> None:
        tools["rocm-smi"] = _cards(*_placeholder_rows(label, _RAPHAEL)[:2])
        assert [s.pci for s in probe_gpu_stats(_fleet(printed)).values()] == [None]


class TestAPlaceholderDeviceBesideANamedDevice:
    def test_the_named_device_reads_and_the_placeholder_takes_no_other_row(self, tools) -> None:
        tools["rocm-smi"] = _cards(*_placeholder_rows("Unknown", _RAPHAEL))
        assert _loads(_fleet("AMD Unknown", _6600_NAME)) == [(None, None), (70, 66)]

    def test_the_placeholder_takes_the_one_row_left(self, tools) -> None:
        tools["rocm-smi"] = _cards(
            _row(70, 66, "0000:07:00.0", _6600_NAME), _row(20, 50, "0000:03:00.0", "Unknown")
        )
        assert _loads(_fleet("AMD Unknown", _6600_NAME)) == [(20, 50), (70, 66)]

    def test_two_placeholder_devices_and_two_placeholder_rows_read_nothing(self, tools) -> None:
        tools["rocm-smi"] = _cards(
            _row(70, 66, "0000:07:00.0", "Unknown"), _row(20, 50, "0000:03:00.0", "Unknown")
        )
        assert _loads(_fleet("AMD Unknown", "AMD Unknown (RADV NAVI23)")) == _NONE_TWICE

    def test_a_named_device_reads_its_card_beside_an_unknown_row(self, tools) -> None:
        tools["rocm-smi"] = _cards(*_placeholder_rows("Unknown", _RAPHAEL)[:2])
        assert _loads(_fleet(_XTX_NAME)) == _XTX_READING

    def test_unknown_inside_a_name_is_no_placeholder(self, tools) -> None:
        name = "AMD Radeon Unknown Edition"
        tools["rocm-smi"] = _cards(*_placeholder_rows(name, _XTX_NAME)[:2])
        assert _loads(_fleet(name)) == _XTX_READING

    def test_the_placeholder_after_the_named_device_takes_no_other_row(self, tools) -> None:
        tools["rocm-smi"] = _cards(*_placeholder_rows("Unknown", _RAPHAEL))
        assert _loads(_fleet(_6600_NAME, "AMD Unknown")) == [(70, 66), (None, None)]

    def test_a_repeated_unknown_is_a_placeholder(self, tools) -> None:
        tools["rocm-smi"] = _cards(*_placeholder_rows("Unknown Unknown", _RAPHAEL)[:2])
        assert _loads(_fleet("AMD Unknown Unknown")) == _NO_READING

    def test_a_first_word_that_only_starts_with_unknown_is_no_placeholder(self, tools) -> None:
        tools["rocm-smi"] = _cards(*_placeholder_rows("Unknownish", _XTX_NAME)[:2])
        assert _loads(_fleet("AMD Unknownish")) == _XTX_READING


_NO_SUFFIX_TAILS = [
    "(NAVI31)",
    "(GFX1100)",
    "(RADV)",
    "(ACO)",
    "(RADV NAVI31 ACO)",
    "(RADV Navi31)",
    "(RADV NAVI31) (GFX1100)",
    "(GFX1100) (RADV NAVI31)",
    "(RADV NAVI31 (LLVM 17.0.6) ACO)",
    "(RADV NAVI31 (LLVM 17.0.6 git))",
    "(RADV NAVI31 (LLVM 17.0.6-rc1))",
    "(RADV NAVI31 (LLVM))",
    "(RADV NAVI31 (LLVM abc))",
    "(RADV NAVI31 (LLVM17))",
    "(RADV NAVI31 (LLVM 17.0.6)) extra",
    "(RADV NAVI31 (LLVM 17.0.6) (ACO))",
]


@pytest.mark.parametrize("tail", _NO_SUFFIX_TAILS)
class TestAnUnrecognizedSuffixStaysInTheName:
    def test_the_name_joins_no_row_without_the_address(self, tools, loader, tail) -> None:
        tools["rocm-smi"] = _cards(_XTX_ROW, _IGPU_ROW)
        assert _loads(_vulkan(f"{_XTX_NAME} {tail}")) == _NO_READING

    def test_the_address_reads_the_card(self, tools, loader, tail) -> None:
        tools["rocm-smi"] = _cards(_XTX_ROW, _IGPU_ROW)
        printed = f"{_XTX_NAME} {tail}"
        loader[printed] = _XTX
        assert _loads(_vulkan(printed)) == _XTX_READING

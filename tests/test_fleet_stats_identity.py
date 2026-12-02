"""A stat lilbee cannot attribute must not be attributed to the wrong card."""

from __future__ import annotations

import pytest

from lilbee.providers.fleet import devices, gpu_stats
from lilbee.providers.fleet.devices import FleetDevice
from lilbee.providers.fleet.gpu_backends import nvidia as nvidia_mod
from lilbee.providers.fleet.gpu_stats import probe_gpu_stats, probe_throttle_signal
from lilbee.providers.fleet.pci import PciAddress
from tests._nvidia_smi import answers_by_column, card

GIB = 1024**3
_BUSY_3090 = card("00000000:01:00.0", uuid="GPU-aaaa-0001", util="11")
_BUSY_3060 = card("00000000:02:00.0", uuid="GPU-bbbb-0002", util="87", name="NVIDIA RTX 3060")


@pytest.fixture(autouse=True)
def _two_cards(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ("CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(nvidia_mod, "run_tool", answers_by_column(_BUSY_3090, _BUSY_3060))
    nvidia_mod._cache.reset()
    nvidia_mod._cards_probe.reset()


def _fleet(count: int) -> list[FleetDevice]:
    return [FleetDevice("CUDA", i, "gpu", 24 * GIB, 20 * GIB) for i in range(count)]


def _util(count: int) -> list[int | None]:
    return [s.utilization_pct for s in probe_gpu_stats(_fleet(count)).values()]


class TestAMaskNamesTheCardNotAnArithmeticOffset:
    """Each mask form picks one card; its reading is the one that card's own row printed."""

    def test_no_mask_reads_the_cards_in_driver_order(self) -> None:
        assert _util(2) == [11, 87]

    def test_a_mask_by_index_reorders_the_fleet(self, monkeypatch) -> None:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1,0")
        assert _util(2) == [87, 11]

    def test_a_mask_by_uuid_reads_the_card_it_names(self, monkeypatch) -> None:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-bbbb")
        assert _util(1) == [87]

    def test_a_mask_naming_no_card_reads_nothing(self, monkeypatch) -> None:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "MIG-GPU-abcdef12/1/0")
        assert _util(1) == [None]

    def test_a_mask_naming_a_card_the_driver_lacks_reads_nothing(self, monkeypatch) -> None:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "7")
        assert _util(1) == [None]

    def test_a_card_whose_address_does_not_read_takes_no_sample(self, monkeypatch) -> None:
        unread = card("[N/A]", uuid="GPU-cccc-0003", util="99")
        monkeypatch.setattr(nvidia_mod, "run_tool", answers_by_column(unread, _BUSY_3060))
        assert _util(2) == [None, 87]


_N3060, _N3090, _AMD = "NVIDIA RTX 3060", "NVIDIA RTX 3090", "AMD Radeon RX 6800"


def _vulkan_fleet(*names: str) -> list[FleetDevice]:
    return [FleetDevice("Vulkan", i, n, 24 * GIB, 20 * GIB) for i, n in enumerate(names)]


class TestAVulkanDeviceReadsTheCardAtItsAddress:
    """The loader's order, the engine's order and the driver's order may all differ."""

    def _loader(self, monkeypatch, by_name: dict[str, PciAddress]) -> None:
        monkeypatch.setattr(gpu_stats, "vulkan_addresses", lambda: by_name)

    def test_each_device_reads_the_card_whose_address_the_loader_gave_its_name(
        self, monkeypatch
    ) -> None:
        self._loader(monkeypatch, {_N3060: PciAddress(0, 2, 0, 0), _N3090: PciAddress(0, 1, 0, 0)})
        stats = probe_gpu_stats(_vulkan_fleet(_N3060, _N3090))
        assert [s.utilization_pct for s in stats.values()] == [87, 11]
        assert [s.pci for s in stats.values()] == [PciAddress(0, 2, 0, 0), PciAddress(0, 1, 0, 0)]

    def test_a_device_the_loader_gave_no_address_reads_nothing(self, monkeypatch) -> None:
        self._loader(monkeypatch, {_N3090: PciAddress(0, 1, 0, 0)})
        stats = probe_gpu_stats(_vulkan_fleet(_N3060, _N3090))
        assert [s.utilization_pct for s in stats.values()] == [None, 11]

    def test_an_address_no_card_printed_reads_nothing(self, monkeypatch) -> None:
        self._loader(monkeypatch, {_N3090: PciAddress(0, 9, 0, 0)})
        stats = probe_gpu_stats(_vulkan_fleet(_N3090))
        assert [s.utilization_pct for s in stats.values()] == [None]

    def test_a_device_of_a_vendor_with_no_reader_address_reads_nothing(self, monkeypatch) -> None:
        """Index 0 of the AMD tool is not Vulkan0; no value beats another card's value."""
        self._loader(monkeypatch, {_AMD: PciAddress(0, 3, 0, 0), _N3090: PciAddress(0, 1, 0, 0)})
        monkeypatch.setattr(gpu_stats, "_safe_sample", lambda *_a: pytest.fail("read by index"))
        stats = probe_gpu_stats(_vulkan_fleet(_AMD, _N3090))
        assert [s.utilization_pct for s in stats.values()] == [None, 11]


class TestTheGroupHelpersOfTheJoin:
    def test_a_group_of_cuda_and_vulkan_cards_gets_the_address_of_both(self, monkeypatch) -> None:
        monkeypatch.setattr(gpu_stats, "cuda_addresses", lambda: {0: PciAddress(0, 1, 0, 0)})
        monkeypatch.setattr(gpu_stats, "vulkan_addresses", lambda: {_N3060: PciAddress(0, 2, 0, 0)})
        group = [
            FleetDevice("CUDA", 0, _N3090, GIB, GIB),
            FleetDevice("Vulkan", 1, _N3060, GIB, GIB),
        ]
        assert gpu_stats._bus_addresses(group) == {
            0: PciAddress(0, 1, 0, 0),
            1: PciAddress(0, 2, 0, 0),
        }

    def test_a_reader_with_no_address_is_asked_for_its_group_by_the_backend_name(
        self, monkeypatch
    ) -> None:
        asked: list[tuple[str, frozenset[int]]] = []

        def sample(backend: str, indexes: frozenset[int]) -> dict[int, object]:
            asked.append((backend, indexes))
            return {}

        monkeypatch.setattr(gpu_stats, "_safe_sample", sample)
        gpu_stats._live_samples("SYCL", [FleetDevice("SYCL", 3, "arc", GIB, GIB)])
        assert asked == [("SYCL", frozenset({3}))]

    def test_a_live_sample_without_memory_keeps_the_structural_figures_and_the_index(
        self, monkeypatch
    ) -> None:
        from lilbee.providers.fleet.gpu_backends import UtilSample

        monkeypatch.setattr(
            gpu_stats, "_live_samples", lambda _name, _group: {0: UtilSample(0, 7, 50, 0, 100)}
        )
        stat = probe_gpu_stats([FleetDevice("CUDA", 0, _N3090, 8 * GIB, 4 * GIB)])[0]
        assert (stat.index, stat.utilization_pct, stat.temperature_c) == (0, 7, 50)
        assert (stat.free_bytes, stat.total_bytes) == (0, 100)

    def test_a_live_sample_with_neither_figure_keeps_the_structural_memory(
        self, monkeypatch
    ) -> None:
        from lilbee.providers.fleet.gpu_backends import UtilSample

        monkeypatch.setattr(
            gpu_stats, "_live_samples", lambda _name, _group: {0: UtilSample(0, 7, 50, 0, 0)}
        )
        stat = probe_gpu_stats([FleetDevice("CUDA", 0, _N3090, 8 * GIB, 4 * GIB)])[0]
        assert (stat.free_bytes, stat.total_bytes) == (4 * GIB, 8 * GIB)

    def test_the_intel_hint_skips_a_vulkan_device_and_goes_on_to_the_next(
        self, monkeypatch
    ) -> None:
        hint = object()
        monkeypatch.setattr(gpu_stats, "_detect_intel_util_hint", lambda: hint)
        devices_ = [
            FleetDevice("Vulkan", 0, "Intel Arc A380", GIB, GIB),
            FleetDevice("SYCL", 1, "Intel Arc A770", GIB, GIB),
        ]
        stats = {0: gpu_stats.GpuStat(0, None, GIB, GIB), 1: gpu_stats.GpuStat(1, None, GIB, GIB)}
        assert gpu_stats.intel_util_hint(devices_, stats) is hint


class TestEachDeviceTakesTheAddressOfItsOwnCard:
    def test_the_probe_attaches_the_address_to_every_cuda_device(self) -> None:
        found = devices.attach_pci(_fleet(2))
        assert [d.pci for d in found] == [PciAddress(0, 1, 0, 0), PciAddress(0, 2, 0, 0)]

    def test_a_mask_gives_the_address_of_the_masked_place(self, monkeypatch) -> None:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-bbbb")
        assert [d.pci for d in devices.attach_pci(_fleet(1))] == [PciAddress(0, 2, 0, 0)]

    def test_another_backend_keeps_no_address(self) -> None:
        rocm = [FleetDevice("ROCm", 0, "gpu", GIB, GIB)]
        assert devices.attach_pci(rocm) == rocm

    def test_a_vulkan_device_takes_the_address_of_the_loader_adapter_with_its_name(
        self, monkeypatch
    ) -> None:
        monkeypatch.setattr(
            devices,
            "vulkan_addresses",
            lambda: {"b": PciAddress(0, 1, 0, 0), "a": PciAddress(0, 2, 0, 0)},
        )
        vulkan = [FleetDevice("Vulkan", 0, "a", GIB, GIB), FleetDevice("Vulkan", 1, "b", GIB, GIB)]
        assert [d.pci for d in devices.attach_pci(vulkan)] == [
            PciAddress(0, 2, 0, 0),
            PciAddress(0, 1, 0, 0),
        ]

    def test_a_vulkan_device_the_loader_names_no_address_for_keeps_none(self, monkeypatch) -> None:
        monkeypatch.setattr(devices, "vulkan_addresses", dict)
        vulkan = [FleetDevice("Vulkan", 0, "a", GIB, GIB)]
        assert devices.attach_pci(vulkan) == vulkan

    def test_a_cuda_listing_never_asks_the_loader(self, monkeypatch) -> None:
        def ask_loader() -> dict[str, PciAddress]:
            raise AssertionError("a CUDA listing does not need the loader")

        monkeypatch.setattr(devices, "vulkan_addresses", ask_loader)
        assert [d.pci for d in devices.attach_pci(_fleet(1))] == [PciAddress(0, 1, 0, 0)]

    def test_a_vulkan_listing_never_reads_the_driver(self, monkeypatch) -> None:
        def read_driver() -> dict[int, PciAddress]:
            raise AssertionError("a Vulkan listing does not need the CUDA card list")

        monkeypatch.setattr(devices, "cuda_addresses", read_driver)
        monkeypatch.setattr(devices, "vulkan_addresses", dict)
        vulkan = [FleetDevice("Vulkan", 0, "a", GIB, GIB)]
        assert devices.attach_pci(vulkan) == vulkan

    def test_a_cuda_device_with_no_card_keeps_no_address(self, monkeypatch) -> None:
        monkeypatch.setattr(nvidia_mod, "run_tool", answers_by_column())
        nvidia_mod._cards_probe.reset()
        assert [d.pci for d in devices.attach_pci(_fleet(1))] == [None]

    def test_the_card_list_of_a_child_carries_the_address(self) -> None:
        assert [c.pci for c in devices.visible_nvidia_cards()] == [
            PciAddress(0, 1, 0, 0),
            PciAddress(0, 2, 0, 0),
        ]

    def test_a_masked_card_list_carries_the_address(self, monkeypatch) -> None:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
        assert [c.pci for c in devices.visible_nvidia_cards()] == [PciAddress(0, 2, 0, 0)]

    def test_the_engine_listing_comes_back_with_the_address_of_each_card(
        self, monkeypatch, tmp_path
    ) -> None:
        listing = (
            "  CUDA0: NVIDIA (24268 MiB, 23500 MiB free)\n"
            "  CUDA1: NVIDIA (12288 MiB, 12000 MiB free)\n"
        )
        monkeypatch.setattr(devices, "_run_list_devices", lambda _binary, _timeout: (listing, 0))
        found = devices.probe_devices(tmp_path / "llama-server").devices
        assert [d.pci for d in found] == [PciAddress(0, 1, 0, 0), PciAddress(0, 2, 0, 0)]


def _cards_read(monkeypatch: pytest.MonkeyPatch, *cards: dict[str, str]) -> None:
    monkeypatch.setattr(nvidia_mod, "run_tool", answers_by_column(*cards))
    nvidia_mod._cache.reset()
    nvidia_mod._cards_probe.reset()


class TestOnlyACudaDeviceTakesACudaCardsAddress:
    def test_a_vulkan_device_beside_a_cuda_device_keeps_no_address(self) -> None:
        mixed = [
            FleetDevice("CUDA", 0, "gpu", GIB, GIB),
            FleetDevice("Vulkan", 1, "gpu", GIB, GIB),
        ]
        assert [d.pci for d in devices.attach_pci(mixed)] == [PciAddress(0, 1, 0, 0), None]

    def test_a_list_with_no_cuda_device_never_starts_nvidia_smi(self, monkeypatch) -> None:
        started: list[object] = []

        def runner(*args: object, **_kwargs: object) -> tuple[str, int | None]:
            started.append(args)
            raise OSError("no nvidia-smi")

        monkeypatch.setattr(nvidia_mod, "run_tool", runner)
        nvidia_mod._cache.reset()
        nvidia_mod._cards_probe.reset()
        vulkan = [FleetDevice("Vulkan", 0, "gpu", GIB, GIB)]
        assert devices.attach_pci(vulkan) == vulkan
        assert started == []


class TestALoneVulkanNvidiaCard:
    def test_reads_under_any_cuda_mask(self, monkeypatch) -> None:
        _cards_read(monkeypatch, _BUSY_3090)
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "5")
        monkeypatch.setattr(
            gpu_stats,
            "vulkan_addresses",
            lambda: {"NVIDIA GeForce RTX 3090": PciAddress(0, 1, 0, 0)},
        )
        lone = [FleetDevice("Vulkan", 0, "NVIDIA GeForce RTX 3090", 24 * GIB, 20 * GIB)]
        assert [s.utilization_pct for s in probe_gpu_stats(lone).values()] == [11]


class TestAnEmptyMaskHidesEveryCard:
    def test_a_cuda_fleet_under_an_empty_mask_takes_no_sample(self, monkeypatch) -> None:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
        assert _util(2) == [None, None]


class TestOneAddressPrintedTwiceNamesNoCard:
    def test_both_cards_read_nothing_and_a_third_still_reads(self, monkeypatch) -> None:
        twin_a = card("00000000:09:00.0", uuid="GPU-twin-a", util="33")
        twin_b = card("00000000:09:00.0", uuid="GPU-twin-b", util="44")
        _cards_read(monkeypatch, twin_a, twin_b, _BUSY_3060)
        assert _util(3) == [None, None, 87]


class TestOneCardThatDoesNotReadDropsOnlyThatCard:
    def test_its_neighbours_keep_their_readings(self, monkeypatch) -> None:
        broken = card("00000000:09:00.0", uuid="GPU-broken", util="55", name="[N/A]")
        _cards_read(monkeypatch, _BUSY_3090, broken, _BUSY_3060)
        assert _util(3) == [11, None, 87]

    def test_a_mask_keeps_the_address_of_the_card_it_names(self, monkeypatch) -> None:
        broken = card("00000000:09:00.0", uuid="GPU-broken", util="55", name="[N/A]")
        _cards_read(monkeypatch, _BUSY_3090, broken, _BUSY_3060)
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
        assert _util(1) == [87]


class TestACudaDeviceAndAVulkanNvidiaDeviceInOneGroup:
    def test_each_reads_by_its_own_key(self, monkeypatch) -> None:
        # CUDA0 joins by its place in the visible list (11 %); the Vulkan device joins by the
        # address the loader gave its name (87 %).
        monkeypatch.setattr(
            gpu_stats, "vulkan_addresses", lambda: {"NVIDIA RTX 3060": PciAddress(0, 2, 0, 0)}
        )
        group = [
            FleetDevice("CUDA", 0, "NVIDIA GeForce RTX 3090", 24 * GIB, 20 * GIB),
            FleetDevice("Vulkan", 1, "NVIDIA RTX 3060", 12 * GIB, 10 * GIB),
        ]
        assert probe_throttle_signal(group).load_pct == 49.0


class TestADeviceWithNoAddressReadsOnlyWhenItIsTheOnlyGpuOfItsVendor:
    def test_a_lone_vulkan_nvidia_device_with_no_address_reads_the_card(self, monkeypatch) -> None:
        _cards_read(monkeypatch, _BUSY_3090)
        monkeypatch.setattr(gpu_stats, "vulkan_addresses", dict)
        assert [s.utilization_pct for s in probe_gpu_stats(_vulkan_fleet(_N3090)).values()] == [11]

    def test_two_nvidia_vulkan_devices_with_no_address_read_nothing(self, monkeypatch) -> None:
        monkeypatch.setattr(gpu_stats, "vulkan_addresses", dict)
        fleet = _vulkan_fleet(_N3090, _N3060)
        assert [s.utilization_pct for s in probe_gpu_stats(fleet).values()] == [None, None]

    def test_a_lone_device_beside_a_cuda_device_of_its_vendor_reads_nothing(
        self, monkeypatch
    ) -> None:
        # The Vulkan device is index 1, the index of the second card: it must not take that card.
        monkeypatch.setattr(gpu_stats, "vulkan_addresses", dict)
        group = [
            FleetDevice("CUDA", 0, _N3090, 24 * GIB, 20 * GIB),
            FleetDevice("Vulkan", 1, _N3060, 12 * GIB, 10 * GIB),
        ]
        assert [s.utilization_pct for s in probe_gpu_stats(group).values()] == [11, None]

    def test_a_lone_device_reads_nothing_when_the_tool_printed_two_cards(self, monkeypatch) -> None:
        monkeypatch.setattr(gpu_stats, "vulkan_addresses", dict)
        assert [s.utilization_pct for s in probe_gpu_stats(_vulkan_fleet(_N3090)).values()] == [
            None
        ]

    def test_a_lone_device_with_an_address_that_no_card_prints_reads_nothing(
        self, monkeypatch
    ) -> None:
        # The one card sits at 01:00.0; the loader puts the device at 09:00.0. No guess is made.
        _cards_read(monkeypatch, _BUSY_3090)
        monkeypatch.setattr(gpu_stats, "vulkan_addresses", lambda: {_N3090: PciAddress(0, 9, 0, 0)})
        assert [s.utilization_pct for s in probe_gpu_stats(_vulkan_fleet(_N3090)).values()] == [
            None
        ]

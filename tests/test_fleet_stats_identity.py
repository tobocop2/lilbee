"""A stat lilbee cannot attribute must not be attributed to the wrong card."""

from __future__ import annotations

import pytest

from lilbee.providers.fleet import devices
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


class TestEachDeviceTakesTheAddressOfItsOwnCard:
    def test_the_probe_attaches_the_address_to_every_cuda_device(self) -> None:
        found = devices.attach_pci(_fleet(2))
        assert [d.pci for d in found] == [PciAddress(0, 1, 0, 0), PciAddress(0, 2, 0, 0)]

    def test_a_mask_gives_the_address_of_the_masked_place(self, monkeypatch) -> None:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-bbbb")
        assert [d.pci for d in devices.attach_pci(_fleet(1))] == [PciAddress(0, 2, 0, 0)]

    def test_another_backend_keeps_no_address(self) -> None:
        vulkan = [FleetDevice("Vulkan", 0, "gpu", GIB, GIB)]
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
    def test_each_reads_by_its_own_key(self) -> None:
        # CUDA0 joins by address (11 %); the Vulkan device is the second card, read by index (87 %).
        group = [
            FleetDevice("CUDA", 0, "NVIDIA GeForce RTX 3090", 24 * GIB, 20 * GIB),
            FleetDevice("Vulkan", 1, "NVIDIA RTX 3060", 12 * GIB, 10 * GIB),
        ]
        assert probe_throttle_signal(group).load_pct == 49.0

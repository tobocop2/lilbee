"""The Vulkan enumeration, driven end to end through a fake loader.

The fake answers each call the way the C library does: it writes into the structs the
probe passes by reference and reads the device from the handle it is given. A call that
passes the wrong handle, layer, count or chain type fails here instead of reading
another adapter's answer.
"""

from __future__ import annotations

import ctypes
from ctypes import POINTER, c_char_p, c_uint32, c_void_p

import pytest

from lilbee.providers.fleet import devices, gpu_select
from lilbee.providers.fleet.pci import PciAddress

GIB = 1024**3
_INSTANCE = 0x1000
_FIRST_HANDLE = 0x2000
_API_1_0 = 1 << 22
_API_1_1 = (1 << 22) | (1 << 12)
# Structure types from the Vulkan registry, spelled out so a wrong constant in the probe fails.
_PROPERTIES_2 = 1000059001
_FEATURES_2 = 1000059000
_MEMORY_PROPERTIES_2 = 1000059006
_ID_PROPERTIES = 1000071004
_16BIT_STORAGE = 1000083000
_MEMORY_BUDGET = 1000237000
_PCI_BUS_INFO = 1000212000
_BUDGET_EXT = b"VK_EXT_memory_budget"
_BUS_EXT = b"VK_EXT_pci_bus_info"


class _Adapter:
    def __init__(self, name: bytes, vendor: int, **kw) -> None:
        self.name = name
        self.vendor = vendor
        self.device_type = kw.get("device_type", 2)
        self.heaps = kw.get("heaps", [(8 * GIB, 1)])
        self.budget = kw.get("budget", [(0, 0)])
        self.uuid = kw.get("uuid", bytes(16))
        self.storage16 = kw.get("storage16", False)
        self.extensions = kw.get("extensions", [])
        self.bus = kw.get("bus", (0, 0, 0, 0))


class _Sym:
    """A symbol of the fake library: callable, and it takes ``argtypes`` and ``restype``."""

    def __init__(self, fn) -> None:
        self._fn = fn

    def __call__(self, *args):
        return self._fn(*args)


def _chained(props2_ref, expected_type: int, struct):
    outer = props2_ref._obj
    inner = ctypes.cast(outer.pNext, POINTER(struct))[0]
    assert inner.sType == expected_type
    return outer, inner


class _FakeLoader:
    def __init__(
        self,
        adapters: list[_Adapter],
        *,
        accepts_1_1: bool = True,
        first_enum_result: int = 0,
        with_v2: bool = True,
    ) -> None:
        self.adapters = adapters
        self.accepts_1_1 = accepts_1_1
        self.first_enum_result = first_enum_result
        self.created: list[int] = []
        self.destroyed: list[tuple[object, object]] = []
        v1 = {
            "vkCreateInstance": self._create,
            "vkDestroyInstance": self._destroy,
            "vkEnumeratePhysicalDevices": self._enum_physical,
            "vkGetPhysicalDeviceProperties": self._get_properties,
            "vkGetPhysicalDeviceMemoryProperties": self._get_memory,
        }
        v2 = {
            "vkGetPhysicalDeviceProperties2": self._get_properties2,
            "vkGetPhysicalDeviceFeatures2": self._get_features2,
            "vkGetPhysicalDeviceMemoryProperties2": self._get_memory2,
            "vkEnumerateDeviceExtensionProperties": self._enum_extensions,
        }
        self._symbols = {k: _Sym(v) for k, v in (v1 | (v2 if with_v2 else {})).items()}

    def __getattr__(self, name: str) -> _Sym:
        try:
            return self._symbols[name]
        except KeyError:
            raise AttributeError(name) from None

    def _adapter(self, handle) -> _Adapter:
        return self.adapters[handle.value - _FIRST_HANDLE]

    def _create(self, info_ref, alloc, instance_ref) -> int:
        assert alloc is None
        version = info_ref._obj.pApplicationInfo[0].apiVersion
        self.created.append(version)
        if version == _API_1_1 and not self.accepts_1_1:
            return -9
        instance_ref._obj.value = _INSTANCE
        return 0

    def _destroy(self, instance, alloc) -> None:
        self.destroyed.append((instance.value, alloc))

    def _enum_physical(self, instance, count_ref, handles) -> int:
        assert instance.value == _INSTANCE
        if handles is None:
            count_ref._obj.value = len(self.adapters)
            return self.first_enum_result
        assert count_ref._obj.value == len(self.adapters)
        for i in range(len(self.adapters)):
            handles[i] = _FIRST_HANDLE + i
        return 0

    def _get_properties(self, handle, props_ref) -> None:
        a = self._adapter(handle)
        props = props_ref._obj
        props.vendorID = a.vendor
        props.deviceType = a.device_type
        props.deviceName = a.name

    def _get_memory(self, handle, mem_ref) -> None:
        a = self._adapter(handle)
        mem = mem_ref._obj
        mem.memoryHeapCount = len(a.heaps)
        for i, (size, flags) in enumerate(a.heaps):
            mem.memoryHeaps[i].size = size
            mem.memoryHeaps[i].flags = flags

    def _get_properties2(self, handle, props2_ref) -> None:
        a = self._adapter(handle)
        outer = props2_ref._obj
        assert outer.sType == _PROPERTIES_2
        chained_type = ctypes.cast(outer.pNext, POINTER(c_uint32))[0]
        if chained_type == _ID_PROPERTIES:
            _, ids = _chained(props2_ref, _ID_PROPERTIES, gpu_select._VkPhysicalDeviceIDProperties)
            ids.deviceUUID[:] = list(a.uuid)
        else:
            _, bus = _chained(
                props2_ref, _PCI_BUS_INFO, gpu_select._VkPhysicalDevicePCIBusInfoPropertiesEXT
            )
            bus.pciDomain, bus.pciBus, bus.pciDevice, bus.pciFunction = a.bus

    def _get_features2(self, handle, features2_ref) -> None:
        a = self._adapter(handle)
        outer = features2_ref._obj
        assert outer.sType == _FEATURES_2
        _, storage = _chained(
            features2_ref, _16BIT_STORAGE, gpu_select._VkPhysicalDevice16BitStorageFeatures
        )
        storage.storageBuffer16BitAccess = int(a.storage16)

    def _get_memory2(self, handle, mem2_ref) -> None:
        a = self._adapter(handle)
        outer, budget = _chained(
            mem2_ref, _MEMORY_BUDGET, gpu_select._VkPhysicalDeviceMemoryBudgetPropertiesEXT
        )
        assert outer.sType == _MEMORY_PROPERTIES_2
        outer.memoryProperties.memoryHeapCount = len(a.heaps)
        for i, (size, flags) in enumerate(a.heaps):
            outer.memoryProperties.memoryHeaps[i].size = size
            outer.memoryProperties.memoryHeaps[i].flags = flags
            budget.heapBudget[i], budget.heapUsage[i] = a.budget[i]

    def _enum_extensions(self, handle, layer, count_ref, props) -> int:
        assert layer is None
        a = self._adapter(handle)
        if props is None:
            count_ref._obj.value = len(a.extensions)
            return 0
        assert count_ref._obj.value == len(a.extensions)
        for i, name in enumerate(a.extensions):
            props[i].extensionName = name
        return 0


def _adapters() -> list[_Adapter]:
    return [
        _Adapter(
            b"NVIDIA GeForce RTX 3060",
            0x10DE,
            heaps=[(8 * GIB, 1), (4 * GIB, 1), (32 * GIB, 0)],
            budget=[(7 * GIB, 2 * GIB), (3 * GIB, 5 * GIB), (99 * GIB, 1 * GIB)],
            uuid=bytes(range(1, 17)),
            storage16=True,
            extensions=[b"VK_KHR_swapchain", _BUDGET_EXT, _BUS_EXT],
            bus=(0, 0x0A, 0x1F, 3),
        ),
        _Adapter(
            b"RX \xff6800",
            0x1002,
            device_type=1,
            heaps=[(16 * GIB, 1)],
            extensions=[b"VK_KHR_swapchain"],
        ),
    ]


class TestEveryFieldComesFromTheHandleOfItsOwnAdapter:
    def test_the_enumeration_reads_each_adapter_through_the_loader(self) -> None:
        lib = _FakeLoader(_adapters())

        found = gpu_select._list_devices_with_instance(lib)

        assert [d.index for d in found] == [0, 1]
        assert [d.device_name for d in found] == ["NVIDIA GeForce RTX 3060", "RX �6800"]
        assert [d.vendor_id for d in found] == [0x10DE, 0x1002]
        assert [d.device_type for d in found] == [2, 1]
        assert [d.vram_bytes for d in found] == [12 * GIB, 16 * GIB]
        assert [d.device_uuid for d in found] == [bytes(range(1, 17)), b""]
        assert [d.storage_buffer_16bit for d in found] == [True, False]
        assert [d.free_bytes for d in found] == [5 * GIB, None]
        assert [d.pci_address for d in found] == [PciAddress(0, 0x0A, 0x1F, 3), None]
        assert lib.created == [_API_1_1]
        assert lib.destroyed == [(_INSTANCE, None)]

    def test_a_loader_that_only_speaks_vulkan_1_0_is_not_asked_the_1_1_questions(self) -> None:
        lib = _FakeLoader(_adapters(), accepts_1_1=False)

        found = gpu_select._list_devices_with_instance(lib)

        assert lib.created == [_API_1_1, _API_1_0]
        assert [d.device_name for d in found] == ["NVIDIA GeForce RTX 3060", "RX �6800"]
        assert [d.device_uuid for d in found] == [b"", b""]
        assert [d.storage_buffer_16bit for d in found] == [None, None]
        assert [d.free_bytes for d in found] == [None, None]
        assert [d.pci_address for d in found] == [None, None]
        assert lib.destroyed == [(_INSTANCE, None)]

    def test_a_loader_without_the_1_1_symbols_gives_adapters_without_the_extras(self) -> None:
        lib = _FakeLoader(_adapters(), with_v2=False)

        found = gpu_select._list_devices_with_instance(lib)

        assert [d.pci_address for d in found] == [None, None]
        assert [d.free_bytes for d in found] == [None, None]
        assert [d.device_uuid for d in found] == [b"", b""]

    def test_a_failed_first_count_is_no_adapters_whatever_the_count_says(self) -> None:
        lib = _FakeLoader(_adapters(), first_enum_result=-1)

        assert gpu_select._list_devices_with_instance(lib) == []
        assert lib.destroyed == [(_INSTANCE, None)]

    def test_no_adapters_is_an_empty_list_and_the_instance_is_destroyed(self) -> None:
        lib = _FakeLoader([])

        assert gpu_select._list_devices_with_instance(lib) == []
        assert lib.destroyed == [(_INSTANCE, None)]


class TestEachResolvedSymbolIsStampedWithTheCallingConvention:
    def test_the_extension_enumerator(self) -> None:
        stamped = gpu_select._resolve_enum_extensions(_FakeLoader([]))

        assert stamped is not None
        assert stamped.argtypes == [
            c_void_p,
            c_char_p,
            POINTER(c_uint32),
            POINTER(gpu_select._VkExtensionProperties),
        ]
        assert stamped.restype is c_uint32

    def test_the_memory_budget_pair(self) -> None:
        resolved = gpu_select._resolve_memory_budget(_FakeLoader([]))

        assert resolved is not None
        get_memory2, enum_extensions = resolved
        assert get_memory2.argtypes == [
            c_void_p,
            POINTER(gpu_select._VkPhysicalDeviceMemoryProperties2),
        ]
        assert get_memory2.restype is None
        assert enum_extensions.restype is c_uint32

    def test_the_memory_budget_pair_needs_the_extension_enumerator(self) -> None:
        lib = _FakeLoader([])
        del lib._symbols["vkEnumerateDeviceExtensionProperties"]

        assert gpu_select._resolve_memory_budget(lib) is None


def test_an_adapter_whose_heaps_hold_no_budget_has_no_free_memory() -> None:
    adapter = _Adapter(b"gpu", 1, extensions=[_BUDGET_EXT], budget=[(0, 0)])
    lib = _FakeLoader([adapter])

    assert gpu_select._list_devices_with_instance(lib)[0].free_bytes == 0


def test_the_address_of_an_adapter_reaches_the_device_module_through_the_loader(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    found = gpu_select._list_devices_with_instance(_FakeLoader(_adapters()))
    monkeypatch.setattr(gpu_select, "_enumerate_vulkan_devices", lambda: found)
    gpu_select.vulkan_addresses_by_name.cache_clear()
    try:
        assert devices.vulkan_addresses() == {
            "NVIDIA GeForce RTX 3060": PciAddress(0, 0x0A, 0x1F, 3)
        }
    finally:
        gpu_select.vulkan_addresses_by_name.cache_clear()

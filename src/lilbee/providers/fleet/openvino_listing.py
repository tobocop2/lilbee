"""The device list lines of an OpenVINO build of llama.cpp."""

from __future__ import annotations

import re
from dataclasses import dataclass

OPENVINO_BACKEND = "OPENVINO"
"""The backend string the engine prints in its device list."""
DEVICE_VAR = "GGML_OPENVINO_DEVICE"
_GPU_DEVICE = "GPU"
_INTEL = "intel"
_INTEGRATED_MARK = "(iGPU)"
_DEVICE_LINE = re.compile(
    r"^\s*OPENVINO\d+:\s*" + DEVICE_VAR + r"=([\w.]+)(\s*\(selected\))?\s*-\s*([^\n]*)",
    re.MULTILINE,
)
_MEMORY_FIGURES = re.compile(r"\s*\(\d+ MiB[^()]*\)\s*$")


@dataclass(frozen=True)
class ListedDevice:
    """One line of ``llama-server --list-devices``: the device, its description, and selection."""

    name: str
    description: str
    selected: bool = False

    @property
    def is_intel_gpu(self) -> bool:
        """Whether this is an Intel GPU, the only GPU the OpenVINO GPU plugin runs on."""
        gpu = self.name == _GPU_DEVICE or self.name.startswith(_GPU_DEVICE + ".")
        return gpu and self.description.lower().startswith(_INTEL)


def parse_devices(output: str) -> tuple[ListedDevice, ...]:
    """The devices that ``llama-server --list-devices`` printed, in list order."""
    return tuple(
        ListedDevice(name, rest, bool(selected))
        for name, selected, rest in _DEVICE_LINE.findall(output)
    )


def planned_gpu_name(line: str) -> str | None:
    """The hardware name of the selected Intel GPU on a device list line, or None.

    A build runs on the one selected device, so no other line is a GPU that a model can go on.
    """
    for device in parse_devices(line):
        if device.selected and device.is_intel_gpu:
            return _MEMORY_FIGURES.sub("", device.description)
    return None


def is_integrated(hardware_name: str) -> bool:
    """Whether a GPU of this name shares its memory with the host."""
    return hardware_name.endswith(_INTEGRATED_MARK)

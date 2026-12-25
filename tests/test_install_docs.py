"""The install texts name the llama.cpp pack that the code installs on each computer."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest

from lilbee.providers.fleet.engine_manifest import MANIFESTS
from lilbee.providers.fleet.engines.base import EngineName
from lilbee.providers.fleet.engines.llama import _ROCM_GFX, pack_backend
from lilbee.providers.fleet.engines.proof import experimental_devices
from lilbee.providers.fleet.gpu_select import PCIVendorID
from lilbee.providers.fleet.host_caps import HostCaps, collect
from lilbee.server.routes.documents import add_route, add_upload_route
from lilbee.server.routes.models import models_pull_route

_ROOT = Path(__file__).resolve().parents[1]
_INSTALL = _ROOT / "docs/install.md"
_ENGINE_INSTALL = _ROOT / "docs/engines/install.md"
_CLAIM_PAGES = ("CHANGELOG.md", "docs/install.md", "docs/usage.md", "site/index.html")
_PACK_DENIAL = re.compile(
    r"\bno\b.*\bpack (?:exists|is published)\b|\bthere is no\b.*\bpack\b", re.IGNORECASE
)
_USAGE = _ROOT / "docs/usage.md"
_WARNED = (
    "On a computer with AMD or Intel graphics that no pack can use, lilbee installs the "
    "CPU pack and logs a warning that names the GPU vendor."
)
_CPU_FALLBACKS = {
    "CHANGELOG.md": [
        "On a computer with AMD or Intel graphics that no pack can use, for example with no "
        "Vulkan loader, lilbee installs the CPU pack and logs a warning that names the GPU "
        "vendor."
    ],
    "docs/install.md": [
        "If no other GPU pack fits, lilbee installs the CPU pack and logs a warning that "
        "names the reason.",
        _WARNED,
    ],
    "docs/usage.md": [_WARNED],
    "site/index.html": [],
}
_NO_NUMA_SENTENCE = (
    "Without the library, an Instinct card (MI200, MI300 or MI350) gets the CPU pack, and a "
    "Radeon card gets the Vulkan pack."
)
_EXPERIMENTAL_SENTENCE = "The ROCm pack is experimental: it was not run on an AMD GPU."
_ROCM_ACCESS_SENTENCE = (
    "The ROCm engine needs read and write access to `/dev/kfd`, which you usually get from "
    "the `render` and `video` groups."
)
_SITE_ROCM_NOTE = (
    "Linux only. lilbee downloads the ROCm engine pack for a supported AMD card. The pack "
    "needs the NUMA library (<code>libnuma1</code> or <code>numactl-libs</code>)."
)
_SITE_BUILD_NOTE = "Linux only. The default build uses Metal on macOS, Vulkan on Windows."
_SITE_ROCM_NOTES = re.compile(
    r'<div class="variant rocm">(?:(?!<div class="variant ).)*?<p class="variant-note">(.*?)</p>',
    re.DOTALL,
)
_SENTENCE_END = re.compile(r"(?<=\.) ")
_SERVED_BACKENDS = ("AMD", "ROCm", "Vulkan")
_NO_PACK_SENTENCE = "No pack exists for Linux on ARM, Windows on ARM, or Intel Macs."
_STREAM_CODE = re.compile(r"add streams answer (\d+)")


def _host(system: str, machine: str = "x86_64", **readings: Any) -> HostCaps:
    facts: dict[str, Any] = {"cpu_info": {}, "nvidia": None, **readings}
    return collect(system=system, machine=machine, **facts)


def _nvidia(system: str, cuda: int = 12040) -> HostCaps:
    facts = {"driver": "550", "cuda_driver": cuda, "gpus": [{"name": "card", "cc": [8, 6]}]}
    return _host(system, nvidia=facts, display_vendors=[PCIVendorID.NVIDIA], vulkan_loader=True)


_AMD = [PCIVendorID.AMD]
_INTEL = [PCIVendorID.INTEL]
_ROWS = [
    ("Apple silicon", "Metal", [_host("Darwin", "arm64", mac_ver="15.1")]),
    (
        "Linux or Windows on x86_64, NVIDIA with a usable driver",
        "CUDA",
        [_nvidia("Linux"), _nvidia("Windows")],
    ),
    (
        "Linux on x86_64, a supported AMD card and the NUMA library",
        "ROCm",
        [
            _host(
                "Linux",
                amd_gfx=["gfx1100"],
                libnuma=True,
                display_vendors=_AMD,
                vulkan_loader=True,
            )
        ],
    ),
    (
        "Linux or Windows on x86_64, AMD or Intel graphics and the Vulkan loader",
        "Vulkan",
        [
            _host("Linux", display_vendors=_AMD, vulkan_loader=True),
            _host("Linux", display_vendors=_INTEL, vulkan_loader=True),
            _host("Windows", display_vendors=_AMD, vulkan_loader=True),
        ],
    ),
    (
        "Any other x86_64 Linux or Windows computer",
        "CPU",
        [
            _host("Linux"),
            _host("Windows"),
            _host("Linux", display_vendors=_AMD),
            _nvidia("Linux", cuda=12030),
        ],
    ),
]


def _pack_table() -> list[tuple[str, str]]:
    lines = _INSTALL.read_text(encoding="utf-8").splitlines()
    start = next(n for n, line in enumerate(lines) if line.startswith("| Computer "))
    rows = []
    for line in lines[start + 2 :]:
        if not line.startswith("|"):
            break
        computer, pack = (cell.strip() for cell in line.strip().strip("|").split("|"))
        rows.append((computer, pack))
    return rows


def _claims(page: str) -> str:
    text = (_ROOT / page).read_text(encoding="utf-8")
    if page == "CHANGELOG.md":
        return text.split("\n## ")[1]
    return text


def test_the_install_page_lists_the_pack_of_each_computer() -> None:
    assert _pack_table() == [(computer, pack) for computer, pack, _ in _ROWS]


@pytest.mark.parametrize(("computer", "pack", "hosts"), _ROWS, ids=[row[1] for row in _ROWS])
def test_the_code_installs_the_pack_that_the_row_names(
    computer: str, pack: str, hosts: list[HostCaps]
) -> None:
    assert hosts
    assert [pack_backend(host) for host in hosts] == [pack.lower()] * len(hosts)


def test_the_computers_with_no_pack_are_the_ones_the_page_names() -> None:
    (version,) = MANIFESTS[EngineName.LLAMA.value].values()
    assert {key.rsplit("-", 1)[0] for key in version} == {
        "linux-x86_64",
        "macos-arm64",
        "windows-x86_64",
    }
    assert _NO_PACK_SENTENCE in _INSTALL.read_text(encoding="utf-8")


def _unwrapped(text: str) -> str:
    """*text* on one line, so a wrapped claim reads as one."""
    return " ".join(text.split())


def _false_denials(text: str) -> list[str]:
    """The sentences of *text* that deny a pack for a GPU that has one."""
    return [
        sentence
        for sentence in _SENTENCE_END.split(_unwrapped(text))
        if _PACK_DENIAL.search(sentence) and any(name in sentence for name in _SERVED_BACKENDS)
    ]


@pytest.mark.parametrize("page", _CLAIM_PAGES)
def test_no_page_says_that_a_published_pack_does_not_exist(page: str) -> None:
    assert _false_denials(_claims(page)) == []


@pytest.mark.parametrize(
    "claim",
    [
        "No ROCm engine pack exists yet.",
        "No llama.cpp pack exists for AMD.",
        "No pack\nexists for Vulkan.",
        "A pack exists for CUDA. No pack exists for AMD.",
        "No ROCm pack is published yet.",
        "There is no ROCm pack yet.",
    ],
)
def test_a_false_denial_is_found(claim: str) -> None:
    assert len(_false_denials(claim)) == 1


@pytest.mark.parametrize("page", ("docs/install.md", "site/index.html"))
def test_no_page_says_that_every_install_downloads_the_cpu_pack(page: str) -> None:
    assert "downloads the CPU engine pack" not in _unwrapped(_claims(page))


def test_the_site_names_every_pack_a_gpu_computer_gets() -> None:
    notes = [line for line in _claims("site/index.html").splitlines() if "CPU otherwise" in line]
    assert notes
    assert all("ROCm or Vulkan" in line for line in notes)


def test_the_engine_page_states_the_status_of_the_pull_and_add_streams() -> None:
    (stated,) = _STREAM_CODE.findall(_ENGINE_INSTALL.read_text(encoding="utf-8"))
    routes = (models_pull_route, add_route, add_upload_route)
    assert {route.status_code for route in routes} == {int(stated)}


@pytest.mark.parametrize("page", _CLAIM_PAGES)
def test_each_page_sends_only_the_right_computers_to_the_cpu_pack(page: str) -> None:
    sentences = _SENTENCE_END.split(_unwrapped(_claims(page)))
    assert [s for s in sentences if "installs the CPU pack" in s] == _CPU_FALLBACKS[page]


def test_an_old_nvidia_card_beside_intel_graphics_gets_the_vulkan_pack() -> None:
    facts = {"driver": "470", "cuda_driver": 11040, "gpus": [{"name": "card", "cc": [8, 6]}]}
    host = _host(
        "Linux",
        nvidia=facts,
        display_vendors=[PCIVendorID.NVIDIA, PCIVendorID.INTEL],
        vulkan_loader=True,
    )
    assert pack_backend(host) == "vulkan"


def test_without_the_numa_library_the_pages_name_the_pack_of_each_amd_card() -> None:
    instinct = _host("Linux", amd_gfx=["gfx950"], vulkan_loader=True)
    radeon = _host("Linux", amd_gfx=["gfx1100"], display_vendors=_AMD, vulkan_loader=True)
    assert (pack_backend(instinct), pack_backend(radeon)) == ("cpu", "vulkan")
    for page in (_INSTALL, _USAGE):
        assert _NO_NUMA_SENTENCE in _unwrapped(page.read_text(encoding="utf-8"))


def test_the_pages_call_the_rocm_pack_experimental_while_it_has_no_record() -> None:
    assert experimental_devices(EngineName.LLAMA.value, "linux-x86_64-rocm") == ("AMD GPU",)
    for page in (_INSTALL, _USAGE):
        assert _EXPERIMENTAL_SENTENCE in _unwrapped(page.read_text(encoding="utf-8"))


def _amd_section() -> str:
    return _INSTALL.read_text(encoding="utf-8").split("\n## AMD (ROCm)\n")[1].split("\n## ")[0]


def test_the_amd_rows_for_pip_and_uv_are_the_plain_commands() -> None:
    lines = _amd_section().splitlines()
    rows = [line for line in lines if line.startswith(("| **pip**", "| **uv**"))]
    assert [row.split("|")[2].strip() for row in rows] == [
        "`pip install --pre lilbee`",
        "`uv tool install --prerelease=allow lilbee`",
    ]


def test_the_amd_section_names_the_access_that_the_engine_needs() -> None:
    assert _ROCM_ACCESS_SENTENCE in _unwrapped(_amd_section())


def test_the_supported_cards_are_the_targets_of_the_rocm_pack() -> None:
    (line,) = [s for s in _amd_section().splitlines() if s.startswith("Supported cards:")]
    listed = line.split(". ")[0]
    assert set(re.findall(r"gfx[0-9a-f]+", listed)) == _ROCM_GFX


def test_the_site_rocm_notes_say_that_lilbee_downloads_the_pack() -> None:
    notes = _SITE_ROCM_NOTES.findall(_claims("site/index.html"))
    assert notes == [_SITE_BUILD_NOTE] * 3 + [_SITE_ROCM_NOTE] * 3

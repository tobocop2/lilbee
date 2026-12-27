"""The content of engines/cells.yml that no single engine test holds."""

from __future__ import annotations

import json
import re

import pytest
import yaml

from tests._pack_cells import CELLS_FILE, pack_cells, pack_pins
from tests._pack_tools import ROOT, gen

_PINS_FILE = ROOT / "engine-pins.json"
_LIST = yaml.safe_load(CELLS_FILE.read_text(encoding="utf-8"))
_ENGINES = list(_LIST["engines"])


def _held_keys() -> set[str]:
    """Every key of the pin files, and every key that engine-pins.json makes from them."""
    packs = json.loads(_PINS_FILE.read_text(encoding="utf-8"))
    return set(gen.read_pins(ROOT)) | {key for pins in packs.values() for key in pins}


def _shape(cell: dict[str, str]) -> tuple[str, str, str, str]:
    return cell["cell"], cell["backend"], cell["platform"], cell["runner"]


@pytest.mark.parametrize("engine", _ENGINES)
def test_the_list_holds_no_pin_that_a_pin_file_holds(engine: str) -> None:
    held = _held_keys()
    assert {"TEI_TAG", "PACK_VERSION"} <= held
    assert not held & set(_LIST["engines"][engine].get("pins", {}))


def test_the_build_image_names_a_digest() -> None:
    assert re.search(r"@sha256:[0-9a-f]{64}$", _LIST["manylinux_image"])


def test_every_cell_has_an_id_of_its_own() -> None:
    ids = [
        cell["cell"] if cell["cell"].startswith(f"{engine}-") else f"{engine}-{cell['cell']}"
        for engine in _ENGINES
        for cell in pack_cells(engine)
    ]
    assert ids
    assert len(ids) == len(set(ids))


def test_the_macos_floor_of_the_source_builds_is_one_value() -> None:
    floor = pack_pins("llama")["MACOSX_DEPLOYMENT_TARGET"]
    assert re.fullmatch(r"\d+\.\d+", floor)
    assert pack_pins("mistralrs")["MACOSX_DEPLOYMENT_TARGET"] == floor
    assert pack_pins("tei")["MACOSX_DEPLOYMENT_TARGET"] == floor


@pytest.mark.parametrize(
    ("engine", "key"),
    [
        ("mistralrs", "MISTRALRS_CHAT_MODEL"),
        ("mistralrs", "CARGO_ABOUT_VERSION"),
        ("tei", "RUSTC_VERSION"),
        ("tei", "CUDA_VERSION"),
        ("tei", "CUDA_PACKAGE_SUFFIX"),
    ],
)
def test_the_list_holds_the_build_pin(engine: str, key: str) -> None:
    assert str(pack_pins(engine)[key]).strip()


def test_the_ik_platform_is_a_manylinux_tag() -> None:
    assert pack_pins("ik")["PLATFORM"].startswith("manylinux_")


# The pack check reads the target of the Metal libraries only. It cannot see a class that an
# older macOS lacks, and candle makes a residency set, which macOS 15 has first.
def test_the_metal_cell_of_mistralrs_is_tagged_for_macos_15() -> None:
    (cell,) = (c for c in pack_cells("mistralrs") if c["backend"] == "metal")
    assert cell["cell"] == "mistralrs-macos-arm64-metal"
    assert cell["platform"] == "macosx_15_0_arm64"


def test_the_mlx_cell_is_the_macos_14_metal_cell() -> None:
    (cell,) = pack_cells("mlx")
    assert _shape(cell)[1:] == ("metal", "macosx_14_0_arm64", "macos-15")


def test_the_ovms_cells_are_the_linux_and_windows_openvino_cells() -> None:
    linux, windows = pack_cells("ovms")
    assert _shape(linux) == (
        "linux-x86_64-openvino",
        "openvino",
        "manylinux_2_35_x86_64",
        "ubuntu-22.04",
    )
    assert _shape(windows) == ("windows-x86_64-openvino", "openvino", "win_amd64", "windows-2022")
    assert windows["license"] == f"{linux['license']} AND LicenseRef-Microsoft-VC-Runtime"


def test_the_lemonade_cells_are_the_linux_and_windows_npu_cells() -> None:
    linux, windows = pack_cells("lemonade")
    assert _shape(linux) == ("linux-x86_64-npu", "npu", "manylinux_2_38_x86_64", "ubuntu-24.04")
    assert _shape(windows) == ("windows-x86_64-npu", "npu", "win_amd64", "windows-2022")
    assert windows["license"] == linux["license"]


def test_the_list_names_the_engines_of_the_pack_workflow() -> None:
    assert _ENGINES == ["llama", "mistralrs", "tei", "ik", "mlx", "ovms", "lemonade"]


# The workflow uploads dist/<name> for mistralrs and tei, and dist/<engine>-<name> for llama and ik.
@pytest.mark.parametrize(
    ("engine", "prefixed"), [("mistralrs", True), ("tei", True), ("llama", False), ("ik", False)]
)
def test_a_cell_name_holds_the_engine_where_the_workflow_expects_it(
    engine: str, prefixed: bool
) -> None:
    names = [cell["cell"] for cell in pack_cells(engine)]
    assert names
    assert all(name.startswith(f"{engine}-") is prefixed for name in names)


def test_the_openvino_cell_of_llama_is_one_linux_cell() -> None:
    (cell,) = (c for c in pack_cells("llama") if c["backend"] == "openvino")
    assert _shape(cell) == (
        "linux-x86_64-openvino",
        "openvino",
        "manylinux_2_34_x86_64",
        "ubuntu-22.04",
    )
    assert cell["license"] == "MIT AND Apache-2.0 AND BSD-2-Clause"

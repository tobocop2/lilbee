"""The licence terms of each pin are those of its published wheel."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from lilbee.catalog import runnable
from lilbee.providers.fleet import engine_manifest, host_caps
from lilbee.providers.fleet.engine_record import build_licences, read_record
from lilbee.providers.fleet.engine_store import NOTICE_RULES, licence_permitted
from lilbee.providers.fleet.engines import ik_llama, lemonade, mistral, openvino, ovms
from lilbee.providers.fleet.engines.base import EngineName
from lilbee.providers.fleet.engines.choice import ADAPTERS
from lilbee.providers.fleet.engines.llama import pack_backend


def _host() -> host_caps.HostCaps:
    return host_caps.collect(
        system="Linux",
        machine="x86_64",
        cpu_info={"flags": ["avx2"], "brand_raw": "Test CPU"},
        nvidia=None,
    )


@pytest.mark.parametrize("name", list(ADAPTERS), ids=str)
def test_each_pin_record_states_the_licence_of_its_published_wheel(
    name: EngineName, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(runnable, "session_host", _host)
    pin: Any = ADAPTERS[name].pin_record()
    recorded = "MIT AND Zlib"
    engine = "llama.cpp" if name is EngineName.OPENVINO else name.value
    backend = pack_backend(_host()) if name is EngineName.LLAMA else pin["backend"]
    key = engine_manifest.cell_key(_host(), backend)
    records = {engine: {pin["version"]: {key: recorded}}}
    monkeypatch.setattr(engine_manifest, "LICENCES", records)
    assert ADAPTERS[name].pin_record()["licenses"] == [recorded]


def test_a_cell_without_a_published_wheel_keeps_the_terms_of_its_adapter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(engine_manifest, "LICENCES", {})
    assert engine_manifest.pack_licences("tei", "1", _host(), "cpu", ["Apache-2.0"]) == [
        "Apache-2.0"
    ]
    assert engine_manifest.pack_licences("tei", "1", _host(), None, ["MIT"]) == ["MIT"]


def _linux_cuda_host() -> host_caps.HostCaps:
    card = {"driver": "550.135", "cuda_driver": 12040, "gpus": [{"name": "card", "cc": [8, 9]}]}
    return host_caps.collect(
        system="Linux", machine="x86_64", cpu_info={"flags": ["avx2"]}, nvidia=card
    )


def _windows_host() -> host_caps.HostCaps:
    return host_caps.collect(
        system="Windows", machine="AMD64", cpu_info={"flags": ["avx2"]}, nvidia=None
    )


@pytest.mark.parametrize(
    ("name", "host", "expected"),
    [
        pytest.param(EngineName.LEMONADE, _host, lemonade._LICENCES, id="lemonade"),
        pytest.param(EngineName.OPENVINO, _host, openvino._LICENCES, id="openvino"),
        pytest.param(EngineName.MISTRAL, _host, mistral._UNPUBLISHED_LICENCES, id="mistral"),
        pytest.param(EngineName.TEI, _host, ["Apache-2.0"], id="tei"),
        pytest.param(EngineName.OVMS, _host, ovms._LICENCES, id="ovms-linux"),
        pytest.param(EngineName.OVMS, _windows_host, ovms._WINDOWS_LICENCES, id="ovms-windows"),
        pytest.param(EngineName.IK_LLAMA, _host, ik_llama._CPU_LICENCES, id="ik-cpu"),
        pytest.param(EngineName.IK_LLAMA, _linux_cuda_host, ik_llama._CUDA_LICENCES, id="ik-cuda"),
    ],
)
def test_an_unrecorded_cell_keeps_the_licence_terms_of_its_adapter(
    name: EngineName,
    host: Callable[[], host_caps.HostCaps],
    expected: list[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(runnable, "session_host", host)
    monkeypatch.setattr(engine_manifest, "LICENCES", {})
    assert ADAPTERS[name].pin_record()["licenses"] == expected


def test_every_published_pack_has_a_permitted_licence_in_the_record() -> None:
    notices = frozenset(rule.file for rule in NOTICE_RULES.values())
    record = build_licences(read_record())
    stated = [
        (engine, version, cell, licence)
        for engine, versions in record.items()
        for version, cells in versions.items()
        for cell, licence in cells.items()
    ]
    assert stated
    for engine, version, cell, licence in stated:
        assert licence_permitted(licence, notices), (engine, version, cell)

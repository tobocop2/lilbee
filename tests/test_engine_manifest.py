"""Pack digests come from the generated digest table, one per cell."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest

from lilbee._generated.engine_pins import TEI_VERSION
from lilbee.catalog import runnable
from lilbee.providers.fleet import engine_manifest, engine_store, host_caps
from lilbee.providers.fleet.engine_manifest import MANIFESTS
from lilbee.providers.fleet.engine_record import PACKAGES_URL, public_version
from lilbee.providers.fleet.engines import ik_llama, mistral, tei
from lilbee.providers.fleet.engines.base import EngineName
from lilbee.providers.fleet.engines.choice import ADAPTERS, NoPublishedPackError, pin_lock
from lilbee.providers.fleet.engines.llama import _PACK_VERSION, LLAMA, LlamaCppAdapter
from tests._published import pack_row, render_table

LINUX = "a" * 64
WINDOWS = "b" * 64
MACOS = "c" * 64


def _host(system: str, machine: str) -> host_caps.HostCaps:
    return host_caps.collect(
        system=system,
        machine=machine,
        cpu_info={"flags": ["avx2"], "brand_raw": "Test CPU"},
        nvidia=None,
    )


def _table(name: EngineName, cells: dict[str, str], version: str | None = None) -> dict[str, Any]:
    """The table the generator writes for the wheels of *name* in *cells*."""
    pinned = version or ADAPTERS[name].pin_record()["version"]
    return render_table([(pack_row(name, pinned, key), sha, 1) for key, sha in cells.items()])


def _pin(monkeypatch: pytest.MonkeyPatch, name: EngineName, system: str, machine: str) -> Any:
    monkeypatch.setattr(runnable, "session_host", lambda: _host(system, machine))
    return ADAPTERS[name].pin_record()


def test_every_row_of_the_shipped_table_states_a_download() -> None:
    for versions in engine_manifest.MANIFESTS.values():
        for cells in versions.values():
            for row in cells.values():
                assert re.fullmatch(r"[0-9a-f]{64}", row["sha256"])
                assert row["url"].startswith("https://")
                assert row["size"] > 0
                assert row["min_os"] is None or re.fullmatch(r"\d+\.\d+", row["min_os"])


def _recorded_digest(engine: str, cell: str) -> str:
    """The sha256 that the committed pack record gives the *cell* of *engine*."""
    versions = MANIFESTS[engine]
    return str(versions[max(versions, key=public_version)][cell]["sha256"])


def test_every_shipped_row_lives_under_the_pack_index_and_matches_its_adapter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert engine_manifest.MANIFESTS
    for engine, versions in engine_manifest.MANIFESTS.items():
        pin = _pin(monkeypatch, EngineName(engine), "Linux", "x86_64")
        assert pin["engine"] == engine
        assert (_PACK_VERSION if engine == EngineName.LLAMA else pin["version"]) in versions
        assert len(versions) <= 2  # the pinned version and the one before it
        for cells in versions.values():
            for row in cells.values():
                assert row["url"].startswith(PACKAGES_URL)


def test_an_empty_table_publishes_no_pack(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(engine_manifest, "MANIFESTS", {})
    for name in (EngineName.MISTRAL, EngineName.TEI, EngineName.IK_LLAMA):
        pin = _pin(monkeypatch, name, "Linux", "x86_64")
        assert (pin["sha256"], pin["platforms"]) == (None, {})


def test_cell_key_joins_os_arch_and_backend() -> None:
    host = _host("Linux", "x86_64")
    assert engine_manifest.cell_key(host, "cuda128-sm89") == "linux-x86_64-cuda128-sm89"
    assert engine_manifest.cell_key(host, None) is None


def test_an_unreadable_host_has_no_cell() -> None:
    host = _host("Plan9", "mips")
    assert host.os is None
    assert engine_manifest.cell_key(host, "cpu") is None
    assert engine_manifest.pack_digest("mistral.rs", "0.9.5", host, "cpu") is None


def test_mistral_cpu_digests_differ_between_linux_and_windows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cells = {"linux-x86_64-cpu": LINUX, "windows-x86_64-cpu": WINDOWS}
    monkeypatch.setattr(engine_manifest, "MANIFESTS", _table(EngineName.MISTRAL, cells))
    linux = _pin(monkeypatch, EngineName.MISTRAL, "Linux", "x86_64")
    windows = _pin(monkeypatch, EngineName.MISTRAL, "Windows", "AMD64")
    assert (linux["backend"], linux["sha256"]) == ("cpu", LINUX)
    assert (windows["backend"], windows["sha256"]) == ("cpu", WINDOWS)


def test_ik_llama_digest_follows_the_host_cell(monkeypatch: pytest.MonkeyPatch) -> None:
    cells = {"linux-x86_64-cpu": LINUX, "macos-arm64-cpu": MACOS}
    monkeypatch.setattr(engine_manifest, "MANIFESTS", _table(EngineName.IK_LLAMA, cells))
    assert _pin(monkeypatch, EngineName.IK_LLAMA, "Linux", "x86_64")["sha256"] == LINUX
    assert _pin(monkeypatch, EngineName.IK_LLAMA, "Darwin", "arm64")["sha256"] == MACOS
    assert _pin(monkeypatch, EngineName.IK_LLAMA, "Windows", "AMD64")["sha256"] is None


def test_tei_digest_follows_the_host_cell(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        engine_manifest, "MANIFESTS", _table(EngineName.TEI, {"linux-x86_64-cpu": LINUX})
    )
    assert _pin(monkeypatch, EngineName.TEI, "Linux", "x86_64")["sha256"] == LINUX
    assert _pin(monkeypatch, EngineName.TEI, "Windows", "AMD64")["sha256"] is None


_TEI_CPU_METAL_RELEASE = (PACKAGES_URL + "engine-packs-20261224-tei/", 1)
_TEI_CUDA_RELEASE = (PACKAGES_URL + "engine-packs-20261224-tei/", 2)
_TEI_CELLS = {
    "cpu": "linux-x86_64-cpu",
    "metal": "macos-arm64-metal",
    "sm75": "linux-x86_64-cuda-sm75",
    "sm80": "linux-x86_64-cuda-sm80",
    "sm86": "linux-x86_64-cuda-sm86",
    "sm89": "linux-x86_64-cuda-sm89",
    "sm90": "linux-x86_64-cuda-sm90",
    "sm100": "linux-x86_64-cuda-sm100",
    "sm120": "linux-x86_64-cuda-sm120",
}
_TEI_HOSTS = {
    "cpu": ("Linux", "x86_64", None),
    "metal": ("Darwin", "arm64", None),
    "sm75": ("Linux", "x86_64", [7, 5]),
    "sm80": ("Linux", "x86_64", [8, 0]),
    "sm86": ("Linux", "x86_64", [8, 6]),
    "sm89": ("Linux", "x86_64", [8, 9]),
    "sm90": ("Linux", "x86_64", [9, 0]),
    "sm100": ("Linux", "x86_64", [10, 0]),
    "sm120": ("Linux", "x86_64", [12, 0]),
}


@pytest.mark.parametrize("build", _TEI_CELLS)
def test_each_host_resolves_its_own_tei_pack_from_the_shipped_table(
    build: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    cell = _TEI_CELLS[build]
    digest = _recorded_digest("tei", cell)
    system, machine, compute = _TEI_HOSTS[build]
    facts = (
        {"driver": "570.00", "cuda_driver": 12080, "gpus": [{"name": "gpu", "cc": compute}]}
        if compute
        else None
    )
    host = host_caps.collect(
        system=system,
        machine=machine,
        cpu_info={"flags": ["avx2"], "brand_raw": "Test CPU"},
        nvidia=facts,
    )
    monkeypatch.setattr(runnable, "session_host", lambda: host)
    pin = tei.TeiAdapter().pin_record()
    backend = cell.split("-", 2)[2]
    assert pin["backend"] == backend
    assert pin["sha256"] == digest
    assert list(pin["platforms"]) == [cell]
    url = pin["platforms"][cell]["url"]
    release, build_number = _TEI_CUDA_RELEASE if "cuda" in cell else _TEI_CPU_METAL_RELEASE
    assert url.startswith(release)
    assert url.endswith(f"/tei-{pin['version']}-{build_number}-{cell}.tar.gz")


def test_a_cell_with_no_digest_keeps_the_no_pack_refusal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cells = {"linux-x86_64-cpu": LINUX}
    monkeypatch.setattr(engine_manifest, "MANIFESTS", _table(EngineName.MISTRAL, cells))
    pin = _pin(monkeypatch, EngineName.MISTRAL, "Darwin", "arm64")
    with pytest.raises(NoPublishedPackError) as exc:
        pin_lock(pin)
    assert str(exc.value) == "No pack of mistral.rs is published yet. llama.cpp stays in use."


@pytest.mark.parametrize(
    ("name", "other"),
    [
        (EngineName.TEI, "1.9.5"),
        (EngineName.MISTRAL, "0.9.6"),
        (EngineName.IK_LLAMA, "0+git0123456789ab"),
    ],
)
def test_each_pin_gets_the_digest_of_its_own_version(
    monkeypatch: pytest.MonkeyPatch, name: EngineName, other: str
) -> None:
    pinned = ADAPTERS[name].pin_record()["version"]
    file = pack_row(name, pinned, "linux-x86_64-cpu")
    newer = pack_row(name, other, "linux-x86_64-cpu")
    table = render_table([(newer, MACOS, 2), (file, LINUX, 1)])
    monkeypatch.setattr(engine_manifest, "MANIFESTS", table)
    pin = _pin(monkeypatch, name, "Linux", "x86_64")
    assert pin["sha256"] == LINUX
    assert pin["platforms"]["linux-x86_64-cpu"]["sha256"] == LINUX


def test_a_pin_whose_version_is_not_in_the_table_has_no_pack(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    newer = pack_row(EngineName.TEI, "1.9.5", "linux-x86_64-cpu")
    monkeypatch.setattr(engine_manifest, "MANIFESTS", render_table([(newer, MACOS, 2)]))
    pin = _pin(monkeypatch, EngineName.TEI, "Linux", "x86_64")
    with pytest.raises(NoPublishedPackError, match=r"No pack of tei is published yet\."):
        pin_lock(pin)


def test_a_published_pack_reaches_the_pin_with_its_url_size_and_floor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    file = pack_row(EngineName.TEI, TEI_VERSION, "linux-x86_64-cpu", "2.34")
    monkeypatch.setattr(engine_manifest, "MANIFESTS", render_table([(file, LINUX, 777)]))
    lock = pin_lock(_pin(monkeypatch, EngineName.TEI, "Linux", "x86_64"))
    asset = lock.platforms["linux-x86_64-cpu"]
    assert (asset.sha256, asset.size, asset.min_os) == (LINUX, 777, "2.34")
    assert asset.url == file["url"]


def test_ik_llama_version_is_a_pep_440_version() -> None:
    from packaging.version import Version

    assert f"0+git{ik_llama.IK_LLAMA_COMMIT[:12]}" == ik_llama.VERSION
    assert str(Version(ik_llama.VERSION)) == ik_llama.VERSION


def test_ik_llama_pin_record_holds_its_own_fields(monkeypatch: pytest.MonkeyPatch) -> None:
    pin = _pin(monkeypatch, EngineName.IK_LLAMA, "Linux", "x86_64")
    assert pin["launch"][0] == "{binary}"
    assert pin["licenses"] == [
        "MIT AND Apache-2.0 AND MIT-0 AND Unlicense AND LicenseRef-libgomp-exception"
    ]
    assert pin["memory"]["rule"] is None
    shipped = engine_manifest.MANIFESTS["ik_llama.cpp"][ik_llama.VERSION]
    assert pin["platforms"] == {"linux-x86_64-cpu": shipped["linux-x86_64-cpu"]}
    assert pin["sha256"] == shipped["linux-x86_64-cpu"]["sha256"]


_IK_L4 = {"driver": "550.135", "cuda_driver": 12040, "gpus": [{"name": "NVIDIA L4", "cc": [8, 9]}]}
SHIPPED_IK = {
    "cpu": (
        None,
        "linux-x86_64-cpu",
        "1f2ca1e91bc0cbf1ad8aee6f400940d9d43583d4420fd63ff15a99a88c3cd40e",
        f"ik_llama.cpp-{ik_llama.VERSION}-4-linux-x86_64-cpu.tar.gz",
        "engine-packs-20261224-ik",
    ),
    "cuda": (
        _IK_L4,
        "linux-x86_64-cuda",
        "eeafe509506041f2e9acfd0d9fc6956522f80f96fbb02fa22d062c54eeb083de",
        f"ik_llama.cpp-{ik_llama.VERSION}-3-linux-x86_64-cuda.tar.gz",
        "engine-packs-20261224-ik",
    ),
}


@pytest.mark.parametrize("build", SHIPPED_IK)
def test_each_linux_host_resolves_its_own_ik_pack_from_the_shipped_table(
    build: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    nvidia, cell, digest, file, release = SHIPPED_IK[build]
    cpu_info = {"flags": ["avx2"], "brand_raw": "Test CPU"}
    host = host_caps.collect(system="Linux", machine="x86_64", cpu_info=cpu_info, nvidia=nvidia)
    monkeypatch.setattr(runnable, "session_host", lambda: host)
    pin = ADAPTERS[EngineName.IK_LLAMA].pin_record()
    assert pin["backend"] == build
    assert pin["sha256"] == digest
    assert list(pin["platforms"]) == [cell]
    assert pin["platforms"][cell]["url"] == f"{PACKAGES_URL}{release}/{file}"


def test_ik_llama_pin_record_does_not_read_the_llama_record(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(type(LLAMA), "pin_record", lambda _self: {"llama-only-field": True})
    pin = _pin(monkeypatch, EngineName.IK_LLAMA, "Linux", "x86_64")
    assert "llama-only-field" not in pin
    assert set(pin) == {
        "engine",
        "version",
        "upstream_ref",
        "backend",
        "sha256",
        "tool",
        "launch",
        "platforms",
        "memory",
        "licenses",
    }


def test_no_adapter_keeps_a_single_pack_digest() -> None:
    for module in (mistral, tei, ik_llama):
        assert not hasattr(module, "PACK_SHA256")


SHIPPED_LLAMA = {
    ("Darwin", "arm64"): (
        "macos-arm64-metal",
        "cf8f0b5cd407f39d6d0060cf437f45db7eb45bc77c047490906677109fa0c5d2",
        "engine-packs-20261226-llama-metal5",
        5,
    ),
    ("Linux", "x86_64"): (
        "linux-x86_64-cpu",
        "954314e0c722505c5d36e6eea4d0bd95308a75640cf797ca57a64ba225d6c1d8",
        "engine-packs-20261224-llama",
        4,
    ),
    ("Windows", "AMD64"): (
        "windows-x86_64-cpu",
        "eccd026faeddde3bca46234fcd3e61cfa922ef5cbf5f8b2f9367e8a023973e67",
        "engine-packs-20261224-llama",
        5,
    ),
}


@pytest.mark.parametrize(("system", "machine"), SHIPPED_LLAMA)
def test_each_host_resolves_its_own_llama_pack_from_the_shipped_table(
    system: str, machine: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    cell, digest, release, build = SHIPPED_LLAMA[(system, machine)]
    host = _host(system, machine)
    monkeypatch.setattr(runnable, "session_host", lambda: host)
    pin = LlamaCppAdapter().pack_pin()
    assert pin["sha256"] == digest
    assert list(pin["platforms"]) == [cell]
    url = pin["platforms"][cell]["url"]
    assert f"/{release}/" in url
    assert url.endswith((f"-{build}-{cell}.tar.gz", f"-{build}-{cell}.zip"))


SHIPPED_LLAMA_CUDA = {
    ("Linux", "x86_64"): (
        "linux-x86_64-cuda",
        "ab727149097fec6666a4d9b2a225b954c46ca04d518e884f90c847fce9988968",
        "engine-packs-20261224-llama",
    ),
    ("Windows", "AMD64"): (
        "windows-x86_64-cuda",
        "aad42676f5d27c2011e3e15d934cc418fc7ec56fae82d4f3643bb3a0d47a5d2c",
        "engine-packs-20261224-llama",
    ),
}


@pytest.mark.parametrize(("system", "machine"), SHIPPED_LLAMA_CUDA)
def test_a_host_with_an_nvidia_driver_resolves_the_cuda_llama_pack_from_the_shipped_table(
    system: str, machine: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    cell, digest, release = SHIPPED_LLAMA_CUDA[(system, machine)]
    facts = {"driver": "550.135", "cuda_driver": 12040, "gpus": [{"name": "c", "cc": [6, 1]}]}
    host = host_caps.collect(system=system, machine=machine, cpu_info={}, nvidia=facts)
    monkeypatch.setattr(runnable, "session_host", lambda: host)
    pin = LlamaCppAdapter().pack_pin()
    assert pin["backend"] == "cuda"
    assert pin["sha256"] == digest
    assert list(pin["platforms"]) == [cell]
    assert pin["platforms"][cell]["url"].startswith(
        f"https://github.com/tobocop2/lilbee-engine-packs/releases/download/{release}/"
    )


_MISTRAL_RELEASE = "https://github.com/tobocop2/lilbee-engine-packs/releases/download/engine-packs-20261224-mistralrs/"

SHIPPED_MISTRAL = {
    ("Darwin", "arm64"): (
        "macos-arm64-metal",
        "b1198a8b48506bf2b1b94732c53a9ec0acd3711cf18e57f4d62e6213a66cc6cd",
    ),
    ("Linux", "x86_64"): (
        "linux-x86_64-cpu",
        "cdc2b40a81f6f8df11c2df4ddf8cafe2cb116f6446e590f3f30475083edac5ee",
    ),
    ("Windows", "AMD64"): (
        "windows-x86_64-cpu",
        "9c06c0fc29d349372fc3e7ac8022c585be6d3ebfe890e08e5a8ec725a45a2ccf",
    ),
}


@pytest.mark.parametrize(("system", "machine"), SHIPPED_MISTRAL)
def test_each_host_resolves_its_own_mistral_pack_from_the_shipped_table(
    system: str, machine: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    cell, digest = SHIPPED_MISTRAL[(system, machine)]
    pin = _pin(monkeypatch, EngineName.MISTRAL, system, machine)
    assert pin["sha256"] == digest
    assert list(pin["platforms"]) == [cell]
    assert pin["platforms"][cell]["url"].startswith(_MISTRAL_RELEASE)


def test_the_metal_mistral_pack_states_the_macos_15_floor(monkeypatch: pytest.MonkeyPatch) -> None:
    pin = _pin(monkeypatch, EngineName.MISTRAL, "Darwin", "arm64")
    assert pin["platforms"]["macos-arm64-metal"]["min_os"] == "15.0"


def test_an_apple_silicon_host_resolves_the_mlx_pack_from_the_shipped_table(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pin = _pin(monkeypatch, EngineName.MLX, "Darwin", "arm64")
    assert pin["sha256"] == "a2c92edf280921d4709ddad66f05a6c39378bf0b32ece722f6833d45806c539c"
    assert list(pin["platforms"]) == ["macos-arm64-metal"]
    row = pin["platforms"]["macos-arm64-metal"]
    assert row["url"].startswith(
        "https://github.com/tobocop2/lilbee-engine-packs/releases/download/"
        "engine-packs-20261224-mlx/"
    )
    assert row["min_os"] == "14.0"


SHIPPED_MISTRAL_CUDA = {
    80: "cc6caafa12778763a64b787052b0deab133b0f25dea0905df48578a0585f9d5e",
    86: "c6fb53619a2c06aba3c52d2f1079fb49e56af42d88fb982752ace87e496fa84c",
    89: "8e761550d8f7a72ccc1c4c424ca4226ff2e56c037c4edc95dbb5792f2a3d698e",
    90: "55036846bd9e56917f7c803ea49c9dd214d44e81c5c66be35a268d9003133041",
    100: "2892f7238bac077ccb4ce9e361ea39aa6c751e5b15f0941a4bf64b044c69d870",
    120: "d8720cf8a45426aeba2b0138be1bb43dd6e381a2f72728566f350a8b87acc356",
}


@pytest.mark.parametrize("cc", SHIPPED_MISTRAL_CUDA)
def test_a_linux_host_with_a_cuda_12_8_driver_resolves_the_mistral_pack_of_its_card(
    cc: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    card = {"name": "c", "cc": [cc // 10, cc % 10]}
    facts = {"driver": "570.86", "cuda_driver": 12080, "gpus": [card]}
    host = host_caps.collect(system="Linux", machine="x86_64", cpu_info={}, nvidia=facts)
    monkeypatch.setattr(runnable, "session_host", lambda: host)
    pin = ADAPTERS[EngineName.MISTRAL].pin_record()
    cell = f"linux-x86_64-cuda-sm{cc}"
    assert pin["sha256"] == SHIPPED_MISTRAL_CUDA[cc]
    assert list(pin["platforms"]) == [cell]
    assert pin["platforms"][cell]["url"] == (f"{_MISTRAL_RELEASE}mistral.rs-0.9.5-2-{cell}.tar.gz")


class _Reached(Exception):
    """The download check passed and the fetch went on to the disk check."""


def _fetch(monkeypatch: pytest.MonkeyPatch, url: str, tmp_path: Path) -> None:
    def reached(*_args: object) -> str:
        raise _Reached

    monkeypatch.setattr("lilbee.catalog.download.disk_shortfall", reached)
    asset = engine_store.PlatformAsset(url=url, sha256="0" * 64, size=1, min_os=None)
    lock = engine_store.PinLock(
        engine="llama.cpp",
        version="1",
        backend="cpu",
        platforms={"linux-x86_64-cpu": asset},
        licences=(),
        sha256="0" * 64,
        tool="llama-server",
    )
    engine_store.fetch_frozen(lock, "linux-x86_64-cpu", dest=tmp_path)


def test_the_shipped_pack_base_is_the_release_downloads_of_the_packs_repository() -> None:
    assert PACKAGES_URL == "https://github.com/tobocop2/lilbee-engine-packs/releases/download/"


@pytest.mark.parametrize(
    "url",
    [
        "https://github.com/other/repo/releases/download/x/y.whl",
        "https://github.com/tobocop2/lilbee/releases/download/x/y.whl",
        "https://github.com/tobocop2/lilbee-engine-packs/archive/y.whl",
        "https://raw.githubusercontent.com/tobocop2/lilbee-engine-packs/main/y.whl",
    ],
)
def test_the_shipped_pack_base_refuses_a_url_outside_the_packs_releases(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, url: str
) -> None:
    with pytest.raises(engine_store.PackUrlError, match="not under the pack release address"):
        _fetch(monkeypatch, url, tmp_path)


def test_the_shipped_pack_base_accepts_every_committed_row(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    rows = [
        row
        for versions in MANIFESTS.values()
        for cells in versions.values()
        for row in cells.values()
    ]
    assert rows
    for row in rows:
        with pytest.raises(_Reached):
            _fetch(monkeypatch, row["url"], tmp_path)

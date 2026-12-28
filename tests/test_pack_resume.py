"""A failed engine or router pack download resumes from its kept partial file.

Each row runs once for the engine pack and once for the router archive. The pack server is an
oracle apart from the product: the bytes it sent during an attempt are the bytes that attempt
fetched. Both install paths run through their real entry points; only the server, the host
description, the pin and the data folder are stand-ins.
"""

from __future__ import annotations

import collections
import hashlib
import io
import os
import random
import shutil
import tarfile
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path

import pytest
from huggingface_hub import constants as hub_constants

from lilbee._generated.engine_pins import ROUTER_VERSION
from lilbee.app import engine_service
from lilbee.app.services import set_services
from lilbee.catalog import download, runnable
from lilbee.core.config import cfg
from lilbee.core.config.enums import EngineSetting
from lilbee.providers.fleet import binary as binary_mod
from lilbee.providers.fleet import engine_store, first_use, host_caps, tool_install
from lilbee.providers.fleet.binary import EngineTool
from lilbee.providers.fleet.engine_store import PACK_DIR, EngineStore, engines_root
from lilbee.providers.fleet.engines import choice
from lilbee.providers.fleet.engines.base import EngineName
from tests._archives import Member, make_pack
from tests._pack_server import PackServer, pack_server
from tests.conftest import make_mock_services
from tests.test_engine_install import ENGINE, RELEASE, ROW, StandIn
from tests.test_engine_service import GGUF_ENGINE

MIB = 1024 * 1024
THIRTY_DAYS = 30 * 24 * 3600

PAD_BYTES = 8 * 1024 * 1024
ENGINE_FILE = RELEASE
ROUTER_FILE = "llama-swap_accept_linux_amd64.tar.gz"
MIT_TEXT = "MIT License\n\nCopyright (c) 2024 Benson Wong\n"


class Refusal:
    """What an install attempt raised, as the kind of refusal a user reads."""

    def __init__(self, exc: BaseException | None) -> None:
        self.exc = exc
        text = "" if exc is None else str(exc)
        if exc is None:
            self.kind = "ok"
        elif "does not match its pin" in text:
            self.kind = "checksum"
        elif "Not enough disk space" in text:
            self.kind = "disk"
        elif "cannot be downloaded" in text or "failed" in text:
            self.kind = "download"
        else:
            self.kind = f"other:{type(exc).__name__}:{text[:80]}"

    def __repr__(self) -> str:
        return self.kind


def _padded(seed: int) -> bytes:
    """Incompressible bytes, so a flipped or shifted byte changes the checksum."""
    return random.Random(seed).randbytes(PAD_BYTES)


def _wheel_bytes(seed: int) -> bytes:
    """A pack archive of about ``PAD_BYTES``; its bytes follow *seed*."""
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "pack.tar.gz"
        make_pack(path, extra=[Member("pad.bin", _padded(seed))], row=ROW)
        return path.read_bytes()


def _tar_bytes(seed: int) -> bytes:
    out = io.BytesIO()
    members = {
        "llama-swap": b"#!/bin/sh\nexit 0\n",
        "LICENSE.md": MIT_TEXT.encode(),
        "pad.bin": _padded(seed),
    }
    with tarfile.open(fileobj=out, mode="w:gz", compresslevel=0) as archive:
        for name, body in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(body)
            info.mode = 0o755
            archive.addfile(info, io.BytesIO(body))
    return out.getvalue()


class Arena:
    """One install path: a pinned pack on the server and a way to install it."""

    name: str
    filename: str
    server_path: str
    after_fetch: str
    """How an install ends when its download fits and leaves 1 MiB free."""

    def __init__(self, server: PackServer, monkeypatch: pytest.MonkeyPatch, data: Path) -> None:
        self.server = server
        self.monkeypatch = monkeypatch
        self.data = data
        self.body = b""
        self.sha = ""

    @property
    def size(self) -> int:
        return len(self.body)

    def publish(self, seed: int) -> None:
        """Serve pack *seed* at the pack path and pin its checksum."""
        raise NotImplementedError

    def _install(self) -> None:
        raise NotImplementedError

    def installed(self) -> bool:
        raise NotImplementedError

    def root(self) -> Path:

        return engines_root(cfg.models_dir)

    def install(self) -> Refusal:
        """One install attempt, as a user makes it; the refusal it ended with, or ok."""
        try:
            self._install()
        except Exception as exc:
            return Refusal(exc)
        return Refusal(None)

    def partials(self) -> list[Path]:
        """Every file under the engines root that holds the pack by its file name."""
        found = [p for p in self.root().rglob(self.filename) if p.is_file()]
        return [p for p in found if PACK_DIR not in p.relative_to(self.root()).parts]

    def fail_first_attempt(self) -> int:
        """Run one install that dies halfway; the bytes of the pack left on disk."""
        self.server.budget = self.size // 2
        outcome = self.install()
        self.server.budget = None
        assert outcome.kind == "download", f"attempt 1 should fail its download, got {outcome}"
        files = self.partials()
        kept = files[0].stat().st_size if files else 0
        chunk = hub_constants.DOWNLOAD_CHUNK_SIZE
        whole_chunks = self.size // 2 // chunk * chunk
        assert kept == whole_chunks, f"{self.name}: the server sent {self.size // 2}, kept {kept}"
        return kept

    def free_space(self, free: int) -> None:
        """Report *free* bytes on every volume, the layer the space check reads."""
        usage = collections.namedtuple("usage", "total used free")
        self.monkeypatch.setattr(
            shutil, "disk_usage", lambda _p: usage(10**12, 10**12 - free, free)
        )


class EngineArena(Arena):
    name = "engine"
    after_fetch = "disk"  # the unpacked pack is larger than what is left
    filename = ENGINE_FILE
    server_path = f"/{ENGINE_FILE}"

    def __init__(self, server: PackServer, monkeypatch: pytest.MonkeyPatch, data: Path) -> None:
        super().__init__(server, monkeypatch, data)

        self._engine_service = engine_service
        self._choice = choice
        self._engine = ENGINE
        monkeypatch.setattr(hub_constants, "HF_HUB_OFFLINE", False)
        monkeypatch.setattr(engine_store, "PACKAGES_URL", "http://127.0.0.1:")
        monkeypatch.setenv("LILBEE_DATA", str(data))
        monkeypatch.setenv("LILBEE_MCP_ENGINES_ENABLED", "true")
        monkeypatch.setattr(cfg, "data_root", data)
        monkeypatch.setattr(cfg, "models_dir", data / "models")
        monkeypatch.setattr(cfg, "allow_http_engines", True)
        monkeypatch.setattr(cfg, "mcp_engines_enabled", True)
        monkeypatch.setattr(cfg, "preferred_engine", EngineSetting.AUTO)
        monkeypatch.setattr(cfg, "engine_choices", None)
        monkeypatch.setitem(choice.ADAPTERS, EngineName.LLAMA, GGUF_ENGINE)
        host = host_caps.collect(
            system="Linux",
            machine="x86_64",
            cpu_info={"flags": ["avx2"], "brand_raw": "Test CPU"},
            nvidia=None,
        )
        monkeypatch.setattr(runnable, "detect", lambda: host)
        monkeypatch.setattr(engine_service, "install_tool", lambda _tool, **_kw: None)
        set_services(make_mock_services())

    def publish(self, seed: int) -> None:
        self.body = _wheel_bytes(seed)
        self.sha = hashlib.sha256(self.body).hexdigest()
        self.server.files[self.server_path] = self.body
        cell = {
            "linux-x86_64-cpu": {
                "url": f"{self.server.url}{self.server_path}",
                "sha256": self.sha,
                "size": self.size,
                "min_os": None,
            }
        }
        self.monkeypatch.setitem(
            self._choice.ADAPTERS,
            self._engine,
            StandIn(self.sha, cells=cell),  # type: ignore[arg-type]
        )

    def _install(self) -> None:
        self._engine_service.install(self._engine.value)

    def installed(self) -> bool:
        return bool(EngineStore(self.root()).installed())


class RouterArena(Arena):
    name = "router"
    after_fetch = "ok"
    filename = ROUTER_FILE

    def __init__(self, server: PackServer, monkeypatch: pytest.MonkeyPatch, data: Path) -> None:
        super().__init__(server, monkeypatch, data)
        self._tools = tool_install
        monkeypatch.setattr(hub_constants, "HF_HUB_OFFLINE", False)
        monkeypatch.setattr(cfg, "data_root", data)
        monkeypatch.setattr(cfg, "models_dir", data / "models")
        monkeypatch.setattr(cfg, "llama_server_path", "")
        host = host_caps.collect(
            system="Linux", machine="x86_64", cpu_info={"flags": ["avx2"]}, nvidia=None
        )
        monkeypatch.setattr(runnable, "session_host", lambda: host)
        monkeypatch.setattr(binary_mod, "_bundled_tool", lambda _tool: None)
        monkeypatch.setattr(binary_mod.shutil, "which", lambda _name: None)
        monkeypatch.setattr(tool_install, "_refusals", first_use.RefusedInstalls())
        # The real download against the local server; the suite stubs it for other tests.
        monkeypatch.setattr(tool_install, "download_url", download.download_url)

    @property
    def server_path(self) -> str:  # type: ignore[override]
        return f"/releases/download/{ROUTER_VERSION}/{ROUTER_FILE}"

    def publish(self, seed: int) -> None:
        self.body = _tar_bytes(seed)
        self.sha = hashlib.sha256(self.body).hexdigest()
        self.server.files[self.server_path] = self.body
        asset = self._tools.ToolAsset(
            filename=ROUTER_FILE,
            sha256=self.sha,
            size=self.size,
            archive=self._tools.ArchiveKind.TAR_GZ,
            binary="llama-swap",
        )
        pinned = replace(
            self._tools.TOOLS[EngineTool.LLAMA_SWAP],
            repository=self.server.url,
            assets={"linux-x86_64": asset},
        )
        self.monkeypatch.setitem(self._tools.TOOLS, EngineTool.LLAMA_SWAP, pinned)

    def _install(self) -> None:
        self._tools.install_tool(EngineTool.LLAMA_SWAP)

    def installed(self) -> bool:
        return self._tools.installed_tool(EngineTool.LLAMA_SWAP) is not None


ARENAS: dict[str, Callable[..., Arena]] = {"engine": EngineArena, "router": RouterArena}


def corrupt(path: Path, offset: int = 100) -> None:
    """Flip one byte inside the partial, so a resumed file has the right length and wrong bytes."""
    body = bytearray(path.read_bytes())
    body[offset] ^= 0xFF
    path.write_bytes(body)


def grow(path: Path, extra: int = 1024) -> None:
    """Append bytes, so the partial is longer than the pack."""
    with path.open("ab") as handle:
        handle.write(b"x" * extra)


@pytest.fixture(params=sorted(ARENAS))
def arena(
    request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[Arena]:
    """An install path with pack 1 published; the retry wait is zero."""
    monkeypatch.setattr(download, "_RETRY_BACKOFF_SECONDS", 0)
    with pack_server() as server:
        built = ARENAS[request.param](server, monkeypatch, tmp_path)
        built.publish(1)
        yield built


def _need_partial(arena: Arena, kept: int) -> None:
    assert kept > 0, f"{arena.name}: attempt 1 left no partial file under {arena.root()}"
    assert kept < arena.size, f"{arena.name}: the partial holds the whole pack ({kept})"


def test_P1_a_failed_download_leaves_its_partial_for_the_next_attempt(arena: Arena) -> None:
    kept = arena.fail_first_attempt()
    _need_partial(arena, kept)
    assert not arena.installed()


def test_P2_the_partial_is_named_by_pack_name_and_checksum(arena: Arena) -> None:
    arena.fail_first_attempt()
    files = arena.partials()
    assert files, f"{arena.name}: no partial file"
    assert files[0].parent.name == arena.sha[:16], (
        f"{files[0]} is not in the folder of the first 16 hex of the pinned sha256 {arena.sha[:16]}"
    )


def test_P3_the_second_attempt_fetches_only_the_missing_bytes(arena: Arena) -> None:
    kept = arena.fail_first_attempt()
    _need_partial(arena, kept)
    before = arena.server.mark()
    outcome = arena.install()
    fetched = arena.server.sent - before
    assert outcome.kind == "ok", f"attempt 2 ended with {outcome}"
    assert fetched == arena.size - kept, (
        f"attempt 2 fetched {fetched} bytes; the pack is {arena.size}, the partial {kept}"
    )


def test_P4_the_resumed_install_is_the_pinned_pack(arena: Arena) -> None:
    arena.fail_first_attempt()
    assert arena.install().kind == "ok"
    assert arena.installed()


def test_P5_the_space_check_counts_only_the_bytes_still_to_fetch(arena: Arena) -> None:
    kept = arena.fail_first_attempt()
    _need_partial(arena, kept)
    remaining = arena.size - kept
    assert remaining + MIB < arena.size
    arena.free_space(remaining + MIB)
    before = arena.server.mark()
    outcome = arena.install()
    case = f"{remaining + MIB} bytes free, {remaining} to fetch: {outcome}"
    assert arena.server.sent - before == remaining, case
    assert outcome.kind == arena.after_fetch, case


def test_P6_a_short_partial_does_not_lower_the_need_below_the_remainder(arena: Arena) -> None:
    kept = arena.fail_first_attempt()
    _need_partial(arena, kept)
    remaining = arena.size - kept
    arena.free_space(remaining - MIB)
    outcome = arena.install()
    assert outcome.kind == "disk", f"{remaining - MIB} bytes free, {remaining} to fetch: {outcome}"


def test_P7_a_full_pack_is_still_refused_when_nothing_is_kept(arena: Arena) -> None:
    arena.free_space(arena.size - MIB)
    assert arena.install().kind == "disk"
    assert arena.server.sent == 0


def test_P8_a_finished_install_leaves_no_partial(arena: Arena) -> None:
    arena.fail_first_attempt()
    assert arena.install().kind == "ok"
    assert arena.partials() == []
    assert not [p for p in arena.root().iterdir() if p.name.startswith(".download-")]


def test_C1_a_corrupt_partial_ends_in_a_checksum_error_and_is_dropped(arena: Arena) -> None:
    kept = arena.fail_first_attempt()
    _need_partial(arena, kept)
    corrupt(arena.partials()[0])
    outcome = arena.install()
    assert outcome.kind == "checksum", f"attempt 2 ended with {outcome}"
    assert not arena.installed()
    assert arena.partials() == [], "a partial that failed its checksum stays for the next attempt"


def test_C2_the_attempt_after_a_checksum_error_downloads_the_whole_pack(arena: Arena) -> None:
    kept = arena.fail_first_attempt()
    _need_partial(arena, kept)
    corrupt(arena.partials()[0])
    arena.install()
    before = arena.server.mark()
    outcome = arena.install()
    assert outcome.kind == "ok", f"attempt 3 ended with {outcome}"
    assert arena.server.sent - before == arena.size


def test_V1_a_new_pack_of_the_same_name_is_fetched_whole_and_the_old_partial_goes(
    arena: Arena,
) -> None:
    arena.fail_first_attempt()
    arena.publish(2)
    before = arena.server.mark()
    outcome = arena.install()
    assert outcome.kind == "ok", f"the new pack ended with {outcome}"
    assert arena.server.sent - before == arena.size
    assert arena.partials() == [], "the partial of the old pack stays after the new pack installs"


def test_S1_a_server_that_ignores_range_sends_the_whole_pack_and_installs(arena: Arena) -> None:
    arena.fail_first_attempt()
    arena.server.ignore_range = True
    before = arena.server.mark()
    outcome = arena.install()
    assert outcome.kind == "ok", f"attempt 2 ended with {outcome}"
    assert arena.server.sent - before == arena.size


def test_S2_a_partial_longer_than_the_pack_is_dropped_and_the_pack_installs(arena: Arena) -> None:
    kept = arena.fail_first_attempt()
    _need_partial(arena, kept)
    grow(arena.partials()[0], arena.size)
    before = arena.server.mark()
    outcome = arena.install()
    assert outcome.kind == "ok", f"attempt 2 ended with {outcome}"
    assert arena.server.sent - before == arena.size


def test_S3_a_server_that_refuses_the_range_with_416_gets_a_fresh_download(arena: Arena) -> None:
    kept = arena.fail_first_attempt()
    _need_partial(arena, kept)
    arena.server.range_416 = True
    before = arena.server.mark()
    outcome = arena.install()
    assert outcome.kind == "ok", f"attempt 2 ended with {outcome}"
    assert arena.server.sent - before == arena.size


def test_K1_the_sweep_keeps_a_recent_partial(arena: Arena) -> None:
    kept = arena.fail_first_attempt()
    _need_partial(arena, kept)
    EngineStore(arena.root()).sweep()
    assert arena.partials(), "the sweep removed the partial of a failed attempt"


def test_K2_the_sweep_removes_a_partial_that_nobody_touched_for_thirty_days(arena: Arena) -> None:
    kept = arena.fail_first_attempt()
    _need_partial(arena, kept)
    old = time.time() - THIRTY_DAYS
    for path in arena.partials():
        for stale in (path, *path.relative_to(arena.root()).parents):
            os.utime(path if stale == path else arena.root() / stale, (old, old))
    EngineStore(arena.root()).sweep()
    assert arena.partials() == [], "a partial of thirty days ago stays on disk"


def test_X1_two_installs_at_once_fetch_the_pack_once(arena: Arena) -> None:
    arena.server.pace = 0.02
    outcomes: list[str] = []

    def run() -> None:
        outcomes.append(arena.install().kind)

    first = threading.Thread(target=run)
    second = threading.Thread(target=run)
    first.start()
    time.sleep(0.4)
    second.start()
    first.join(120)
    second.join(120)
    assert outcomes == ["ok", "ok"], f"outcomes {outcomes}"
    assert arena.server.sent == arena.size, (
        f"{arena.server.sent} bytes were sent for one pack of {arena.size}"
    )


def test_G1_a_first_install_fetches_the_whole_pack_once_and_installs(arena: Arena) -> None:
    outcome = arena.install()
    assert outcome.kind == "ok", f"{outcome}"
    assert arena.server.sent == arena.size
    assert arena.installed()


def test_G2_a_second_install_of_an_installed_pack_fetches_nothing(arena: Arena) -> None:
    arena.install()
    before = arena.server.mark()
    assert arena.install().kind == "ok"
    assert arena.server.sent == before


def test_G3_the_model_download_space_check_is_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    usage = collections.namedtuple("usage", "total used free")
    monkeypatch.setattr(shutil, "disk_usage", lambda _p: usage(100 * MIB, 0, 50 * MIB))
    assert download.disk_shortfall(tmp_path, "org/model", 60 * MIB) is not None
    assert download.disk_shortfall(tmp_path, "org/model", 40 * MIB) is None


def _pack_with_a_partial(tmp_path: Path, held: int, free: int) -> str | None:
    (tmp_path / "pack.whl").write_bytes(b"x" * held)
    usage = collections.namedtuple("usage", "total used free")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(shutil, "disk_usage", lambda _p: usage(100 * MIB, 0, free))
        return download.pack_shortfall(tmp_path, "https://host/pack.whl", 10)


def test_a_partial_longer_than_the_pack_still_needs_the_whole_pack_of_space(
    tmp_path: Path,
) -> None:
    assert _pack_with_a_partial(tmp_path, held=40, free=9) is not None
    assert _pack_with_a_partial(tmp_path, held=40, free=10) is None


def test_a_complete_partial_needs_no_space(tmp_path: Path) -> None:
    assert _pack_with_a_partial(tmp_path, held=10, free=0) is None

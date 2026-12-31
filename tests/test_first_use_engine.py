"""The first use of an engine installs the llama.cpp pack once, then the launch goes on."""

from __future__ import annotations

import hashlib
import io
import json
import re
import sys
import tarfile
import threading
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from lilbee import mcp_server
from lilbee._generated.engine_archs import ENGINE_LLAMA_CPP_REF
from lilbee.app import engine_service
from lilbee.catalog import runnable
from lilbee.catalog.download import OfflineDownloadError
from lilbee.cli import app as cli_app
from lilbee.cli.tui import engine_commands
from lilbee.core.config import Config, cfg
from lilbee.providers.base import ProviderError, ProviderErrorKind
from lilbee.providers.fleet import binary as binary_mod
from lilbee.providers.fleet import (
    engine_diagnostics,
    engine_manifest,
    engine_store,
    first_use,
    tool_install,
)
from lilbee.providers.fleet.binary import (
    EngineTool,
    resolve_engine_tool,
    resolve_gguf_parser,
    resolve_llama_server,
    resolve_llama_swap,
)
from lilbee.providers.fleet.engine_install import engine_install_hint
from lilbee.providers.fleet.engine_store import EngineStore, MissingPackError, engines_root
from lilbee.providers.fleet.engines import LLAMA, proof
from lilbee.providers.fleet.engines.base import EngineName
from lilbee.providers.fleet.engines.llama import _PACK_VERSION
from lilbee.providers.fleet.host_caps import collect
from lilbee.providers.roles import WorkerRole
from lilbee.runtime.cancellation import TaskCancelledError
from lilbee.server.routes import engines as engine_routes
from tests._archives import PACK_SUFFIX, Kind, Member, program
from tests._archives import make_pack as make_archive
from tests._published import pack_row, publish_table
from tests.cli.test_engine_builds import install as install_fx
from tests.cli.test_engine_builds import record_fx

CELL = "linux-x86_64-cpu"
RELEASE = pack_row(EngineName.LLAMA, _PACK_VERSION, CELL)["url"].rsplit("/", 1)[1]
NAMED = f"The llama.cpp pack {_PACK_VERSION} for linux-x86_64-cpu is not published yet."


def make_pack(path: Path, cell: str = CELL, library: str = "lib") -> str:
    """A llama.cpp pack with the three tools and the base library; returns its sha256."""
    others = [program(f"bin/{tool}") for tool in ("llama-swap", "gguf-parser")]
    extra = [*others, Member("lib/libggml-base.so", library)]
    row = pack_row(EngineName.LLAMA, _PACK_VERSION, cell)
    return make_archive(path, tool="llama-server", extra=extra, row=row)


@pytest.fixture(autouse=True)
def _isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    snapshot = cfg.model_copy()
    cfg.data_root = tmp_path
    cfg.models_dir = tmp_path / "models"
    cfg.llama_server_path = ""
    host = collect(system="Linux", machine="x86_64", cpu_info={"flags": ["avx2"]}, nvidia=None)
    monkeypatch.setattr(runnable, "session_host", lambda: host)
    monkeypatch.setattr(engine_service, "refresh_session_host", lambda: host)
    monkeypatch.setattr(binary_mod, "_bundled_tool", lambda _tool: None)
    monkeypatch.setattr(binary_mod.shutil, "which", lambda _name: None)
    monkeypatch.setattr(engine_manifest, "MANIFESTS", {})
    yield
    for name in Config.model_fields:
        setattr(cfg, name, getattr(snapshot, name))


def publish(monkeypatch: pytest.MonkeyPatch, sha: str) -> None:
    publish_table(monkeypatch, pack_row(EngineName.LLAMA, _PACK_VERSION, CELL), sha)


@pytest.fixture
def fetched(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """A published pack and a fake download that records each fetch."""
    wheel = tmp_path / "pack" / "llama.whl"
    wheel.parent.mkdir()
    publish(monkeypatch, make_pack(wheel))
    calls: list[str] = []

    def fake(lock: Any, cell: str, *, dest: Path, **_signals: Any) -> Path:
        calls.append(cell)
        dest.mkdir(parents=True, exist_ok=True)
        copy = dest / wheel.name
        copy.write_bytes(wheel.read_bytes())
        return copy

    monkeypatch.setattr(first_use, "fetch_frozen", fake)
    return calls


@pytest.fixture
def released(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Published linux files of both tools and a download that records each fetch."""
    folder = tmp_path / "release"
    folder.mkdir()
    router = folder / "llama-swap_test_linux_amd64.tar.gz"
    with tarfile.open(router, "w:gz") as archive:
        for name, body in (("llama-swap", b"#!/bin/sh\n"), ("LICENSE.md", b"MIT License\n")):
            info = tarfile.TarInfo(name)
            info.size = len(body)
            archive.addfile(info, io.BytesIO(body))
    parser = folder / "gguf-parser-linux-amd64"
    parser.write_bytes(b"#!/bin/sh\n")
    files = {
        EngineTool.LLAMA_SWAP: (router, tool_install.ArchiveKind.TAR_GZ),
        EngineTool.GGUF_PARSER: (parser, tool_install.ArchiveKind.BARE),
    }
    for tool, (path, kind) in files.items():
        data = path.read_bytes()
        asset = tool_install.ToolAsset(
            path.name, hashlib.sha256(data).hexdigest(), len(data), kind, tool.value
        )
        pinned = replace(tool_install.TOOLS[tool], assets={"linux-x86_64": asset})
        monkeypatch.setitem(tool_install.TOOLS, tool, pinned)
    calls: list[str] = []

    def fake(url: str, dest: Path, size: int, **_signals: Any) -> Path:
        calls.append(url.rsplit("/", 1)[-1])
        dest.mkdir(parents=True, exist_ok=True)
        copy = dest / calls[-1]
        copy.write_bytes((folder / calls[-1]).read_bytes())
        return copy

    monkeypatch.setattr(tool_install, "download_url", fake)
    monkeypatch.setattr(engine_service, "install_tool", tool_install.install_tool)
    return calls


def _go_offline(monkeypatch: pytest.MonkeyPatch) -> None:
    def offline(*_args: object, **_kwargs: object) -> Path:
        raise RuntimeError("offline")

    monkeypatch.setattr(tool_install, "download_url", offline)
    monkeypatch.setattr(first_use, "fetch_frozen", offline)


def _install_by_service() -> None:
    engine_service.install(EngineName.LLAMA.value)


def _install_by_cli() -> None:
    result = CliRunner().invoke(cli_app, ["engine", "install", "llama.cpp"])
    assert result.exit_code == 0, result.output


@pytest.mark.parametrize("install", [_install_by_service, _install_by_cli, resolve_llama_server])
def test_installing_llama_cpp_leaves_both_tools_for_offline_use(
    install: Callable[[], object], fetched, released, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An old copy on PATH loses to the installed download."""
    monkeypatch.setattr(
        binary_mod.shutil, "which", lambda name: None if name == "llama-server" else f"/old/{name}"
    )
    install()
    assert sorted(released) == ["gguf-parser-linux-amd64", "llama-swap_test_linux_amd64.tar.gz"]
    _go_offline(monkeypatch)
    for tool, resolve in (
        (EngineTool.LLAMA_SWAP, resolve_llama_swap),
        (EngineTool.GGUF_PARSER, resolve_gguf_parser),
    ):
        assert resolve() == tool_install.tool_dir(tool) / tool.value


def test_a_first_use_gives_the_server_when_a_tool_cannot_download(
    fetched, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def offline(*_args: object, **_kwargs: object) -> Path:
        raise RuntimeError("offline")

    monkeypatch.setattr(tool_install, "download_url", offline)
    assert resolve_llama_server().name == "llama-server"
    for tool in ("llama-swap", "gguf-parser"):
        assert f"{tool} was not installed" in caplog.text


def test_a_missing_engine_installs_the_pack_once_and_the_launch_gets_the_server(fetched) -> None:
    first = resolve_llama_server()
    second = resolve_llama_server()
    assert first == second
    assert first.name == "llama-server"
    assert first.is_file()
    assert fetched == [CELL]


def test_an_installed_pack_does_not_stand_in_for_a_refused_helper_download(fetched) -> None:
    """The pack can hold an older tool than the pin."""
    server = resolve_llama_server()
    assert (server.parent / "gguf-parser").is_file()
    with pytest.raises(ProviderError, match=r"^gguf-parser binary not found"):
        resolve_gguf_parser()
    assert fetched == [CELL]


def test_an_unpublished_pack_gives_the_named_error_and_says_there_is_nothing_to_download() -> None:
    with pytest.raises(ProviderError) as excinfo:
        resolve_llama_server()
    assert NAMED in str(excinfo.value)
    assert "nothing to download" in str(excinfo.value)
    assert "lilbee engine install" not in str(excinfo.value)
    assert excinfo.value.kind is ProviderErrorKind.NOT_FOUND


def test_a_refused_helper_is_unknown_not_not_found_and_installs_no_pack(fetched) -> None:
    with pytest.raises(ProviderError, match=r"^gguf-parser binary not found") as excinfo:
        resolve_engine_tool(EngineTool.GGUF_PARSER)
    assert excinfo.value.kind is ProviderErrorKind.UNKNOWN
    assert fetched == []


def test_a_pack_copied_into_the_cache_by_hand_is_used_without_a_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = EngineStore(engines_root(cfg.models_dir))
    lock, _cell = _lock_for(monkeypatch, tmp_path)
    pack = store.pack_path(lock)
    pack.parent.mkdir(parents=True)
    pack.write_bytes((tmp_path / "hand.whl").read_bytes())

    def refuse(*_args: object, **_kwargs: object) -> Path:
        raise AssertionError("the pack in the cache needs no download")

    monkeypatch.setattr(first_use, "fetch_frozen", refuse)
    assert resolve_llama_server().is_file()


def _lock_for(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    wheel = tmp_path / "hand.whl"
    publish(monkeypatch, make_pack(wheel))
    return first_use.pack_lock()


def test_two_concurrent_first_uses_download_once(fetched) -> None:
    results: list[Path] = []
    errors: list[BaseException] = []

    def run() -> None:
        try:
            results.append(resolve_llama_server())
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=run) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []
    assert len(set(results)) == 1
    assert fetched == [CELL]


def test_a_failed_download_names_the_pack_to_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    publish(monkeypatch, make_pack(tmp_path / "w.whl"))

    def offline(*_args: object, **_kwargs: object) -> Path:
        raise OSError("no network")

    monkeypatch.setattr(first_use, "fetch_frozen", offline)
    with pytest.raises(ProviderError, match=re.escape(f"Copy {RELEASE}")) as caught:
        resolve_llama_server()
    assert str(caught.value).endswith(engine_install_hint())


def test_a_lazy_install_that_offline_mode_refuses_names_it_and_drops_the_install_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    publish(monkeypatch, make_pack(tmp_path / "w.whl"))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.delenv("TRANSFORMERS_OFFLINE", raising=False)

    def switched_off(*_args: object, **_kwargs: object) -> Path:
        raise OfflineDownloadError("Downloads are switched off")

    monkeypatch.setattr(first_use, "fetch_frozen", switched_off)
    with pytest.raises(ProviderError) as caught:
        resolve_llama_server()
    text = str(caught.value)
    assert "because offline mode is on (HF_HUB_OFFLINE is set). Unset HF_HUB_OFFLINE" in text
    assert f"Or copy {RELEASE} into " in text
    assert text.endswith("and run the install again.")
    assert "lilbee engine install" not in text


def test_a_refused_router_install_names_the_router_not_the_llama_cpp_pack(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from lilbee.providers.fleet import tool_install

    def refused(_tool: EngineTool) -> Path:
        raise tool_install.ToolDownloadError("the router download failed")

    monkeypatch.setattr(tool_install, "tool_on_first_use", refused)
    with pytest.raises(ProviderError) as excinfo:
        resolve_engine_tool(EngineTool.LLAMA_SWAP)
    assert str(excinfo.value).startswith("llama-swap binary not found. the router download failed")
    assert "llama.cpp pack" not in str(excinfo.value)


def test_an_unreadable_engine_store_gives_the_engine_error_not_a_raw_os_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    publish(monkeypatch, make_pack(tmp_path / "w.whl"))

    def unreadable(_self: EngineStore) -> list[Any]:
        raise PermissionError("the engines folder cannot be listed")

    monkeypatch.setattr(EngineStore, "installed", unreadable)
    with pytest.raises(ProviderError, match="llama-server binary not found") as excinfo:
        resolve_llama_server()
    assert excinfo.value.kind is ProviderErrorKind.NOT_FOUND
    assert "the engines folder cannot be listed" in str(excinfo.value)
    assert "lilbee engine install" in str(excinfo.value)


def test_a_missing_pack_installs_over_a_llama_server_on_the_path(
    fetched, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    own_server = _own_server(monkeypatch, tmp_path, on_path=True)
    served = resolve_llama_server()
    assert served != own_server
    assert served.is_relative_to(engines_root(cfg.models_dir))
    assert fetched == [CELL]
    assert binary_mod.engine_build_id().startswith(f"pack:{served}@")


def test_the_install_hint_does_not_name_the_engine_extra(monkeypatch) -> None:
    monkeypatch.setattr(first_use, "pack_lock", lambda: (None, "cell"))
    from lilbee.providers.fleet.engine_install import engine_install_hint

    for bundled in (True, False):
        assert "[engine]" not in engine_install_hint(bundled=bundled)
    assert "lilbee engine install" in engine_install_hint(bundled=False)


def test_the_engine_pin_follows_the_installed_pack(fetched, monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "lilbee_engine_llama_cpp", None)
    assert binary_mod.engine_build_id() == "unpinned"
    server = resolve_llama_server()
    assert binary_mod.engine_build_id().startswith(f"pack:{server}")


def test_the_install_command_fetches_the_pack_when_no_engine_is_present(fetched) -> None:
    from typer.testing import CliRunner

    from lilbee.cli.app import app as cli_app

    result = CliRunner().invoke(cli_app, ["engine", "install"])
    assert result.exit_code == 0, result.output
    assert "Installed engine llama.cpp" in result.output
    assert fetched == [CELL]
    assert resolve_llama_server().is_file()
    assert fetched == [CELL]


def test_the_served_by_version_is_the_version_the_engine_list_shows(
    fetched, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    from lilbee.providers.routing_provider import RoutingProvider
    from lilbee.providers.serving import served_by

    resolve_llama_server()
    listed = [b.version for b in engine_service.engine_list().builds if b.engine == "llama.cpp"]
    assert listed == [_PACK_VERSION]
    provider = RoutingProvider()
    served = served_by("org/chat-GGUF/chat.gguf", LLAMA, native=True)
    with caplog.at_level("INFO", logger="lilbee.providers.routing_provider"):
        provider._log_served(WorkerRole.CHAT, "org/chat-GGUF/chat.gguf", served)
    line = f"served by engine=llama.cpp version={listed[0]} build={ENGINE_LLAMA_CPP_REF} role=chat"
    assert line in caplog.text


def test_a_test_that_fakes_no_download_installs_no_pack(monkeypatch: pytest.MonkeyPatch) -> None:
    publish(monkeypatch, "0" * 64)
    with pytest.raises(MissingPackError) as refused:
        first_use.first_use_tool(EngineTool.LLAMA_SERVER.value)
    assert str(refused.value.__cause__) == "tests reach no network"


def test_installing_the_pack_reports_bytes_and_retries_and_honours_cancel(
    fetched, released, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = first_use.fetch_frozen
    seen: dict[str, Any] = {}

    def reporting(lock: Any, cell: str, *, dest: Path, **signals: Any) -> Path:
        seen.update(signals)
        signals["on_progress"](4, 10)
        signals["on_retry"](1, 3, "Transfer failed: reset")
        return real(lock, cell, dest=dest)

    monkeypatch.setattr(first_use, "fetch_frozen", reporting)
    updates: list[float] = []
    retries: list[str] = []
    cancel = threading.Event()
    built = engine_service.install(
        EngineName.LLAMA.value,
        on_update=lambda p: updates.append(p.percent),
        on_retry=retries.append,
        cancel=cancel,
    )
    assert built.engine == EngineName.LLAMA.value
    assert updates == [40.0]
    assert retries == ["Transfer failed: reset. Attempt 1 of 3 failed; trying again."]
    assert seen["cancel"] is cancel
    assert fetched == [CELL]


def _tool_download_ends_in(
    monkeypatch: pytest.MonkeyPatch, error: Exception
) -> tuple[list[float], list[str], list[object]]:
    """A tool download that reports progress and one retry, then raises *error*."""
    updates: list[float] = []
    retries: list[str] = []
    cancels: list[object] = []

    def download(_tool: EngineTool, **signals: Any) -> Path:
        cancels.append(signals["cancel"])
        signals["on_progress"](1, 2)
        signals["on_retry"](1, 3, "Transfer failed: reset")
        raise error

    monkeypatch.setattr(engine_service, "install_tool", download)
    return updates, retries, cancels


def _install_llama(updates: list[float], retries: list[str], cancel: threading.Event) -> None:
    engine_service.install(
        EngineName.LLAMA.value,
        on_update=lambda p: updates.append(p.percent),
        on_retry=retries.append,
        cancel=cancel,
    )


def test_a_refused_tool_download_names_llama_cpp_and_was_heard(
    fetched, monkeypatch: pytest.MonkeyPatch
) -> None:
    updates, retries, cancels = _tool_download_ends_in(
        monkeypatch, tool_install.ToolDownloadError("No network.")
    )
    cancel = threading.Event()
    with pytest.raises(engine_service.EngineRefusedError) as refused:
        _install_llama(updates, retries, cancel)
    assert str(refused.value) == (
        "Engine llama.cpp is installed, but the llama-swap router is not. No network."
    )
    assert updates == [50.0]
    assert retries == ["Transfer failed: reset. Attempt 1 of 3 failed; trying again."]
    assert cancels == [cancel]


def test_a_cancel_during_the_tool_download_carries_the_installed_pack(
    fetched, monkeypatch: pytest.MonkeyPatch
) -> None:
    updates, retries, cancels = _tool_download_ends_in(monkeypatch, TaskCancelledError())
    cancel = threading.Event()
    with pytest.raises(engine_service.ToolCancelledError) as cancelled:
        _install_llama(updates, retries, cancel)
    built = cancelled.value.built
    assert built.engine == EngineName.LLAMA.value
    stored = EngineStore(engines_root(cfg.models_dir)).installed()
    assert [(b.engine, b.version, b.backend) for b in stored] == [
        (built.engine, built.version, built.backend)
    ]
    assert updates == [50.0]
    assert retries == ["Transfer failed: reset. Attempt 1 of 3 failed; trying again."]
    assert cancels == [cancel]


def test_the_install_command_names_the_missing_pack_when_none_is_published() -> None:
    with pytest.raises(engine_service.EngineRefusedError, match="is not published yet"):
        engine_service.install(EngineName.LLAMA.value)


def test_a_host_older_than_the_floor_of_the_pack_gets_the_floor_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    file = pack_row(EngineName.LLAMA, _PACK_VERSION, CELL, "2.28")
    publish_table(monkeypatch, file, make_pack(tmp_path / "w.whl"))
    monkeypatch.setattr(engine_manifest, "host_os_version", lambda _os: "2.17")
    with pytest.raises(ProviderError, match=r"needs glibc 2\.28 or later"):
        resolve_llama_server()


def test_the_install_command_reports_a_lock_held_too_long(
    fetched, monkeypatch: pytest.MonkeyPatch
) -> None:
    from lilbee.core.security import FileLockUnavailableError

    def busy(*_args: object, **_kwargs: object) -> Path:
        raise FileLockUnavailableError("another lilbee process held the lock")

    monkeypatch.setattr(first_use, "install_pack", busy)
    with pytest.raises(engine_service.EngineRefusedError, match="held the lock"):
        engine_service.install(EngineName.LLAMA.value)


@pytest.mark.parametrize(
    ("engine", "version", "backend"),
    [
        ("fx", _PACK_VERSION, "cpu"),
        ("llama.cpp", "0.0.1", "cpu"),
        ("llama.cpp", _PACK_VERSION, "cuda"),
    ],
    ids=["other-engine", "old-version", "other-backend"],
)
def test_a_runnable_build_that_does_not_match_the_pin_is_not_the_llama_server(
    engine: str, version: str, backend: str
) -> None:
    import json

    build = engines_root(cfg.models_dir) / engine / f"{version}-{backend}"
    (build / "bin").mkdir(parents=True)
    server = build / "bin" / "llama-server"
    server.write_text("#!/bin/sh\n", encoding="utf-8")
    server.chmod(0o755)
    record = {
        "engine": engine,
        "version": version,
        "backend": backend,
        "sha256": "0" * 64,
        "licences": ["MIT"],
        "installed_at": "2026-01-01T00:00:00+00:00",
        "binary": "bin/llama-server",
    }
    (build / "ENGINE-RECORD.json").write_text(json.dumps(record), encoding="utf-8")
    assert any(b.binary == server for b in EngineStore(engines_root(cfg.models_dir)).installed())
    assert first_use.installed_tool("llama-server") is None


def test_a_wheel_file_installs_the_pack_with_no_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wheel = tmp_path / "given.whl"
    publish(monkeypatch, make_pack(wheel))

    def refuse(*_args: object, **_kwargs: object) -> Path:
        raise AssertionError("a given wheel needs no download")

    monkeypatch.setattr(first_use, "fetch_frozen", refuse)
    first_use.install_pack(wheel)
    assert EngineStore(engines_root(cfg.models_dir)).installed()[0].engine == "llama.cpp"
    assert first_use.installed_tool("gguf-parser") is not None


def test_an_unreadable_store_leaves_the_engine_pin_unpinned(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "lilbee_engine_llama_cpp", None)

    def unreadable(_tool: str) -> Path:
        raise OSError("store unreadable")

    monkeypatch.setattr(first_use, "installed_tool", unreadable)
    assert binary_mod.engine_build_id() == "unpinned"


def _host_with_vendors(
    monkeypatch: pytest.MonkeyPatch,
    vendors: frozenset[int],
    system: str = "Linux",
    machine: str = "x86_64",
) -> None:
    """Make the session host a computer whose display controllers have these PCI vendors."""
    host = collect(
        system=system,
        machine=machine,
        cpu_info={"flags": ["avx2"]},
        nvidia=None,
        display_vendors=tuple(vendors),
    )
    monkeypatch.setattr(runnable, "session_host", lambda: host)
    monkeypatch.setattr(engine_service, "refresh_session_host", lambda: host)


@pytest.mark.parametrize(("vendor_id", "vendor"), [(0x1002, "AMD"), (0x8086, "Intel")])
def test_installing_the_cpu_pack_on_an_unserved_gpu_host_names_the_vendor(
    vendor_id: int,
    vendor: str,
    fetched: list[str],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _host_with_vendors(monkeypatch, frozenset({vendor_id}))
    with caplog.at_level("WARNING", logger=first_use.__name__):
        first_use.install_pack()
    assert fetched == [CELL]
    [record] = caplog.records
    message = record.getMessage()
    assert f"has an {vendor} GPU" in message
    assert "installs the CPU build" in message
    assert "LILBEE_LLAMA_SERVER_PATH" in message


@pytest.mark.parametrize(
    "vendors",
    [frozenset(), frozenset({0x1AF4})],
    ids=["none", "other"],
)
def test_a_host_with_no_known_gpu_installs_the_cpu_pack_silently(
    vendors: frozenset[int],
    fetched: list[str],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _host_with_vendors(monkeypatch, vendors)
    with caplog.at_level("WARNING", logger=first_use.__name__):
        first_use.install_pack()
    assert fetched == [CELL]
    assert caplog.records == []


def test_a_repeat_install_with_the_pack_present_is_not_warned(
    fetched: list[str], monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    _host_with_vendors(monkeypatch, frozenset({0x1002}))
    with caplog.at_level("WARNING", logger=first_use.__name__):
        first_use.install_pack()
        assert len(caplog.records) == 1
        caplog.clear()
        first_use.install_pack()
    assert fetched == [CELL]
    assert caplog.records == []


def test_an_install_from_a_given_wheel_is_not_warned(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    wheel = tmp_path / "given.whl"
    publish(monkeypatch, make_pack(wheel))
    _host_with_vendors(monkeypatch, frozenset({0x1002}))
    with caplog.at_level("WARNING", logger=first_use.__name__):
        first_use.install_pack(wheel)
    assert first_use.installed_tool("gguf-parser") is not None
    assert caplog.records == []


def test_a_host_with_no_pack_is_refused_before_any_warning(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    _host_with_vendors(monkeypatch, frozenset({0x1002}), machine="aarch64")
    with (
        caplog.at_level("WARNING", logger=first_use.__name__),
        pytest.raises(first_use.PackNotPublishedError, match="has no engine for this"),
    ):
        first_use.install_pack()
    assert caplog.records == []


def test_a_host_whose_pack_uses_the_gpu_is_not_warned(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    _host_with_vendors(monkeypatch, frozenset({0x1002}), "Darwin", "arm64")
    with caplog.at_level("WARNING", logger=first_use.__name__):
        first_use.warn_if_gpu_unserved()
    assert caplog.records == []


def test_the_log_line_is_the_text_the_user_reads(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    linux = collect(
        system="Linux", machine="x86_64", cpu_info={}, nvidia=None, display_vendors=(0x1002,)
    )
    monkeypatch.setattr(runnable, "session_host", lambda: linux)
    with caplog.at_level("WARNING", logger=first_use.__name__):
        first_use.warn_if_gpu_unserved()
    held = first_use.take_install_warnings()
    assert len(held) == 1
    assert [record.getMessage() for record in caplog.records] == [held[0].line]
    assert held[0].line.startswith("This computer has an AMD GPU")


def test_a_new_holder_holds_nothing_and_returns_a_warning_once() -> None:
    from lilbee.core.health_warnings import HealthWarning, WarningCode

    holder = first_use._InstallWarnings()
    assert holder.take() == []
    warning = HealthWarning(code=WarningCode.GPU_NOT_SERVED, message="No GPU use.")
    holder.set(warning)
    assert holder.take() == [warning]
    assert holder.take() == []


def test_a_wheel_that_is_not_a_zip_is_refused_by_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    broken = tmp_path / "broken.whl"
    broken.write_bytes(b"not a zip")
    publish(monkeypatch, hashlib.sha256(broken.read_bytes()).hexdigest())
    with pytest.raises(engine_service.EngineRefusedError, match="cannot be unpacked"):
        engine_service.install(EngineName.LLAMA.value, broken)


def test_a_llama_pack_with_a_link_is_refused_by_the_install(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pack = tmp_path / f"linked{PACK_SUFFIX}"
    link = Member("bin/link", kind=Kind.SYMLINK, link="llama-server")
    publish(monkeypatch, make_archive(pack, tool="llama-server", extra=[link]))
    with pytest.raises(engine_service.EngineRefusedError, match="not a regular file"):
        engine_service.install(EngineName.LLAMA.value, pack)


def _own_server(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *, on_path: bool) -> Path:
    server = tmp_path / "my" / "llama-server"
    server.parent.mkdir()
    server.write_text("#!/bin/sh\n", encoding="utf-8")
    server.chmod(0o755)
    if on_path:
        monkeypatch.setattr(
            binary_mod.shutil, "which", lambda name: str(server) if name == "llama-server" else None
        )
    else:
        cfg.llama_server_path = str(server)
    return server


@pytest.mark.parametrize("on_path", [False, True], ids=["configured-path", "on-path"])
@pytest.mark.parametrize("tool", [EngineTool.GGUF_PARSER, EngineTool.LLAMA_SWAP])
def test_your_own_server_gets_the_pinned_helper_and_no_pack(
    tool: EngineTool,
    on_path: bool,
    fetched,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pinned = tmp_path / "pinned" / tool.value
    monkeypatch.setattr(binary_mod, "_download_on_first_use", lambda _tool: pinned)
    _own_server(monkeypatch, tmp_path, on_path=on_path)
    assert resolve_engine_tool(tool) == pinned
    assert fetched == []


@pytest.mark.parametrize("on_path", [False, True], ids=["configured-path", "on-path"])
@pytest.mark.parametrize("tool", [EngineTool.GGUF_PARSER, EngineTool.LLAMA_SWAP])
def test_an_installed_pack_gives_no_helper_to_your_own_server(
    tool: EngineTool, on_path: bool, fetched, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pack_server = resolve_llama_server()
    assert (pack_server.parent / tool.value).is_file()
    _own_server(monkeypatch, tmp_path, on_path=on_path)
    with pytest.raises(ProviderError, match=f"^{tool.value} binary not found"):
        resolve_engine_tool(tool)
    assert fetched == [CELL]


def test_a_server_the_install_does_not_supply_is_named_as_missing(
    fetched, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(binary_mod, "_first_use_server", lambda _tool: None)
    with pytest.raises(ProviderError, match=r"^llama-server binary not found") as excinfo:
        resolve_llama_server()
    assert excinfo.value.kind is ProviderErrorKind.NOT_FOUND
    assert fetched == []


def test_a_helper_on_path_wins_over_the_installed_pack(
    fetched, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    resolve_llama_server()
    on_path = tmp_path / "bin" / "gguf-parser"
    on_path.parent.mkdir()
    on_path.write_text("#!/bin/sh\n", encoding="utf-8")
    monkeypatch.setattr(binary_mod.shutil, "which", lambda name: str(on_path))
    assert resolve_gguf_parser() == on_path


def test_the_installed_pack_beats_a_llama_server_on_the_path(
    fetched, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pack_server = resolve_llama_server()
    _own_server(monkeypatch, tmp_path, on_path=True)
    assert resolve_llama_server() == pack_server
    assert binary_mod.installed_llama_server() == pack_server
    assert binary_mod.llama_server_source() == (binary_mod.EngineSource.PACK, pack_server)
    assert binary_mod.engine_build_id().startswith(f"pack:{pack_server}@")
    assert fetched == [CELL]


def test_a_lookup_that_may_not_install_takes_the_server_on_the_path(
    fetched, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    own_server = _own_server(monkeypatch, tmp_path, on_path=True)
    assert binary_mod.installed_llama_server() == own_server
    assert binary_mod.llama_server_source() == (binary_mod.EngineSource.PATH, own_server)
    assert binary_mod.engine_build_id().startswith(f"path:{own_server}@")
    assert fetched == []


@pytest.mark.parametrize("published", [True, False], ids=["download-fails", "no-pack"])
def test_a_pack_that_cannot_install_leaves_the_path_server_and_warns_once(
    published: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    attempts: list[str] = []

    def offline(*_args: object, **_kwargs: object) -> Path:
        attempts.append("fetch")
        raise OSError("no network")

    if published:
        publish(monkeypatch, make_pack(tmp_path / "w.whl"))
    monkeypatch.setattr(first_use, "fetch_frozen", offline)
    own_server = _own_server(monkeypatch, tmp_path, on_path=True)
    cause = "cannot be downloaded" if published else "is not published yet"
    with caplog.at_level("WARNING", logger="lilbee.providers.fleet.binary"):
        assert resolve_llama_server() == own_server
        assert resolve_llama_server() == own_server
        assert binary_mod.installed_llama_server() == own_server
    warnings = [r.getMessage() for r in caplog.records if r.name == binary_mod.log.name]
    assert len(warnings) == 1
    assert str(own_server) in warnings[0]
    assert "could not be installed" in warnings[0]
    assert cause in warnings[0]
    assert attempts == (["fetch"] if published else [])


@pytest.mark.parametrize("source", ["configured-path", "bundled-wheel"])
def test_a_configured_path_and_the_bundled_wheel_beat_the_installed_pack(
    source: str, fetched, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    resolve_llama_server()
    expected = _own_server(monkeypatch, tmp_path, on_path=False)
    if source == "bundled-wheel":
        cfg.llama_server_path = ""
        monkeypatch.setattr(binary_mod, "_bundled_tool", lambda _tool: expected)
    monkeypatch.setattr(binary_mod.shutil, "which", lambda name: f"/usr/bin/{name}")
    assert resolve_llama_server() == expected
    assert fetched == [CELL]


def test_the_install_command_fetches_the_pack_over_a_server_on_the_path(
    fetched, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    own_server = _own_server(monkeypatch, tmp_path, on_path=True)
    result = CliRunner().invoke(cli_app, ["engine", "install"])
    assert result.exit_code == 0, result.output
    assert fetched == [CELL]
    assert resolve_llama_server() != own_server


def test_a_failed_first_use_install_is_not_retried_in_the_same_process(
    fetched, monkeypatch: pytest.MonkeyPatch
) -> None:
    from lilbee.providers.fleet.engine_store import PackUrlError

    attempts: list[str] = []

    def offline(_lock: Any, cell: str, **_kwargs: Any) -> Path:
        attempts.append(cell)
        raise PackUrlError("no network")

    monkeypatch.setattr(first_use, "fetch_frozen", offline)
    for _ in range(3):
        with pytest.raises(first_use.INSTALL_REFUSALS, match="no network"):
            first_use.first_use_tool("llama-server")
    assert attempts == [CELL]


def test_the_install_command_retries_after_a_failed_first_use(
    fetched, monkeypatch: pytest.MonkeyPatch
) -> None:
    from lilbee.providers.fleet.engine_store import PackUrlError

    good = first_use.fetch_frozen
    monkeypatch.setattr(
        first_use, "fetch_frozen", lambda *_a, **_k: (_ for _ in ()).throw(PackUrlError("down"))
    )
    with pytest.raises(PackUrlError):
        first_use.first_use_tool("llama-server")
    monkeypatch.setattr(first_use, "fetch_frozen", good)
    first_use.install_pack()
    assert first_use.first_use_tool("llama-server").is_file()


def test_a_first_use_install_does_not_remember_an_in_use_refusal(
    fetched, monkeypatch: pytest.MonkeyPatch
) -> None:
    from lilbee.providers.fleet.engine_store import EngineInUseError

    real = first_use.install_pack

    def held() -> Any:
        raise EngineInUseError("llama.cpp is in use")

    monkeypatch.setattr(first_use, "install_pack", held)
    for _ in range(2):
        with pytest.raises(EngineInUseError):
            first_use.first_use_tool("llama-server")
    monkeypatch.setattr(first_use, "install_pack", real)
    assert first_use.first_use_tool("llama-server").is_file()
    assert fetched == [CELL]


def test_the_pack_install_refuses_a_damaged_pack_that_a_launch_holds(
    fetched, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from lilbee.providers.fleet.build_use import BuildHolds
    from lilbee.providers.fleet.engine_store import RECORD_NAME, EngineInUseError

    lock = first_use.install_pack()
    build = EngineStore(engines_root(cfg.models_dir)).build_dir(lock)
    (build / RECORD_NAME).unlink()
    hold = BuildHolds([build])
    try:
        with pytest.raises(EngineInUseError, match="is in use"):
            first_use.install_pack()
        with pytest.raises(engine_service.EngineRefusedError, match="lilbee engine stop"):
            engine_service.install(EngineName.LLAMA.value)
    finally:
        hold.close()
    assert not (build / RECORD_NAME).exists()
    first_use.install_pack()
    assert (build / RECORD_NAME).is_file()


def test_the_install_command_clears_a_refusal_the_pack_then_outlives(
    fetched, monkeypatch: pytest.MonkeyPatch
) -> None:
    from lilbee.providers.fleet.engine_store import PackUrlError

    good = first_use.fetch_frozen
    monkeypatch.setattr(
        first_use, "fetch_frozen", lambda *_a, **_k: (_ for _ in ()).throw(PackUrlError("down"))
    )
    with pytest.raises(PackUrlError):
        first_use.first_use_tool("llama-server")
    monkeypatch.setattr(first_use, "fetch_frozen", good)
    first_use.install_pack()
    assert first_use.first_use_tool("a-tool-the-pack-lacks") is None


def _list_json() -> dict[str, Any]:
    result = CliRunner().invoke(cli_app, ["--json", "engine", "list"])
    assert result.exit_code == 0
    return json.loads(result.output)


def test_the_list_names_llama_cpp_missing_when_no_server_can_launch() -> None:
    result = CliRunner().invoke(cli_app, ["engine", "list"])
    clause = proof.experimental_clause(proof.experimental_devices("llama.cpp"))
    assert f"llama.cpp not installed{clause}" in result.output.splitlines()
    body = _list_json()
    assert body["not_installed"].count("llama.cpp") == 1
    assert body["builds"] == []


def test_a_stored_pack_lists_llama_cpp_as_installed_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wheel = tmp_path / "given.whl"
    publish(monkeypatch, make_pack(wheel))
    first_use.install_pack(wheel)
    body = _list_json()
    assert [b["engine"] for b in body["builds"]] == ["llama.cpp"]
    assert "llama.cpp" not in body["not_installed"]
    text = CliRunner().invoke(cli_app, ["engine", "list"]).output.splitlines()
    assert not any(line.startswith("llama.cpp not installed") for line in text)
    assert sum(line.startswith("llama.cpp ") for line in text) == 1


@pytest.mark.parametrize("on_path", [False, True], ids=["configured-file", "on-path"])
def test_a_server_that_can_launch_keeps_llama_cpp_out_of_the_missing_list(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, on_path: bool
) -> None:
    _own_server(monkeypatch, tmp_path, on_path=on_path)
    if cfg.llama_server_path:
        monkeypatch.setenv("LILBEE_LLAMA_SERVER_PATH", cfg.llama_server_path)
    assert "llama.cpp" not in _list_json()["not_installed"]


def test_the_list_and_the_launch_agree_on_the_wheel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wheel_server = tmp_path / "wheel" / "llama-server"
    wheel_server.parent.mkdir()
    wheel_server.write_text("#!/bin/sh\n", encoding="utf-8")
    monkeypatch.setattr(binary_mod, "_bundled_tool", lambda _tool: wheel_server)
    assert "llama.cpp" not in _list_json()["not_installed"]
    assert resolve_llama_server() == wheel_server


def test_a_configured_path_that_is_not_a_file_leaves_llama_cpp_listed_as_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LILBEE_LLAMA_SERVER_PATH", str(tmp_path / "no-such-llama-server"))
    assert "llama.cpp" in _list_json()["not_installed"]
    with pytest.raises(ProviderError, match="is not a file"):
        resolve_llama_server()


def test_an_unreadable_computer_is_named_this_computer_in_the_unpublished_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    unreadable = collect(system="Plan9", machine="x86_64", cpu_info={}, nvidia=None)
    monkeypatch.setattr(runnable, "session_host", lambda: unreadable)
    with pytest.raises(ProviderError) as excinfo:
        resolve_llama_server()
    assert f"The llama.cpp pack {_PACK_VERSION} for this computer is not published yet." in str(
        excinfo.value
    )


def test_the_install_checks_the_wheel_against_the_digest_of_the_host_cell(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wheel = tmp_path / "pack" / "llama.whl"
    wheel.parent.mkdir()
    cell_sha = make_pack(wheel)
    publish(monkeypatch, cell_sha)
    real_pin = type(LLAMA).pack_pin

    def pin_with_other_top_digest(self: Any) -> dict[str, Any]:
        return {**real_pin(self), "sha256": "cd" * 32}

    monkeypatch.setattr(type(LLAMA), "pack_pin", pin_with_other_top_digest)
    fetched_digests: list[str] = []

    def fake(lock: Any, cell: str, *, dest: Path, **_signals: Any) -> Path:
        fetched_digests.append(lock.sha256)
        dest.mkdir(parents=True, exist_ok=True)
        copy = dest / wheel.name
        copy.write_bytes(wheel.read_bytes())
        return copy

    monkeypatch.setattr(first_use, "fetch_frozen", fake)
    installed = first_use.install_pack()
    assert installed.sha256 == cell_sha
    assert fetched_digests == [cell_sha]


def _publish_new_pack(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    """Publish a pack of the same version with other bytes; the fake download now serves it."""
    wheel = tmp_path / "pack" / "llama.whl"
    sha = make_pack(wheel, library="newer lib")
    publish(monkeypatch, sha)
    return sha


def _llama_differs() -> list[bool]:
    return [b.differs_from_pin for b in engine_service.builds() if b.engine == LLAMA.name]


def test_the_listed_pack_reads_as_the_pin_build(fetched) -> None:
    first_use.install_pack()
    assert _llama_differs() == [False]
    assert engine_service.engine_list().notice is None


def test_a_pack_of_the_same_version_with_another_checksum_is_named_on_each_surface(
    fetched, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first_use.install_pack()
    old = resolve_llama_server()
    _publish_new_pack(tmp_path, monkeypatch)
    command = "lilbee engine install llama.cpp"
    term = engine_service.DIFFERS_FROM_PIN_TEXT

    view = engine_service.engine_list()
    assert _llama_differs() == [True]
    assert LLAMA.name not in view.not_installed
    assert command in str(view.notice)
    assert f"llama.cpp {_PACK_VERSION} (cpu) build" in str(view.notice)

    cli = CliRunner().invoke(cli_app, ["engine", "list"], env={"COLUMNS": "600"})
    assert cli.exit_code == 0, cli.output
    assert term in cli.output
    assert command in cli.output
    as_json = CliRunner().invoke(cli_app, ["--json", "engine", "list"])
    body = json.loads(as_json.output.strip().splitlines()[-1])
    assert [b["differs_from_pin"] for b in body["builds"]] == [True]
    assert command in body["notice"]

    slash = engine_commands.run_engine_command("list").text
    assert term in slash
    assert command in slash
    monkeypatch.setattr(cfg, "mcp_engines_enabled", True)
    assert "engine_install" in mcp_server.engine_list_tool()["notice"]
    states = [r.state for r in engine_service.engine_rows() if r.version]
    assert states == [engine_service.EngineState.DIFFERS_FROM_PIN]

    assert resolve_llama_server() == old
    assert fetched == [CELL]


async def test_the_rest_list_names_the_route_that_replaces_the_pack(
    fetched, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first_use.install_pack()
    _publish_new_pack(tmp_path, monkeypatch)
    notice = str((await engine_routes.engine_builds_route.fn()).notice)
    assert "POST /api/engines/install" in notice


def test_install_replaces_the_pack_that_differs(
    fetched, released, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first_use.install_pack()
    sha = _publish_new_pack(tmp_path, monkeypatch)
    engine_service.install(EngineName.LLAMA.value)
    store = EngineStore(engines_root(cfg.models_dir))
    assert [b.sha256 for b in store.installed() if b.engine == LLAMA.name] == [sha]
    assert _llama_differs() == [False]
    assert engine_service.engine_list().notice is None
    assert fetched == [CELL, CELL]


def test_a_set_server_path_that_cannot_be_read_leaves_the_builds_listed(
    fetched, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first_use.install_pack()
    _publish_new_pack(tmp_path, monkeypatch)
    shut = tmp_path / "shut" / "llama-server"
    monkeypatch.setattr(cfg, "llama_server_path", str(shut))
    real_is_file = Path.is_file

    def is_file(path: Path, **kwargs: Any) -> bool:
        if path == shut:
            raise PermissionError(13, "Permission denied", str(path))
        return real_is_file(path, **kwargs)

    monkeypatch.setattr(Path, "is_file", is_file)
    assert _llama_differs() == [False]
    assert engine_service.read_engines().backends[LLAMA.name] == "cpu"


def test_a_second_engine_beside_a_stale_pack_reads_as_the_pin_build(
    fetched, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first_use.install_pack()
    _publish_new_pack(tmp_path, monkeypatch)
    record_fx(monkeypatch)
    install_fx(cfg.models_dir)
    marks = {b.engine: b.differs_from_pin for b in engine_service.builds()}
    assert marks == {LLAMA.name: True, "fx": False}


@pytest.mark.parametrize("source", ["override", "wheel"])
def test_a_stale_pack_beside_another_server_is_not_named(
    source: str, fetched, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first_use.install_pack()
    _publish_new_pack(tmp_path, monkeypatch)
    own = tmp_path / "own-llama-server"
    own.write_bytes(b"#!/bin/sh\n")
    if source == "override":
        monkeypatch.setattr(cfg, "llama_server_path", str(own))
    else:
        monkeypatch.setattr(binary_mod, "_bundled_tool", lambda _tool: own)
    assert _llama_differs() == [False]
    assert engine_service.engine_list().notice is None


def test_a_pack_with_no_published_digest_is_not_named(
    fetched, monkeypatch: pytest.MonkeyPatch
) -> None:
    first_use.install_pack()
    monkeypatch.setattr(engine_manifest, "MANIFESTS", {})
    assert _llama_differs() == [False]
    assert engine_service.engine_list().notice is None


@pytest.mark.parametrize(
    ("release", "package_step"),
    [
        ({"ID": "arch"}, " Install the package libxml2-legacy (sudo pacman -S libxml2-legacy)."),
        ({"ID": "ubuntu", "ID_LIKE": "debian"}, ""),
        (None, ""),
    ],
    ids=["arch", "ubuntu", "no-release-file"],
)
def test_the_llama_cpp_install_names_a_missing_library(
    release: dict[str, str] | None,
    package_step: str,
    fetched,
    released,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def os_release() -> dict[str, str]:
        if release is None:
            raise OSError("no os-release file")
        return release

    monkeypatch.setattr(engine_diagnostics.platform, "freedesktop_os_release", os_release)
    monkeypatch.setattr(
        engine_diagnostics,
        "ldd_output",
        lambda _binary, _env: "\tlibxml2.so.2 => not found\n",
    )

    result = CliRunner().invoke(cli_app, ["engine", "install", "llama.cpp"])

    assert result.exit_code == 0, result.output
    sentence = "This computer does not have the library libxml2.so.2, which the engine needs."
    assert f"{sentence}{package_step}" in " ".join(result.output.split())


def test_the_libraries_are_read_on_linux_only(
    fetched, released, monkeypatch: pytest.MonkeyPatch
) -> None:
    built = engine_service.install(EngineName.LLAMA.value)
    windows = collect(system="Windows", machine="AMD64", cpu_info={}, nvidia=None)
    monkeypatch.setattr(runnable, "session_host", lambda: windows)
    monkeypatch.setattr(
        engine_diagnostics, "ldd_output", lambda _binary, _env: "\tmsys.dll => not found\n"
    )

    assert engine_service._missing_library_note(LLAMA, built) == built


def test_an_install_with_every_library_adds_no_note(
    fetched, released, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        engine_diagnostics, "ldd_output", lambda _binary, _env: "\tlibc.so.6 => /l (0x1)\n"
    )
    assert engine_service.install(EngineName.LLAMA.value).note == ""


def _nvidia_host(
    monkeypatch: pytest.MonkeyPatch, system: str = "Linux", machine: str = "x86_64"
) -> None:
    facts = {
        "driver": "550.135",
        "cuda_driver": 12040,
        "gpus": [{"name": "card0", "cc": [8, 9]}],
    }
    host = collect(system=system, machine=machine, cpu_info={"flags": ["avx2"]}, nvidia=facts)
    monkeypatch.setattr(runnable, "session_host", lambda: host)
    monkeypatch.setattr(engine_service, "refresh_session_host", lambda: host)


@pytest.mark.parametrize(
    ("system", "machine", "computer"),
    [("Linux", "x86_64", "linux-x86_64"), ("Windows", "AMD64", "windows-x86_64")],
)
def test_the_archive_of_another_build_is_named_and_not_called_damaged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, system: str, machine: str, computer: str
) -> None:
    _nvidia_host(monkeypatch, system, machine)
    vulkan = tmp_path / "vulkan.tar.gz"
    vulkan_sha = make_pack(vulkan, f"{computer}-vulkan")
    other = pack_row(EngineName.LLAMA, _PACK_VERSION, f"{computer}-vulkan")
    cuda = pack_row(EngineName.LLAMA, _PACK_VERSION, f"{computer}-cuda")
    publish_table(monkeypatch, cuda, "a" * 64)
    rows = [{**cuda, "sha256": "a" * 64, "size": 1}, {**other, "sha256": vulkan_sha, "size": 1}]
    monkeypatch.setattr(engine_store, "read_record", lambda: rows)

    result = CliRunner().invoke(
        cli_app, ["engine", "install", "llama.cpp", "--archive", str(vulkan)]
    )

    assert result.exit_code != 0
    text = "".join(result.output.split())
    name = cuda["url"].rsplit("/", 1)[1]
    assert f"isthellama.cpp{_PACK_VERSION}packfor{computer}-vulkan." in text
    assert f"Thiscomputertakesthellama.cpppackfor{computer}-cuda:download{name}from" in text
    assert "".join(str(vulkan).split()) in text
    assert "Orremoveit" not in text
    assert "doesnotmatch" not in text
    assert "againfrom" not in text
    assert EngineStore(engines_root(cfg.models_dir)).installed() == []


def _recorded_cuda_pack(monkeypatch: pytest.MonkeyPatch, path: Path) -> str:
    """Publish the CUDA pack at *path* and record its row; return the release file name."""
    _nvidia_host(monkeypatch)
    sha = make_pack(path, "linux-x86_64-cuda")
    row = pack_row(EngineName.LLAMA, _PACK_VERSION, "linux-x86_64-cuda")
    publish_table(monkeypatch, row, sha)
    monkeypatch.setattr(engine_store, "read_record", lambda: [{**row, "sha256": sha, "size": 1}])
    return str(row["url"]).rsplit("/", 1)[1]


def test_the_recorded_pack_of_this_computer_installs_from_an_archive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pack = tmp_path / f"cuda{PACK_SUFFIX}"
    _recorded_cuda_pack(monkeypatch, pack)

    engine_service.install(EngineName.LLAMA.value, archive=pack)

    assert len(EngineStore(engines_root(cfg.models_dir)).installed()) == 1


def test_the_recorded_pack_of_this_computer_installs_from_the_packs_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pack = tmp_path / f"cuda{PACK_SUFFIX}"
    name = _recorded_cuda_pack(monkeypatch, pack)
    folder = engines_root(cfg.models_dir) / "packs"
    folder.mkdir(parents=True)
    (folder / name).write_bytes(pack.read_bytes())

    engine_service.install(EngineName.LLAMA.value)

    assert len(EngineStore(engines_root(cfg.models_dir)).installed()) == 1


@pytest.mark.parametrize(
    ("engine", "version", "cell"),
    [
        (EngineName.LLAMA, _PACK_VERSION, "linux-x86_64-vulkan"),
        (EngineName.TEI, "1.9.4", "linux-x86_64-cuda"),
    ],
)
def test_a_wrong_file_in_the_packs_folder_is_named_with_the_step_that_removes_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    engine: EngineName,
    version: str,
    cell: str,
) -> None:
    name = _recorded_cuda_pack(monkeypatch, tmp_path / f"cuda{PACK_SUFFIX}")
    folder = engines_root(cfg.models_dir) / "packs"
    folder.mkdir(parents=True)
    wrong = folder / name
    wrong.write_bytes(b"the pack of another build")
    rows = engine_store.read_record()
    other = {**pack_row(engine, version, cell), "size": 1}
    other["sha256"] = hashlib.sha256(wrong.read_bytes()).hexdigest()
    monkeypatch.setattr(engine_store, "read_record", lambda: [*rows, other])

    with pytest.raises(engine_service.EngineRefusedError) as refused:
        engine_service.install(EngineName.LLAMA.value)

    text = str(refused.value)
    assert f"The file {wrong} is the {engine} {version} pack for {cell}." in text
    assert f"This computer takes the llama.cpp pack for linux-x86_64-cuda: download {name}" in text
    assert text.endswith(f"Or remove it from {folder} to download it.")


@pytest.mark.parametrize(("system", "machine"), [("Windows", "ARM64"), ("Linux", "aarch64")])
def test_a_computer_with_no_engine_is_told_so_and_what_works(
    system: str, machine: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    host = collect(system=system, machine=machine, cpu_info={}, nvidia=None)
    monkeypatch.setattr(runnable, "session_host", lambda: host)
    monkeypatch.setattr(engine_service, "refresh_session_host", lambda: host)

    with pytest.raises(engine_service.EngineRefusedError) as refused:
        engine_service.install(EngineName.LLAMA.value)
    with pytest.raises(ProviderError) as launched:
        resolve_llama_server()

    text = str(refused.value)
    assert text.startswith("lilbee has no engine for this computer.")
    assert "a model server on another computer or a hosted provider" in text
    assert "LILBEE_OLLAMA_BASE_URL" in text
    assert str(launched.value) == f"llama-server binary not found. {text}"
    for bundled in (True, False):
        assert engine_install_hint(bundled) == text
    for useless in ("brew", "npm", "lilbee engine install", "not published yet"):
        assert useless not in str(launched.value)

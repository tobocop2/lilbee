"""A model call reads no more of the engines folder than its answer needs, and never a stale one."""

from __future__ import annotations

import contextlib
import logging
import os
from collections import Counter
from collections.abc import Callable, Iterator
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from lilbee.app.engine_choice import EngineBook
from lilbee.core.config import cfg
from lilbee.core.config.enums import EngineSetting
from lilbee.providers import serving
from lilbee.providers.fleet.engine_store import (
    RECORD_NAME,
    EngineStore,
    PinLock,
    engines_root,
)
from lilbee.providers.fleet.engines.base import EngineName
from lilbee.providers.fleet.engines.choice import ADAPTERS, NoEngineError
from lilbee.providers.fleet.engines.host_gate import PASS, HostGate
from lilbee.providers.fleet.host_caps import HostCaps
from lilbee.providers.fleet.provider import FleetProvider
from lilbee.providers.roles import WorkerRole
from lilbee.providers.routing_provider import RoutingProvider
from lilbee.retrieval import canary_probe
from tests._archives import make_pack
from tests.conformance.fake_adapter import FakeAdapter
from tests.conftest import install_fake_model

_SERVER_VERSION = "1.2.3"


class _SecondEngine(FakeAdapter):
    """A second engine that loads GGUF and is installed as a build in the engines folder."""

    name = "mistral.rs"
    formats = frozenset({"gguf"})
    sha = ""

    def host_gate(self, host: HostCaps) -> HostGate:
        return PASS

    def pin_record(self) -> dict:
        return {**super().pin_record(), "sha256": self.sha, "platforms": {}}


@pytest.fixture()
def second(monkeypatch: pytest.MonkeyPatch) -> _SecondEngine:
    adapter = _SecondEngine()
    monkeypatch.setitem(ADAPTERS, EngineName.MISTRAL, adapter)  # type: ignore[arg-type]
    return adapter


@pytest.fixture(autouse=True)
def embed_model() -> str:
    cfg.embedding_model = install_fake_model("org/embed-GGUF", "embed.gguf", "embedding")
    return cfg.embedding_model


def _store() -> EngineStore:
    return EngineStore(engines_root(cfg.models_dir))


def _install(adapter: _SecondEngine, tag: str = "") -> Path:
    """Install one build of *adapter* and pin the adapter to it; *tag* makes the pack differ."""
    archive = cfg.models_dir.parent / f"pack{tag}.tar.gz"
    adapter.sha = make_pack(archive, body=f"#!/bin/sh\n# {tag}\n")
    lock = PinLock(adapter.name, _SERVER_VERSION, "cpu", {}, ("MIT",), adapter.sha, "server")
    return _store().install_from_archive(lock, archive)


def _router() -> tuple[RoutingProvider, MagicMock]:
    provider = RoutingProvider()
    local = MagicMock()
    local.embed.return_value = [[0.0]]
    provider._local = local
    return provider, local


def _served(provider: RoutingProvider, caplog: pytest.LogCaptureFixture) -> str:
    """The engine that the next embed call says serves it."""
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="lilbee.providers.routing_provider"):
        provider.embed(["a text"])
    line = next(r for r in caplog.records if r.getMessage().startswith("served by"))
    return line.getMessage().split()[2].removeprefix("engine=")


def _by_request() -> object:
    return _router()[0].embed(["a text"])


def _by_book() -> object:
    return EngineBook(cfg).for_role(WorkerRole.EMBED)


def _by_state() -> object:
    return _router()[0].role_state(WorkerRole.EMBED)


def _by_canary() -> object:
    return canary_probe._engine_identity(cfg)


def _by_status() -> object:
    return serving.role_serving(WorkerRole.EMBED, cfg.embedding_model)


def _by_embed_window() -> object:
    return FleetProvider().embed_train_window()


def _by_embed_cap() -> object:
    return FleetProvider().embed_token_cap()


@contextlib.contextmanager
def _folder_reads(monkeypatch: pytest.MonkeyPatch) -> Iterator[Counter[str]]:
    """Count the folder listings under the engines folder, by folder."""
    root = os.path.normpath(str(engines_root(cfg.models_dir)))
    reads: Counter[str] = Counter()
    real = os.scandir

    def counted(path: object = ".") -> object:
        folder = os.path.normpath(os.fsdecode(path))  # type: ignore[arg-type]
        if folder.startswith(root):
            reads[os.path.relpath(folder, root)] += 1
        return real(path)  # type: ignore[arg-type]

    with monkeypatch.context() as patch:
        patch.setattr(os, "scandir", counted)
        yield reads


def test_an_embed_call_reads_no_engine_folder_when_llama_cpp_is_the_only_engine(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (engines_root(cfg.models_dir) / EngineName.LLAMA.value / "1.0.0-cpu").mkdir(parents=True)
    provider, local = _router()
    with _folder_reads(monkeypatch) as reads:
        provider.embed(["a text"])
    local.embed.assert_called_once_with(["a text"])
    assert reads == Counter()


def test_an_embed_call_reads_each_folder_once_with_a_second_engine(
    monkeypatch: pytest.MonkeyPatch, second: _SecondEngine
) -> None:
    _install(second)
    provider, _local = _router()
    with _folder_reads(monkeypatch) as reads:
        provider.embed(["a text"])
    assert reads[second.name] == 1
    assert max(reads.values()) == 1


@pytest.mark.parametrize(
    "ask",
    [_by_request, _by_book, _by_state, _by_canary, _by_status, _by_embed_window, _by_embed_cap],
)
def test_one_role_reads_no_model_of_another_role(
    monkeypatch: pytest.MonkeyPatch, second: _SecondEngine, ask: Callable[[], object]
) -> None:
    from lilbee.app import engine_choice

    _install(second)
    cfg.chat_model = install_fake_model("org/chat-GGUF", "chat.gguf", "chat")
    read: list[str] = []

    def metadata(path: Path) -> dict[str, str]:
        read.append(path.name)
        return {"architecture": "llama"}

    monkeypatch.setattr(engine_choice, "read_gguf_metadata", metadata)
    ask()
    assert len(read) == 1


def _link_folder(folder: Path) -> None:
    real = folder.with_name("elsewhere")
    folder.rename(real)
    folder.symlink_to(real, target_is_directory=True)


def _spoil_record(folder: Path) -> None:
    next(folder.glob(f"*/{RECORD_NAME}")).write_text("{", encoding="utf-8")


def _file_for_folder(folder: Path) -> None:
    folder.rename(folder.with_name("elsewhere"))
    folder.write_text("", encoding="utf-8")


def _other_engine_in_record(folder: Path) -> None:
    record = next(folder.glob(f"*/{RECORD_NAME}"))
    renamed = record.read_text(encoding="utf-8").replace("mistral.rs", "llama.cpp")
    record.write_text(renamed, encoding="utf-8")


def _no_folder(folder: Path) -> None:
    folder.rename(folder.with_name("elsewhere"))


@pytest.mark.parametrize(
    "spoil",
    [None, _no_folder, _link_folder, _spoil_record, _file_for_folder, _other_engine_in_record],
)
def test_one_folder_holds_a_build_when_the_whole_store_lists_it(
    second: _SecondEngine, spoil: Callable[[Path], object] | None
) -> None:
    folder = _install(second).parent
    if spoil is not None:
        spoil(folder)
    listed = any(build.engine == second.name for build in _store().installed())
    assert _store().holds_build(second.name) is listed


def test_the_next_call_sees_an_install_and_a_remove(
    second: _SecondEngine, caplog: pytest.LogCaptureFixture
) -> None:
    cfg.preferred_engine = EngineSetting.MISTRAL
    provider, _local = _router()
    assert _served(provider, caplog) == EngineName.LLAMA
    _install(second)
    assert _served(provider, caplog) == EngineName.MISTRAL
    _store().remove(second.name, _SERVER_VERSION, "cpu", lambda *_: False)
    assert _served(provider, caplog) == EngineName.LLAMA


def test_the_next_call_sees_an_upgrade(
    second: _SecondEngine, caplog: pytest.LogCaptureFixture
) -> None:
    cfg.preferred_engine = EngineSetting.MISTRAL
    _install(second)
    provider, _local = _router()
    assert _served(provider, caplog) == EngineName.MISTRAL
    second.sha = "0" * 64
    assert _served(provider, caplog) == EngineName.LLAMA
    _install(second, tag="newer")
    assert _served(provider, caplog) == EngineName.MISTRAL


@pytest.mark.parametrize("damaged", [RECORD_NAME, "bin/server"])
def test_the_next_call_sees_a_file_deleted_by_hand_and_a_repair(
    second: _SecondEngine, caplog: pytest.LogCaptureFixture, damaged: str
) -> None:
    cfg.preferred_engine = EngineSetting.MISTRAL
    build = _install(second)
    provider, _local = _router()
    assert _served(provider, caplog) == EngineName.MISTRAL
    (build / damaged).unlink()
    assert _served(provider, caplog) == EngineName.LLAMA
    _install(second, tag="repaired")
    assert _served(provider, caplog) == EngineName.MISTRAL


def test_the_next_call_sees_a_changed_engine_setting(
    second: _SecondEngine, caplog: pytest.LogCaptureFixture, embed_model: str
) -> None:
    _install(second)
    provider, _local = _router()
    assert _served(provider, caplog) == EngineName.LLAMA
    cfg.preferred_engine = EngineSetting.MISTRAL
    assert _served(provider, caplog) == EngineName.MISTRAL
    cfg.preferred_engine = EngineSetting.AUTO
    cfg.engine_choices = f'{{"{embed_model}": "{EngineName.MISTRAL.value}"}}'
    assert _served(provider, caplog) == EngineName.MISTRAL


def test_the_next_call_sees_a_changed_server_path(
    second: _SecondEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A set server path adds llama.cpp to the engines that list an unlisted architecture."""
    from lilbee.app import engine_choice

    _install(second)
    unlisted = {"architecture": "fakearch"}
    monkeypatch.setattr(engine_choice, "read_gguf_metadata", lambda _p: unlisted)
    provider, _local = _router()
    with pytest.raises(NoEngineError):
        provider.embed(["a text"])
    cfg.llama_server_path = str(cfg.models_dir / "llama-server")
    provider.embed(["a text"])
    cfg.llama_server_path = ""
    with pytest.raises(NoEngineError):
        provider.embed(["a text"])


def test_a_build_that_is_not_the_pin_is_named_in_the_notice(
    second: _SecondEngine, caplog: pytest.LogCaptureFixture
) -> None:
    _install(second)
    second.sha = "0" * 64
    cfg.engine_choices = f'{{"{cfg.embedding_model}": "{second.name}"}}'
    provider, _local = _router()
    with caplog.at_level(logging.WARNING):
        provider.embed(["a text"])
    assert "not the one this lilbee uses" in caplog.text

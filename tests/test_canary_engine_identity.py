"""The embedder trigger names the build of the engine that embeds, whichever engine it is."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

from lilbee.app import engine_choice
from lilbee.core.config import cfg
from lilbee.data.store import Store
from lilbee.data.store.canary import CanaryProbe
from lilbee.providers.fleet.engine_store import engines_root
from lilbee.providers.fleet.engines.base import EngineName
from lilbee.providers.fleet.engines.choice import ADAPTERS
from lilbee.providers.roles import WorkerRole
from lilbee.retrieval import canary_probe as probe_module
from lilbee.retrieval.canary_probe import embedder_trigger
from tests.test_canary_preset import Engine, _make_records

OTHER_EMBED_ENGINES = [
    name
    for name, adapter in ADAPTERS.items()
    if name != EngineName.LLAMA and WorkerRole.EMBED in adapter.served_roles
]


def _write_build(engine: EngineName, version: str, backend: str, body: str = "#!/bin/sh\n") -> Path:
    """The server file of one installed build, at the place the engine store puts it."""
    build = engines_root(cfg.models_dir) / engine / f"{version}-{backend}"
    binary = build / "pack" / "bin" / "server"
    binary.parent.mkdir(parents=True, exist_ok=True)
    staged = binary.with_suffix(".new")
    staged.write_text(body, encoding="utf-8")
    staged.replace(binary)
    return binary


def _embed_on(monkeypatch: pytest.MonkeyPatch, engine: EngineName) -> None:
    assignment = SimpleNamespace(choices={WorkerRole.EMBED: SimpleNamespace(name=engine)})
    monkeypatch.setattr(engine_choice, "resolve_engines", lambda _config: assignment)


@pytest.fixture()
def model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "embed.gguf"
    path.write_bytes(b"1")
    monkeypatch.setattr(probe_module, "resolve_model_path", lambda *_: path)
    monkeypatch.setattr(probe_module, "engine_build_id", lambda: "llama-1")
    return path


def _trigger() -> str | None:
    config = cfg.model_copy(update={"embedding_model": "org/repo/embed.gguf"})
    return embedder_trigger(config, mock.MagicMock())


@pytest.fixture(params=OTHER_EMBED_ENGINES)
def installed(
    request: pytest.FixtureRequest, model: Path, monkeypatch: pytest.MonkeyPatch
) -> SimpleNamespace:
    """One embed engine other than llama.cpp, serving version 1 of its cpu build."""
    engine = request.param
    active = SimpleNamespace(engine=engine, binary=_write_build(engine, "1", "cpu"))
    monkeypatch.setattr(type(ADAPTERS[engine]), "binary", lambda _adapter: active.binary)
    _embed_on(monkeypatch, engine)
    return active


def test_engines_other_than_llama_serve_embeddings() -> None:
    assert set(OTHER_EMBED_ENGINES) == {
        EngineName.IK_LLAMA,
        EngineName.MISTRAL,
        EngineName.MLX,
        EngineName.TEI,
        EngineName.LEMONADE,
        EngineName.OVMS,
    }


def test_a_new_version_of_the_engine_is_another_trigger(installed: SimpleNamespace) -> None:
    before = _trigger()
    installed.binary = _write_build(installed.engine, "2", "cpu")

    assert _trigger() != before


def test_another_backend_of_the_engine_is_another_trigger(installed: SimpleNamespace) -> None:
    before = _trigger()
    installed.binary = _write_build(installed.engine, "1", "cuda")

    assert _trigger() != before


def test_a_rebuild_of_the_same_version_is_another_trigger(installed: SimpleNamespace) -> None:
    before = _trigger()
    _write_build(installed.engine, "1", "cpu", body="#!/bin/sh\nexit 0\n")

    assert _trigger() != before


def test_an_unchanged_engine_keeps_the_trigger(installed: SimpleNamespace) -> None:
    assert _trigger() == _trigger()


def test_a_llama_build_change_keeps_the_trigger_of_another_engine(
    installed: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = _trigger()
    monkeypatch.setattr(probe_module, "engine_build_id", lambda: "llama-2")

    assert _trigger() == before


def test_the_trigger_holds_the_folder_of_the_build_and_the_engine(
    installed: SimpleNamespace,
) -> None:
    """Removing the build asks first, and it finds the build by these two parts."""
    trigger = _trigger()

    assert trigger is not None
    folder = engines_root(cfg.models_dir) / installed.engine / "1-cpu"
    assert f"{folder}{os.sep}" in trigger
    assert trigger.endswith(f"|engine={installed.engine}")


def test_a_llama_build_change_is_another_trigger_while_llama_embeds(
    model: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _embed_on(monkeypatch, EngineName.LLAMA)
    before = _trigger()
    monkeypatch.setattr(probe_module, "engine_build_id", lambda: "llama-2")

    after = _trigger()

    file = f"{model}@1-{model.stat().st_mtime_ns}"
    assert before == f"llama-1|{file}"
    assert after == f"llama-2|{file}"


@pytest.mark.skipif(sys.platform == "win32", reason="the PATH lookup wants an .exe on Windows")
@pytest.mark.parametrize(
    ("engine", "tool"), [(EngineName.OVMS, "ovms"), (EngineName.LEMONADE, "lemond")]
)
def test_an_upgrade_of_a_server_the_user_installed_is_another_trigger(
    engine: EngineName,
    tool: str,
    model: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    server = tmp_path / "bin" / tool
    server.parent.mkdir()
    server.write_text("#!/bin/sh\n", encoding="utf-8")
    server.chmod(0o755)
    monkeypatch.setenv("PATH", str(server.parent))
    _embed_on(monkeypatch, engine)
    before = _trigger()
    server.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")

    after = _trigger()

    assert before is not None and str(server) in before
    assert after != before


def test_an_engine_with_no_server_names_no_embedder(
    model: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PATH", str(tmp_path))
    _embed_on(monkeypatch, EngineName.OVMS)

    assert _trigger() is None


@pytest.mark.parametrize("distance", [0.0, 0.5])
def test_an_index_with_the_earlier_identity_text_is_compared_once(
    tmp_path: Path, distance: float
) -> None:
    """The vectors decide, not the text: the same space passes and stores the new identity."""
    config = cfg.model_copy(update={"lancedb_dir": tmp_path / "lancedb_identity"})
    trigger = SimpleNamespace(now="llama-1|/m.gguf@1-2|engine=mlx")
    server = SimpleNamespace(engine=Engine(), calls=0)

    def embed(texts: list[str]) -> list:
        server.calls += 1
        return server.engine.embed(texts)

    probe = CanaryProbe(embed=embed, trigger=lambda: trigger.now)
    Store(config, canary_probe=probe).add_chunks(_make_records())
    trigger.now = "/engines/mlx/1-metal/server@9|/m.gguf@1-2|engine=mlx"
    server.engine = Engine(distance=distance)
    server.calls = 0

    reopened = Store(config, canary_probe=probe)
    mismatch = reopened.canary_mismatch()

    state = reopened.canary_state()
    assert state is not None
    assert (mismatch is None) == (distance == 0.0)
    assert state.trigger.startswith("/engines/") == (distance == 0.0)
    assert server.calls == 1
    assert (Store(config, canary_probe=probe).canary_mismatch() is None) == (distance == 0.0)
    assert server.calls == (1 if distance == 0.0 else 2)

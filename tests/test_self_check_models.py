"""The self-check loads the configured model of each role, on an engine that runs its format."""

from __future__ import annotations

import importlib
import io
import json
import re
import urllib.error
import urllib.request
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import numpy as np
import pytest
from typer.testing import CliRunner

from lilbee.catalog.types import DeclaredArch, ModelFormat, ModelTask
from lilbee.cli.app import app
from lilbee.cli.commands import setup
from lilbee.core.config import cfg
from lilbee.modelhub.registry import ModelRegistry
from lilbee.providers.fleet.device_use import DeviceReport
from lilbee.providers.fleet.engines import choice
from lilbee.providers.fleet.engines.base import EngineName
from lilbee.providers.fleet.engines.host_gate import HostGate
from lilbee.providers.fleet.host_caps import collect
from lilbee.providers.fleet.readback import DeviceEvidence, DeviceUse
from lilbee.providers.roles import WorkerRole
from tests.conftest import install_fake_model
from tests.test_registry_formats import _install, repo

__all__ = ["repo"]

runner = CliRunner()

_OPENVINO_REF = "org/repo#openvino"
_MLX_REF = "org/repo#mlx"
_SAFETENSORS_REF = "org/repo#safetensors"
_GONE_REF = "gone/model-GGUF/gone.gguf"
_ENGINES = {
    EngineName.LLAMA: frozenset({ModelFormat.GGUF}),
    EngineName.OVMS: frozenset({ModelFormat.OPENVINO}),
}


@dataclass(frozen=True)
class _Launched:
    """One launch the check asked for."""

    role: WorkerRole
    path: Path
    engine: EngineName
    ref: str | None


@dataclass(frozen=True)
class _Launch:
    model_id: str = "m"
    env_overrides: dict[str, str] = field(default_factory=dict)


@pytest.fixture
def engine_client() -> mock.MagicMock:
    """The server client of the launched engines; answers the self-check correctly."""
    client = mock.MagicMock()
    client.chat_result.return_value = SimpleNamespace(text="Paris")
    client.embed.return_value = [np.array([0.5], dtype=np.float32)]
    return client


@pytest.fixture
def launched(
    repo: Path, monkeypatch: pytest.MonkeyPatch, engine_client: mock.MagicMock
) -> Iterator[list[_Launched]]:
    """Run the check against engines that record each launch and answer correctly."""
    monkeypatch.setattr(cfg, "models_dir", repo)
    monkeypatch.setattr(cfg, "chat_model", "")
    monkeypatch.setattr(cfg, "embedding_model", "")
    monkeypatch.setattr(cfg, "engine_choices", json.dumps({_OPENVINO_REF: "ovms"}))
    # The data root of the invocation has no config file to overlay the choice with.
    cli_app = importlib.import_module("lilbee.cli.app")
    monkeypatch.setattr(cli_app, "overlay_persisted_settings", lambda _root: None)
    monkeypatch.setattr("lilbee.app.engine_choice.installed_engines", lambda: _ENGINES)
    monkeypatch.setattr(choice, "host_answer", lambda *_a: HostGate(True))
    seen: list[_Launched] = []

    def _plan(
        role: WorkerRole, path: Path, *, engine: Any, model_ref: str | None = None
    ) -> _Launch:
        seen.append(_Launched(role, path, engine.name, model_ref))
        return _Launch()

    swap = mock.MagicMock()
    swap.device_report.return_value = DeviceReport(DeviceEvidence(DeviceUse.UNKNOWN), None)
    with (
        mock.patch("lilbee.providers.fleet.planning.build_single_role_launch", _plan),
        mock.patch("lilbee.providers.fleet.swap_manager.SwapManager", lambda *_a: swap),
        mock.patch(
            "lilbee.providers.fleet.client.LlamaServerClient",
            lambda *_a, **_k: engine_client,
        ),
    ):
        yield seen


def _check(*args: str) -> Any:
    return runner.invoke(app, ["--json", "self-check", *args])


def _payload(result: Any) -> dict[str, Any]:
    return json.loads(result.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize("reply", ["Paris", "London"], ids=["passing", "failing"])
def test_stdout_under_json_is_one_object_and_progress_goes_to_stderr(
    launched: list[_Launched], engine_client: mock.MagicMock, reply: str
) -> None:
    install_fake_model("acme/chat-GGUF", "chat.gguf", "chat")
    engine_client.chat_result.return_value = SimpleNamespace(text=reply)

    result = _check("--skip-embedding")

    assert json.loads(result.stdout)["ok"] is (reply == "Paris")
    assert "Loading chat model " in result.stderr


def test_every_progress_line_goes_to_stderr_under_json(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    monkeypatch.setattr(cfg, "json_mode", True)
    install_fake_model("acme/chat-GGUF", "chat.gguf", "chat")
    setup._installed_model(ModelTask.CHAT, "ollama/llama3.2:1b")
    absent = (ModelTask.CHAT, "acme/absent-GGUF/absent.gguf", None)
    setup._choose_models({WorkerRole.CHAT: absent})
    folder = SimpleNamespace(
        task=ModelTask.EMBEDDING, format=ModelFormat.OPENVINO, ref="acme/folder"
    )
    monkeypatch.setattr(ModelRegistry, "list_installed", lambda _self: [folder])
    setup._installed_model(ModelTask.EMBEDDING, "")
    replies = iter([urllib.error.URLError("offline"), io.BytesIO(b"gguf")])

    def _urlopen(*_a: Any, **_k: Any) -> io.BytesIO:
        reply = next(replies)
        if isinstance(reply, urllib.error.URLError):  # the first try fails
            raise reply
        return reply

    monkeypatch.setattr(urllib.request, "urlopen", _urlopen)
    monkeypatch.setattr("tempfile.mkdtemp", lambda *_a, **_k: str(tmp_path))
    setup._download_self_check_model("acme/tiny-GGUF", "tiny.gguf")

    out, err = capsys.readouterr()
    assert out == ""
    for line in (
        "covers local models only",
        "Checking the installed model ",
        "Skipping the chat model: ",
        "Skipping acme/folder: ",
        "Downloading ",
        "download attempt 1 failed: ",
    ):
        assert line in err


def _of(seen: list[_Launched], role: WorkerRole) -> list[_Launched]:
    return [launch for launch in seen if launch.role is role]


def test_the_configured_openvino_model_runs_on_its_engine(
    launched: list[_Launched], repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    chat_ref = install_fake_model("acme/chat-GGUF", "chat.gguf", "chat")
    install_fake_model("acme/embed-GGUF", "embed.gguf", "embedding")
    _install(repo, ModelFormat.OPENVINO)
    monkeypatch.setattr(cfg, "chat_model", chat_ref)
    monkeypatch.setattr(cfg, "embedding_model", _OPENVINO_REF)

    result = _check()

    assert result.exit_code == 0, result.output
    folder = ModelRegistry(repo).resolve(_OPENVINO_REF)
    assert _of(launched, WorkerRole.EMBED) == [
        _Launched(WorkerRole.EMBED, folder, EngineName.OVMS, _OPENVINO_REF)
    ], result.output
    assert [(c.engine, c.ref) for c in _of(launched, WorkerRole.CHAT)] == [
        (EngineName.LLAMA, chat_ref)
    ]
    assert "skipped" not in _payload(result)


def test_a_gguf_path_never_runs_on_the_engine_of_an_openvino_model(
    launched: list[_Launched], repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install(repo, ModelFormat.OPENVINO)
    monkeypatch.setattr(cfg, "embedding_model", _OPENVINO_REF)
    model = tmp_path / "given.gguf"
    model.write_bytes(b"GGUF")

    result = _check("--chat-model-path", str(model), "--embed-model-path", str(model))

    assert result.exit_code == 0, result.output
    assert _of(launched, WorkerRole.EMBED) == [
        _Launched(WorkerRole.EMBED, model, EngineName.LLAMA, None)
    ]


def _installed_engines(
    monkeypatch: pytest.MonkeyPatch, engines: dict[EngineName, frozenset[ModelFormat]]
) -> None:
    monkeypatch.setattr("lilbee.app.engine_choice.installed_engines", lambda: engines)
    monkeypatch.setattr(choice, "installed_engines", lambda: engines)


_GGUF = frozenset({ModelFormat.GGUF})
_LLAMA_ONLY = {EngineName.LLAMA: _GGUF}
_WITH_TEI = {**_LLAMA_ONLY, EngineName.TEI: frozenset({ModelFormat.SAFETENSORS})}
_WITH_MISTRAL = {
    **_LLAMA_ONLY,
    EngineName.MISTRAL: frozenset({ModelFormat.GGUF, ModelFormat.SAFETENSORS}),
}
_TWO_GGUF_ENGINES = {EngineName.LLAMA: _GGUF, EngineName.IK_LLAMA: _GGUF}
_WITH_OPENVINO = {EngineName.LLAMA: _GGUF, EngineName.OPENVINO: _GGUF}


_INSTALL_OVMS = "lilbee engine install ovms"
_COMMAND = re.compile(r"lilbee engine (?:install [\w.]+\w|use \w+ \S+ [\w.]+\w)")


def _use(role: str, ref: str, engine: str) -> str:
    return f"lilbee engine use {role} {ref} {engine}"


def _skip_reason(
    monkeypatch: pytest.MonkeyPatch,
    repo: Path,
    role: WorkerRole,
    ref: str,
    fmt: ModelFormat,
    engines: dict[EngineName, frozenset[ModelFormat]],
    choices: dict[str, str],
) -> str:
    """Run the check with *ref* configured for *role*; return why the role was skipped."""
    other = WorkerRole.CHAT if role is WorkerRole.EMBED else WorkerRole.EMBED
    task = "chat" if other is WorkerRole.CHAT else "embedding"
    install_fake_model("acme/other-GGUF", "other.gguf", task)
    _install(repo, fmt)
    _installed_engines(monkeypatch, engines)
    monkeypatch.setattr(cfg, "engine_choices", json.dumps(choices))
    field_name = "chat_model" if role is WorkerRole.CHAT else "embedding_model"
    monkeypatch.setattr(cfg, field_name, ref)

    result = _check()

    assert result.exit_code == 1, result.output
    assert f"Skipping the {role.value} model:" in result.output
    payload = _payload(result)
    assert payload["ok"] is False
    assert set(payload["skipped"]) == {role.value}
    assert payload["skipped"][role.value] in payload["error"]
    return payload["skipped"][role.value]


@pytest.mark.parametrize(
    ("role", "ref", "fmt", "engines", "choices", "commands"),
    [
        pytest.param(
            WorkerRole.EMBED,
            _OPENVINO_REF,
            ModelFormat.OPENVINO,
            _LLAMA_ONLY,
            {_OPENVINO_REF: "ovms"},
            [_INSTALL_OVMS],
            id="embed-engine-missing",
        ),
        pytest.param(
            WorkerRole.EMBED,
            _OPENVINO_REF,
            ModelFormat.OPENVINO,
            _LLAMA_ONLY,
            {},
            [_INSTALL_OVMS],
            id="embed-engine-missing-none-chosen",
        ),
        pytest.param(
            WorkerRole.EMBED,
            _OPENVINO_REF,
            ModelFormat.OPENVINO,
            _ENGINES,
            {_OPENVINO_REF: EngineName.LLAMA},
            [_use("embed", _OPENVINO_REF, "ovms")],
            id="embed-engine-chosen-cannot-load-it",
        ),
        pytest.param(
            WorkerRole.EMBED,
            _OPENVINO_REF,
            ModelFormat.OPENVINO,
            _LLAMA_ONLY,
            {_OPENVINO_REF: EngineName.LLAMA},
            [_INSTALL_OVMS, _use("embed", _OPENVINO_REF, "ovms")],
            id="embed-engine-missing-another-chosen",
        ),
        pytest.param(
            WorkerRole.CHAT,
            _OPENVINO_REF,
            ModelFormat.OPENVINO,
            _LLAMA_ONLY,
            {},
            [_INSTALL_OVMS],
            id="chat-engine-missing",
        ),
        pytest.param(
            WorkerRole.CHAT,
            _SAFETENSORS_REF,
            ModelFormat.SAFETENSORS,
            _WITH_TEI,
            {},
            ["lilbee engine install mistral.rs"],
            id="chat-engine-serves-another-role",
        ),
        pytest.param(
            WorkerRole.EMBED,
            _SAFETENSORS_REF,
            ModelFormat.SAFETENSORS,
            _LLAMA_ONLY,
            {_SAFETENSORS_REF: EngineName.TEI},
            ["lilbee engine install tei"],
            id="the-stored-engine-of-several",
        ),
    ],
)
def test_a_role_that_no_engine_runs_fails_and_names_the_repair(
    launched: list[_Launched],
    repo: Path,
    monkeypatch: pytest.MonkeyPatch,
    role: WorkerRole,
    ref: str,
    fmt: ModelFormat,
    engines: dict[EngineName, frozenset[ModelFormat]],
    choices: dict[str, str],
    commands: list[str],
) -> None:
    reason = _skip_reason(monkeypatch, repo, role, ref, fmt, engines, choices)

    assert _COMMAND.findall(reason) == commands, reason
    other = WorkerRole.CHAT if role is WorkerRole.EMBED else WorkerRole.EMBED
    assert [launch.role for launch in launched] == [other]


@pytest.mark.parametrize(
    ("system", "model_type", "commands"),
    [
        ("Linux", "bert", ["lilbee engine install tei"]),
        ("Windows", "bert", []),
        ("Linux", "nosuch", []),
    ],
    ids=["a-missing-engine-lists-it", "no-engine-here-lists-it", "no-engine-lists-it"],
)
def test_the_repair_never_selects_an_engine_that_does_not_list_the_model(
    launched: list[_Launched],
    repo: Path,
    monkeypatch: pytest.MonkeyPatch,
    system: str,
    model_type: str,
    commands: list[str],
) -> None:
    host = collect(system=system, machine="x86_64", cpu_info={"flags": ["avx2"]}, nvidia=None)
    monkeypatch.setattr("lilbee.catalog.runnable.session_host", lambda: host)
    classes = (f"{model_type.capitalize()}Model",)
    stated = DeclaredArch(ModelFormat.SAFETENSORS, model_type=model_type, classes=classes)
    monkeypatch.setattr("lilbee.app.engine_choice._installed_arch", lambda *_a: stated)

    reason = _skip_reason(
        monkeypatch,
        repo,
        WorkerRole.EMBED,
        _SAFETENSORS_REF,
        ModelFormat.SAFETENSORS,
        _WITH_MISTRAL,
        {},
    )

    assert _COMMAND.findall(reason) == commands, reason


def test_the_repair_names_no_engine_that_lists_the_model_for_another_role_only(
    launched: list[_Launched], repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    host = collect(system="Linux", machine="x86_64", cpu_info={"flags": ["avx2"]}, nvidia=None)
    monkeypatch.setattr("lilbee.catalog.runnable.session_host", lambda: host)
    # mistral.rs lists this class for chat and not for embed.
    stated = DeclaredArch(ModelFormat.SAFETENSORS, model_type="phi3", classes=("Phi3ForCausalLM",))
    monkeypatch.setattr(
        "lilbee.app.engine_choice._installed_arch",
        lambda _config, ref: stated if ref == _SAFETENSORS_REF else None,
    )

    reason = _skip_reason(
        monkeypatch,
        repo,
        WorkerRole.EMBED,
        _SAFETENSORS_REF,
        ModelFormat.SAFETENSORS,
        _WITH_MISTRAL,
        {},
    )

    assert _COMMAND.findall(reason) == [], reason


@pytest.mark.parametrize("choices", [{}, {_OPENVINO_REF: "ovms"}], ids=["none", "stored"])
def test_an_engine_that_cannot_be_installed_gets_no_command(
    launched: list[_Launched],
    repo: Path,
    monkeypatch: pytest.MonkeyPatch,
    choices: dict[str, str],
) -> None:
    refusal = "No pack of ovms is published yet, so there is nothing to install."
    monkeypatch.setattr(choice, "install_advice", lambda *_a: refusal)

    reason = _skip_reason(
        monkeypatch,
        repo,
        WorkerRole.EMBED,
        _OPENVINO_REF,
        ModelFormat.OPENVINO,
        _LLAMA_ONLY,
        choices,
    )

    assert reason.count(refusal) == 1, reason
    assert not _COMMAND.findall(reason), reason


def test_a_refused_configured_engine_keeps_its_reason_and_names_no_other(
    launched: list[_Launched], repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    refusal = "No pack of tei is published yet, so there is nothing to install."

    def _advice(adapter: Any, _host: object) -> str:
        if adapter.name == EngineName.TEI:
            return refusal
        return f"Run lilbee engine install {adapter.name}."

    monkeypatch.setattr(choice, "install_offered", lambda name, _host: name != EngineName.TEI)
    monkeypatch.setattr(choice, "install_advice", _advice)

    reason = _skip_reason(
        monkeypatch,
        repo,
        WorkerRole.EMBED,
        _SAFETENSORS_REF,
        ModelFormat.SAFETENSORS,
        _LLAMA_ONLY,
        {_SAFETENSORS_REF: EngineName.TEI},
    )

    assert reason.count(refusal) == 1, reason
    assert not _COMMAND.findall(reason), reason


def test_an_installed_model_that_stands_in_keeps_its_stored_engine(
    launched: list[_Launched], repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ref = install_fake_model("acme/chat-GGUF", "chat.gguf", "chat")
    _installed_engines(monkeypatch, _TWO_GGUF_ENGINES)
    monkeypatch.setattr(cfg, "engine_choices", json.dumps({ref: EngineName.IK_LLAMA}))

    result = _check("--skip-embedding")

    assert result.exit_code == 0, result.output
    assert [(c.engine, c.ref) for c in launched] == [(EngineName.IK_LLAMA, ref)]


def test_a_broken_installed_model_does_not_end_the_search(
    launched: list[_Launched], repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    broken = install_fake_model("acme/a-broken-GGUF", "a.gguf", "chat")
    whole = install_fake_model("acme/b-whole-GGUF", "b.gguf", "chat")
    registry = ModelRegistry(repo)
    assert [m.ref for m in registry.list_installed()] == [broken, whole]
    resolve = ModelRegistry.resolve

    def _resolve(self: ModelRegistry, ref: str) -> Path:
        if ref == broken:
            raise ValueError("the manifest names no file")
        return resolve(self, ref)

    monkeypatch.setattr(ModelRegistry, "resolve", _resolve)

    result = _check("--skip-embedding")

    assert result.exit_code == 0, result.output
    assert [c.ref for c in launched] == [whole]


def test_the_plain_report_of_a_skipped_role_never_says_passed(
    launched: list[_Launched], repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    install_fake_model("acme/embed-GGUF", "embed.gguf", "embedding")
    _install(repo, ModelFormat.MLX)
    monkeypatch.setattr(cfg, "chat_model", _MLX_REF)

    result = runner.invoke(app, ["self-check"])

    assert result.exit_code == 1, result.output
    assert "Skipping the chat model:" in result.output
    assert "SELF-CHECK FAILED" in result.output
    assert "SELF-CHECK PASSED" not in result.output


def test_a_left_out_embedding_is_not_a_skipped_role(
    launched: list[_Launched], repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    install_fake_model("acme/chat-GGUF", "chat.gguf", "chat")
    _install(repo, ModelFormat.OPENVINO)
    _installed_engines(monkeypatch, _LLAMA_ONLY)
    monkeypatch.setattr(cfg, "embedding_model", _OPENVINO_REF)

    result = _check("--skip-embedding")

    assert result.exit_code == 0, result.output
    assert "skipped" not in _payload(result)


@pytest.mark.parametrize("ref", [_GONE_REF, "/no/such/folder/gone.gguf"], ids=["ref", "path"])
def test_a_configured_model_whose_file_is_absent_fails_and_is_named(
    launched: list[_Launched], monkeypatch: pytest.MonkeyPatch, ref: str
) -> None:
    install_fake_model("acme/chat-GGUF", "chat.gguf", "chat")
    monkeypatch.setattr(cfg, "chat_model", ref)

    result = _check("--skip-embedding")

    assert result.exit_code == 1, result.output
    assert launched == []
    assert ref in _payload(result)["skipped"]["chat"]


def test_a_configured_model_file_outside_the_registry_is_checked(
    launched: list[_Launched], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = tmp_path / "loose.gguf"
    model.write_bytes(b"GGUF")
    monkeypatch.setattr(cfg, "chat_model", str(model))

    result = _check("--skip-embedding")

    assert result.exit_code == 0, result.output
    assert [launch.path for launch in launched] == [model]


@pytest.mark.parametrize("ref", ["ollama/llama3.2:1b", "openai/gpt-4o-mini"])
def test_a_remote_model_is_named_as_outside_the_check(
    launched: list[_Launched], monkeypatch: pytest.MonkeyPatch, ref: str
) -> None:
    other = install_fake_model("acme/chat-GGUF", "chat.gguf", "chat")
    monkeypatch.setattr(cfg, "chat_model", ref)

    result = _check("--skip-embedding")

    assert result.exit_code == 0, result.output
    said = " ".join(result.output.split())
    assert "covers local models only" in said
    assert ref in said
    assert f"Checking the installed model {other} instead." in said
    assert "not installed" not in said
    assert [launch.ref for launch in launched] == [other]


def test_an_engine_choice_that_raises_ends_through_the_failure_output(
    launched: list[_Launched],
) -> None:
    with mock.patch(
        "lilbee.app.engine_choice.engine_for_role", side_effect=RuntimeError("broken store")
    ):
        result = _check("--skip-embedding")

    assert result.exit_code == 1, result.output
    assert isinstance(result.exception, SystemExit)
    assert "broken store" in _payload(result)["error"]


@pytest.mark.parametrize(
    "case", ["chat-on-ovms", "given-path", "role-at-the-rule", "embed-only-engine"]
)
def test_each_role_runs_on_the_engine_the_user_meant(
    launched: list[_Launched],
    repo: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
) -> None:
    chat_ref = install_fake_model("acme/chat-GGUF", "chat.gguf", "chat")
    embed_ref = install_fake_model("acme/embed-GGUF", "embed.gguf", "embedding")
    monkeypatch.setattr(cfg, "chat_model", chat_ref)
    monkeypatch.setattr(cfg, "embedding_model", embed_ref)
    args: tuple[str, ...] = ()
    if case == "chat-on-ovms":
        _install(repo, ModelFormat.OPENVINO)
        monkeypatch.setattr(cfg, "chat_model", _OPENVINO_REF)
        want = [(EngineName.OVMS, _OPENVINO_REF), (EngineName.LLAMA, embed_ref)]
    elif case == "given-path":
        _installed_engines(monkeypatch, _TWO_GGUF_ENGINES)
        monkeypatch.setattr(cfg, "engine_choices", json.dumps({chat_ref: EngineName.IK_LLAMA}))
        model = tmp_path / "given.gguf"
        model.write_bytes(b"GGUF")
        args = ("--chat-model-path", str(model))
        want = [(EngineName.IK_LLAMA, None), (EngineName.LLAMA, embed_ref)]
    elif case == "embed-only-engine":
        _install(repo, ModelFormat.SAFETENSORS)
        _installed_engines(monkeypatch, _WITH_TEI)
        monkeypatch.setattr(cfg, "engine_choices", json.dumps({_SAFETENSORS_REF: EngineName.TEI}))
        monkeypatch.setattr(cfg, "embedding_model", _SAFETENSORS_REF)
        want = [(EngineName.LLAMA, chat_ref), (EngineName.TEI, _SAFETENSORS_REF)]
    else:
        _installed_engines(monkeypatch, _WITH_OPENVINO)
        monkeypatch.setattr(cfg, "preferred_engine", EngineName.OPENVINO)
        want = [(EngineName.OPENVINO, chat_ref), (EngineName.LLAMA, embed_ref)]

    result = _check(*args)

    assert result.exit_code == 0, result.output
    assert [(launch.engine, launch.ref) for launch in launched] == want


def test_with_no_installed_model_the_pinned_one_is_downloaded(
    launched: list[_Launched], tmp_path: Path
) -> None:
    fetched = tmp_path / "dl" / "pinned.gguf"
    fetched.parent.mkdir()
    fetched.write_bytes(b"GGUF")

    with mock.patch(
        "lilbee.cli.commands.setup._download_self_check_model", return_value=fetched
    ) as download:
        result = _check("--skip-embedding")

    assert result.exit_code == 0, result.output
    download.assert_called_once()
    assert launched == [_Launched(WorkerRole.CHAT, fetched, EngineName.LLAMA, None)]

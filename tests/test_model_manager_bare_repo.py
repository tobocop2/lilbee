"""A pull judges and reports the file it installs, whatever the ref names."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from unittest import mock
from unittest.mock import MagicMock

import pytest
from litestar.exceptions import HTTPException
from typer.testing import CliRunner

from conftest import make_hf_client, make_mock_services
from lilbee.app.models import RoleAdoption
from lilbee.app.services import set_services
from lilbee.catalog import compat
from lilbee.catalog.compat import UnsupportedArchError
from lilbee.catalog.header_probe import GgufHeader
from lilbee.catalog.models import CatalogModel
from lilbee.catalog.types import ModelSource
from lilbee.cli.app import app as root_app
from lilbee.core.config import cfg
from lilbee.mcp_server import model_pull
from lilbee.modelhub.model_manager import ModelManager
from lilbee.server import handlers

REPO = "acme/foo-GGUF"


@pytest.fixture
def downloads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The file name each download was asked for; the download itself is stubbed."""
    set_services(mock.MagicMock())
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    asked: list[str] = []

    def _fake(entry: CatalogModel, _engine: object, **_kw: object) -> Path:
        asked.append(entry.gguf_filename)
        return models_dir / "x.gguf"

    monkeypatch.setattr("lilbee.catalog.download_model", _fake)
    return asked


def _manager(tmp_path: Path) -> ModelManager:
    return ModelManager(tmp_path / "models", cfg, hf_client=make_hf_client(cfg))


def _repo_holds(monkeypatch: pytest.MonkeyPatch, headers: dict[str, GgufHeader]) -> None:
    """The repo lists *headers* and each file's header reads as given."""
    monkeypatch.setattr("lilbee.catalog.download._repo_sibling_files", lambda _repo: list(headers))

    def _probe(url: str) -> GgufHeader:
        return next(h for name, h in headers.items() if url.endswith(f"/{name}"))

    monkeypatch.setattr(compat, "probe_header", _probe)


def _model(arch: str) -> GgufHeader:
    return GgufHeader(architecture=arch, file_type="model")


def test_pull_refuses_a_bare_repo_whose_only_file_has_an_unsupported_arch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, downloads: list[str]
) -> None:
    _repo_holds(monkeypatch, {"w-Q4_K_M.gguf": _model("lumina2")})
    with pytest.raises(UnsupportedArchError) as excinfo:
        _manager(tmp_path).pull(REPO, ModelSource.NATIVE)
    assert excinfo.value.architecture == "lumina2"
    assert excinfo.value.ref == REPO
    assert downloads == []


def test_pull_refuses_a_bare_repo_when_every_quant_has_an_unsupported_arch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, downloads: list[str]
) -> None:
    _repo_holds(monkeypatch, {"w-Q8_0.gguf": _model("whisper"), "w-Q4_K_M.gguf": _model("whisper")})
    with pytest.raises(UnsupportedArchError, match="whisper"):
        _manager(tmp_path).pull(REPO, ModelSource.NATIVE)
    assert downloads == []


def test_enforce_arch_compat_names_the_arch_of_the_file_a_bare_repo_resolves_to(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, downloads: list[str]
) -> None:
    _repo_holds(monkeypatch, {"w-Q4_K_M.gguf": _model("sdxl_vae")})
    with pytest.raises(UnsupportedArchError) as excinfo:
        _manager(tmp_path).enforce_arch_compat(REPO)
    assert excinfo.value.architecture == "sdxl_vae"


def test_pull_takes_the_supported_file_of_a_bare_repo_beside_an_unsupported_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, downloads: list[str]
) -> None:
    _repo_holds(monkeypatch, {"w-Q8_0.gguf": _model("whisper"), "w-Q4_K_M.gguf": _model("llama")})
    _manager(tmp_path).pull(REPO, ModelSource.NATIVE)
    assert downloads == ["w-Q4_K_M.gguf"]


def test_pull_ignores_an_unsupported_adapter_beside_a_supported_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, downloads: list[str]
) -> None:
    _repo_holds(
        monkeypatch,
        {
            "w-Q4_K_M.gguf": _model("llama"),
            "adapter-F16.gguf": GgufHeader(architecture="whisper", file_type="adapter"),
        },
    )
    _manager(tmp_path).pull(REPO, ModelSource.NATIVE)
    assert downloads == ["w-Q4_K_M.gguf"]


def test_allow_unsupported_downloads_a_bare_repo_of_an_unsupported_arch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, downloads: list[str]
) -> None:
    _repo_holds(monkeypatch, {"w-Q4_K_M.gguf": _model("lumina2")})
    _manager(tmp_path).pull(REPO, ModelSource.NATIVE, allow_unsupported=True)
    assert downloads == ["w-Q4_K_M.gguf"]


def test_a_bare_repo_that_cannot_be_listed_is_left_to_the_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, downloads: list[str]
) -> None:
    def _unlistable(_repo: str) -> list[str]:
        raise RuntimeError(f"Cannot query files for {REPO}")

    monkeypatch.setattr("lilbee.catalog.download._repo_sibling_files", _unlistable)
    _manager(tmp_path).pull(REPO, ModelSource.NATIVE)
    assert downloads == ["*.gguf"]


def test_a_bare_repo_that_cannot_be_listed_reads_no_header(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    probed: list[str] = []

    def _unlistable(_repo: str) -> list[str]:
        raise RuntimeError(f"Cannot query files for {REPO}")

    monkeypatch.setattr("lilbee.catalog.download._repo_sibling_files", _unlistable)
    monkeypatch.setattr(compat, "probe_header", lambda url: probed.append(url) or GgufHeader())
    hf_client = make_hf_client(cfg)
    judged: list[str] = []
    cache_lookup = hf_client.get_cached_arch
    monkeypatch.setattr(
        hf_client, "get_cached_arch", lambda ref: judged.append(ref) or cache_lookup(ref)
    )
    ModelManager(tmp_path / "models", cfg, hf_client=hf_client).enforce_arch_compat(REPO)
    assert probed == []
    assert judged == [REPO]


def test_an_engine_that_reads_every_arch_leaves_a_bare_repo_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, downloads: list[str]
) -> None:
    _repo_holds(monkeypatch, {"w-Q4_K_M.gguf": _model("lumina2")})
    reads_all = mock.MagicMock()
    reads_all.formats = frozenset({"gguf"})
    reads_all.arch_set.return_value = None
    reads_all.assert_loadable = mock.MagicMock()
    manager = _manager(tmp_path)
    monkeypatch.setattr(manager, "require_engine", lambda _ref: reads_all)
    manager.pull(REPO, ModelSource.NATIVE)
    assert downloads == ["w-Q4_K_M.gguf"]


def test_the_arch_guard_on_a_bare_ref_never_asks_the_engine_to_load_a_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _repo_holds(monkeypatch, {"w-Q4_K_M.gguf": _model("llama"), "w-Q8_0.gguf": _model("llama")})
    engine = mock.MagicMock()
    engine.formats = frozenset({"gguf"})
    engine.arch_set.return_value = None
    engine.assert_loadable = mock.MagicMock()
    manager = _manager(tmp_path)
    monkeypatch.setattr(manager, "require_engine", lambda _ref: engine)
    manager.enforce_arch_compat(REPO)
    assert engine.assert_loadable.call_count == 0


def test_the_arch_guard_reads_no_header_for_a_safetensors_ref(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    probed: list[str] = []
    monkeypatch.setattr(compat, "probe_header", lambda url: probed.append(url) or GgufHeader())
    _manager(tmp_path).enforce_arch_compat(f"{REPO}#safetensors")
    assert probed == []


def test_a_bare_ref_that_is_not_a_pullable_repo_is_left_to_the_pull(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    probed: list[str] = []
    monkeypatch.setattr(compat, "probe_header", lambda url: probed.append(url) or GgufHeader())
    monkeypatch.setattr("lilbee.catalog.resolve_pull_target", lambda _ref, *, hf_client: None)
    _manager(tmp_path).enforce_arch_compat(REPO)
    assert probed == []


@pytest.fixture
def refused_bare_repo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, downloads: list[str]
) -> None:
    """Services hold a real manager over a bare repo whose only file has an unsupported arch."""
    _repo_holds(monkeypatch, {"w-Q4_K_M.gguf": _model("lumina2")})
    manager = _manager(tmp_path)
    services = mock.MagicMock(model_manager=manager)
    set_services(services)


async def test_the_http_409_names_the_ref_the_caller_typed(refused_bare_repo: None) -> None:
    with pytest.raises(HTTPException) as excinfo:
        await handlers.enforce_pull_arch_compat(REPO, source="native")
    assert excinfo.value.status_code == 409
    assert excinfo.value.extra["arch"] == "lumina2"
    assert excinfo.value.extra["ref"] == REPO


def test_the_cli_json_error_names_the_ref_the_caller_typed(
    refused_bare_repo: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cfg, "json_mode", False)
    result = CliRunner().invoke(root_app, ["--json", "model", "pull", REPO])
    assert result.exit_code == 1
    payload = json.loads(result.stdout)
    assert payload["error"] == "unsupported_arch"
    assert payload["ref"] == REPO


async def test_the_mcp_error_names_the_ref_the_caller_typed(refused_bare_repo: None) -> None:
    result = await model_pull(model=REPO)
    assert result["ok"] is False
    assert result["error"]["arch"] == "lumina2"
    assert result["error"]["ref"] == REPO


@pytest.mark.parametrize(
    ("named", "header"),
    [
        ("mtp-head-Q8_0.gguf", GgufHeader(architecture="gemma4_mtp", file_type="model")),
        ("mmproj-w-f16.gguf", GgufHeader(architecture="clip", file_type="mmproj")),
    ],
)
def test_pull_of_a_helper_file_says_which_file_it_fetches_instead(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    downloads: list[str],
    named: str,
    header: GgufHeader,
) -> None:
    _repo_holds(monkeypatch, {named: header, "w-Q4_K_M.gguf": _model("llama")})
    notices: list[str] = []

    _manager(tmp_path).pull(
        f"{REPO}/{named}", ModelSource.NATIVE, on_notice=notices.append, allow_unsupported=True
    )

    assert downloads == ["w-Q4_K_M.gguf"]
    assert notices == [_swap_notice(named)]


def _swap_notice(named: str) -> str:
    return f"{named} is not a full model. lilbee pulls w-Q4_K_M.gguf from {REPO} instead."


@pytest.fixture
def helper_pull(monkeypatch: pytest.MonkeyPatch, downloads: list[str]) -> Iterator[str]:
    """A repo with a model and a projector; yields the ref of the projector."""
    header = GgufHeader(architecture="clip", file_type="mmproj")
    files = {"mmproj-w-f16.gguf": header, "w-Q4_K_M.gguf": _model("llama")}
    _repo_holds(monkeypatch, files)
    set_services(make_mock_services(model_manager=_manager(cfg.models_dir.parent)))
    projector = MagicMock(return_value=None)
    monkeypatch.setattr("lilbee.app.models.ensure_vision_projector", projector)
    monkeypatch.setattr("lilbee.server.handlers.models.ensure_vision_projector", projector)
    adopted: list[str] = []

    def _adopt(ref: str) -> RoleAdoption:
        adopted.append(ref)
        return RoleAdoption(role_set="chat_model")

    monkeypatch.setattr("lilbee.app.models.adopt_pulled_model", _adopt)
    yield f"{REPO}/mmproj-w-f16.gguf"
    assert [c.args[0] for c in projector.call_args_list] == [_FULL]
    assert adopted in ([], [_FULL])
    set_services(None)


_FULL = f"{REPO}/w-Q4_K_M.gguf"


def test_the_cli_reports_the_model_a_helper_pull_installed(helper_pull: str) -> None:
    result = CliRunner().invoke(root_app, ["--json", "model", "pull", helper_pull])

    done = json.loads(result.stdout.strip().splitlines()[-1])
    assert (done["model"], done["role_set"]) == (_FULL, "chat_model")
    assert done["warning"] == _swap_notice("mmproj-w-f16.gguf")


def test_the_command_line_names_the_model_a_helper_pull_installed(helper_pull: str) -> None:
    result = CliRunner().invoke(root_app, ["model", "pull", helper_pull])

    assert result.exit_code == 0, result.output
    assert f"Pulled {_FULL}." in " ".join(result.output.split())


async def test_mcp_reports_the_model_a_helper_pull_installed(helper_pull: str) -> None:
    result = await model_pull(model=helper_pull)

    assert (result["model"], result["role_set"]) == (_FULL, "chat_model")


async def test_http_sets_the_role_of_the_model_a_helper_pull_installed(helper_pull: str) -> None:
    events = [chunk async for chunk in handlers.models_pull(helper_pull, source="native")]

    done = json.loads(events[-1].split("data: ", 1)[1])
    assert done["role_set"] == "chat_model"
    assert done["warning"] == _swap_notice("mmproj-w-f16.gguf")


@pytest.mark.parametrize("ref", [REPO, f"{REPO}/w-Q4_K_M.gguf"])
def test_pull_of_a_full_model_or_a_bare_repo_says_nothing_about_the_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, downloads: list[str], ref: str
) -> None:
    _repo_holds(monkeypatch, {"w-Q4_K_M.gguf": _model("llama")})
    notices: list[str] = []

    _manager(tmp_path).pull(ref, ModelSource.NATIVE, on_notice=notices.append)

    assert downloads == ["w-Q4_K_M.gguf"]
    assert notices == []

"""CLI: --allow-unsupported overrides the gate; refusal exits non-zero."""

from __future__ import annotations

import json
from unittest.mock import patch

from typer.testing import CliRunner

from lilbee.catalog.compat import UnsupportedArchError
from lilbee.cli.model import model_app
from lilbee.modelhub.model_manager import ReadOnlySourceError


def test_pull_exits_nonzero_on_unsupported() -> None:
    runner = CliRunner()
    with patch(
        "lilbee.cli.model.pull_model_data",
        side_effect=UnsupportedArchError("acme/foo-GGUF", "kimi_k2", frozenset()),
    ):
        result = runner.invoke(model_app, ["pull", "acme/foo-GGUF"])
    assert result.exit_code == 1
    assert "No engine on this computer supports the architecture 'kimi_k2'." in (
        result.stdout.replace("\n", " ")
    )
    assert "--allow-unsupported" in result.stdout


def test_pull_with_override_proceeds() -> None:
    runner = CliRunner()
    seen: dict[str, object] = {}

    def _capture(ref, src, *, on_update, on_retry, allow_unsupported, report_no_engine):
        seen["ref"] = ref
        seen["allow_unsupported"] = allow_unsupported
        from lilbee.app.models import PullResult, PullStatus

        return PullResult(model=ref, source="native", status=PullStatus.OK)

    with patch("lilbee.cli.model.pull_model_data", side_effect=_capture):
        result = runner.invoke(model_app, ["pull", "acme/foo-GGUF", "--allow-unsupported"])
    assert result.exit_code == 0
    assert seen["allow_unsupported"] is True


def test_pull_json_mode_emits_structured_error_on_unsupported() -> None:
    """`--json` is a top-level lilbee flag; invoke the root CLI to enable it."""
    from lilbee.cli.app import app as root_app
    from lilbee.core.config import cfg

    runner = CliRunner()
    original_json_mode = cfg.json_mode
    try:
        with patch(
            "lilbee.cli.model.pull_model_data",
            side_effect=UnsupportedArchError("acme/foo-GGUF", "kimi_k2", frozenset()),
        ):
            result = runner.invoke(root_app, ["--json", "model", "pull", "acme/foo-GGUF"])
        assert result.exit_code == 1
        out = result.stdout.replace(" ", "")
        assert '"error":"unsupported_arch"' in out
        assert '"arch":"kimi_k2"' in out
    finally:
        cfg.json_mode = original_json_mode


def test_pull_of_a_safetensors_repo_names_the_working_command(monkeypatch) -> None:
    """A bare pull of a repo with no GGUF exits 1 and prints the ref that pulls its folder."""
    from types import SimpleNamespace

    from huggingface_hub import HfApi
    from huggingface_hub.hf_api import RepoSibling

    from lilbee.catalog import build_adhoc_entry, resolve_filename
    from lilbee.providers.fleet.engines import LLAMA

    names = ["config.json", "model.safetensors", "tokenizer.json"]
    monkeypatch.setattr(
        HfApi,
        "model_info",
        lambda self, repo_id, **_kw: SimpleNamespace(
            siblings=[RepoSibling(rfilename=name) for name in names], tags=["safetensors"]
        ),
    )

    def _pull(ref, src, *, on_update, on_retry, allow_unsupported, report_no_engine):
        resolve_filename(build_adhoc_entry(ref), LLAMA)

    with patch("lilbee.cli.model.pull_model_data", side_effect=_pull):
        result = CliRunner().invoke(model_app, ["pull", "Qwen/Qwen3-Embedding-0.6B"])
    assert result.exit_code == 1
    assert "lilbee model pull Qwen/Qwen3-Embedding-0.6B#safetensors" in result.stdout.replace(
        "\n", ""
    )


_OLLAMA_REFUSAL = (
    "lilbee runs Ollama models but doesn't download them. "
    "Add the model in Ollama, then pick it here."
)


def test_pull_from_a_read_only_source_prints_the_refusal_and_exits_1() -> None:
    with patch(
        "lilbee.cli.model.pull_model_data", side_effect=ReadOnlySourceError(_OLLAMA_REFUSAL)
    ):
        result = CliRunner().invoke(model_app, ["pull", "acme/foo-GGUF", "--source", "ollama"])
    assert isinstance(result.exception, SystemExit)
    assert result.exit_code == 1
    assert "doesn't download them" in result.stdout.replace("\n", " ")
    assert "Traceback" not in result.stdout


def test_pull_from_a_read_only_source_in_json_mode_emits_the_error() -> None:
    from lilbee.cli.app import app as root_app
    from lilbee.core.config import cfg

    original_json_mode = cfg.json_mode
    try:
        with patch(
            "lilbee.cli.model.pull_model_data", side_effect=ReadOnlySourceError(_OLLAMA_REFUSAL)
        ):
            result = CliRunner().invoke(
                root_app, ["--json", "model", "pull", "acme/foo-GGUF", "--source", "ollama"]
            )
        assert isinstance(result.exception, SystemExit)
        assert result.exit_code == 1
        assert json.loads(result.stdout) == {"error": _OLLAMA_REFUSAL}
    finally:
        cfg.json_mode = original_json_mode


def test_pull_leaves_an_unrelated_value_error_uncaught() -> None:
    with patch("lilbee.cli.model.pull_model_data", side_effect=ValueError("bad ref")):
        result = CliRunner().invoke(model_app, ["pull", "acme/foo-GGUF"])
    assert isinstance(result.exception, ValueError)
    assert str(result.exception) == "bad ref"

"""App creation, console, and global callback."""

import logging
import os
import sys
from pathlib import Path
from typing import Any

import typer
from pydantic import ValidationError
from typer.core import TyperCommand

from lilbee.app.services import (
    follow_config_one_off,
    install_engine_lifecycle_hooks,
    report_library_upgrade,
)
from lilbee.app.version import get_version
from lilbee.cli.helpers import is_interactive_terminal, is_stderr_terminal
from lilbee.cli.helpers import json_output as json_out
from lilbee.cli.log_redaction import (
    install_redacting_excepthook,
    install_redacting_record_factory,
)
from lilbee.cli.upgrade_line import UpgradeLine
from lilbee.core.config import RefusedVariableError, cfg, refuse_environment
from lilbee.core.config.model import export_download_environment
from lilbee.core.settings import overlay_persisted_settings
from lilbee.providers.fleet.redact import redact_output
from lilbee.runtime.console import PlainConsole
from lilbee.runtime.lock import LibraryRefusedError
from lilbee.runtime.onefile_cache import cleanup_stale_onefile_caches

app = typer.Typer(help="lilbee: Local RAG knowledge base", invoke_without_command=True)
# Long-running servers make no release request and print no notice.
_SERVER_COMMANDS = frozenset({"acp", "mcp", "serve"})
console = PlainConsole()

_MODEL_FLAG = "--model"
_TEMPERATURE_FLAG = "--temperature"
_TOP_P_FLAG = "--top-p"
_TOP_K_SAMPLING_FLAG = "--top-k-sampling"
_REPEAT_PENALTY_FLAG = "--repeat-penalty"
MAX_TOKENS_FLAG = "--max-tokens"
_NUM_CTX_FLAG = "--num-ctx"
_SEED_FLAG = "--seed"

data_dir_option = typer.Option(
    None,
    "--data-dir",
    "-d",
    help="Override data directory (default: platform-specific, see 'lilbee status')",
)

model_option = typer.Option(
    None,
    _MODEL_FLAG,
    "-m",
    help="Override chat model (default: $LILBEE_CHAT_MODEL or the configured chat model)",
)

json_option = typer.Option(
    False,
    "--json",
    "-j",
    help="Emit structured JSON output (for agent/script consumption).",
)

global_option = typer.Option(
    False,
    "--global",
    "-g",
    help="Use the global database, ignoring any local .lilbee/ directory.",
)

_log_level_option = typer.Option(
    None,
    "--log-level",
    help="Set log level (DEBUG, INFO, WARNING, ERROR). Overrides LILBEE_LOG_LEVEL.",
)

temperature_option = typer.Option(None, _TEMPERATURE_FLAG, "-t", help="Sampling temperature.")
top_p_option = typer.Option(None, _TOP_P_FLAG, help="Top-p (nucleus) sampling threshold.")
top_k_sampling_option = typer.Option(None, _TOP_K_SAMPLING_FLAG, help="Top-k sampling count.")
repeat_penalty_option = typer.Option(None, _REPEAT_PENALTY_FLAG, help="Repeat penalty factor.")
num_ctx_option = typer.Option(None, _NUM_CTX_FLAG, help="Context window size (tokens).")
seed_option = typer.Option(None, _SEED_FLAG, help="Random seed for reproducibility.")


def _apply_data_root(root: Path) -> None:
    """Point cfg paths at *root*, export ``LILBEE_DATA``, overlay config.toml.

    Exporting the env var keeps spawn-context worker subprocesses on the
    same data root after their fresh ``import lilbee``. The root is
    canonicalized so a symlinked or relative ``--data-dir`` keys the same lock
    as another process on the same directory.
    """
    from lilbee.core.system import canonical_data_root

    root = canonical_data_root(root)
    cfg.data_root = root
    # An explicit LILBEE_DOCUMENTS_DIR wins over the root-derived default,
    # matching the env precedence a bare ``import lilbee`` applies.
    documents_env = os.environ.get("LILBEE_DOCUMENTS_DIR", "")
    cfg.documents_dir = Path(documents_env) if documents_env.strip() else root / "documents"
    cfg.data_dir = root / "data"
    cfg.lancedb_dir = root / "data" / "lancedb"
    os.environ["LILBEE_DATA"] = str(root)
    overlay_persisted_settings(root)
    export_download_environment()


def _resolve_data_root(data_dir: Path | None, use_global: bool) -> None:
    """Resolve the data-root precedence: --data-dir | --global | LILBEE_DATA | default."""
    if use_global:
        from lilbee.core.system import default_data_dir

        _apply_data_root(default_data_dir())
        return
    if data_dir is not None:
        from lilbee.core.system import LOCAL_ROOT_DIRNAME

        # A project folder holding .lilbee/ names that knowledge base, as it does from the cwd.
        local = data_dir / LOCAL_ROOT_DIRNAME
        _apply_data_root(local if local.is_dir() else data_dir)
        return
    data_env = os.environ.get("LILBEE_DATA", "")
    if data_env:
        _apply_data_root(Path(data_env))


class _OverrideState:
    """The one-off CLI overrides given this invocation, wherever the flag sat
    (typer binds --model both before and after the subcommand)."""

    def __init__(self) -> None:
        self.values: dict[str, Any] = {}


_override_state = _OverrideState()


class _ReleaseNotice:
    """Whether this invocation ends with the release notice."""

    def __init__(self) -> None:
        self.wanted = False


_release_notice = _ReleaseNotice()


def _show_release_line(*_result: object, **_params: object) -> None:
    """After a command that succeeds, name a newer release on a terminal's stderr."""
    if not _release_notice.wanted or cfg.json_mode or not is_stderr_terminal():
        return
    # circular: app.release_check -> lilbee.cli (messages) -> cli.app
    from lilbee.app.release_check import pending_release_line

    line = pending_release_line()
    if line is not None:
        typer.echo(line, err=True)


def clear_overrides() -> None:
    """Forget the one-off CLI overrides; each invocation starts with none."""
    _override_state.values.clear()


def chat_model_overridden() -> bool:
    """Whether --model was passed anywhere on this invocation's command line."""
    return "chat_model" in _override_state.values


def refuse_bad_option(attr: str, flag: str, value: Any) -> None:
    """Raise ``typer.BadParameter`` naming *flag* unless the config field *attr* accepts *value*."""
    try:
        setattr(cfg.model_copy(), attr, value)
    except ValidationError as exc:
        raise typer.BadParameter(f"{flag}: {exc.errors()[0]['msg']}") from None


def apply_overrides(
    data_dir: Path | None = None,
    model: str | None = None,
    use_global: bool = False,
    temperature: float | None = None,
    top_p: float | None = None,
    top_k_sampling: int | None = None,
    repeat_penalty: float | None = None,
    num_ctx: int | None = None,
    seed: int | None = None,
) -> None:
    """Apply CLI overrides to config before any work begins.
    Precedence (highest first):
    --data-dir / LILBEE_DATA  >  .lilbee/ (local walk-up)  >  global platform default
    """
    if data_dir is not None and use_global:
        raise typer.BadParameter("Cannot use --global with --data-dir")

    _resolve_data_root(data_dir, use_global)

    # attr -> (flag, value)
    overrides: dict[str, tuple[str, Any]] = {
        "chat_model": (_MODEL_FLAG, model),
        "temperature": (_TEMPERATURE_FLAG, temperature),
        "top_p": (_TOP_P_FLAG, top_p),
        "top_k_sampling": (_TOP_K_SAMPLING_FLAG, top_k_sampling),
        "repeat_penalty": (_REPEAT_PENALTY_FLAG, repeat_penalty),
        "num_ctx": (_NUM_CTX_FLAG, num_ctx),
        "seed": (_SEED_FLAG, seed),
    }
    given = {attr: value for attr, (_, value) in overrides.items() if value is not None}
    if model is not None:
        # heavy: the engine rule pulls the fleet adapters; only a --model pick needs it.
        from lilbee.app.engine_choice import pick_refusal

        unchosen = pick_refusal("chat_model", model, cfg)
        if unchosen is not None:
            raise typer.BadParameter(f"{_MODEL_FLAG}: {unchosen}")
    for attr, value in given.items():
        refuse_bad_option(attr, overrides[attr][0], value)
    _override_state.values.update(given)
    # Re-applied every call: a later call's data-root overlay resets the fields.
    for attr, value in _override_state.values.items():
        setattr(cfg, attr, value)
    # The flags win over a later write of the same key to config.toml.
    follow_config_one_off(frozenset(_override_state.values))


def _refuse_environment(json_output: bool) -> None:
    """Exit with one error line when the environment sets a variable lilbee does not run with."""
    try:
        refuse_environment()
    except RefusedVariableError as exc:
        if json_output:
            json_out({"error": str(exc)})
        else:
            typer.echo(f"Error: {redact_output(str(exc))}", err=True)
        raise SystemExit(1) from None


class RefusingCommand(TyperCommand):
    """A command that refuses the environment when it runs, after its --help is parsed.

    A library that refuses a change ends it with the error, as JSON or text, and exit 1.
    """

    def invoke(self, *args: Any, **kwargs: Any) -> Any:
        _refuse_environment(cfg.json_mode)
        try:
            return super().invoke(*args, **kwargs)
        except LibraryRefusedError as exc:
            # circular: cli.commands._shared -> cli.app via console
            from lilbee.cli.commands._shared import fail

            fail(str(exc))


def refuse_environment_in(typer_app: typer.Typer) -> None:
    """Make every command registered on *typer_app*, nested groups included, a refusing one."""
    for command in typer_app.registered_commands:
        command.cls = RefusingCommand
    for group in typer_app.registered_groups:
        if group.typer_instance is not None:
            refuse_environment_in(group.typer_instance)


@app.callback(result_callback=_show_release_line)
def _default(
    ctx: typer.Context,
    data_dir: Path | None = data_dir_option,
    model: str | None = model_option,
    json_output: bool = json_option,
    use_global: bool = global_option,
    log_level: str | None = _log_level_option,
    show_version: bool = typer.Option(
        False,
        "--version",
        "-V",
        help="Show version and exit.",
        is_eager=True,
    ),
) -> None:
    """Start interactive chat when no command is given."""
    clear_overrides()
    if show_version:
        typer.echo(f"lilbee {get_version()}")
        raise SystemExit(0)

    env_level = os.environ.get("LILBEE_LOG_LEVEL", "")
    level_str = (log_level or env_level or "WARNING").upper()
    from lilbee.cli.log_routing import set_explicit_verbosity

    set_explicit_verbosity(bool(log_level or env_level))
    _log_levels = {
        "DEBUG": logging.DEBUG,
        "INFO": logging.INFO,
        "WARNING": logging.WARNING,
        "ERROR": logging.ERROR,
    }
    level = _log_levels.get(level_str, logging.WARNING)
    install_redacting_record_factory()
    install_redacting_excepthook()
    logging.basicConfig(
        level=level, format="%(levelname)s %(name)s: %(message)s", stream=sys.stderr
    )
    # basicConfig is a no-op when handlers already exist, so always set level explicitly
    logging.getLogger().setLevel(level)

    cleanup_stale_onefile_caches()

    # Swallow lancedb's shutdown-time thread noise: opt-in side effect, not
    # imposed on library consumers of lilbee.
    from lilbee.data.store import install_lancedb_thread_error_suppressor

    install_lancedb_thread_error_suppressor()

    # A terminal close or `kill` otherwise leaves the engine fleet running and its
    # VRAM pinned, because the default disposition skips the atexit teardown.
    install_engine_lifecycle_hooks()
    # On stderr, so stdout stays the command's output.
    report_library_upgrade(UpgradeLine(PlainConsole(stderr=True)))

    cfg.json_mode = json_output
    _release_notice.wanted = ctx.invoked_subcommand not in _SERVER_COMMANDS
    # Typer binds options placed before the subcommand name to this callback;
    # apply them here for every invocation. Subcommands re-call apply_overrides
    # with their own (post-subcommand) flags, and re-applying None is a no-op,
    # so ``--data-dir`` / ``--model`` / ``--global`` work in either position.
    apply_overrides(data_dir=data_dir, model=model, use_global=use_global)
    from lilbee.providers.fleet.engine_store import prune_engines, sweep_engines

    sweep_engines(cfg.models_dir)
    prune_engines(cfg.models_dir)
    # Backend-level logging toggles are applied lazily by SdkLLMProvider
    # on first use, so nothing else is needed here.
    if ctx.invoked_subcommand is None:
        _refuse_environment(json_output)
        if cfg.json_mode:
            json_out({"error": "Interactive chat requires a terminal, not --json"})
            raise SystemExit(1)
        if not is_interactive_terminal():
            typer.echo("Error: Interactive chat requires a terminal.", err=True)
            raise SystemExit(1)
        from lilbee.cli.tui import run_tui

        run_tui()

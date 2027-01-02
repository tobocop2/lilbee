"""Launcher protocol and the orchestrator that runs any launcher."""

from __future__ import annotations

import subprocess
from typing import Protocol

import typer

from lilbee.app.agent_configs.window import AGENT_CHAT_CTX_FLOOR, agent_chat_ctx_target
from lilbee.app.models import installed_chat_model_refs, with_configured_chat
from lilbee.cli.launchers.server import (
    LOOPBACK,
    ensure_server_running,
    served_chat_ctx,
    stop_spawned_server,
    wait_for_chat_warm,
)
from lilbee.core.config import cfg

# The env var each launcher sets to the server's key for agents; the written config
# references it (opencode `{env:...}`, hermes `${...}`) so no literal lands on disk.
LILBEE_TOKEN_ENV_VAR = "LILBEE_TOKEN"  # noqa: S105 (env var name, not a secret)

# Config key the spawned `lilbee serve` reads for its working chat window; a
# LILBEE_ env var overrides config.toml, so the launcher raises it per launch.
_CHAT_CTX_TARGET_ENV_VAR = "LILBEE_CHAT_N_CTX_TARGET"


class Launcher(Protocol):
    """A third-party AI client that lilbee knows how to launch."""

    name: str
    """CLI subcommand name; ``lilbee launch <name>`` runs this launcher."""

    install_hint: str
    """User-facing message shown when ``find_binary`` returns None."""

    def find_binary(self) -> str | None:
        """Return the absolute path to the client binary, or None if not installed."""
        ...

    def prepare(
        self, *, token: str, port: int, model_refs: list[str]
    ) -> tuple[list[str], dict[str, str]]:
        """Return ``(extra_args, env)`` for the client invocation.

        Side effects (skill installs, picker-state writes, config-file
        materialization) happen here. The orchestrator does not introspect
        them; whatever the launcher decides is the launcher's business.
        """
        ...


def _warn_on_model_pin_gaps(model_refs: list[str]) -> None:
    """Warn when the launched client cannot open on a lilbee-served chat model."""
    if not model_refs:
        # The client provider is written with no models, so it cannot use lilbee.
        # Some clients (e.g. opencode) then silently fall back to their own default
        # provider, so make the cause loud instead of leaving an empty picker.
        typer.secho(
            "Warning: no chat models are installed, so the launched client will have "
            "no lilbee models to select. Pull one first, e.g. "
            "'lilbee model pull Qwen/Qwen3-8B-GGUF'.",
            err=True,
            fg=typer.colors.YELLOW,
        )
    elif cfg.chat_model and str(cfg.chat_model) not in model_refs:
        # The startup pin would point at a model the provider does not serve,
        # so the client opens on its own default provider instead of lilbee.
        typer.secho(
            f"Warning: configured chat model '{cfg.chat_model}' is not installed; "
            "the launched client will not open on a lilbee model. Pull it first "
            "or set chat_model to an installed ref.",
            err=True,
            fg=typer.colors.YELLOW,
        )


def _warn_on_reused_small_window(port: int) -> None:
    """Say when a reused server's window is below the agent floor, with the remedy.

    The env override only reaches a freshly spawned ``lilbee serve``; a server
    that was already running keeps the window it booted with, and this launch
    cannot resize it. A cold chat engine reports no window yet, so nothing can
    be checked then and the probe stays silent.
    """
    ctx = served_chat_ctx(port)
    if ctx is None or ctx >= AGENT_CHAT_CTX_FLOOR:
        return
    typer.secho(
        f"Warning: reusing the running lilbee server, which serves a {ctx:,}-token "
        f"context window; an agent's first turn needs about {AGENT_CHAT_CTX_FLOOR:,}. "
        "The window is fixed when the server starts. Stop that server, run "
        "'lilbee engine stop', then re-run this command to start one sized for agents.",
        err=True,
        fg=typer.colors.YELLOW,
    )


def _bypass_proxy_for_loopback(env: dict[str, str]) -> dict[str, str]:
    """*env* with the loopback address the client calls added to its no-proxy lists."""
    lower, upper = env.get("no_proxy", ""), env.get("NO_PROXY", "")
    # A client reads one of the two, so each keeps its own list.
    return {
        **env,
        "no_proxy": _with_loopback(lower or upper),
        "NO_PROXY": _with_loopback(upper or lower),
    }


def _with_loopback(no_proxy: str) -> str:
    """The *no_proxy* list, naming the loopback address unless it already covers it."""
    entries = [entry for entry in no_proxy.split(",") if entry]
    # "*" bypasses every host only as the whole list.
    if no_proxy == "*" or LOOPBACK in entries:
        return no_proxy
    return ",".join([*entries, LOOPBACK])


def run_launcher(launcher: Launcher) -> None:
    """Find the client, ensure a lilbee server is up, prepare, exec, clean up."""
    binary = launcher.find_binary()
    if binary is None:
        typer.secho(launcher.install_hint, err=True, fg=typer.colors.RED)
        raise typer.Exit(1)
    # The launcher only reads the registry and talks to the spawned `lilbee serve`
    # over HTTP; it runs no inference itself. Skip the eager warm so get_services()
    # here doesn't start a second llama-swap that races the server's for the model
    # port (the loser gets connection-refused). The spawned serve warms its own.
    cfg.worker_pool_eager_start = False
    # Size the served window for the agent before the server spawns: in-process so
    # the warm wait and window warning agree, and via the child's env (LILBEE_
    # overrides config.toml) so the spawned serve actually grows it.
    agent_target = agent_chat_ctx_target(cfg.chat_n_ctx_target)
    cfg.chat_n_ctx_target = agent_target
    (token, port), spawned = ensure_server_running(
        env_overrides={_CHAT_CTX_TARGET_ENV_VAR: str(agent_target)}
    )
    if spawned is None:
        _warn_on_reused_small_window(port)
    # Everything after the spawn runs under the finally so a raise from prepare()
    # (e.g. the user declining opencode setup) or the warm wait can't leak the
    # spawned `lilbee serve` process.
    try:
        native_refs = installed_chat_model_refs()
        model_refs = with_configured_chat(native_refs, cfg.chat_model)
        _warn_on_model_pin_gaps(model_refs)
        # Wait out the cold model load before handing off, so the client opens onto a
        # warm engine instead of an apparently-dead stream. Only meaningful when a
        # native chat model is installed to warm; a remote-configured model has no
        # local load to wait for.
        if native_refs:
            wait_for_chat_warm(port)
        extra_args, env = launcher.prepare(token=token, port=port, model_refs=model_refs)
        env = _bypass_proxy_for_loopback(env)
        # The client paints its own UI only after its runtime boots, a few silent
        # seconds; announce the handoff so the warm bar isn't followed by a dead
        # screen with no explanation.
        typer.secho(f"Launching {launcher.name}...", fg=typer.colors.GREEN)
        # binary resolved via the launcher's find_binary on PATH; no shell.
        result = subprocess.run([binary, *extra_args], env=env, check=False)  # noqa: S603
    finally:
        if spawned is not None:
            stop_spawned_server(spawned)
    raise typer.Exit(result.returncode)

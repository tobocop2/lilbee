"""Engine lifecycle commands: manage the shared engine without opening the TUI."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Annotated, TypeVar

import typer
from rich.progress import BarColumn, TextColumn

from lilbee.app import engine_service
from lilbee.catalog.models import DownloadProgress
from lilbee.cli.app import console, json_out
from lilbee.cli.helpers import is_interactive_terminal, print_error_text
from lilbee.core.config import cfg
from lilbee.providers.fleet.engines.base import EngineName
from lilbee.providers.fleet.engines.llama_build import ServerBuild
from lilbee.providers.fleet.engines.proof import (
    EXPERIMENTAL_NOTE,
    experimental_clause,
    experimental_devices,
)
from lilbee.providers.fleet.swap_manager import stop_engine
from lilbee.providers.roles import WorkerRole
from lilbee.runtime.console import PlainConsole, live_progress
from lilbee.runtime.engine_lock import build_lock, machine_engine_dir, private_engine_dir
from lilbee.runtime.progress import SseErrorCode
from lilbee.runtime.progress.columns import literal_text_column

engine_app = typer.Typer(
    name="engine",
    help="Manage the local inference engine.",
    no_args_is_help=True,
)

_Result = TypeVar("_Result")
_STOPPED = "Stopped the engine and freed its memory."
_NOTHING_RUNNING = "No engine is running."


@engine_app.command("stop")
def stop() -> None:
    """Stop the shared engine now, whoever started it."""
    stopped: list[str] = []
    # Machine slot, this root's overflow dir, and the pre-upgrade legacy location
    # (base builds recorded state directly under data_dir): a stale legacy engine
    # must still be stoppable after an upgrade relocated the engine dirs.
    dirs = dict.fromkeys((machine_engine_dir(), private_engine_dir(cfg.data_root), cfg.data_dir))
    for engine_dir in dirs:
        # Serialize against a concurrent builder, whose spawn + state write + health
        # wait all run under this lock; an unlocked stop landing mid-build would kill
        # the just-spawned engine and unlink its fresh record. best_effort so a wedged
        # builder cannot make the off switch hang.
        with build_lock(engine_dir, best_effort=True):
            stopped.extend(stop_engine(engine_dir))
    if cfg.json_mode:
        json_out({"command": "engine stop", "stopped": sorted(set(stopped))})
        return
    console.print(_STOPPED if stopped else _NOTHING_RUNNING)


def _print_engines_folder() -> None:
    """Name the engines folder and the variable that moves it."""
    folder = engine_service.engines_folder()
    console.print(engine_service.FOLDER_LINE.format(folder=folder), soft_wrap=True)


def _print_server_build(build: ServerBuild | None) -> None:
    """Say that the engine that runs is older than the pinned build."""
    if build is not None and build.message:
        console.print(build.message, soft_wrap=True, markup=False, highlight=False)


@engine_app.command("list")
def list_builds() -> None:
    """List the engine builds installed beside the models."""
    view = engine_service.engine_list()
    builds, absent = view.builds, view.not_installed
    if cfg.json_mode:
        json_out({"command": "engine list", **view.payload()})
        return
    if not builds:
        console.print(engine_service.NO_BUILDS)
    stale = {build.engine: build for build in reversed(builds) if build.engine in absent}
    for build in builds:
        if build.engine not in absent:
            console.print(build.label, soft_wrap=True)
    for name in absent:
        clause = experimental_clause(experimental_devices(name))
        if name in stale:
            old = stale[name]
            console.print(
                f"{name} not installed: the installed build {old.version} ({old.backend}) "
                f"{engine_service.DIFFERS_FROM_PIN_TEXT}{clause}",
                soft_wrap=True,
            )
        else:
            console.print(f"{name} not installed{clause}", soft_wrap=True)
    for error in view.damaged:
        console.print(str(error), soft_wrap=True)
    _print_server_build(view.server_build)
    if view.experimental():
        console.print(EXPERIMENTAL_NOTE, soft_wrap=True)
    if view.notice:
        console.print(view.notice, soft_wrap=True)
    _print_engines_folder()


@engine_app.command("install")
def install(
    name: str = typer.Argument(
        EngineName.LLAMA.value, help="Engine name, as 'lilbee engine roles' shows it."
    ),
    wheel: Annotated[
        Path | None,
        typer.Option("--wheel", help="Install from this wheel file instead of the packs folder."),
    ] = None,
) -> None:
    """Install an engine build from its wheel or from a pack in the packs folder."""
    if wheel is not None and not wheel.is_file():
        raise _refuse(
            "engine install",
            engine_service.EngineRefusedError(f"{wheel} is not a file. Name a wheel file."),
        )
    err = PlainConsole(stderr=True)
    try:
        with live_progress(
            literal_text_column("Downloading {task.description}"),
            BarColumn(),
            TextColumn("{task.percentage:>3.0f}%"),
            literal_text_column("{task.fields[detail]}"),
            console=err,
            transient=True,
        ) as progress:
            task_id = progress.add_task(name, total=100, detail="")

            def on_update(p: DownloadProgress) -> None:
                progress.update(task_id, completed=p.percent, detail=p.detail)

            built = engine_service.install(
                name, wheel, on_update=on_update, on_retry=lambda text: err.print(text)
            )
    except engine_service.EngineRefusedError as exc:
        raise _refuse("engine install", exc) from exc
    if cfg.json_mode:
        json_out(
            {
                "command": "engine install",
                "installed": built.plain_label,
                "note": built.note,
                "not_run_on": list(built.not_run_on),
                "engines_folder": str(engine_service.engines_folder()),
            }
        )
        return
    console.print(f"Installed engine {built.label}.", soft_wrap=True)
    _print_engines_folder()
    if built.note:
        console.print(built.note)


_YES_OPTION = typer.Option(
    False, "--yes", help="Confirm a change that can make the index vectors unusable."
)


@engine_app.command("update")
def update(
    name: str | None = typer.Argument(
        None, help="Engine name, as 'lilbee engine list' shows it. Omit to update every engine."
    ),
    yes: bool = _YES_OPTION,
) -> None:
    """Update installed engine builds to the newest pack that fits this lilbee."""
    err = PlainConsole(stderr=True)
    try:
        changed = _confirming(
            lambda confirmed: engine_service.update(
                name, on_retry=lambda text: err.print(text), confirmed=confirmed
            ),
            yes,
        )
    except engine_service.EngineRefusedError as exc:
        raise _refuse("engine update", exc) from exc
    if cfg.json_mode:
        json_out(
            {
                "command": "engine update",
                "updated": [change.label for change in changed],
                "engines_folder": str(engine_service.engines_folder()),
            }
        )
        return
    for change in changed:
        console.print(engine_service.UPDATE_DONE.format(change=change.label), soft_wrap=True)
    if not changed:
        console.print(engine_service.NO_UPDATES)


def _refuse(command: str, exc: Exception) -> typer.Exit:
    """Show a refusal from the engine service on the surface and return the exit."""
    if cfg.json_mode:
        code = (
            {"code": SseErrorCode.ENGINE_INSTALL_REFUSED}
            if isinstance(exc, engine_service.EngineInstallRefusedError)
            else {}
        )
        json_out({"command": command, "error": str(exc), **code})
    else:
        print_error_text(PlainConsole(stderr=True), exc)
    return typer.Exit(1)


def _confirming(action: Callable[[bool], _Result], yes: bool) -> _Result:
    """Run *action*; ask once to confirm, or refuse and name ``--yes`` when none can answer."""
    try:
        return action(yes)
    except engine_service.EmbedConfirmRequiredError as exc:
        if cfg.json_mode or not is_interactive_terminal():
            raise engine_service.EngineRefusedError(
                f"{exc} Run the command again with --yes."
            ) from exc
        if not typer.confirm(f"{exc} Continue?", default=False):
            raise engine_service.EngineRefusedError("The engine is unchanged.") from exc
        return action(True)


@engine_app.command("roles")
def roles() -> None:
    """Show the engine of each role, with the notice when it fell back."""
    views = engine_service.roles()
    if cfg.json_mode:
        json_out(
            {
                "command": "engine roles",
                "roles": [
                    {
                        "role": str(v.role),
                        "model": v.model,
                        "format": v.format,
                        "engine": v.engine,
                        "notice": v.notice,
                    }
                    for v in views
                ],
            }
        )
        return
    for view in views:
        console.print(f"{view.role}: {view.model} ({view.format}) on {view.engine or 'no engine'}")
    for notice in dict.fromkeys(view.notice for view in views if view.notice):
        console.print(notice)


@engine_app.command("use")
def use(
    role: Annotated[WorkerRole, typer.Argument(help="Role: chat, embed, rerank or vision.")],
    model: str = typer.Argument(help="The model of that role."),
    engine: str = typer.Argument(help="Engine name, or 'auto' to remove the choice."),
    yes: bool = _YES_OPTION,
) -> None:
    """Choose the engine that runs the model of one role."""
    try:
        chosen = _confirming(
            lambda confirmed: engine_service.use_for_role(role, model, engine, confirmed=confirmed),
            yes,
        )
    except engine_service.WRITE_FAILURES as exc:
        raise _refuse("engine use", exc) from exc
    if cfg.json_mode:
        json_out({"command": "engine use", "role": str(role), "model": model, "engine": chosen})
        return
    console.print(f"{role} model {model} uses engine {chosen}.")


@engine_app.command("prefer")
def prefer(
    name: str = typer.Argument(help="Engine name, or 'auto' for the default for each model."),
    yes: bool = _YES_OPTION,
) -> None:
    """Set the engine to use for every model that has no choice of its own."""
    try:
        chosen = _confirming(lambda confirmed: engine_service.prefer(name, confirmed), yes)
    except engine_service.WRITE_FAILURES as exc:
        raise _refuse("engine prefer", exc) from exc
    if cfg.json_mode:
        json_out({"command": "engine prefer", "engine": chosen})
        return
    console.print(f"The preferred engine is {chosen}.")


@engine_app.command("remove")
def remove(
    engine: str = typer.Argument(help="Engine name, as 'lilbee engine list' shows it."),
    version: str = typer.Argument(help="Build version."),
    backend: str = typer.Argument(help="Build backend."),
    yes: bool = _YES_OPTION,
) -> None:
    """Remove one installed engine build."""
    try:
        label = _confirming(
            lambda confirmed: engine_service.remove_build(
                engine, version, backend, confirmed=confirmed
            ),
            yes,
        )
    except engine_service.EngineRefusedError as exc:
        raise _refuse("engine remove", exc) from exc
    if cfg.json_mode:
        json_out({"command": "engine remove", "removed": label})
        return
    console.print(engine_service.REMOVE_DONE.format(build=label))

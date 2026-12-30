"""RAM detection, model selection, interactive picker, and auto-install for chat models."""

import logging
import os
import shutil
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from rich.progress import BarColumn, DownloadColumn, SpinnerColumn, TextColumn
from rich.table import Table
from rich.text import Text

from lilbee.catalog.refs import model_format
from lilbee.catalog.runnable import session_host
from lilbee.catalog.types import ModelTask
from lilbee.core.client_text import full_text
from lilbee.core.config.model import cfg
from lilbee.core.remedy import Step, remedy
from lilbee.modelhub.registry import ModelRegistry
from lilbee.providers.added_servers import (
    added_server_ref,
    server_refusal,
    unadded_server_hint,
)
from lilbee.providers.fleet.engines.choice import (
    choose_engine,
    installed_engines,
    loadable_refs,
    outdated_engines,
)
from lilbee.providers.roles import WorkerRole
from lilbee.runtime.console import PlainConsole, live_progress, styled
from lilbee.runtime.progress.columns import literal_text_column

if TYPE_CHECKING:
    from lilbee.catalog.hf_client import HfClient

log = logging.getLogger(__name__)

FEATURED_STAR = "★"

# Extra headroom required beyond model size (GB)
_DISK_HEADROOM_GB = 2

MODELS_BROWSE_URL = "https://huggingface.co/models?library=gguf&sort=trending"


@dataclass(frozen=True)
class ModelInfo:
    """A curated chat model with metadata for the picker UI."""

    ref: str  # canonical HF ref (e.g. "Qwen/Qwen3-0.6B-GGUF")
    display_name: str  # UI label (e.g. "Qwen3 0.6B")
    size_gb: float
    min_ram_gb: float
    description: str


def _catalog_from_picks(picks: tuple) -> tuple[ModelInfo, ...]:
    """Build a ModelInfo tuple from ``lilbee.catalog``'s CatalogModel entries."""
    return tuple(
        ModelInfo(m.ref, m.display_name, m.size_gb, m.min_ram_gb, m.description) for m in picks
    )


def _get_model_catalog(*, hf_client: "HfClient") -> tuple[ModelInfo, ...]:
    """Chat picks as ModelInfo. Not cached here: picks are already memoized for
    the process, and a second cache would survive ``reset_picks()``."""
    from lilbee.catalog import picks_for

    return _catalog_from_picks(picks_for(ModelTask.CHAT, hf_client=hf_client))


def get_system_ram_gb() -> float:
    """Return total system RAM in GB. Falls back to 8.0 if detection fails."""
    try:
        if sys.platform == "win32":
            import ctypes

            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(stat)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))  # type: ignore[attr-defined]
            return stat.ullTotalPhys / (1024**3)
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        return (pages * page_size) / (1024**3)
    except (OSError, AttributeError, ValueError):
        log.debug("RAM detection failed, falling back to 8.0 GB")
        return 8.0


def get_free_disk_gb(path: Path) -> float:
    """Return free disk space in GB for the filesystem containing *path*."""
    check_path = path if path.exists() else path.parent
    while not check_path.exists():
        check_path = check_path.parent
    usage = shutil.disk_usage(check_path)
    return usage.free / (1024**3)


def pick_default_model(ram_gb: float, *, hf_client: "HfClient") -> ModelInfo:
    """Choose the largest catalog model that fits in *ram_gb*.

    Raises ``RuntimeError`` when the catalog is empty, which happens when
    HuggingFace cannot be reached: callers surface that far better than the
    ``IndexError`` an empty catalog would otherwise produce.
    """
    catalog = _get_model_catalog(hf_client=hf_client)
    if not catalog:
        raise RuntimeError(
            "Could not reach HuggingFace to choose a chat model. Check your connection, or "
            + remedy(Step.CHOOSE_MODEL, "pull one explicitly with 'lilbee model pull <ref>'")
            + "."
        )
    eligible = [m for m in catalog if m.min_ram_gb <= ram_gb]
    if not eligible:
        # Nothing fits: the smallest entry is the only honest offer.
        return min(catalog, key=lambda m: m.size_gb)
    return max(eligible, key=lambda m: m.size_gb)


def display_model_picker(
    ram_gb: float,
    free_disk_gb: float,
    *,
    hf_client: "HfClient",
    console: PlainConsole | None = None,
) -> ModelInfo:
    """Show a Rich table of catalog models and return the recommended model."""
    console = console or PlainConsole(stderr=True)
    recommended = pick_default_model(ram_gb, hf_client=hf_client)

    table = Table(title="Available Models", show_lines=False)
    table.add_column("#", justify="right", style="bold")
    table.add_column("Model", style="cyan")
    table.add_column("Size", justify="right")
    table.add_column("Description")

    for idx, model in enumerate(_get_model_catalog(hf_client=hf_client), 1):
        is_recommended = model == recommended
        disk_too_small = free_disk_gb < model.size_gb + _DISK_HEADROOM_GB
        emphasis = "bold" if is_recommended else ""
        label = f"{model.display_name} ★" if is_recommended else model.display_name
        table.add_row(
            Text.assemble((str(idx), emphasis)),
            Text.assemble((label, emphasis)),
            Text.assemble((f"{model.size_gb:.1f} GB", "red" if disk_too_small else "")),
            Text.assemble((model.description, emphasis)),
        )

    console.print()
    console.print(styled(("No chat model found.", "bold"), " Pick one to download:\n"))
    console.print(table)
    console.print(f"\n  System: {ram_gb:.0f} GB RAM, {free_disk_gb:.1f} GB free disk")
    console.print(f"  {FEATURED_STAR} = recommended for your system")
    console.print(f"  Browse more models at {MODELS_BROWSE_URL}\n")

    return recommended


_CHAT_SERVER_REFUSAL = "Chat model '{model}' cannot answer: {reason}."
NO_CHAT_MODEL_GUIDANCE = "No chat model is installed. " + remedy(
    Step.INSTALL_FIRST_MODEL,
    "Run 'lilbee model pull <model>' to install one, "
    "or run 'lilbee' in a terminal to pick from the model catalog.",
)


def prompt_model_choice(ram_gb: float, *, hf_client: "HfClient") -> ModelInfo:
    """Prompt the user to pick a model by number. Returns the chosen ModelInfo.

    Raises ``RuntimeError`` when input ends or is interrupted: no one chose.
    The prompt goes to stderr with the catalog table, so stdout keeps only output.
    """
    free_disk_gb = get_free_disk_gb(cfg.data_dir)
    recommended = display_model_picker(ram_gb, free_disk_gb, hf_client=hf_client)
    catalog = _get_model_catalog(hf_client=hf_client)
    default_idx = list(catalog).index(recommended) + 1

    while True:
        sys.stderr.write(f"Choice [{default_idx}]: ")
        sys.stderr.flush()
        try:
            raw = input().strip()
        except (EOFError, KeyboardInterrupt):
            raise RuntimeError(NO_CHAT_MODEL_GUIDANCE) from None

        if not raw:
            return recommended

        try:
            choice = int(raw)
        except ValueError:
            sys.stderr.write(f"Enter a number 1-{len(catalog)}.\n")
            continue

        if 1 <= choice <= len(catalog):
            return catalog[choice - 1]

        sys.stderr.write(f"Enter a number 1-{len(catalog)}.\n")


def validate_disk_and_pull(
    model_info: ModelInfo,
    free_gb: float,
    *,
    describe: Callable[[str], str],
    console: PlainConsole | None = None,
    report_no_engine: bool = True,
) -> str:
    """Check disk space and pull the model. Returns the pulled ref; persist via the caller.

    *report_no_engine* False leaves the no-engine notice out of the pull, for a caller
    whose settings update reports it.
    """
    required_gb = model_info.size_gb + _DISK_HEADROOM_GB
    if free_gb < required_gb:
        raise RuntimeError(
            f"Not enough disk space to download '{model_info.display_name}': "
            f"need {required_gb:.1f} GB, have {free_gb:.1f} GB free. "
            f"Free up space or choose a smaller model."
        )

    pull_with_progress(
        model_info.ref, describe=describe, console=console, report_no_engine=report_no_engine
    )
    return model_info.ref


def pull_with_progress(
    model: str,
    *,
    describe: Callable[[str], str],
    console: PlainConsole | None = None,
    report_no_engine: bool = True,
) -> None:
    """Pull a model via model_manager with a progress bar, then check its vision projector.

    *describe* turns the ref into the text that names the model in the progress line.
    """
    from lilbee.app.models import ensure_vision_projector, join_warnings
    from lilbee.app.services import get_services
    from lilbee.catalog.download import retry_reporter
    from lilbee.catalog.types import ModelSource

    if console is None:
        console = PlainConsole(stderr=True, file=sys.__stderr__ or sys.stderr)
    manager = get_services().model_manager
    notices: list[str] = []
    with live_progress(
        SpinnerColumn(),
        literal_text_column("{task.description}"),
        BarColumn(),
        DownloadColumn(),
        TextColumn("{task.percentage:>3.0f}%"),
        literal_text_column("{task.fields[detail]}"),
        transient=True,
        console=console,
    ) as progress:
        desc = f"Downloading model {describe(model)}..."
        ptask = progress.add_task(desc, total=None, detail="")

        def _on_bytes(downloaded: int, total: int) -> None:
            if total > 0:
                progress.update(ptask, total=total, completed=downloaded, detail="")

        def _on_retry(text: str) -> None:
            progress.update(ptask, detail=full_text(text))

        manager.pull(
            model,
            ModelSource.NATIVE,
            on_bytes=_on_bytes,
            on_notice=notices.append,
            on_retry=retry_reporter(_on_retry),
            report_no_engine=report_no_engine,
        )
    warning = join_warnings(*notices, ensure_vision_projector(model, warn_unreadable=True))
    if warning is not None:
        console.print(f"Warning: {full_text(warning)}", soft_wrap=True)
    console.print(f"Model '{model}' ready.", soft_wrap=True)


def ensure_chat_model(
    *, hf_client: "HfClient", describe: Callable[[str], str], report_no_engine: bool = True
) -> str | None:
    """If no chat models are installed, prompt for one and pull it. Returns the pulled ref or None.

    *report_no_engine* False leaves the no-engine notice out of the pull, for a caller
    whose settings update reports it.

    Interactive (TTY): show catalog picker with descriptions and sizes.
    Non-interactive (CI/pipes): raise with guidance; models are never
    downloaded without the user choosing one.
    The caller is responsible for persisting the returned ref via the
    settings boundary; this function only handles the pull side.
    """
    # Only an actual chat-task model counts. Treating any non-embedding install as
    # a chat model let a pulled vision/reranker model, or any remote model the
    # local servers report, short-circuit the bootstrap, leaving cfg.chat_model
    # pointing at an unpulled default. list_installed_models() classifies by task.
    if list_installed_models() or _added_server_chats():
        return None

    _refuse_a_model_with_no_engine()
    hint = unadded_server_hint(cfg.chat_model)
    refusal = None
    if hint is not None:
        reason = f"it isn't installed and {hint}"
        refusal = _CHAT_SERVER_REFUSAL.format(model=cfg.chat_model, reason=reason)
    if not sys.stdin.isatty():
        raise RuntimeError(refusal or NO_CHAT_MODEL_GUIDANCE)
    if refusal is not None:
        PlainConsole(stderr=True).print(refusal, soft_wrap=True)

    ram_gb = get_system_ram_gb()
    free_gb = get_free_disk_gb(cfg.data_dir)
    model_info = prompt_model_choice(ram_gb, hf_client=hf_client)
    return validate_disk_and_pull(
        model_info, free_gb, describe=describe, report_no_engine=report_no_engine
    )


def _added_server_chats() -> bool:
    """Whether the chat ref is of an added server that can answer.

    Raises ``RuntimeError`` with the reason when an added server cannot.
    """
    ref = added_server_ref(cfg.chat_model)
    if ref is None:
        return False
    reason = server_refusal(ref, WorkerRole.CHAT)
    if reason is not None:
        raise RuntimeError(_CHAT_SERVER_REFUSAL.format(model=cfg.chat_model, reason=reason))
    return True


def _remote_chat_model_names() -> list[str]:
    """Chat-task names reported by the configured local servers.

    A server that is down, or one whose listing is unreadable, contributes
    nothing: discovery returns an empty list for it.
    """
    # circular: modelhub.model_manager.discovery imports modelhub.models at top
    from lilbee.modelhub.model_manager import classify_all_remote_models

    return [m.name for m in classify_all_remote_models() if m.task == ModelTask.CHAT]


def list_installed_models() -> list[str]:
    """Return installed chat-task model names.

    Sources both the native registry (manifest ``task`` field) and the
    SDK backend catalog (classified by name/family). Non-chat roles
    (embedding, vision, rerank) are excluded so TUI pickers don't offer
    refs that fail pydantic task validation at assignment time.

    Raises ``OSError`` when the registry cannot be read, so an unreadable
    tree never reads as "no chat model is installed". An unusable remote
    server only drops its own names.
    """
    names = loadable_refs(_registry_chat_refs(), WorkerRole.CHAT)
    names.extend(_remote_chat_model_names())
    return sorted(set(names))


def _registry_chat_refs() -> list[str]:
    """Chat-task refs in the native registry, whether or not an engine loads them."""
    return [
        manifest.ref
        for manifest in ModelRegistry(cfg.models_dir).list_installed()
        if manifest.task == ModelTask.CHAT
    ]


def _refuse_a_model_with_no_engine() -> None:
    """Raise the engine notice when a chat model is installed but no engine loads it."""
    refs = _registry_chat_refs()
    if not refs:
        return
    installed = installed_engines()
    choice = choose_engine(
        fmt=model_format(refs[0]),
        host=session_host,
        installed=installed,
        preferred=str(cfg.preferred_engine),
        override=None,
        model=refs[0],
        outdated=outdated_engines(installed),
    )
    if choice.name is None:
        raise RuntimeError(full_text(choice.notice or ""))

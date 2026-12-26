"""Token (server auth), HuggingFace login, self-check, and crawler-setup commands."""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import http.client
import importlib
import json
import math
import re
import shutil
import signal
import ssl
import tempfile
from collections.abc import Callable, Iterator
from pathlib import Path
from types import FrameType
from typing import TYPE_CHECKING, Any, TypeVar

import typer
from huggingface_hub import constants, hf_hub_url
from rich.text import Text

from lilbee.catalog.header_probe import BAD_HUB_ADDRESS, is_web_address
from lilbee.cli import theme
from lilbee.cli.app import (
    MAX_TOKENS_FLAG,
    apply_overrides,
    console,
    data_dir_option,
    global_option,
    refuse_bad_option,
)
from lilbee.cli.helpers import is_interactive_terminal, json_output, print_prefixed
from lilbee.cli.tui import messages as msg
from lilbee.core.config import cfg
from lilbee.crawler import CrawlerBrowserError, bootstrap_chromium, chromium_installed
from lilbee.providers.base import aux_options, is_header_safe
from lilbee.providers.factory import sdk_library
from lilbee.providers.fleet.placement_spec import PlacementError
from lilbee.providers.fleet.redact import redact_output
from lilbee.providers.roles import WorkerRole
from lilbee.runtime.asyncio_loop import run_main
from lilbee.runtime.console import styled
from lilbee.runtime.progress import EventType, SetupProgressEvent

if TYPE_CHECKING:
    from lilbee.core.vectors import Vector
    from lilbee.providers.fleet.client import LlamaServerClient
    from lilbee.providers.fleet.device_use import DeviceReport
    from lilbee.providers.fleet.swap_manager import SwapManager

_LegResultT = TypeVar("_LegResultT")

_SELF_CHECK_CHAT_REPO = "Qwen/Qwen3-0.6B-GGUF"
_SELF_CHECK_CHAT_FILE = "Qwen3-0.6B-Q8_0.gguf"
_SELF_CHECK_EMBED_REPO = "nomic-ai/nomic-embed-text-v1.5-GGUF"
_SELF_CHECK_EMBED_FILE = "nomic-embed-text-v1.5.Q4_K_M.gguf"
_SELF_CHECK_MAX_TOKENS = 64
_HUB_ADDRESS_HAS_LOGIN = (
    "The self-check cannot use an HF_ENDPOINT that holds a user name or a password. "
    "Remove that part, or unset HF_ENDPOINT."
)
_SELF_CHECK_QUESTION = "What is the capital of France? Answer with one word."
_SELF_CHECK_ANSWER = "Paris"
_SELF_CHECK_REPLY_SHOWN = 80


class _UnusableAnswerError(RuntimeError):
    """An engine answered with output that no working model gives."""


def _download_tls_context() -> ssl.SSLContext:
    """Verify against the certifi bundle: a fresh Windows root store lacks the CDN's root."""
    import certifi

    return ssl.create_default_context(cafile=certifi.where())


def _download_self_check_model(repo: str, filename: str) -> Path:
    """Fetch a GGUF from the Hub or its mirror via urllib (stdlib only).

    Avoids the HTTP clients of huggingface_hub and httpx. Inside the Nuitka --onefile
    binary, huggingface_hub's retry path has re-entered a closed httpx client
    after transient DNS failures on macOS runners. urllib is synchronous,
    lives in the stdlib, and has no long-lived client to close.
    """
    import tempfile
    import urllib.request

    url = hf_hub_url(repo, filename)
    # Checked before anything prints: a user name or a password must never reach the output.
    if "@" in constants.ENDPOINT:
        raise RuntimeError(_HUB_ADDRESS_HAS_LOGIN)
    if not is_web_address(url):
        raise RuntimeError(BAD_HUB_ADDRESS)
    context = _download_tls_context()
    dest_dir = Path(tempfile.mkdtemp(prefix="lilbee-self-check-"))
    dest = dest_dir / filename
    console.print(f"Downloading {redact_output(url)}", soft_wrap=True)
    last_exc: BaseException | None = None
    # Any exit other than a successful return drops the temp dir, so a failed
    # download never leaves an empty/partial dir behind.
    try:
        for attempt in range(3):
            try:
                with urllib.request.urlopen(  # noqa: S310  http or https, checked above
                    url, timeout=120, context=context
                ) as response:
                    dest.write_bytes(response.read())
                return dest
            except http.client.InvalidURL:
                # urllib refuses a space or a control character in the address.
                raise RuntimeError(BAD_HUB_ADDRESS) from None
            except (OSError, urllib.error.URLError) as exc:
                last_exc = exc
                failure = redact_output(repr(exc))
                console.print(f"download attempt {attempt + 1} failed: {failure}", soft_wrap=True)
        failure = redact_output(repr(last_exc))
        raise RuntimeError(f"GGUF download failed after 3 attempts: {failure}")
    except BaseException:
        shutil.rmtree(dest_dir, ignore_errors=True)
        raise


def _installed_model_path(want: str, configured: str) -> Path | None:
    """Path of an installed native GGUF whose task is *want*, or ``None``.

    Prefers the configured ref when it is installed and matches the role,
    so the check exercises the model the user actually runs.
    """
    from lilbee.catalog.types import ModelFormat
    from lilbee.modelhub.registry import ModelRegistry

    registry = ModelRegistry(cfg.models_dir)
    manifests = [m for m in registry.list_installed() if m.task == want]
    for skipped in (m for m in manifests if m.format is not ModelFormat.GGUF):
        console.print(f"Skipping {skipped.ref}: the self-check loads GGUF files only.")
    refs = [m.ref for m in manifests if m.format is ModelFormat.GGUF]
    ordered = [configured, *refs] if configured in refs else refs
    for ref in ordered:
        try:
            return registry.resolve(ref)
        except (KeyError, ValueError):
            continue
    return None


_self_check_chat_path_option = typer.Option(
    None,
    "--chat-model-path",
    help="Path to a chat GGUF file. Skips the HuggingFace download.",
)
_self_check_embed_path_option = typer.Option(
    None,
    "--embed-model-path",
    help="Path to an embedding GGUF file. Skips the HuggingFace download.",
)
_self_check_max_tokens_option = typer.Option(
    _SELF_CHECK_MAX_TOKENS, MAX_TOKENS_FLAG, help="Tokens to generate."
)
_self_check_skip_embedding_option = typer.Option(
    False,
    "--skip-embedding",
    help="Skip the embedding-model leg of the self-check.",
)


def _self_check_emit_failure(error: str, **details: Any) -> None:
    if cfg.json_mode:
        json_output({"ok": False, "error": error, **details})
    else:
        print_prefixed(console, "SELF-CHECK FAILED: ", error, style=theme.ERROR)


def _resolved_provider_kwargs() -> dict[str, Any]:
    """Snapshot of the provider-stack knobs self-check exercises.

    Echoed back in the JSON payload + human readout so users can confirm
    which dynamic ctx / FA / KV cache / GPU layers values their install
    chose without grepping debug logs.
    """
    from lilbee.app.engine_choice import EngineBook
    from lilbee.core.config.enums import KvCacheType
    from lilbee.providers.fleet.planning import chat_cache_type_flag

    engine = EngineBook(cfg).adapters().get(WorkerRole.CHAT)
    return {
        "num_ctx": cfg.num_ctx,
        "num_ctx_max": cfg.num_ctx_max,
        "chat_n_ctx_target": cfg.chat_n_ctx_target,
        "flash_attention": cfg.flash_attention,
        "kv_cache_type": (chat_cache_type_flag(engine) if engine is not None else None)
        or KvCacheType.F16.value,
        "n_gpu_layers": cfg.n_gpu_layers,
        "cpu_moe": cfg.cpu_moe,
        "n_cpu_moe": cfg.n_cpu_moe,
        "ngram_speculation": cfg.ngram_speculation,
        "mtp_speculation": cfg.mtp_speculation,
        "gpu_devices": cfg.gpu_devices,
    }


def _self_check_server(
    role: WorkerRole, model_path: Path
) -> tuple[SwapManager, LlamaServerClient, Path]:
    """Start a one-model llama-swap for *model_path* in *role* and return its
    manager plus an OpenAI client.

    Asks the planner for the launch it would build rather than assembling one
    beside it, so the check exercises the slots, context, pinning and flags a
    real request drives. The upstream loads on the first request; the caller
    shuts the manager down.
    """
    from lilbee.app.engine_choice import resolve_engines
    from lilbee.providers.fleet.client import LlamaServerClient
    from lilbee.providers.fleet.groups import SwapGroup
    from lilbee.providers.fleet.planning import build_single_role_launch
    from lilbee.providers.fleet.provider import load_role
    from lilbee.providers.fleet.readback import load_report_env
    from lilbee.providers.fleet.swap_manager import SwapManager

    engine = resolve_engines(cfg).for_role(role).adapter
    launch = build_single_role_launch(role, model_path, engine=engine)
    # The layer count of the load report is the device evidence.
    launch = dataclasses.replace(
        launch, env_overrides={**launch.env_overrides, **load_report_env()}
    )
    work_dir = Path(tempfile.mkdtemp(prefix="lilbee-self-check-"))
    swap = SwapManager(work_dir, SwapGroup(role.value))
    try:
        swap.start([launch], engines={role: engine})
    except BaseException:
        # start() raises on engine-load failure (the case self-check exists to
        # catch); work_dir is never returned, so clean it here rather than orphan it.
        swap.shutdown()
        shutil.rmtree(work_dir, ignore_errors=True)
        raise
    client = LlamaServerClient(
        swap.endpoint(),
        launch.model_id,
        lift_reasoning=role is WorkerRole.CHAT,
        profile=engine.request_profile(role),
        load=functools.partial(load_role, role),
    )
    return swap, client, work_dir


def _self_check_chat(model_path: Path, max_tokens: int) -> tuple[str, DeviceReport]:
    """Ask the test question on a one-off llama-swap, report its device, tear down."""
    from lilbee.providers.engine_params import chat_options_to_kwargs

    swap, client, work_dir = _self_check_server(WorkerRole.CHAT, model_path)
    try:
        result = client.chat_result(
            [{"role": "user", "content": _SELF_CHECK_QUESTION}],
            options=chat_options_to_kwargs(aux_options(max_tokens, temperature=0.0)),
            with_defaults=False,
        )
        return result.text, swap.device_report(WorkerRole.CHAT)
    finally:
        swap.shutdown()
        shutil.rmtree(work_dir, ignore_errors=True)


def _self_check_embed(model_path: Path) -> tuple[int, DeviceReport]:
    """Embed on a one-off llama-swap, return the vector dim and the device report."""
    swap, client, work_dir = _self_check_server(WorkerRole.EMBED, model_path)
    try:
        vectors = client.embed(["test"])
        vector: Vector | list[float] = vectors[0] if vectors else []
        dims = len(vector)
        if dims and not (all(map(math.isfinite, vector)) and any(vector)):
            raise _UnusableAnswerError(
                "The embedding model returned a vector of zeros or of values that are not finite."
            )
        return dims, swap.device_report(WorkerRole.EMBED)
    finally:
        swap.shutdown()
        shutil.rmtree(work_dir, ignore_errors=True)


def _self_check_leg(
    model_path: Path | None,
    repo: str,
    filename: str,
    label: str,
    check: Callable[[Path], _LegResultT],
) -> tuple[_LegResultT, Path]:
    """Resolve a model (user path or download), run *check*, and clean any download.

    On any failure emits the structured failure and exits 1, matching the
    per-leg error handling the self-check command used inline.
    """
    download_dir: Path | None = None
    try:
        if model_path is None:
            model_path = _download_self_check_model(repo, filename)
            download_dir = model_path.parent
        console.print(Text.assemble(f"Loading {label} model ", str(model_path)), soft_wrap=True)
        result = check(model_path)
    except Exception as exc:
        _self_check_emit_failure(
            str(exc) if isinstance(exc, (PlacementError, _UnusableAnswerError)) else repr(exc)
        )
        raise typer.Exit(1) from exc
    finally:
        if download_dir is not None:
            shutil.rmtree(download_dir, ignore_errors=True)
    return result, model_path


def _chat_failure(reply: str) -> str | None:
    """Why *reply* fails the check, or ``None`` when it holds the known answer."""
    if not reply.strip():
        return "empty inference response"
    if re.search(rf"\b{_SELF_CHECK_ANSWER}\b", reply, re.IGNORECASE):
        return None
    return (
        "The chat model did not give the expected answer. "
        f"Question: {_SELF_CHECK_QUESTION!r}. Expected: {_SELF_CHECK_ANSWER!r}. "
        f"Reply: {reply.strip()[:_SELF_CHECK_REPLY_SHOWN]!r}"
    )


def _missed_gpu_errors(reports: dict[WorkerRole, tuple[DeviceReport, Path]]) -> list[str]:
    """One error line for each model that ran on the CPU where a GPU run was expected."""
    from lilbee.providers.fleet.readback import cpu_run_warning

    return [
        cpu_run_warning(role, path.name).line
        for role, (report, path) in reports.items()
        if report.missed_gpu
    ]


def _print_devices(reports: dict[WorkerRole, tuple[DeviceReport, Path]]) -> None:
    """Print the device of each model, with a warning for a partial offload."""
    from lilbee.providers.fleet.readback import DeviceUse

    for role, (report, _path) in reports.items():
        line = f"{role.value.capitalize()} device: {report.text}"
        console.print(Text(line), soft_wrap=True)
        if report.evidence.use is DeviceUse.PARTIAL:
            print_prefixed(
                console,
                "Warning: ",
                f"part of the {role.value} model runs on the CPU, so it is slower.",
                style=theme.WARNING,
            )


@contextlib.contextmanager
def _teardown_on_sigterm() -> Iterator[None]:
    """Convert SIGTERM into an exception so the self-check teardown runs.

    Each leg tears its fleet down and removes its temp dir in a ``finally``. The
    default SIGTERM disposition ends the interpreter without unwinding, orphaning
    the engine; raising instead runs the same cleanup a ctrl-c (SIGINT) does.
    No-op off the main thread and where SIGTERM is not delivered (Windows).
    """

    def _raise(_signum: int, _frame: FrameType | None) -> None:
        raise KeyboardInterrupt

    try:
        previous = signal.signal(signal.SIGTERM, _raise)
    except ValueError:  # pragma: no cover - not the main thread
        yield
        return
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous)


def _self_check_report(
    reports: dict[WorkerRole, tuple[DeviceReport, Path]],
    text: str,
    chat_path: Path,
    embedding_dims: int | None,
) -> None:
    """Print the result of the legs; exit 1 when a model missed the GPU."""
    devices = {role.value: report.to_payload() for role, (report, _) in reports.items()}
    errors = _missed_gpu_errors(reports)
    if errors:
        if not cfg.json_mode:
            _print_devices(reports)
        _self_check_emit_failure(" ".join(errors), devices=devices)
        raise typer.Exit(1)

    provider_kwargs = _resolved_provider_kwargs()
    if cfg.json_mode:
        payload: dict[str, Any] = {
            "ok": True,
            "chat_response": text,
            "chat_model": str(chat_path),
            "provider": provider_kwargs,
            "devices": devices,
        }
        if embedding_dims is not None:
            payload["embedding_dims"] = embedding_dims
        json_output(payload)
    else:
        console.print(f"Chat response: {text!r}")
        if embedding_dims is not None:
            console.print(f"Embedding dims: {embedding_dims}")
        _print_devices(reports)
        console.print(
            f"Provider: num_ctx={provider_kwargs['num_ctx']} "
            f"num_ctx_max={provider_kwargs['num_ctx_max']} "
            f"chat_n_ctx_target={provider_kwargs['chat_n_ctx_target']} "
            f"flash_attention={provider_kwargs['flash_attention']} "
            f"kv_cache_type={provider_kwargs['kv_cache_type']} "
            f"n_gpu_layers={provider_kwargs['n_gpu_layers']} "
            f"gpu_devices={provider_kwargs['gpu_devices']}",
        )
        console.print(styled(("SELF-CHECK PASSED", theme.ACCENT)))


def self_check_cmd(
    chat_model_path: Path | None = _self_check_chat_path_option,
    embed_model_path: Path | None = _self_check_embed_path_option,
    max_tokens: int = _self_check_max_tokens_option,
    skip_embedding: bool = _self_check_skip_embedding_option,
) -> None:
    """Verify the installation can launch llama-server and run real inference.

    Spawns a one-off llama-server for each leg with the same launch builder the
    fleet uses (so the dynamic-``n_ctx`` picker, flash-attention default, KV cache
    type, and ``n_gpu_layers`` resolution all fire), then issues a request over
    HTTP -- i.e. the same engine a real ``lilbee ask`` / ``lilbee chat`` drives.
    Failure here means either the bundled binary / its shared libraries don't load
    or one of the cfg-driven knobs is misconfigured for the host.

    Two legs, each preferring an already-installed model of the role. Only when
    nothing suitable is installed does a leg download a pinned tiny model to a
    temp dir, removed when the leg finishes:

    1. **Chat**: ``Qwen3-0.6B-Q8_0.gguf`` (~640MB). The reply to one question
       must hold its known answer.
    2. **Embedding**: ``nomic-embed-text-v1.5.Q4_K_M.gguf`` (~84MB). One vector
       must hold finite values that are not all zero.

    Exits 0 on success, 1 on any failure. Intended for post-install
    verification and as the end-to-end gate in release CI.
    """
    from lilbee.catalog.types import ModelTask

    refuse_bad_option("max_tokens", MAX_TOKENS_FLAG, max_tokens)
    try:
        if chat_model_path is None:
            chat_model_path = _installed_model_path(ModelTask.CHAT, cfg.chat_model)
        if embed_model_path is None and not skip_embedding:
            embed_model_path = _installed_model_path(ModelTask.EMBEDDING, cfg.embedding_model)
    except OSError as exc:
        _self_check_emit_failure(f"Could not read the model registry: {exc}")
        raise typer.Exit(1) from exc

    with _teardown_on_sigterm():
        (text, chat_device), chat_path = _self_check_leg(
            chat_model_path,
            _SELF_CHECK_CHAT_REPO,
            _SELF_CHECK_CHAT_FILE,
            "chat",
            lambda p: _self_check_chat(p, max_tokens),
        )

        failure = _chat_failure(text)
        if failure is not None:
            _self_check_emit_failure(failure)
            raise typer.Exit(1)

        reports = {WorkerRole.CHAT: (chat_device, chat_path)}
        embedding_dims: int | None = None
        if not skip_embedding:
            (embedding_dims, embed_device), embed_path = _self_check_leg(
                embed_model_path,
                _SELF_CHECK_EMBED_REPO,
                _SELF_CHECK_EMBED_FILE,
                "embedding",
                _self_check_embed,
            )

            if not embedding_dims:
                _self_check_emit_failure("empty embedding vector")
                raise typer.Exit(1)
            reports[WorkerRole.EMBED] = (embed_device, embed_path)

    _self_check_report(reports, text, chat_path, embedding_dims)


_SELF_CHECK_EXTRAS = ("providers", "crawlberg", "ada_url", "spacy", "graspologic_native", "xberg")


def self_check_extras_cmd() -> None:
    """Verify optional extras (crawler, providers, graph) are bundled and importable."""
    results: dict[str, Any] = {}
    failed: list[str] = []
    # Extras whose importable module name differs from the label the check prints.
    modules = {"providers": sdk_library().module}
    for name in _SELF_CHECK_EXTRAS:
        try:
            importlib.import_module(modules.get(name, name))
            results[name] = True
        except ImportError as exc:
            results[name] = False
            results[f"{name}_error"] = str(exc)
            failed.append(name)

    if cfg.json_mode:
        json_output({"ok": not failed, **results})
    else:
        for name in _SELF_CHECK_EXTRAS:
            ok = results.get(name) is True
            tag = ("ok", theme.ACCENT) if ok else ("MISSING", theme.ERROR)
            console.print(styled(f"  {name}: ", tag))
            if not ok:
                console.print(f"    {results.get(f'{name}_error', '')}", soft_wrap=True)

    if failed:
        raise typer.Exit(1)


def token(
    data_dir: Path | None = data_dir_option,
    use_global: bool = global_option,
) -> None:
    """Print the auth token for a running server."""
    from lilbee.server.auth import server_json_path

    apply_overrides(data_dir=data_dir, use_global=use_global)
    path = server_json_path()
    if not path.exists():
        if cfg.json_mode:
            json_output({"error": "No running server found"})
        else:
            console.print("No running server found (server.json missing).")
        raise SystemExit(1)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        tok = data.get("token", "")
    # UnicodeDecodeError is a ValueError, not a JSONDecodeError.
    except (json.JSONDecodeError, UnicodeDecodeError, OSError) as exc:
        if cfg.json_mode:
            json_output({"error": f"Could not read server.json: {exc}"})
        else:
            console.print(
                Text.assemble(
                    ("Error: ", theme.ERROR),
                    f"Could not read server.json: {redact_output(str(exc))}",
                ),
                soft_wrap=True,
            )
        raise SystemExit(1) from None
    if cfg.json_mode:
        json_output({"token": tok})
        return
    console.print(tok, soft_wrap=True)


_HF_SETTINGS_PAGE = "https://huggingface.co/settings/tokens"

_login_open_option = typer.Option(
    None,
    "--open/--no-open",
    help="Open the token page in the browser. Defaults to yes on a terminal, no otherwise.",
)


def login(open_browser: bool | None = _login_open_option) -> None:
    """Log in to HuggingFace for access to gated models (Mistral, Llama, etc.)."""
    import webbrowser

    from huggingface_hub import get_token
    from huggingface_hub import login as hf_login

    if get_token():
        typer.echo("Already logged in to HuggingFace.")
        if not typer.confirm("Log in again?", default=False):
            return

    typer.echo(f"HuggingFace token page: {_HF_SETTINGS_PAGE}")
    typer.echo("Create a token with 'Read' access, then paste it below.\n")
    if is_interactive_terminal() if open_browser is None else open_browser:
        webbrowser.open(_HF_SETTINGS_PAGE)

    token = typer.prompt("Paste your HuggingFace token", hide_input=True)
    if not token.strip():
        typer.echo("No token provided.", err=True)
        raise typer.Exit(1)

    token = token.strip()
    if not is_header_safe(token):
        typer.echo(msg.CHAT_LOGIN_UNSENDABLE, err=True)
        raise typer.Exit(1)

    try:
        hf_login(token=token, add_to_git_credential=False)
    except Exception:
        # No chained exception and no str(exc): the library's text can echo the token.
        typer.echo(msg.CHAT_LOGIN_FAILED, err=True)
        raise typer.Exit(1) from None
    typer.echo("Logged in! Gated models (Mistral, Llama, etc.) are now accessible.")


setup_app = typer.Typer(help="One-time setup for optional runtime components.")


@setup_app.command(name="crawler")
def setup_crawler_cmd() -> None:
    """Install Playwright's Chromium browser, needed for /crawl.

    No-op when Chromium is already present. Emits a simple progress
    readout; use '--json' mode on the top-level 'lilbee' command to get
    a single JSON blob with the final install state instead.
    """
    if chromium_installed():
        if cfg.json_mode:
            typer.echo(json.dumps({"component": "chromium", "already_installed": True}))
        else:
            typer.echo("Chromium already installed.")
        return

    last_pct: list[int] = [-1]

    def _on_progress(event_type: object, data: object) -> None:
        if event_type != EventType.SETUP_PROGRESS or not isinstance(data, SetupProgressEvent):
            return
        total = data.total_bytes or 0
        pct = int(data.downloaded_bytes * 100 / total) if total > 0 else 0
        if pct != last_pct[0] and not cfg.json_mode:
            last_pct[0] = pct
            typer.echo(msg.SETUP_CHROMIUM_CLI_PROGRESS.format(pct=pct), err=True)

    try:
        run_main(bootstrap_chromium(on_progress=_on_progress))
    except CrawlerBrowserError as exc:
        if cfg.json_mode:
            typer.echo(json.dumps({"component": "chromium", "error": redact_output(str(exc))}))
        else:
            typer.secho(f"Install failed: {redact_output(str(exc))}", fg=typer.colors.RED)
        raise typer.Exit(code=1) from exc

    if cfg.json_mode:
        typer.echo(json.dumps({"component": "chromium", "installed": True}))
    else:
        typer.echo("Chromium installed.")

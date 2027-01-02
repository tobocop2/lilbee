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

from lilbee._hub_load import hub_load
from lilbee.catalog.header_probe import BAD_HUB_ADDRESS, hub_address_problem, is_web_address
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
from lilbee.cli.launchers.server import OLDER_SERVER
from lilbee.cli.tui import messages as msg
from lilbee.core.client_text import full_text
from lilbee.core.config import cfg
from lilbee.crawler import CrawlerBrowserError, bootstrap_chromium, chromium_installed
from lilbee.providers.base import aux_options, is_header_safe
from lilbee.providers.factory import sdk_library
from lilbee.providers.fleet.placement_spec import PlacementError
from lilbee.providers.fleet.redact import redact_output
from lilbee.providers.roles import WorkerRole
from lilbee.runtime.asyncio_loop import run_main
from lilbee.runtime.console import PlainConsole, styled
from lilbee.runtime.progress import EventType, SetupProgressEvent

if TYPE_CHECKING:
    from lilbee.catalog.types import ModelTask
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


@dataclasses.dataclass(frozen=True)
class _LegModel:
    """The model of one leg; a ``path`` of ``None`` means the pinned download."""

    path: Path | None = None
    ref: str | None = None
    engine_ref: str = ""


class _UnusableAnswerError(RuntimeError):
    """An engine answered with output that no working model gives."""


def _progress(line: str | Text) -> None:
    """Print a progress line; under --json it goes to stderr, not into the result."""
    out = PlainConsole(stderr=True) if cfg.json_mode else console
    out.print(line, soft_wrap=True)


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
        raise RuntimeError(hub_address_problem())
    context = _download_tls_context()
    dest_dir = Path(tempfile.mkdtemp(prefix="lilbee-self-check-"))
    dest = dest_dir / filename
    _progress(f"Downloading {redact_output(url)}")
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
                _progress(f"download attempt {attempt + 1} failed: {failure}")
        failure = redact_output(repr(last_exc))
        raise RuntimeError(f"GGUF download failed after 3 attempts: {failure}")
    except BaseException:
        shutil.rmtree(dest_dir, ignore_errors=True)
        raise


def _installed_model(want: ModelTask, configured: str) -> _LegModel:
    """The configured local model of the role; without one, an installed GGUF, else none.

    Raises ``ProviderError`` when the configured local model cannot be loaded.
    """
    from lilbee.catalog.types import ModelFormat
    from lilbee.modelhub.registry import ModelRegistry
    from lilbee.providers.engine_params import resolve_model_path
    from lilbee.providers.model_ref import parse_model_ref

    registry = ModelRegistry(cfg.models_dir)
    manifests = [m for m in registry.list_installed() if m.task == want]
    remote = bool(configured) and parse_model_ref(configured).is_remote
    if configured and not remote:
        return _LegModel(resolve_model_path(configured, registry), configured, configured)
    if remote:
        line = (
            f"The self-check covers local models only. "
            f"The configured {want.value} model {configured} is not checked."
        )
        _progress(Text(line))
    else:
        for skipped in (m for m in manifests if m.format is not ModelFormat.GGUF):
            line = f"Skipping {skipped.ref}: with no configured model, only GGUF files are checked."
            _progress(Text(line))
    for ref in (m.ref for m in manifests if m.format is ModelFormat.GGUF):
        try:
            path = registry.resolve(ref)
        except (KeyError, ValueError):
            continue
        if remote:
            _progress(Text(f"Checking the installed model {ref} instead."))
        return _LegModel(path, ref, ref)
    return _LegModel()


def _chosen_model(want: ModelTask, configured: str, explicit: Path | None) -> _LegModel:
    """The model one leg loads: the file the user names, or what :func:`_installed_model` finds."""
    from lilbee.catalog.refs import model_format
    from lilbee.catalog.types import ModelFormat

    if explicit is None:
        return _installed_model(want, configured)
    is_gguf = model_format(configured) is ModelFormat.GGUF
    return _LegModel(explicit, engine_ref=configured if is_gguf else "")


def _with_repair_command(role: WorkerRole, ref: str, reason: str) -> str:
    """*reason*, with each command still needed for an engine to run *ref* for *role*."""
    from lilbee.app.engine_choice import engine_once_installed, listing_names, stored_choices
    from lilbee.catalog.refs import model_format
    from lilbee.catalog.runnable import session_host
    from lilbee.providers.fleet.engines.choice import (
        ADAPTERS,
        install_advice,
        install_offered,
        installed_engines,
        server_advice,
        serving_engines,
    )

    servers = listing_names(cfg, ref, serving_engines(model_format(ref), role), role)
    if not servers:
        return reason
    chosen = stored_choices(cfg.engine_choices).get(ref)
    installed = installed_engines()
    asked = chosen or str(cfg.preferred_engine)
    host = session_host()
    # The engine the config names, else an installed one, else the first that serves the role.
    target = min(servers, key=lambda server: (server != asked, server not in installed))
    commands = []
    if target not in installed:
        advice = install_advice(ADAPTERS[target], host)
        if target != asked and not install_offered(target, host):
            advice = server_advice(servers, host)
        advice = full_text(advice)
        if advice != f"Run lilbee engine install {target}.":
            return reason if advice in reason else f"{reason} {advice}"
        commands.append(f"lilbee engine install {target}")
    if chosen != target and engine_once_installed(role, ref, target, cfg) is None:
        commands.append(f"lilbee engine use {role.value} {ref} {target}")
    return " ".join([reason, *(f"Run {c}." for c in commands if c not in reason)])


def _choose_models(
    wanted: dict[WorkerRole, tuple[ModelTask, str, Path | None]],
) -> tuple[dict[WorkerRole, _LegModel], dict[WorkerRole, str]]:
    """The model of each role that can be checked, and the reason for each that cannot."""
    from lilbee.app.engine_choice import engine_for_role
    from lilbee.providers.base import ProviderError
    from lilbee.providers.fleet.engines.choice import NoEngineError

    models: dict[WorkerRole, _LegModel] = {}
    skipped: dict[WorkerRole, str] = {}
    for role, (want, configured, explicit) in wanted.items():
        try:
            model = _chosen_model(want, configured, explicit)
            engine_for_role(role, model.engine_ref, cfg)
        except NoEngineError as exc:
            skipped[role] = _with_repair_command(role, model.engine_ref, str(exc))
        except ProviderError as exc:
            skipped[role] = str(exc)
        else:
            models[role] = model
            continue
        _progress(Text(f"Skipping the {role.value} model: {skipped[role]}"))
    return models, skipped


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
    role: WorkerRole, model_path: Path, *, engine_ref: str = "", ref: str | None = None
) -> tuple[SwapManager, LlamaServerClient, Path]:
    """Start a one-model llama-swap for *model_path* in *role* and return its
    manager plus an OpenAI client.

    Asks the planner for the launch it would build rather than assembling one
    beside it, so the check exercises the slots, context, pinning and flags a
    real request drives. The upstream loads on the first request; the caller
    shuts the manager down.
    """
    from lilbee.app.engine_choice import engine_for_role
    from lilbee.providers.fleet.client import LlamaServerClient
    from lilbee.providers.fleet.groups import SwapGroup
    from lilbee.providers.fleet.planning import build_single_role_launch
    from lilbee.providers.fleet.provider import load_role
    from lilbee.providers.fleet.readback import load_report_env
    from lilbee.providers.fleet.swap_manager import SwapManager

    engine = engine_for_role(role, engine_ref, cfg)
    launch = build_single_role_launch(role, model_path, engine=engine, model_ref=ref)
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
        api_key=swap.api_key,
        lift_reasoning=role is WorkerRole.CHAT,
        profile=engine.request_profile(role),
        load=functools.partial(load_role, role),
    )
    return swap, client, work_dir


def _self_check_chat(
    model_path: Path, max_tokens: int, *, engine_ref: str = "", ref: str | None = None
) -> tuple[str, DeviceReport]:
    """Ask the test question on a one-off llama-swap, report its device, tear down."""
    from lilbee.providers.engine_params import chat_options_to_kwargs

    swap, client, work_dir = _self_check_server(
        WorkerRole.CHAT, model_path, engine_ref=engine_ref, ref=ref
    )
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


def _self_check_embed(
    model_path: Path, *, engine_ref: str = "", ref: str | None = None
) -> tuple[int, DeviceReport]:
    """Embed on a one-off llama-swap, return the vector dim and the device report."""
    swap, client, work_dir = _self_check_server(
        WorkerRole.EMBED, model_path, engine_ref=engine_ref, ref=ref
    )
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
        _progress(Text.assemble(f"Loading {label} model ", str(model_path)))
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
    text: str | None,
    embedding_dims: int | None,
    skipped: dict[WorkerRole, str],
) -> None:
    """Print the result of the legs; exit 1 when a model was skipped or missed the GPU."""
    devices = {role.value: report.to_payload() for role, (report, _) in reports.items()}
    skipped_payload = {role.value: reason for role, reason in skipped.items()}
    errors = _missed_gpu_errors(reports) + [
        f"The {role.value} model was not checked: {reason}" for role, reason in skipped.items()
    ]
    if errors:
        if not cfg.json_mode:
            _print_devices(reports)
        details: dict[str, Any] = {"devices": devices}
        if skipped:
            details["skipped"] = skipped_payload
        _self_check_emit_failure(" ".join(errors), **details)
        raise typer.Exit(1)

    provider_kwargs = _resolved_provider_kwargs()
    if cfg.json_mode:
        payload: dict[str, Any] = {
            "ok": True,
            "provider": provider_kwargs,
            "devices": devices,
        }
        _, chat_path = reports[WorkerRole.CHAT]
        payload["chat_response"] = text
        payload["chat_model"] = str(chat_path)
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

    Two legs. Each loads the configured local model of its role, on the engine of
    that model. With no configured local model it loads an installed GGUF, and with
    none it downloads a pinned tiny model to a temp dir that it removes afterwards.
    A model on a remote service is outside the check.

    1. **Chat**: ``Qwen3-0.6B-Q8_0.gguf`` (~640MB). The reply to one question
       must hold its known answer.
    2. **Embedding**: ``nomic-embed-text-v1.5.Q4_K_M.gguf`` (~84MB). One vector
       must hold finite values that are not all zero.

    Exits 0 only when each model asked for was tested: chat, and embedding without
    ``--skip-embedding``. Exits 1 when a test fails, when a configured local model
    is not installed, or when no installed engine runs it.
    """
    from lilbee.catalog.types import ModelTask

    refuse_bad_option("max_tokens", MAX_TOKENS_FLAG, max_tokens)
    wanted = {WorkerRole.CHAT: (ModelTask.CHAT, cfg.chat_model, chat_model_path)}
    if not skip_embedding:
        wanted[WorkerRole.EMBED] = (ModelTask.EMBEDDING, cfg.embedding_model, embed_model_path)
    try:
        models, skipped = _choose_models(wanted)
    except OSError as exc:
        _self_check_emit_failure(f"Could not read the model registry: {exc}")
        raise typer.Exit(1) from exc
    except Exception as exc:
        _self_check_emit_failure(repr(exc))
        raise typer.Exit(1) from exc

    reports: dict[WorkerRole, tuple[DeviceReport, Path]] = {}
    text: str | None = None
    embedding_dims: int | None = None
    with _teardown_on_sigterm():
        if WorkerRole.CHAT in models:
            text, reports[WorkerRole.CHAT] = _chat_leg(models[WorkerRole.CHAT], max_tokens)
        if WorkerRole.EMBED in models:
            embedding_dims, reports[WorkerRole.EMBED] = _embed_leg(models[WorkerRole.EMBED])

    _self_check_report(reports, text, embedding_dims, skipped)


def _chat_leg(model: _LegModel, max_tokens: int) -> tuple[str, tuple[DeviceReport, Path]]:
    """Run the chat leg; exit 1 when the reply fails the check."""
    (text, device), path = _self_check_leg(
        model.path,
        _SELF_CHECK_CHAT_REPO,
        _SELF_CHECK_CHAT_FILE,
        "chat",
        lambda p: _self_check_chat(p, max_tokens, engine_ref=model.engine_ref, ref=model.ref),
    )
    failure = _chat_failure(text)
    if failure is not None:
        _self_check_emit_failure(failure)
        raise typer.Exit(1)
    return text, (device, path)


def _embed_leg(model: _LegModel) -> tuple[int, tuple[DeviceReport, Path]]:
    """Run the embedding leg; exit 1 when it returns no vector or an unusable one."""
    (dims, device), path = _self_check_leg(
        model.path,
        _SELF_CHECK_EMBED_REPO,
        _SELF_CHECK_EMBED_FILE,
        "embedding",
        lambda p: _self_check_embed(p, engine_ref=model.engine_ref, ref=model.ref),
    )
    if not dims:
        _self_check_emit_failure("empty embedding vector")
        raise typer.Exit(1)
    return dims, (device, path)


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
    agent: bool = typer.Option(False, "--agent", help="Print the key for agents instead."),
    data_dir: Path | None = data_dir_option,
    use_global: bool = global_option,
) -> None:
    """Print the auth token for a running server."""
    from lilbee.server.auth import KeyField, server_json_path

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
        tok = data.get(KeyField.AGENT if agent else KeyField.PERSON, "")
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
    if agent and not tok:
        if cfg.json_mode:
            json_output({"error": OLDER_SERVER})
        else:
            console.print(OLDER_SERVER, soft_wrap=True)
        raise SystemExit(1)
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

    if hub_load.refusal:
        typer.echo(hub_load.refusal, err=True)
        raise typer.Exit(1)

    if get_token():
        typer.echo("Already logged in to HuggingFace.")
        if constants.HF_HUB_DISABLE_IMPLICIT_TOKEN:
            typer.echo(msg.LOGIN_SWITCH_NOTE)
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
    if constants.HF_HUB_DISABLE_IMPLICIT_TOKEN:
        typer.echo(f"Logged in. {msg.LOGIN_SWITCH_NOTE}")
    else:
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

"""Per-role llama-server specs and the argv builder for the fleet.

A data table (not per-role functions) keyed by ``WorkerRole``: each spec carries
the OpenAI endpoint path, the role-specific server flags, and whether the role is
viable on a server today. ``build_server_argv`` reads a spec plus placement data
to assemble one llama-server command line.
"""

from __future__ import annotations

import functools
import logging
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from enum import StrEnum
from pathlib import Path
from types import MappingProxyType

from lilbee.core.client_text import for_client
from lilbee.core.config.enums import RerankerType
from lilbee.providers.base import ProviderError, ProviderErrorKind
from lilbee.providers.fleet.binary import engine_help, help_lists_option, help_lists_value
from lilbee.providers.fleet.rerank_pair import rerank_pair_from_meta
from lilbee.providers.reasoning_limit import BUDGET_MESSAGE
from lilbee.providers.roles import RerankMode, WorkerRole
from lilbee.runtime.cpu import engine_thread_count

log = logging.getLogger(__name__)

_HOST = "127.0.0.1"
# llama-server batch flags; gguf-parser accepts the same names, so vram.py shares these.
FLAG_REASONING_BUDGET_MESSAGE = "--reasoning-budget-message"
FLAG_BATCH_SIZE = "--batch-size"
FLAG_UBATCH_SIZE = "--ubatch-size"
FLAG_DEVICE = "--device"
FLAG_MMPROJ = "--mmproj"
# The value of ``--device`` that names no device: the engine opens no card.
NO_DEVICE = "none"
FLAG_FIT_TARGET = "--fit-target"
FLAG_KV_UNIFIED = "--kv-unified"
FLAG_KV_UNIFIED_PER_SLOT = "--kv-unified-per-slot"
# Refuse a prompt longer than the context instead of cutting it.
FLAG_NO_CONTEXT_SHIFT = "--no-context-shift"
# llama-server sends a ":" comment this often while a stream waits for its first token.
# The flag on the command line beats LLAMA_ARG_SSE_PING_INTERVAL=-1 in the user's
# environment, and the client's idle bound after the headers relies on the comment.
FLAG_SSE_PING = "--sse-ping-interval"
SSE_PING_SECONDS = "30"
# The host memory the engine may keep idle prompts in, in MiB, and the context
# checkpoints each slot keeps. Both live in system memory, and the plan sizes both.
FLAG_CACHE_RAM = "--cache-ram"
# Drafts the next tokens, so a chat answer decodes faster. One type runs at a time.
FLAG_SPEC_TYPE = "--spec-type"


class SpecType(StrEnum):
    """A kind of speculative decoding a chat launch can ask for."""

    NGRAM_SIMPLE = "ngram-simple"
    """Drafts from the text already in the context."""
    DRAFT_MTP = "draft-mtp"
    """Drafts with the multi-token-prediction layers that the chat file carries."""


LLAMA_SPEC_VALUES: Mapping[SpecType, str] = MappingProxyType(
    {SpecType.NGRAM_SIMPLE: "ngram-simple", SpecType.DRAFT_MTP: "draft-mtp"}
)
"""The ``--spec-type`` value a llama.cpp build takes for each type."""
NO_SPEC_VALUES: Mapping[SpecType, str] = MappingProxyType({})
"""The value table of an engine that drafts no tokens."""


def spec_type_value(values: Mapping[SpecType, str], speculation: SpecType | None) -> str | None:
    """The ``--spec-type`` value *values* names for *speculation*; None when it names none."""
    return None if speculation is None else values.get(speculation)


FLAG_CTX_CHECKPOINTS = "--ctx-checkpoints"
# The smallest chunk of a resent prompt that the engine moves in the KV cache instead of
# reprocessing. The engine turns it off for a multimodal or non-shiftable context.
FLAG_CACHE_REUSE = "--cache-reuse"
CACHE_REUSE_TOKENS = 256
# The device cache, in MiB, for the expert tensors that stay in system memory.
FLAG_MOE_CACHE_MIB = "--moe-cache-mib"
FLAG_OVERRIDE_TENSOR = "--override-tensor"
FLAG_LAZY_MODE = "--lazy-mode"
_LAZY_AUTO = "auto"
BUFFER_TYPE_CPU = "CPU"
# The engine serves a web page on its loopback port. Lilbee does not use it.
FLAG_NO_WEBUI = "--no-webui"


@dataclass(frozen=True)
class RoleServerSpec:
    """How one role maps onto a llama-server instance."""

    role: WorkerRole
    endpoint_path: str
    extra_args: tuple[str, ...]
    server_capable: bool


# Every role runs on the fleet by mirroring the in-process primitive over HTTP:
# a cross-encoder rerank is /v1/rerank on a rank-pooled server, which does not cut a
# long pair, so the client cuts the texts; vision uses the chat endpoint with an
# --mmproj projector.
ROLE_SPECS: dict[WorkerRole, RoleServerSpec] = {
    WorkerRole.CHAT: RoleServerSpec(
        role=WorkerRole.CHAT,
        endpoint_path="/v1/chat/completions",
        # --jinja renders the model's own chat template and parses native
        # tool-call syntax into structured message.tool_calls.
        # --reasoning-format deepseek makes the server parse every model's native
        # reasoning dialect (<think>, gpt-oss harmony, ...) into reasoning_content;
        # the chat client keeps it as reasoning parts, apart from the answer, so
        # control tokens never leak into answers.
        # --no-prefill-assistant keeps a trailing assistant message a finished turn:
        # by default the server continues its text instead of answering, and rejects
        # two trailing assistant messages with a 400. Agents compacting their history
        # send both shapes, and OpenAI's API accepts them.
        # --reasoning-budget-message is the text before a forced end of thinking; a build
        # that reads it only at launch gets it here.
        extra_args=(
            "--jinja",
            "--reasoning-format",
            "deepseek",
            "--no-prefill-assistant",
            FLAG_REASONING_BUDGET_MESSAGE,
            BUDGET_MESSAGE,
        ),
        server_capable=True,
    ),
    WorkerRole.EMBED: RoleServerSpec(
        role=WorkerRole.EMBED,
        endpoint_path="/v1/embeddings",
        extra_args=("--embeddings",),
        server_capable=True,
    ),
    WorkerRole.RERANK: RoleServerSpec(
        role=WorkerRole.RERANK,
        endpoint_path="/v1/rerank",
        extra_args=("--embeddings", "--pooling", "rank"),
        server_capable=True,
    ),
    WorkerRole.VISION: RoleServerSpec(
        role=WorkerRole.VISION,
        endpoint_path="/v1/chat/completions",
        extra_args=(),
        server_capable=True,
    ),
}

# Decoder-only architectures. Served generatively as rerankers (Qwen3-Reranker,
# mxbai-rerank-v2), and their embeddings use last-token (EOS) pooling, not the
# encoder default of mean/cls.
_DECODER_ARCHS: frozenset[str] = frozenset(
    {"qwen2", "qwen3", "llama", "mistral", "gemma", "gemma2", "gemma3", "phi3"}
)

LLM_RERANK_SPEC = RoleServerSpec(
    role=WorkerRole.RERANK,
    endpoint_path="/v1/chat/completions",
    extra_args=("--jinja",),
    server_capable=True,
)

_RERANK_MODE_SPECS: dict[RerankMode, RoleServerSpec] = {
    RerankMode.CROSS_ENCODER: ROLE_SPECS[WorkerRole.RERANK],
    RerankMode.LLM: LLM_RERANK_SPEC,
}

# An LLM reranker scores one chat request per candidate; this is both the client's
# per-rerank request fan-out and the server's --parallel slot ceiling, so the
# server can decode concurrently instead of serializing the fan-out.
LLM_RERANK_CONCURRENCY = 8

_FLAG_THREADS = "--threads"
_FLAG_POOLING = "--pooling"


def resolve_rerank_mode(reranker_type: RerankerType, arch: str | None) -> RerankMode:
    """Pick the reranker serving mode from the config setting and GGUF arch.

    ``auto`` serves a known decoder arch generatively; encoder/unknown archs stay
    cross-encoder. Explicit settings override the arch.
    """
    if reranker_type is RerankerType.LLM:
        return RerankMode.LLM
    if reranker_type is RerankerType.CROSS_ENCODER:
        return RerankMode.CROSS_ENCODER
    if arch in _DECODER_ARCHS:
        return RerankMode.LLM
    return RerankMode.CROSS_ENCODER


def rerank_spec(mode: RerankMode, meta: Mapping[str, str] | None) -> RoleServerSpec:
    """The server spec for a RERANK launch given its resolved mode and GGUF facts."""
    spec = _RERANK_MODE_SPECS[mode]
    pair = rerank_pair_from_meta(meta) if mode is RerankMode.CROSS_ENCODER else None
    if pair is None:
        return spec
    return replace(spec, extra_args=(*spec.extra_args, *pair.overrides()))


class PoolingType(StrEnum):
    """A llama-server ``--pooling`` value (also the GGUF pooling_type enum names)."""

    NONE = "none"
    MEAN = "mean"
    CLS = "cls"
    LAST = "last"
    RANK = "rank"


# GGUF <arch>.pooling_type integer (as read_gguf_metadata returns it, a string) ->
# the --pooling value. NONE (0) is omitted: a 0 on an embedder is the unset default,
# so it falls through to the arch-based choice rather than per-token (non-)pooling.
_GGUF_POOLING: dict[str, PoolingType] = {
    "1": PoolingType.MEAN,
    "2": PoolingType.CLS,
    "3": PoolingType.LAST,
    "4": PoolingType.RANK,
}


def embed_spec(meta: dict[str, str] | None) -> RoleServerSpec:
    """The EMBED server spec with the model's pooling resolved for llama-server."""
    # The GGUF's declared pooling wins; else a decoder-only embedder pools on its
    # last/EOS token (llama-server would otherwise default to mean, which is wrong).
    arch = meta.get("architecture") if meta else None
    pooling_type = meta.get("pooling_type") if meta else None
    pooling = _GGUF_POOLING.get(pooling_type or "")
    if pooling is None and arch in _DECODER_ARCHS:
        pooling = PoolingType.LAST
    base = ROLE_SPECS[WorkerRole.EMBED]
    if pooling is None:
        return base
    return replace(base, extra_args=(*base.extra_args, "--pooling", pooling.value))


_BLOCK_TENSOR = re.compile(r"blk\.(\d+)\.(.+)")


def expert_offload_patterns(
    expert_tensors: Iterable[str], *, cpu_moe: bool, n_cpu_moe: int | None
) -> tuple[str, ...]:
    """Tensor-name patterns whose experts live in system memory, launch order.

    *expert_tensors* are the names the model file declares as routed experts.
    Offload of every expert is one pattern for each group of blocks that hold the same
    expert tensors, while a layer count N is one pattern per block with an index below N.
    A pattern matches a whole tensor name, and only in the blocks that declare it, so no
    other tensor is charged.
    """
    by_block: dict[int, list[str]] = {}
    loose: list[str] = []
    for name in expert_tensors:
        match = _BLOCK_TENSOR.fullmatch(name)
        if match is None:
            loose.append(name)
        else:
            by_block.setdefault(int(match[1]), []).append(match[2])
    if n_cpu_moe is not None:
        return tuple(
            f"^blk\\.{block}\\.{_alternatives(suffixes)}$"
            for block, suffixes in sorted(by_block.items())
            if block < n_cpu_moe
        )
    if not cpu_moe:
        return ()
    groups: dict[tuple[str, ...], list[str]] = {}
    for block, suffixes in sorted(by_block.items()):
        groups.setdefault(tuple(sorted(suffixes)), []).append(str(block))
    patterns = [
        f"^blk\\.(?:{'|'.join(blocks)})\\.{_alternatives(suffixes)}$"
        for suffixes, blocks in groups.items()
    ]
    return tuple(patterns) + tuple(f"^{re.escape(name)}$" for name in loose)


def override_tensor_value(patterns: Iterable[str]) -> str:
    """The ``--override-tensor`` value that keeps the tensors *patterns* match in system memory."""
    return ",".join(f"{pattern}={BUFFER_TYPE_CPU}" for pattern in patterns)


def _alternatives(names: Iterable[str]) -> str:
    """A regex group that matches any one of *names* exactly."""
    return "(?:" + "|".join(re.escape(n) for n in names) + ")"


def attention_args(flash_attn: str | None, cache_type: str | None) -> list[str]:
    """Flash-attention and KV cache flags; each stays absent to keep the engine default.

    One *cache_type* goes to both K and V: llama-server refuses K != V on MLA models.
    """
    args: list[str] = []
    if flash_attn is not None:
        args += ["--flash-attn", flash_attn]
    if cache_type is not None:
        args += ["--cache-type-k", cache_type, "--cache-type-v", cache_type]
    return args


def _fit_and_kv_pool_args(
    fit_target_mib: tuple[int, ...], kv_unified_per_slot: int | None
) -> list[str]:
    """``--fit-target`` per device and the shared KV pool flags, each only when given."""
    args: list[str] = []
    if fit_target_mib:
        args += [FLAG_FIT_TARGET, ",".join(str(mib) for mib in fit_target_mib)]
    if kv_unified_per_slot is not None:
        args += [FLAG_KV_UNIFIED, FLAG_KV_UNIFIED_PER_SLOT, str(kv_unified_per_slot)]
    return args


def _host_cache_args(cache_ram_mib: int | None, ctx_checkpoints: int | None) -> list[str]:
    """``--ctx-checkpoints`` and ``--cache-ram``, each only when given."""
    args: list[str] = []
    if ctx_checkpoints is not None:
        args += [FLAG_CTX_CHECKPOINTS, str(ctx_checkpoints)]
    if cache_ram_mib is not None:
        args += [FLAG_CACHE_RAM, str(cache_ram_mib)]
    return args


def _reuse_and_ui_args(moe_cache_mib: int | None, cache_reuse: int | None) -> list[str]:
    """``--moe-cache-mib`` and ``--cache-reuse`` when given, then ``--no-webui``."""
    args: list[str] = []
    if moe_cache_mib is not None:
        args += [FLAG_MOE_CACHE_MIB, str(moe_cache_mib)]
    if cache_reuse is not None:
        args += [FLAG_CACHE_REUSE, str(cache_reuse)]
    return [*args, FLAG_NO_WEBUI]


def _thread_args() -> list[str]:
    """``--threads`` when a CPU cap applies to this process, else empty.

    llama.cpp counts host cores and sees neither a cgroup quota nor an affinity
    mask, so a container-bound engine oversubscribes its quota badly. Only the
    generation flag is emitted: ``--threads-batch`` defaults to ``--threads``.
    """
    threads = engine_thread_count()
    return [] if threads is None else [_FLAG_THREADS, str(threads)]


# The flags that load the weights into a host copy instead of mapping the file.
# llama.cpp replaced --no-mmap with --load-mode, and each build refuses the
# other's flag at startup, so the binary's own --help picks one.
_FLAG_LOAD_MODE = "--load-mode"
_LOAD_MODE_NO_MMAP = "none"
_FLAG_NO_MMAP = "--no-mmap"


def _no_mmap_args(binary: Path) -> list[str]:
    """The no-mmap flag *binary* lists in its ``--help``, ``--load-mode`` first; else empty."""
    help_text = engine_help(binary)
    if help_lists_option(help_text, _FLAG_LOAD_MODE):
        return [_FLAG_LOAD_MODE, _LOAD_MODE_NO_MMAP]
    if help_lists_option(help_text, _FLAG_NO_MMAP):
        return [_FLAG_NO_MMAP]
    return []


@dataclass(frozen=True)
class _OptionalFlag:
    """An optional flag: how many values follow it, and what its absence changes."""

    values: int
    effect: str


# Every optional flag the argv builder and the role specs write, by flag. The embeddings
# flag and the planner gated flags (--memory, --fit-target, --kv-unified-per-slot) are
# written by other rules.
_OPTIONAL_FLAGS: dict[str, _OptionalFlag] = {
    FLAG_DEVICE: _OptionalFlag(1, "the engine picks its own devices"),
    "--tensor-split": _OptionalFlag(1, "the engine splits the layers by its own rule"),
    "--flash-attn": _OptionalFlag(1, "flash attention stays at the engine default"),
    "--cache-type-k": _OptionalFlag(1, "the K cache keeps the engine default type"),
    "--cache-type-v": _OptionalFlag(1, "the V cache keeps the engine default type"),
    FLAG_BATCH_SIZE: _OptionalFlag(1, "the batch size stays at the engine default"),
    FLAG_UBATCH_SIZE: _OptionalFlag(1, "the micro-batch size stays at the engine default"),
    FLAG_MMPROJ: _OptionalFlag(1, "images are not read"),
    FLAG_OVERRIDE_TENSOR: _OptionalFlag(1, "expert tensors stay on the GPU"),
    FLAG_MOE_CACHE_MIB: _OptionalFlag(1, "no expert cache sits on the GPU"),
    FLAG_CACHE_REUSE: _OptionalFlag(1, "a resent prompt is reprocessed after its first change"),
    FLAG_NO_WEBUI: _OptionalFlag(0, "the engine serves its web page"),
    _FLAG_THREADS: _OptionalFlag(1, "the engine picks its own thread count"),
    "--jinja": _OptionalFlag(0, "the model's chat template is not applied"),
    "--reasoning-format": _OptionalFlag(1, "reasoning text stays in the answer"),
    "--no-prefill-assistant": _OptionalFlag(0, "a trailing assistant message is continued"),
    FLAG_REASONING_BUDGET_MESSAGE: _OptionalFlag(
        1, "a reasoning limit stops the thinking without a sentence"
    ),
    _FLAG_POOLING: _OptionalFlag(1, "the model's own pooling applies"),
    FLAG_KV_UNIFIED: _OptionalFlag(0, "the slots keep separate KV caches"),
    FLAG_NO_CONTEXT_SHIFT: _OptionalFlag(0, "the engine keeps its own context shift default"),
    FLAG_SSE_PING: _OptionalFlag(1, "a prefill with no output for 120 s ends the chat stream"),
    FLAG_CTX_CHECKPOINTS: _OptionalFlag(1, "each slot keeps the engine's default checkpoints"),
    FLAG_CACHE_RAM: _OptionalFlag(1, "the prompt cache keeps the engine's default size"),
    FLAG_SPEC_TYPE: _OptionalFlag(1, "no speculative decoding runs"),
}


@functools.lru_cache(maxsize=256)
def _warn_once(message: str) -> None:
    log.warning("%s", message)


def _drop_unlisted_flags(binary: Path, args: list[str]) -> list[str]:
    """*args* without the optional flags *binary*'s ``--help`` does not list, with their values.

    A build that prints no help is not judged: its flags stay, since no evidence
    says they are missing. Each dropped flag is logged once for each binary.
    """
    help_text = engine_help(binary)
    if not help_text.strip():
        _warn_once(f"{binary} printed no --help text; its optional flags are sent unchecked")
        return args
    kept: list[str] = []
    skip = 0
    for at, arg in enumerate(args):
        if skip:
            skip -= 1
            continue
        optional = _OPTIONAL_FLAGS.get(arg)
        if optional is None:
            kept.append(arg)
            continue
        missing = _unlisted(help_text, arg, args[at + 1 : at + 1 + optional.values])
        if missing is None:
            kept.append(arg)
            continue
        skip = optional.values
        _warn_once(f"{binary} does not list {missing}; launching without it, so {optional.effect}")
    return kept


def _unlisted(help_text: str, flag: str, values: list[str]) -> str | None:
    """What the help text lacks for *flag* and its *values*: the flag, the type, or nothing."""
    if not help_lists_option(help_text, flag):
        return flag
    if flag == FLAG_SPEC_TYPE and not help_lists_value(help_text, flag, values[0].split(":", 1)[0]):
        return f"{flag} {values[0]}"
    return None


class RankPoolingMissingError(ProviderError):
    """A rank-pooled reranker was asked of a build whose help lists no ``--pooling``."""


def _require_rank_pooling(binary: Path, spec: RoleServerSpec) -> None:
    """Refuse a rank-pooled reranker on a build whose ``--help`` lists no ``--pooling``.

    Without rank pooling the engine returns no real relevance scores. A build that
    prints no help is not judged.
    """
    if spec.role is not WorkerRole.RERANK or _FLAG_POOLING not in spec.extra_args:
        return
    help_text = engine_help(binary)
    if help_text.strip() and not help_lists_option(help_text, _FLAG_POOLING):
        raise for_client(
            RankPoolingMissingError(
                f"The engine build {binary} does not list {_FLAG_POOLING}, so it cannot score "
                f"rerank results. Install an engine build that lists {_FLAG_POOLING}, "
                "or use the LLM reranker type.",
                kind=ProviderErrorKind.BAD_REQUEST,
            ),
            "This engine build cannot score rerank results. Install an engine build that lists "
            "--pooling, or use the LLM reranker type.",
        )


def _placed_weight_args(expert_offload: tuple[str, ...], lazy_read: bool) -> list[str]:
    """The flags that keep weights off the card or on the disk."""
    args: list[str] = []
    if expert_offload:
        args += [FLAG_OVERRIDE_TENSOR, override_tensor_value(expert_offload)]
    if lazy_read:
        args += [FLAG_LAZY_MODE, _LAZY_AUTO]
    return args


def build_server_argv(
    *,
    binary: Path,
    spec: RoleServerSpec,
    model_path: Path,
    devices: tuple[int, ...],
    device_names: tuple[str, ...] = (),
    n_gpu_layers: int,
    slots: int,
    ctx_per_slot: int,
    tensor_split: tuple[int, ...] = (),
    mmproj: Path | None = None,
    flash_attn: str | None = None,
    cache_type: str | None = None,
    batch_size: int | None = None,
    ubatch_size: int | None = None,
    no_mmap: bool = False,
    expert_offload: tuple[str, ...] = (),
    lazy_read: bool = False,
    moe_cache_mib: int | None = None,
    cache_reuse: int | None = None,
    memory_endpoint: bool = False,
    fit_target_mib: tuple[int, ...] = (),
    kv_unified_per_slot: int | None = None,
    cache_ram_mib: int | None = None,
    ctx_checkpoints: int | None = None,
    spec_type: str | None = None,
) -> list[str]:
    """Assemble the llama-server command line for one instance, minus ``--port``.

    ``--ctx-size`` is the per-slot context times the slot count, since
    llama-server divides total context across parallel slots. ``expert_offload``
    holds the tensor-name patterns that stay in system memory; they go out as one
    ``--override-tensor`` value, the same one the memory estimate is given.
    ``lazy_read`` sends ``--lazy-mode auto``: the engine reads its large marked tensors
    from disk.
    ``memory_endpoint`` is set only for a binary whose ``--help`` advertises
    ``--memory`` (readback.supports_memory_readback): a stock engine dies at
    launch on the unknown flag. ``no_mmap`` sends the no-mmap flag the binary's
    ``--help`` lists, or nothing when it lists neither. ``fit_target_mib`` is
    the memory the engine's own fit leaves free on each device, in
    ``--device`` order.
    ``kv_unified_per_slot`` makes the slots share one KV pool, each slot capped
    at that window. Every argv carries ``--no-context-shift`` when the binary's
    ``--help`` lists it. ``cache_ram_mib`` and ``ctx_checkpoints`` bound the engine's
    prompt cache and the context checkpoints of each slot; each stays absent when unset.
    ``ubatch_size`` raises only ``--ubatch-size``; ``batch_size`` raises both. The expert
    cache flag follows an expert offload only, and ``cache_reuse`` is one chunk size.
    Every argv carries ``--no-webui`` when the binary's ``--help`` lists it.
    ``spec_type`` is the one ``--spec-type`` value to send; the pair stays out when the binary's
    ``--help`` does not list the flag or the type.
    """
    argv = [
        str(binary),
        "--model",
        str(model_path),
        "--host",
        _HOST,
        "--n-gpu-layers",
        str(n_gpu_layers),
        "--parallel",
        str(slots),
        "--cont-batching",
        "--ctx-size",
        str(ctx_per_slot * slots),
    ]
    optional: list[str] = []
    optional += _thread_args()
    optional += attention_args(flash_attn, cache_type)
    if batch_size is not None:
        optional += [FLAG_BATCH_SIZE, str(batch_size), FLAG_UBATCH_SIZE, str(batch_size)]
    elif ubatch_size is not None:
        optional += [FLAG_UBATCH_SIZE, str(ubatch_size)]
    if mmproj is not None:  # vision: the CLIP/mtmd projector sidecar
        optional += [FLAG_MMPROJ, str(mmproj)]
    if device_names:
        # Names as --list-devices prints them, which is the space they were parsed
        # from. The Vulkan visible-devices variable takes RAW loader indices
        # instead, so re-emitting parsed ordinals into it silently changes index
        # space, and setting it also turns off ggml's own type filter, support
        # check and same-UUID dedup. This keeps all of that active.
        optional += [FLAG_DEVICE, ",".join(device_names)]
    if len(devices) > 1 and tensor_split:
        # Only a ratio the planner actually chose. Inventing an even one for a
        # group that did not choose disables the engine's own fit: it aborts the
        # fit pass when tensor_split is user-set, and a negative n_gpu_layers
        # then means every layer. The one group that arrives without a ratio is
        # the tight placement, whose whole promise is that the engine keeps what
        # fits and spills the rest, so an invented split turns that promise into
        # a load-time out-of-memory.
        optional += ["--tensor-split", ",".join(str(r) for r in tensor_split)]
    if no_mmap:
        optional += _no_mmap_args(binary)
    optional += _placed_weight_args(expert_offload, lazy_read)
    optional += _fit_and_kv_pool_args(fit_target_mib, kv_unified_per_slot)
    optional += _host_cache_args(cache_ram_mib, ctx_checkpoints)
    if memory_endpoint:
        from lilbee.providers.fleet.readback import MEMORY_FLAG

        optional += [MEMORY_FLAG]
    optional += [FLAG_NO_CONTEXT_SHIFT]
    optional += list(spec.extra_args)
    optional += [FLAG_SSE_PING, SSE_PING_SECONDS]
    if spec_type is not None:
        optional += [FLAG_SPEC_TYPE, spec_type]
    optional += _reuse_and_ui_args(moe_cache_mib if expert_offload else None, cache_reuse)
    _require_rank_pooling(binary, spec)
    return argv + _drop_unlisted_flags(binary, optional)

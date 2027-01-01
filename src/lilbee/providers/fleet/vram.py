"""gguf-parser-backed, UMA-aware memory estimation for one llama-server instance.

See docs/internals/engine.md (VRAM estimation).
"""

from __future__ import annotations

import json
import math
import subprocess
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, cast

from lilbee.catalog.header_probe import SPLIT_GGUF_NAME
from lilbee.core.client_text import for_client
from lilbee.core.config import Config
from lilbee.core.config.enums import KV_CACHE_TYPE_BYTES, KvCacheType
from lilbee.providers.base import ProviderError, ProviderErrorKind
from lilbee.providers.fleet.adapters import (
    FLAG_BATCH_SIZE,
    FLAG_OVERRIDE_TENSOR,
    FLAG_UBATCH_SIZE,
    override_tensor_value,
)
from lilbee.providers.fleet.binary import resolve_gguf_parser
from lilbee.providers.fleet.devices import MIB
from lilbee.providers.fleet.proc import run_bounded
from lilbee.providers.gguf_meta import (
    parser_run_failed,
    remember_failed_run,
    starts_with_gguf_magic,
)

# gguf-parser CLI flags (the batch flags are shared with the llama-server argv builder).
_FLAG_PATH = "--path"
_FLAG_CTX = "--ctx-size"
_FLAG_PARALLEL = "--parallel"
_FLAG_GPU_LAYERS = "--gpu-layers"
# The parser refuses llama.cpp's auto layer count (-1) and every value below -2;
# its value for a full offload is -2. Every negative setting maps to it.
_PARSER_GPU_LAYERS_ALL = -2
_FLAG_CACHE_K = "--cache-type-k"
_FLAG_CACHE_V = "--cache-type-v"
_FLAG_MMPROJ = "--mmproj-path"
_FLAG_FLASH = "--flash-attention"
_FLAG_NO_FLASH = "--no-flash-attention"
_FLAG_TENSOR_SPLIT = "--tensor-split"
_FLAG_SPLIT_MODE = "--split-mode"
_SPLIT_MODE_LAYER = "layer"
_FLAG_JSON = "--json"
_FLAG_RAW = "--raw"

# The raw header lists each tensor with its ggml type id and shape. The llama.cpp CPU
# build repacks two-dimensional Q4_0, Q4_K and IQ4_NL tensors into an anonymous copy
# (measured on an AVX2 host; other quant types stay in the mapped file).
_KEY_TENSOR_INFOS = "tensorInfos"
_KEY_TENSOR_NAME = "name"
_KEY_TENSOR_TYPE = "type"
_KEY_TENSOR_DIMS = "nDimensions"
_KEY_TENSOR_SHAPE = "dimensions"
_REPACKED_TYPES = frozenset({2, 12, 20})
_MATRIX_DIMS = 2

# The raw header's metadata list; an array value reports its length under "len".
_KEY_HEADER = "header"
_KEY_HEADER_KV = "metadataKV"
_KEY_HEADER_KEY = "key"
_KEY_HEADER_VALUE = "value"
_KEY_ARRAY_LEN = "len"
_KEY_ARRAY_ITEMS = "array"
_GGUF_ARCH = "general.architecture"
_GGUF_HEADS = "attention.head_count"
_GGUF_KV_HEADS = "attention.head_count_kv"
_GGUF_TOKENS = "tokenizer.ggml.tokens"

# gguf-parser JSON keys: the per-instance footprint lives under estimate.items
# (v0.24.x) or estimate.memory (upstream's post-v0.24.1 rename of the same list).
_KEY_ESTIMATE = "estimate"
_KEY_ITEMS = "items"
_KEY_MEMORY = "memory"
_KEY_RAM = "ram"
_KEY_VRAMS = "vrams"
_KEY_UMA = "uma"
_KEY_NONUMA = "nonuma"
_KEY_METADATA = "metadata"
_KEY_FILE_SIZE = "fileSize"

# gguf-parser JSON keys under "architecture" that size one context checkpoint: the
# sliding-window part of one sequence's KV cache, and the state of a recurrent layer.
_KEY_ARCHITECTURE = "architecture"
_ARCH_BLOCKS = "blockCount"
_ARCH_HEADS = "attentionHeadCount"
_ARCH_KV_HEADS = "attentionHeadCountKV"
_ARCH_KEY_LENGTH = "attentionKeyLength"
_ARCH_VALUE_LENGTH = "attentionValueLength"
_ARCH_WINDOW = "attentionSlidingWindow"
_ARCH_WINDOW_LAYERS = "attentionSlidingWindowLayers"
_ARCH_RECURRENT = "attentionRecurrent"
_ARCH_HYBRID = "attentionHybrid"
_ARCH_SSM_CONV = "ssmConvolutionKernel"
_ARCH_SSM_INNER = "ssmInnerSize"
_ARCH_SSM_STATE = "ssmStateSize"
_ARCH_SSM_GROUPS = "ssmGroupCount"
_RECURRENT_STATE_ELEMENT_BYTES = 4
"""llama.cpp holds the recurrent state in f32."""

_PARSE_TIMEOUT_S = 60
# Bounded wait for a timed-out parser to die before abandoning it (matches the
# device probe): a parser wedged in driver I/O must not hang the warm-up thread.
_PARSE_KILL_WAIT_S = 5.0
# Sized for a whole plan on a wide box, not for one sweep. The ratio ladder and
# the context bisection key separately (the key carries ctx), and slot fitting
# adds more, so an eight-GPU chat split touches on the order of a hundred keys.
# Too small and the winning candidate's keys are evicted before the launch reads
# them back, which spawns gguf-parser again to recompute what was just measured.
_CACHE_SIZE = 256

# The free memory llama-server's own fit leaves on a card when ``--fit-target`` is not given.
ENGINE_FIT_MARGIN_MIB = 1024
_DEFAULT_USABLE_SHARE: float = Config.model_fields["usable_vram_fraction"].default


def share_kept_free(card_bytes: int) -> float:
    """Bytes a usable share below the default keeps free on a card of *card_bytes*, else 0.

    It reads the size of the card, never its free memory, so each reload gives the same figure.
    """
    share = usable_vram_fraction()
    return (1 - share) * card_bytes if share < _DEFAULT_USABLE_SHARE else 0.0


def usable_bytes(free_bytes: float, card_bytes: int) -> float:
    """Bytes placement may charge of the *free_bytes* of a card of *card_bytes*."""
    kept_free = free_bytes - share_kept_free(card_bytes)
    return max(0.0, min(free_bytes * usable_vram_fraction(), kept_free))


def free_bytes_for(usable: float, card_bytes: int) -> float:
    """The free bytes of a card of *card_bytes* for which :func:`usable_bytes` is *usable*."""
    return max(usable / usable_vram_fraction(), usable + share_kept_free(card_bytes))


def fit_target_mib(card_bytes: int, reserved_bytes: int = 0) -> int:
    """MiB the engine's fit leaves free on a card of *card_bytes*, given what later roles reserve.

    The launch passes it as ``--fit-target``; placement reads it with no reserve as the margin
    a fit-placed chat leaves, so the two cannot drift.
    """
    kept = max(ENGINE_FIT_MARGIN_MIB, math.ceil(share_kept_free(card_bytes) / MIB))
    return kept + math.ceil(reserved_bytes / MIB)


def usable_vram_fraction() -> float:
    """Share of a card placement may charge.

    Configurable because it decides admission rather than merely tuning it: at
    the default, a host whose chat model lands just over the line is refused chat
    with no way for its owner to say the card has the room.
    """
    from lilbee.core.config import active_config

    return active_config().usable_vram_fraction


@dataclass(frozen=True)
class GgufVramEstimate:
    """One instance's footprint from gguf-parser, for both memory models.

    ``per_device_*`` carry the per-GPU breakdown gguf-parser returns once a
    ``tensor_split`` is supplied. A tensor-split instance OOMs on its busiest card,
    so the planner fits/charges the largest device, never the sum.
    """

    vram_bytes: int
    """Discrete-GPU model: bytes resident in device VRAM (summed over devices)."""
    ram_bytes: int
    """Discrete-GPU model: host RAM bytes (mmap pages, compute buffers)."""
    unified_bytes: int
    """Unified-memory model: the footprint without the mapped weights."""
    mapped_weights_bytes: int = 0
    """Weight file bytes (the parser's file size) that ``unified_bytes`` leaves out."""
    per_device_vram: tuple[int, ...] = ()
    """Discrete-GPU VRAM per device (gguf-parser ``vrams[].nonuma``)."""
    per_device_unified: tuple[int, ...] = ()
    """Unified-memory footprint per device (``vrams[].uma``)."""
    checkpoint_bytes: int | None = 0
    """Host bytes of one context checkpoint of one sequence (:func:`checkpoint_bytes`)."""

    def footprint(self, *, unified: bool) -> int:
        """Total bytes to charge against a shared budget for this memory model."""
        return self.unified_bytes if unified else self.vram_bytes


def estimate_instance_footprint(
    model_path: Path,
    *,
    ctx: int,
    slots: int,
    gpu_layers: int,
    flash_attn: bool,
    kv_cache_type: KvCacheType,
    mmproj_path: Path | None = None,
    tensor_split: tuple[int, ...] = (),
    batch_size: int | None = None,
    ubatch_size: int | None = None,
    expert_offload: tuple[str, ...] = (),
) -> GgufVramEstimate:
    """gguf-parser's UMA-aware footprint for one llama-server instance.

    Pass *tensor_split* (the per-device proportions a multi-GPU instance launches
    with) so gguf-parser reports the real per-device breakdown; without it the
    estimate is single-device and the per-GPU peak that actually OOMs is invisible.
    Pass *batch_size* when the launch raises ``--batch-size``/``--ubatch-size``
    (pooled embed/rerank), so the compute-buffer estimate matches the launch. Pass
    *ubatch_size* when the launch raises only ``--ubatch-size`` (chat on a discrete card).

    With an *mmproj_path* the discrete-GPU number is corrected: gguf-parser's
    nonuma merge overcharges a multimodal projector by roughly 10 GiB of compute
    buffer (v0.24.x and current main), while its unified-memory accounting stays
    accurate, so the projector is re-charged from that side
    (:func:`_corrected_projector_estimate`).
    """

    def run(mmproj: Path | None) -> GgufVramEstimate:
        model_stat = model_path.stat()
        mmproj_stat = mmproj.stat() if mmproj is not None else None
        return _cached_footprint(
            engine_build_identity(),
            str(model_path),
            model_stat.st_mtime_ns,
            model_stat.st_size,
            ctx,
            slots,
            gpu_layers,
            flash_attn,
            kv_cache_type.value,
            str(mmproj) if mmproj is not None else None,
            mmproj_stat.st_mtime_ns if mmproj_stat is not None else 0,
            mmproj_stat.st_size if mmproj_stat is not None else 0,
            tensor_split,
            batch_size,
            ubatch_size,
            expert_offload,
        )

    if mmproj_path is None:
        return run(None)
    with_projector = run(mmproj_path)
    return _corrected_projector_estimate(run(None), with_projector, mmproj_path.stat().st_size)


def _corrected_projector_estimate(
    base: GgufVramEstimate, with_projector: GgufVramEstimate, mmproj_bytes: int
) -> GgufVramEstimate:
    """Charge the projector at its unified-memory delta, floored at its weights.

    The floor covers a mmap-shared projector whose uma delta hides weights that
    still occupy VRAM once offloaded. The charge lands on the first device:
    llama.cpp loads the projector on the main GPU, not across a split.
    """
    projector = max(with_projector.unified_bytes - base.unified_bytes, mmproj_bytes)
    per_device_vram = tuple(
        vram + (projector if i == 0 else 0) for i, vram in enumerate(base.per_device_vram)
    )
    return GgufVramEstimate(
        vram_bytes=base.vram_bytes + projector,
        ram_bytes=with_projector.ram_bytes,
        unified_bytes=with_projector.unified_bytes,
        mapped_weights_bytes=base.mapped_weights_bytes + mmproj_bytes,
        per_device_vram=per_device_vram,
        per_device_unified=with_projector.per_device_unified,
        checkpoint_bytes=base.checkpoint_bytes,
    )


def engine_build_identity() -> str:
    """Which engine build these numbers describe.

    Part of the memo key. The estimate prices what one particular llama-server
    will allocate, and the key held the model, the sizing and the parser's own
    arguments without a trace of that, so swapping the engine kept the previous
    engine's answers.
    """
    from lilbee.providers.fleet.binary import engine_build_id

    return engine_build_id()


@lru_cache(maxsize=_CACHE_SIZE)
def _cached_footprint(
    _engine_id: str,
    path_str: str,
    _mtime_ns: int,
    _size: int,
    ctx: int,
    slots: int,
    gpu_layers: int,
    flash_attn: bool,
    kv_cache_type: str,
    mmproj: str | None,
    _mmproj_mtime_ns: int,
    _mmproj_size: int,
    tensor_split: tuple[int, ...],
    batch_size: int | None,
    ubatch_size: int | None,
    expert_offload: tuple[str, ...],
) -> GgufVramEstimate:
    """Memoised gguf-parser run keyed on engine + path + mtime + file size + sizing.

    The mtime, size and engine args participate in the cache key only; a re-pulled file
    at the same path invalidates automatically because its mtime or size changes, and a
    swapped engine invalidates because its build identity does.
    """
    argv = estimator_argv(
        path_str,
        ctx=ctx,
        slots=slots,
        gpu_layers=gpu_layers,
        flash_attn=flash_attn,
        kv_cache_type=kv_cache_type,
        mmproj=mmproj,
        tensor_split=tensor_split,
        batch_size=batch_size,
        ubatch_size=ubatch_size,
        expert_offload=expert_offload,
    )
    return _parse_estimate(
        _run_parser(argv, path_str),
        path_str,
        kv_element_bytes=KV_CACHE_TYPE_BYTES[KvCacheType(kv_cache_type)],
    )


def estimator_argv(
    path_str: str,
    *,
    ctx: int,
    slots: int,
    gpu_layers: int,
    flash_attn: bool,
    kv_cache_type: str,
    mmproj: str | None,
    tensor_split: tuple[int, ...],
    batch_size: int | None,
    ubatch_size: int | None = None,
    expert_offload: tuple[str, ...] = (),
) -> list[str]:
    """The gguf-parser command line for one instance's sizing parameters.

    ``ctx`` is the per-slot context, as it is for the launch argv, and
    ``--ctx-size`` carries the total across slots. The parser's ``--parallel``
    does not divide the context the way llama-server's does, so the multiply has
    to reach the parser through ``--ctx-size`` or the attention cache is
    under-reserved by the slot count.

    ``--parallel`` is still passed, and it is not inert. A hybrid or recurrent
    model holds a per-sequence recurrent state that scales with the sequence
    count and not with the context, exactly as llama.cpp sizes it, so the parser
    reads the slot count from this flag. Both flags are load-bearing, for
    different halves of the memory.
    """
    argv = [
        str(resolve_gguf_parser()),
        _FLAG_PATH,
        path_str,
        _FLAG_CTX,
        str(ctx * slots),
        _FLAG_PARALLEL,
        str(slots),
        _FLAG_GPU_LAYERS,
        str(_PARSER_GPU_LAYERS_ALL if gpu_layers < 0 else gpu_layers),
        _FLAG_CACHE_K,
        kv_cache_type,
        _FLAG_CACHE_V,
        kv_cache_type,
        _FLAG_FLASH if flash_attn else _FLAG_NO_FLASH,
        _FLAG_JSON,
    ]
    if batch_size is not None:
        # Pooled embed/rerank launch with --batch-size/--ubatch-size raised to the
        # context; the default ubatch (512) would under-estimate their compute buffer.
        argv += [FLAG_BATCH_SIZE, str(batch_size), FLAG_UBATCH_SIZE, str(batch_size)]
    elif ubatch_size is not None:
        argv += [FLAG_UBATCH_SIZE, str(ubatch_size)]
    if tensor_split:
        # The split proportions are gguf-parser's only signal for the device count,
        # so it returns one ``vrams[]`` entry per GPU instead of a single total.
        argv += [
            _FLAG_TENSOR_SPLIT,
            ",".join(str(p) for p in tensor_split),
            _FLAG_SPLIT_MODE,
            _SPLIT_MODE_LAYER,
        ]
    if expert_offload:
        # Without these the estimate charges the GPU for experts the launch keeps
        # in system memory, and the planner sizes slots against a footprint that
        # never materializes.
        argv += [FLAG_OVERRIDE_TENSOR, override_tensor_value(expert_offload)]
    if mmproj is not None:
        argv += [_FLAG_MMPROJ, mmproj]
    return argv


def _run_parser(argv: list[str], path_str: str) -> str:
    """Run gguf-parser, returning its JSON stdout or a user-facing error.

    Every spawn in this module comes through here, so a file that is not a GGUF (a saved
    login page, a truncated download) is named as such and no parser runs. A run that
    ends with an error is remembered for the files it read, so it is not repeated. A run
    that cannot start, times out or is killed runs again.
    """
    if not starts_with_gguf_magic(Path(path_str)):
        raise for_client(
            ProviderError(
                f"Could not size the model '{path_str}': it is not a GGUF file.",
                kind=ProviderErrorKind.BAD_REQUEST,
            ),
            f"Could not size the model '{Path(path_str).name}': it is not a GGUF file.",
        )
    failed = for_client(
        ProviderError(
            f"Could not size the model '{path_str}': the memory estimator failed to run.",
            kind=ProviderErrorKind.SERVER,
        ),
        f"Could not size the model '{Path(path_str).name}': the memory estimator failed to run.",
    )
    files, parser = _files_read(argv, Path(path_str)), Path(argv[0])
    sizing = _FLAG_RAW not in argv
    if parser_run_failed(files, parser, sizing=sizing):
        raise failed
    try:
        stdout, returncode = run_bounded(
            argv, timeout_s=_PARSE_TIMEOUT_S, kill_wait_s=_PARSE_KILL_WAIT_S, label="gguf-parser"
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise failed from exc
    if returncode != 0:
        if returncode > 0:  # a negative code is a signal, which the files do not explain
            remember_failed_run(files, parser, sizing=sizing)
        raise failed
    return stdout


def _files_read(argv: list[str], model_path: Path) -> list[Path]:
    """The files a run of *argv* reads: the model, its other split parts, the projector."""
    files = [model_path]
    split = SPLIT_GGUF_NAME.fullmatch(model_path.name)
    if split is not None and model_path.parent.is_dir():
        parts = (SPLIT_GGUF_NAME.fullmatch(p.name) for p in model_path.parent.iterdir())
        files += sorted(
            model_path.parent / part.string
            for part in parts
            if part is not None and part["prefix"] == split["prefix"]
        )
    if _FLAG_MMPROJ in argv:
        files.append(Path(argv[argv.index(_FLAG_MMPROJ) + 1]))
    return files


def repacked_weight_bytes(model_path: Path, skip: tuple[str, ...] = ()) -> int:
    """Bytes of the weights the llama.cpp CPU build copies into its repacked layout.

    A tensor named in *skip* stays on disk and is not copied.
    """
    stat = model_path.stat()
    return _cached_repacked_bytes(
        engine_build_identity(), str(model_path), stat.st_mtime_ns, stat.st_size, skip
    )


@lru_cache(maxsize=_CACHE_SIZE)
def _cached_repacked_bytes(
    _engine_id: str, path_str: str, _mtime_ns: int, _size: int, skip: tuple[str, ...]
) -> int:
    """Memoised sum of the matrix tensors that have a repacked CPU layout."""
    with _readable_tensors(path_str):
        return sum(
            _tensor_size(tensor)
            for tensor in _tensor_table(path_str)
            if tensor[_KEY_TENSOR_TYPE] in _REPACKED_TYPES
            and tensor[_KEY_TENSOR_DIMS] == _MATRIX_DIMS
            and not (skip and tensor[_KEY_TENSOR_NAME] in skip)
        )


def tensor_bytes(model_path: Path, name: str) -> int:
    """Bytes of the tensor *name* in a GGUF file or split set; 0 when it has none."""
    stat = model_path.stat()
    return _cached_tensor_bytes(
        engine_build_identity(), str(model_path), stat.st_mtime_ns, stat.st_size, name
    )


@lru_cache(maxsize=_CACHE_SIZE)
def _cached_tensor_bytes(
    _engine_id: str, path_str: str, _mtime_ns: int, _size: int, name: str
) -> int:
    """Memoised size of one named tensor from the raw header."""
    with _readable_tensors(path_str):
        return sum(
            _tensor_size(tensor)
            for tensor in _tensor_table(path_str)
            if tensor[_KEY_TENSOR_NAME] == name
        )


def _tensor_table(path_str: str) -> list[dict[str, Any]]:
    """The parser's raw tensor list; the first shard of a split set lists every shard's."""
    argv = [str(resolve_gguf_parser()), _FLAG_PATH, path_str, _FLAG_RAW]
    return cast("list[dict[str, Any]]", json.loads(_run_parser(argv, path_str))[_KEY_TENSOR_INFOS])


def _tensor_size(tensor: Mapping[str, Any]) -> int:
    """Bytes of one raw tensor entry."""
    from gguf.constants import GGML_QUANT_SIZES, GGMLQuantizationType

    block, type_size = GGML_QUANT_SIZES[GGMLQuantizationType(tensor[_KEY_TENSOR_TYPE])]
    return int(math.prod(tensor[_KEY_TENSOR_SHAPE]) // block * type_size)


@contextmanager
def _readable_tensors(path_str: str) -> Iterator[None]:
    """Name a tensor table the reader cannot take as a user-facing error."""
    try:
        yield
    except (ValueError, KeyError, TypeError) as exc:
        raise for_client(
            ProviderError(
                f"Could not size the model '{path_str}': the estimator returned unreadable output.",
                kind=ProviderErrorKind.SERVER,
            ),
            f"Could not size the model '{Path(path_str).name}': the estimator returned unreadable "
            "output.",
        ) from exc


@dataclass(frozen=True)
class AttentionShape:
    """The header fields the CPU score and logits terms read.

    A per-layer header (a hybrid recurrent model) gives the largest count of any layer, which is
    what one layer's score matrix needs, and sets ``per_layer``.
    """

    heads: int
    kv_heads: int
    vocab: int
    per_layer: bool = False


def attention_shape(model_path: Path) -> AttentionShape | None:
    """Head counts and vocabulary size of a GGUF file; None when the header lacks either."""
    stat = model_path.stat()
    return _cached_attention_shape(
        engine_build_identity(), str(model_path), stat.st_mtime_ns, stat.st_size
    )


def _shape_from_entries(entries: dict[str, object]) -> AttentionShape | None:
    """The shape, or None when a head count or the vocabulary is absent or unreadable."""
    arch = entries.get(_GGUF_ARCH)
    heads = _layer_maximum(entries.get(f"{arch}.{_GGUF_HEADS}"))
    kv_heads = _layer_maximum(entries.get(f"{arch}.{_GGUF_KV_HEADS}"))
    tokens = entries.get(_GGUF_TOKENS)
    if heads is None or kv_heads is None or not isinstance(tokens, dict):
        return None
    return AttentionShape(
        heads=heads[0],
        kv_heads=kv_heads[0],
        vocab=int(tokens[_KEY_ARRAY_LEN]),
        per_layer=heads[1] or kv_heads[1],
    )


def _layer_maximum(value: object) -> tuple[int, bool] | None:
    """A head count and whether it was per layer; None when it is absent or unreadable.

    The raw header is untyped JSON: a scalar count is a number, a per-layer count is an array
    object that lists one count per layer (zero on a layer without attention).
    """
    if isinstance(value, int):
        return value, False
    layers = value.get(_KEY_ARRAY_ITEMS) if isinstance(value, dict) else None
    if not (isinstance(layers, list) and layers and all(isinstance(n, int) for n in layers)):
        return None
    return max(layers), True


@lru_cache(maxsize=_CACHE_SIZE)
def _cached_attention_shape(
    _engine_id: str, path_str: str, _mtime_ns: int, _size: int
) -> AttentionShape | None:
    """Memoised head counts and vocabulary length from the raw header."""
    argv = [str(resolve_gguf_parser()), _FLAG_PATH, path_str, _FLAG_RAW]
    try:
        entries = {
            entry[_KEY_HEADER_KEY]: entry[_KEY_HEADER_VALUE]
            for entry in json.loads(_run_parser(argv, path_str))[_KEY_HEADER][_KEY_HEADER_KV]
        }
        return _shape_from_entries(entries)
    except (ValueError, KeyError, TypeError) as exc:
        raise for_client(
            ProviderError(
                f"Could not size the model '{path_str}': the estimator returned unreadable output.",
                kind=ProviderErrorKind.SERVER,
            ),
            f"Could not size the model '{Path(path_str).name}': the estimator returned unreadable "
            "output.",
        ) from exc


def _count(value: object) -> int:
    """A whole, non-negative header count; 0 when absent or not a number."""
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else 0


def checkpoint_bytes(architecture: Mapping[str, object], kv_element_bytes: float) -> int | None:
    """Host bytes of one context checkpoint of one sequence, from the parser's architecture.

    llama-server copies the sliding-window part of a sequence's KV cache, and the state of
    each recurrent layer, into host memory at each checkpoint. The window part is the
    windowed layers x KV heads x (key + value length) x *kv_element_bytes* x the window.
    The recurrent part is llama.cpp's f32 conv and SSM state, charged on every block: a
    hybrid model's split is not in the header, so this over-counts. 0 for a model with
    neither. ``None`` when the model has either but the header lacks a field to size it.
    """
    blocks = _count(architecture.get(_ARCH_BLOCKS))
    window = _count(architecture.get(_ARCH_WINDOW))
    total = 0
    if window:
        layers = architecture.get(_ARCH_WINDOW_LAYERS)
        windowed = sum(1 for on in layers if on) if isinstance(layers, list) else blocks
        kv_heads = _count(architecture.get(_ARCH_KV_HEADS)) or _count(architecture.get(_ARCH_HEADS))
        key = _count(architecture.get(_ARCH_KEY_LENGTH))
        value = _count(architecture.get(_ARCH_VALUE_LENGTH))
        if not (windowed and kv_heads and key and value):
            return None
        total += int(windowed * kv_heads * (key + value) * window * kv_element_bytes)
    if architecture.get(_ARCH_RECURRENT) or architecture.get(_ARCH_HYBRID):
        conv = _count(architecture.get(_ARCH_SSM_CONV))
        inner = _count(architecture.get(_ARCH_SSM_INNER))
        state = _count(architecture.get(_ARCH_SSM_STATE))
        groups = _count(architecture.get(_ARCH_SSM_GROUPS))
        if not (blocks and conv and inner and state):
            return None
        per_layer = (conv - 1) * (inner + 2 * groups * state) + state * inner
        total += blocks * per_layer * _RECURRENT_STATE_ELEMENT_BYTES
    return total


def _parse_estimate(
    stdout: str, path_str: str, *, kv_element_bytes: float = KV_CACHE_TYPE_BYTES[KvCacheType.F16]
) -> GgufVramEstimate:
    """Parse gguf-parser JSON into a UMA-aware footprint.

    Accepts both estimate payload keys: ``items`` (the pinned v0.24.x releases)
    and ``memory`` (upstream renamed the key after v0.24.1), so an engine built
    past the pin still sizes instead of failing every launch plan.
    *kv_element_bytes* is the KV cache type the estimate ran with, for the checkpoint size.
    """
    try:
        report = json.loads(stdout)
        estimate = report[_KEY_ESTIMATE]
        item = (estimate.get(_KEY_ITEMS) or estimate[_KEY_MEMORY])[0]
        ram = item[_KEY_RAM]
        vrams = item[_KEY_VRAMS]
        per_device_vram = tuple(int(v[_KEY_NONUMA]) for v in vrams)
        per_device_unified = tuple(int(v[_KEY_UMA]) for v in vrams)
        return GgufVramEstimate(
            vram_bytes=sum(per_device_vram),
            ram_bytes=int(ram[_KEY_NONUMA]),
            unified_bytes=int(ram[_KEY_UMA]) + sum(per_device_unified),
            mapped_weights_bytes=int((report.get(_KEY_METADATA) or {}).get(_KEY_FILE_SIZE, 0)),
            per_device_vram=per_device_vram,
            per_device_unified=per_device_unified,
            checkpoint_bytes=checkpoint_bytes(
                report.get(_KEY_ARCHITECTURE) or {}, kv_element_bytes
            ),
        )
    except (ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
        raise for_client(
            ProviderError(
                f"Could not size the model '{path_str}': unexpected estimator output "
                f"({type(exc).__name__}: {exc}).",
                kind=ProviderErrorKind.SERVER,
            ),
            f"Could not size the model '{Path(path_str).name}': unexpected estimator output.",
        ) from exc

"""GGUF metadata helpers: header reads, mmproj sidecar lookup, projector type.

Reads GGUF headers with the standalone ``gguf`` parser (no native binding), so
metadata is available to any provider without loading a model into the engine.
"""

from __future__ import annotations

import contextlib
import functools
import hashlib
import json
import logging
import math
import os
import subprocess
import threading
import time
from collections.abc import Callable, Sequence
from enum import StrEnum
from pathlib import Path
from typing import Any, NamedTuple, TypeVar, cast

from lilbee.catalog.header_probe import GGUF_ARCH_KEY, GGUF_MAGIC
from lilbee.core.client_text import for_client
from lilbee.core.config import active_config
from lilbee.core.file_replace import replace_past_sharing_refusal
from lilbee.providers.base import ProviderError
from lilbee.providers.folder_embed_width import read_folder_config

log = logging.getLogger(__name__)

_HF_BLOBS_DIR_NAME = "blobs"
_HF_SHARD_LEN = 2
_HF_SNAPSHOTS_DIR_NAME = "snapshots"
_HF_REPO_DIR_PREFIX = "models--"
_CLIP_PROJECTOR_TYPE_KEY = "clip.projector_type"
_PROJECTOR_TYPE_FIELD = "projector_type"
_VISION_CONFIG_KEY = "vision_config"
_DEFAULT_ARCH = "llama"
_CHAT_TEMPLATE_KEY = "tokenizer.chat_template"
_RERANK_TEMPLATE_KEY = "tokenizer.chat_template.rerank"
_FILE_TYPE_KEY = "general.file_type"
_NAME_KEY = "general.name"
# Tokenizer keys -> lilbee field names: the facts a cross-encoder's pair layout
# is built from (providers/fleet/rerank_pair.py). "seperator" is llama.cpp's spelling.
_TOKENIZER_FIELDS: dict[str, str] = {
    "tokenizer.ggml.model": "tokenizer_model",
    "tokenizer.ggml.bos_token_id": "bos_token_id",
    "tokenizer.ggml.eos_token_id": "eos_token_id",
    "tokenizer.ggml.seperator_token_id": "sep_token_id",
    "tokenizer.ggml.add_bos_token": "add_bos_token",
    "tokenizer.ggml.add_eos_token": "add_eos_token",
    "tokenizer.ggml.add_sep_token": "add_sep_token",
}

# The sampling values a model file recommends (llama.cpp's general.sampling.* keys)
# -> the name this reader reports them under.
_SAMPLING_FIELDS: dict[str, str] = {
    "general.sampling.temp": "sampling_temperature",
    "general.sampling.top_p": "sampling_top_p",
    "general.sampling.top_k": "sampling_top_k",
    "general.sampling.min_p": "sampling_min_p",
    "general.sampling.penalty_repeat": "sampling_repeat_penalty",
}
# The chat option each reported sampling field fills, with its Python type.
SAMPLING_OPTION_TYPES: dict[str, tuple[str, type]] = {
    "sampling_temperature": ("temperature", float),
    "sampling_top_p": ("top_p", float),
    "sampling_top_k": ("top_k", int),
    "sampling_min_p": ("min_p", float),
    "sampling_repeat_penalty": ("repeat_penalty", float),
}

# The parser reports the parameter count beside the metadata, not inside it. It is kept
# under this name in the scalar map so it travels with the header values.
_PARAMETER_COUNT_KEY = "lilbee.model_parameters"

# Arch-prefixed metadata key suffix -> the lilbee field name it maps to. The
# prefix is the GGUF's general.architecture value (e.g. "qwen3.context_length").
_ARCH_FIELD_SUFFIXES: dict[str, str] = {
    "context_length": "context_length",
    "embedding_length": "embedding_length",
    # Present only when a projection gives vectors of another width than the layers.
    "embedding_length_out": "embedding_length_out",
    "block_count": "block_count",
    "attention.head_count_kv": "head_count_kv",
    "attention.head_count": "head_count",
    "attention.key_length": "key_length",
    "attention.value_length": "value_length",
    # Embedding pooling the model was trained for; absent on most non-embedders.
    "pooling_type": "pooling_type",
    # Routed expert count; present only on MoE models, whose experts offload.
    "expert_count": "expert_count",
    # Multi-token-prediction layers the file carries, counted in block_count too.
    "nextn_predict_layers": "nextn_predict_layers",
}


def train_ctx_from_meta(
    meta: dict[str, str] | None,
    *,
    fallback: int,
    model_path: Path,
) -> int:
    """Resolve ``<arch>.context_length`` from GGUF metadata, clamping junk to ``fallback``.

    Some published GGUFs (nomic-embed, certain Qwen3 and vision builds)
    report ``context_length=0`` in their headers. Passing zero into
    ``Llama(n_ctx=...)`` cascades into ``n_batch=0`` / ``n_ubatch=0``,
    which trips ggml's Vulkan dispatch into undefined behaviour and
    surfaces as STATUS_HEAP_CORRUPTION on Windows. Unparseable values
    and non-positive integers both route to ``fallback``.
    """
    if not meta:
        return fallback
    raw = meta.get("context_length", str(fallback))
    try:
        value = int(raw)
    except (TypeError, ValueError):
        log.warning(
            "GGUF %s has unparseable context_length=%r; using %d",
            model_path.name,
            raw,
            fallback,
        )
        return fallback
    if value <= 0:
        log.warning(
            "GGUF %s reports context_length=%d; using %d to avoid n_batch=0 crash",
            model_path.name,
            value,
            fallback,
        )
        return fallback
    return value


class _Part(StrEnum):
    """A part of a parser report that a read needs."""

    KEY_LIST = "key list"
    TENSOR_TABLE = "tensor table"


_METADATA_CACHE: dict[tuple[str, int, int], dict[str, str] | None] = {}
_METADATA_CACHE_LOCK = threading.Lock()
# Files with no answer, each with the identity of the program that ran. The part
# is None when the run failed, else the part of the report that was unreadable.
_NO_ANSWER: dict[tuple[tuple[str, int, int], _Part | None], str] = {}
_FAILED_RUNS: dict[tuple[tuple[tuple[str, int, int] | None, ...], bool], str] = {}

# Bump when the extracted field set changes, or when the reader does, so old
# entries are ignored rather than served stale. Version 2 reads through
# gguf-parser: entries written by version 1 recorded "no metadata" for files
# whose tensor type gguf-py did not know, and the key is (path, mtime, size),
# so an unchanged file would keep serving that answer after the upgrade.
# Version 3: reads made with no parser, or where the parser did not run, were
# cached as "no metadata" and indistinguishable from the parser's own answer.
# Version 4: the tokenizer fields of the rerank pair layout.
# Version 5: the general.sampling.* values.
# Version 6: the parameter count.
# Version 7: the count of multi-token-prediction layers.
# Version 8: the rerank template.
# Version 9: rejected files and files that could not be opened were cached as "no metadata".
# Version 10: the projector type.
# Version 11: the output width of an embedding model.
_DISK_CACHE_VERSION = 11
_DISK_CACHE_DIRNAME = "gguf-meta"
# Distinguishes "no entry on disk" from a cached "this file has no metadata".
_DISK_MISS = object()


def _disk_cache_file(key: tuple[str, int, int]) -> Path | None:
    """Where *key*'s metadata is cached on disk, or None if no state dir works."""
    from lilbee.core.system import default_cache_dir

    digest = hashlib.sha256(
        "\0".join(str(part) for part in (_DISK_CACHE_VERSION, *key)).encode()
    ).hexdigest()
    try:
        # A cache dir, not the state dir: losing this costs a re-parse, never a
        # lost handle on a running engine.
        return default_cache_dir() / _DISK_CACHE_DIRNAME / f"{digest}.json"
    except OSError:  # pragma: no cover - unwritable/undiscoverable state dir
        return None


def _disk_cache_load(key: tuple[str, int, int]) -> object:
    """The cached metadata for *key*, or ``_DISK_MISS`` when not usable."""
    path = _disk_cache_file(key)
    if path is None:
        return _DISK_MISS
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return _DISK_MISS
    if not isinstance(payload, dict) or "metadata" not in payload:
        return _DISK_MISS
    meta = payload["metadata"]
    if meta is None:
        return None
    if not isinstance(meta, dict) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in meta.items()
    ):
        return _DISK_MISS
    return meta


def _disk_cache_store(key: tuple[str, int, int], result: dict[str, str] | None) -> None:
    """Persist *result* for *key*; best effort, a failure just costs a re-parse."""
    path = _disk_cache_file(key)
    if path is None:
        return
    with contextlib.suppress(OSError, TypeError, ValueError):
        path.parent.mkdir(parents=True, exist_ok=True)
        # Write-then-rename so a concurrent reader never sees a half-written file.
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        try:
            tmp.write_text(json.dumps({"metadata": result}), encoding="utf-8")
            replace_past_sharing_refusal(tmp, path)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise


def _file_key(model_path: Path) -> tuple[str, int, int] | None:
    """The identity of the file at *model_path*, or None when it cannot be statted."""
    try:
        stat = model_path.stat()
    except OSError:
        return None
    return str(model_path), stat.st_mtime_ns, stat.st_size


def read_gguf_metadata(model_path: Path, *, install: bool = True) -> dict[str, str] | None:
    """Read header metadata from a GGUF file with the engine's own parser.

    Cached by ``(path, mtime, size)`` in memory and on disk. The read itself is
    cheap now that it goes through gguf-parser, which reports an array as a type
    and a length rather than its contents; what the cache saves is the process
    spawn, and planning reads the same model several times per fleet build.
    Keying on mtime and size means an edited or replaced file re-reads. Returns a
    copy so callers can't mutate the shared entry.

    Only an answer from the parser is saved. With *install* False a missing
    parser is neither downloaded nor waited for.
    """
    key = _file_key(model_path)
    if key is not None:
        with _METADATA_CACHE_LOCK:
            if key in _METADATA_CACHE:
                cached = _METADATA_CACHE[key]
                return dict(cached) if cached is not None else None
        from_disk = _disk_cache_load(key)
        if from_disk is not _DISK_MISS:
            entry = cast("dict[str, str] | None", from_disk)
            with _METADATA_CACHE_LOCK:
                _METADATA_CACHE[key] = entry
            return dict(entry) if entry is not None else None
    result = _read_gguf_metadata_uncached(model_path, install)
    if isinstance(result, _Unanswered):
        return None
    if key is not None:
        with _METADATA_CACHE_LOCK:
            _METADATA_CACHE[key] = result
        _disk_cache_store(key, result)
    return dict(result) if result is not None else None


def gguf_embedding_width(meta: dict[str, str] | None) -> int | None:
    """The length of the vectors the engine returns for a GGUF model, or None when unstated.

    As in llama.cpp, ``embedding_length_out`` wins when it is above zero, else the
    width is ``embedding_length``, the inner size of the model.
    """
    for name in ("embedding_length_out", "embedding_length"):
        raw = (meta or {}).get(name, "")
        if raw.isdecimal() and int(raw) > 0:
            return int(raw)
    return None


def file_sampling_options(meta: dict[str, str] | None) -> dict[str, float | int]:
    """The chat options a model file's ``general.sampling.*`` keys set, by lilbee's option names.

    A value the file wrote that does not read as its type is left out.
    """
    options: dict[str, float | int] = {}
    for field_name, (option, kind) in SAMPLING_OPTION_TYPES.items():
        raw = (meta or {}).get(field_name)
        if raw is None:
            continue
        try:
            number = float(raw)
            if not math.isfinite(number):
                raise ValueError(raw)
            options[option] = number if kind is float else int(number)
        except ValueError:
            log.debug("Ignoring unreadable GGUF sampling value %s=%r", field_name, raw)
    return options


# Array values report as ``{type, len, startOffset}`` rather than their contents,
# so a 151k-token vocabulary costs nothing to skip. Only scalars are read here.
_PARSER_ARRAY_VALUE_TYPE = 9
# GGUF string value type, in both readers' numbering.
_GGUF_STRING_VALUE_TYPE = 8
_PARSER_TIMEOUT_SECONDS = 60.0
_PARSER_KILL_WAIT_SECONDS = 5.0
_PARSER_LABEL = "gguf-parser"
# How long a search that found no parser stands in for the next one.
_SEARCH_PAUSE_S = 10.0


class _Scalar(NamedTuple):
    """One scalar metadata value, and whether the file typed it as a string.

    A caller that wants text out of a field the file wrote as an integer is
    reading a malformed file, so the type travels with the value rather than
    being inferred from how the digits look.
    """

    text: str
    is_string: bool


class _Unanswered:
    """The parser gave no answer, so there is nothing to cache."""


_Read = TypeVar("_Read")


def _installed_parser() -> Path | None:
    """The installed parser download, looked up in its one folder."""
    from lilbee.providers.fleet.binary import EngineTool, installed_download

    return installed_download(EngineTool.GGUF_PARSER)


def _program_identity(parser: Path) -> str:
    """The location and file identity of the parser program."""
    from lilbee.providers.fleet.binary import binary_signature

    return f"{parser}@{binary_signature(parser)}"


def _find_parser(install: bool) -> Path | None:
    """The parser a read runs; with *install* False only one that is already here."""
    if install:
        return _parser_search.find()
    from lilbee.providers.fleet.binary import EngineTool, present_helper

    return present_helper(EngineTool.GGUF_PARSER)


def forget_failed_runs() -> None:
    """Drop the remembered runs that failed, so each file is tried again."""
    _NO_ANSWER.clear()
    _FAILED_RUNS.clear()


def parser_run_failed(files: Sequence[Path], parser: Path, *, sizing: bool) -> bool:
    """Whether an earlier run of *parser* on these *files* failed."""
    return _FAILED_RUNS.get((tuple(map(_file_key, files)), sizing)) == _program_identity(parser)


def remember_failed_run(files: Sequence[Path], parser: Path, *, sizing: bool) -> None:
    """Keep a failed run until one of *files* or the program changes, or an install runs."""
    _FAILED_RUNS[(tuple(map(_file_key, files)), sizing)] = _program_identity(parser)


class _ParserSearch:
    """Finds the parser; a search that found none is not repeated for a short time.

    An installed download ends that time at once.
    """

    def __init__(self) -> None:
        self._missed_at: dict[Path, float] = {}

    def find(self) -> Path | None:
        from lilbee.providers.fleet.binary import resolve_gguf_parser

        models_dir = active_config().models_dir
        missed_at = self._missed_at.get(models_dir)
        if (
            missed_at is not None
            and time.monotonic() - missed_at < _SEARCH_PAUSE_S
            and _installed_parser() is None
        ):
            return None
        try:
            parser = resolve_gguf_parser()
        except Exception as exc:
            log.debug("No gguf-parser: %s", exc)
            self._missed_at[models_dir] = time.monotonic()
            return None
        self._missed_at.pop(models_dir, None)
        return parser


_parser_search = _ParserSearch()


def starts_with_gguf_magic(path: Path) -> bool:
    """Whether the file opens with the GGUF magic; the registry stores blobs with no suffix."""
    try:
        with path.open("rb") as handle:
            return handle.read(len(GGUF_MAGIC)) == GGUF_MAGIC
    except OSError:
        return False


@functools.lru_cache(maxsize=256)
def _warn_not_gguf(model_path: Path) -> None:
    """Warn once that *model_path* is left unread for want of the GGUF magic."""
    log.warning("Not reading %s: it does not start with the GGUF magic bytes", model_path)


def _read_report(
    model_path: Path,
    part: _Part,
    extract: Callable[[dict[str, Any]], _Read],
    install: bool = True,
) -> _Read | _Unanswered:
    """What *extract* reads from the engine parser's report for *model_path*.

    Returns ``_Unanswered`` when there is no parser to ask, when the parser did not
    run or printed no header report, when *extract* cannot read *part* of the report,
    or when the file does not open with the GGUF magic and the parser is not asked.
    A failed run on a file, or an unreadable *part*, is remembered in this process
    until the program or the file changes, or an install runs. A failed run answers
    every part; an unreadable part leaves the other parts readable. The metadata
    reads in lilbee come through here, and the estimator's spawns in
    ``fleet/vram.py`` check the same magic, so a file that is not a GGUF (a saved
    login page, a truncated download) never reaches a parser.

    gguf-parser is a pinned release with its own reader of tensor types. gguf-py carries its own
    table and trails llama.cpp: a Q2_0 file (tensor type 42) that the engine
    loads makes ``GGUFReader`` raise while it builds tensor descriptors nothing
    here reads, and every field in the file becomes unreadable with it.
    """
    if not starts_with_gguf_magic(model_path):
        _warn_not_gguf(model_path)
        return _Unanswered()
    parser = _find_parser(install)
    if parser is None:
        return _Unanswered()
    key = _file_key(model_path)
    program = _program_identity(parser)
    if key is not None and program in (_NO_ANSWER.get((key, None)), _NO_ANSWER.get((key, part))):
        return _Unanswered()
    report = _run_parser(parser, model_path)
    unread = None
    if report is not None:
        try:
            return extract(report)
        except (KeyError, TypeError) as exc:
            log.warning(
                "gguf-parser returned unreadable output for %s: no %s (%r)", model_path, part, exc
            )
            unread = part
    if key is not None:
        _NO_ANSWER[(key, unread)] = program
    return _Unanswered()


def _run_parser(parser: Path, model_path: Path) -> dict[str, Any] | None:
    """One run of *parser* on *model_path*: its report, or None when the run failed."""
    from lilbee.providers.fleet.proc import run_bounded

    try:
        # merge_stderr stays off: the caller parses stdout as JSON.
        out, code = run_bounded(
            [str(parser), "--path", str(model_path), "--raw"],
            timeout_s=_PARSER_TIMEOUT_SECONDS,
            kill_wait_s=_PARSER_KILL_WAIT_SECONDS,
            label=_PARSER_LABEL,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        log.debug("gguf-parser did not run against %s: %s", model_path, exc)
        return None
    if code != 0:
        log.warning("Could not parse GGUF metadata from %s: gguf-parser exit %d", model_path, code)
        return None
    try:
        report = json.loads(out)
        report["header"]["metadataKV"]
    except (ValueError, KeyError, TypeError) as exc:
        log.warning("gguf-parser returned unreadable output for %s: %s", model_path, exc)
        return None
    return cast("dict[str, Any]", report)


def _key_entries(report: dict[str, Any]) -> list[dict[str, Any]]:
    """The metadata records that name a key. ``TypeError`` when the report has no key list."""
    entries = report["header"]["metadataKV"]
    # The parser's JSON is untyped.
    if isinstance(entries, list):
        named = [e for e in entries if isinstance(e, dict) and isinstance(e.get("key"), str)]
        if named or not entries:
            return named
    raise TypeError("the metadata is not a list of keys")


def _scalars_of(report: dict[str, Any]) -> dict[str, _Scalar]:
    """Every scalar metadata value in *report*, and its parameter count."""
    scalars = {
        e["key"]: _Scalar(str(e["value"]), e.get("valueType") == _GGUF_STRING_VALUE_TYPE)
        for e in _key_entries(report)
        if e.get("valueType") != _PARSER_ARRAY_VALUE_TYPE and e.get("value") is not None
    }
    parameters = report.get("modelParameters")
    if type(parameters) is int and parameters > 0:
        scalars[_PARAMETER_COUNT_KEY] = _Scalar(str(parameters), False)
    return scalars


def _kv_via_parser(model_path: Path, install: bool = True) -> dict[str, _Scalar] | _Unanswered:
    """Every scalar metadata key in *model_path*, read by the engine's own parser."""
    return _read_report(model_path, _Part.KEY_LIST, _scalars_of, install)


# A routed-expert weight is a 3-D tensor (width, height, experts) with the expert
# count as its last dimension, as the parser lists them. A router or a shared
# expert is 2-D, so the shape alone leaves both out.
_EXPERT_TENSOR_RANK = 3
_EXPERT_NAMES_CACHE: dict[tuple[str, int, int, int], tuple[str, ...]] = {}


def _expert_names(report: dict[str, Any], expert_count: int) -> tuple[str, ...]:
    """The tensors in *report* whose last of three dimensions is *expert_count*."""
    return tuple(
        str(t["name"])
        for t in report["tensorInfos"]
        if len(t["dimensions"]) == _EXPERT_TENSOR_RANK and t["dimensions"][-1] == expert_count
    )


def read_expert_tensor_names(model_path: Path, expert_count: int) -> tuple[str, ...]:
    """The names of the tensors in *model_path* that carry its routed-expert dimension.

    The file decides: a tensor counts when it has three dimensions and the last
    equals *expert_count* (``<arch>.expert_count``). Empty when no parser answered
    or the tensor table is unreadable. Cached by ``(path, mtime, size, expert_count)``
    for the process.
    """
    file_key = _file_key(model_path)
    key = None if file_key is None else (*file_key, expert_count)
    if key is not None:
        with _METADATA_CACHE_LOCK:
            if key in _EXPERT_NAMES_CACHE:
                return _EXPERT_NAMES_CACHE[key]
    names = _read_report(
        model_path, _Part.TENSOR_TABLE, lambda report: _expert_names(report, expert_count)
    )
    if isinstance(names, _Unanswered):
        return ()
    if key is not None:
        with _METADATA_CACHE_LOCK:
            _EXPERT_NAMES_CACHE[key] = names
    return names


def _read_gguf_metadata_uncached(
    model_path: Path, install: bool = True
) -> dict[str, str] | None | _Unanswered:
    """The fields read from *model_path*, or ``_Unanswered``."""
    kv = _kv_via_parser(model_path, install)
    if isinstance(kv, _Unanswered):
        return kv
    result: dict[str, str] = {}

    arch_field = kv.get(GGUF_ARCH_KEY)
    if arch_field is not None:
        result["architecture"] = arch_field.text
    arch = arch_field.text if arch_field is not None else _DEFAULT_ARCH

    projector = kv.get(_CLIP_PROJECTOR_TYPE_KEY)
    if projector is not None and projector.is_string:
        result[_PROJECTOR_TYPE_FIELD] = projector.text

    for suffix, out_key in _ARCH_FIELD_SUFFIXES.items():
        value = kv.get(f"{arch}.{suffix}")
        if value is not None:
            result[out_key] = value.text
    for raw_key, out_key in (
        (_CHAT_TEMPLATE_KEY, "chat_template"),
        (_RERANK_TEMPLATE_KEY, "rerank_template"),
        (_FILE_TYPE_KEY, "file_type"),
        (_NAME_KEY, "name"),
        (_PARAMETER_COUNT_KEY, "parameter_count"),
        *_TOKENIZER_FIELDS.items(),
        *_SAMPLING_FIELDS.items(),
    ):
        value = kv.get(raw_key)
        if value is not None:
            result[out_key] = value.text
    return result or None


def _hf_cache_dir_of(model_dir: Path) -> Path | None:
    """The HF-cache repo dir above a ``blobs/`` dir, or None when *model_dir* is not one.

    The blob sits in ``blobs/`` directly. A two-character dir under it
    (``blobs/a0/``) holds the copy an earlier lilbee install made of a blob in
    the shared store, so a model installed that way keeps its projector.
    """
    if model_dir.name == _HF_BLOBS_DIR_NAME:
        return model_dir.parent
    if model_dir.parent.name == _HF_BLOBS_DIR_NAME and len(model_dir.name) == _HF_SHARD_LEN:
        return model_dir.parent.parent
    return None


def is_hf_cache_blob(model_path: Path) -> bool:
    """True when *model_path* is an existing file in the ``blobs/`` dir of an HF-cache repo.

    A repo dir is named ``models--<org>--<repo>``. A loose file in some other dir
    that happens to be called ``blobs`` is not a cache blob.
    """
    repo_dir = _hf_cache_dir_of(model_path.parent)
    return (
        repo_dir is not None
        and repo_dir.name.startswith(_HF_REPO_DIR_PREFIX)
        and model_path.is_file()
    )


def _hf_snapshots_dir_of(model_dir: Path) -> Path | None:
    """Walk an HF-cache ``blobs/`` dir up to its sibling ``snapshots/`` tree."""
    cache_dir = _hf_cache_dir_of(model_dir)
    if cache_dir is None:
        return None
    snapshots_dir = cache_dir / _HF_SNAPSHOTS_DIR_NAME
    return snapshots_dir if snapshots_dir.is_dir() else None


def _find_mmproj_in_hf_snapshots(model_dir: Path) -> Path | None:
    """The projector file in the ``snapshots/`` tree beside an HF-cache ``blobs/`` dir."""
    snapshots_dir = _hf_snapshots_dir_of(model_dir)
    if snapshots_dir is None:
        return None
    for snapshot in snapshots_dir.iterdir():
        candidates = sorted(snapshot.glob("*mmproj*.gguf"))
        if candidates:
            return candidates[0]
    return None


def snapshot_entry_of_blob(model_path: Path) -> Path:
    """The snapshot file named after the cached blob *model_path*; any other path as is."""
    snapshots_dir = _hf_snapshots_dir_of(model_path.parent)
    if snapshots_dir is None:
        return model_path
    for snapshot in sorted(snapshots_dir.iterdir()):
        for entry in sorted(snapshot.rglob("*.gguf")):
            # Both link chains may end in the shared store beside the repo folders,
            # and a copied blob keeps the store name, so the names at the ends compare.
            if entry.resolve().name == model_path.resolve().name:
                return entry
    return model_path


def _find_mmproj_in_flat_dir(model_dir: Path) -> Path | None:
    """Glob ``*mmproj*.gguf`` siblings of a model GGUF (sideloaded layout)."""
    candidates = sorted(model_dir.glob("*mmproj*.gguf"))
    return candidates[0] if candidates else None


def find_repo_mmproj(model_path: Path) -> Path | None:
    """The projector in the model-cache repository folder of *model_path*, or ``None``.

    Only a cached blob has such a folder; a loose file or a model folder gets ``None``.
    """
    if model_path.is_dir():
        return None
    return _find_mmproj_in_hf_snapshots(model_path.parent)


def find_mmproj_for_model(model_path: Path) -> Path:
    """Find the mmproj (CLIP projection) file for a vision model.

    Resolution order: (1) the HuggingFace-cache ``snapshots/`` sibling of
    ``blobs/``, (2) same-directory glob for flat sideloaded layouts. Both look
    beside the model file itself, so a projector is never borrowed from another
    repo. Raises ``ProviderError`` if neither finds a file.
    """
    found = _find_mmproj_in_hf_snapshots(model_path.parent) or _find_mmproj_in_flat_dir(
        model_path.parent
    )
    if found is not None:
        return found

    raise for_client(
        ProviderError(
            f"No mmproj (CLIP projection) file found for vision model {model_path.name}. "
            f"Download the mmproj file to {model_path.parent} or re-download the vision "
            "model through the catalog to get both files.",
        ),
        f"No mmproj (CLIP projection) file found for vision model {model_path.name}. Download the "
        "mmproj file next to the model, or pull the model again.",
    )


def needs_sidecar_projector(model_path: Path) -> bool:
    """False for a model folder, which holds its own vision weights; True for a GGUF."""
    return not model_path.is_dir()


def declares_vision_config(model_dir: Path) -> bool:
    """True when the ``config.json`` of the model folder *model_dir* has a ``vision_config``."""
    return isinstance(read_folder_config(model_dir).get(_VISION_CONFIG_KEY), dict)


def read_mmproj_projector_type(mmproj_path: Path) -> str | None:
    """Read ``clip.projector_type`` from a GGUF mmproj without loading the model."""
    return (read_gguf_metadata(mmproj_path) or {}).get(_PROJECTOR_TYPE_FIELD)

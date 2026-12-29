"""HuggingFace ref helpers: parse and format ``<org>/<repo>/<file>.gguf`` strings."""

from __future__ import annotations

import functools
import re
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass
from enum import IntEnum

from lilbee.catalog.header_probe import SPLIT_GGUF_NAME
from lilbee.catalog.types import ModelFormat
from lilbee.catalog.xdna import XDNA_TAG_RE
from lilbee.core.client_text import for_client

# A native GGUF ref ``<org>/<repo>/<file>.gguf`` has at least two ``/`` separators;
# the filename may add more when a quant lives in a repo subdir (``Q4_K_M/...``).
NATIVE_GGUF_REF_MIN_SLASHES = 2

# Separates the repo from a non-GGUF format; ``#`` cannot occur in a repo id.
FORMAT_SEPARATOR = "#"

WILDCARD = "*"
GGUF_SUFFIX = ".gguf"
GGUF_GLOB = f"{WILDCARD}{GGUF_SUFFIX}"

REPO_ID_HINT = "Write a repo id as '<org>/<repo>', for example 'Qwen/Qwen3-0.6B-GGUF'."

# Vision models need both the main GGUF and an mmproj (CLIP projection) file.
# Resolved by glob rather than a per-repo table: every mainstream VL repo names
# its projector this way, and a table would be one more thing to maintain.
DEFAULT_MMPROJ_PATTERN = f"{WILDCARD}mmproj{WILDCARD}{GGUF_SUFFIX}"

# Quantization labels in descending order of preference, best size/quality
# balance first. This orders the candidates a pull tries; which one is really
# the model is settled by the GGUF header, not by the name.
_QUANT_PREFERENCE = (
    "Q4_K_M",
    "Q4_K_S",
    "Q5_K_M",
    "Q5_K_S",
    "Q8_0",
    "Q6_K",
    "Q3_K_M",
    "IQ4_XS",
    "Q4_0",
    "Q5_0",
    "Q3_K_L",
    "Q3_K_S",
    "Q2_K",
)

# Unquantized types. A repo that publishes one beside quantized packs offers it
# as the reference copy, so it ranks below every quant including unrecognized
# ones: picking it turns a 7 GB pull into a 54 GB one.
FLOAT_QUANTS = frozenset({"F16", "BF16", "F32"})

# Bytes per weight of the three unquantized types a GGUF filename carries. Exact
# by definition rather than measured: a float tensor has no block and no scale.
FLOAT_BYTES_PER_PARAM: dict[str, float] = {"F16": 2.0, "BF16": 2.0, "F32": 4.0}


@functools.cache
def ggml_quant_block_sizes() -> Mapping[str, tuple[int, int]]:
    """ggml's own quantized type table: name -> (block size, type size in bytes).

    Read from ``gguf.constants``, which is the authority llama.cpp itself
    generates the C table from, so the sizes cannot drift from the engine that
    writes the files. Types whose block packs a single weight are dropped: a
    block of one is a scalar type, not a quantization, and
    ``FLOAT_BYTES_PER_PARAM`` above prices the three scalar types a GGUF
    filename carries.

    Imported inside the function and cached because ``gguf.constants`` pulls
    numpy and yaml, which cost about 87 ms that no CLI invocation should pay
    before it needs a quant size.
    """
    from gguf.constants import GGML_QUANT_SIZES, GGMLQuantizationType

    return {t.name: GGML_QUANT_SIZES[t] for t in GGMLQuantizationType if GGML_QUANT_SIZES[t][0] > 1}


@functools.cache
def _quant_token_re() -> re.Pattern[str]:
    """The pattern that reads a quant label out of a GGUF filename.

    ggml's own quantized type names go in whole because a name like ``TQ1_0``
    or ``MXFP4`` states no bit width, so no pattern over a label's shape can
    find it. The leading bit-width alternative already matches every
    ``Q<digit>`` and ``IQ<digit>`` name in that table; the names go in anyway so
    that no upstream name depends on that coincidence.

    Sorting longest first and escaping the names are both future-proofing: no
    ggml name is a prefix of another today, and a type name is always a plain
    identifier, so neither can change a match until upstream adds a name that
    breaks one of those.

    A quant label occupies a whole ``-``/``_``/``.``/``/``-delimited segment of
    the filename. Matching it as a bare substring makes ``Q8_0`` match inside
    ``mmproj-Q8_0`` and ``F16`` inside ``BF16``.
    """
    names_by_length = sorted(
        (re.escape(name) for name in ggml_quant_block_sizes()),
        key=lambda name: (-len(name), name),
    )
    return re.compile(
        r"(?:^|[-_./])P?(I?Q\d[A-Za-z0-9_]*|"
        + "|".join(names_by_length)
        + r"|BF16|F16|F32)(?=$|[-_./])",
        re.IGNORECASE,
    )


_SHARD_NUMBER_WIDTH = 5
_FIRST_SHARD_INDEX = 1

_PREFERENCE_INDEX: dict[str, int] = {quant: i for i, quant in enumerate(_QUANT_PREFERENCE)}


class _QuantTier(IntEnum):
    """Ordering tier of a GGUF candidate, best first."""

    PREFERRED = 0
    UNRANKED = 1
    FLOAT = 2


def quant_label(filename: str) -> str:
    """The GGUF quantization label *filename* names, uppercased, or empty string.

    Reads the last labelled segment: a quant stored in a repo subdir repeats the
    label in both the directory and the file, and a mismatched pair names the
    real type on the file.
    """
    matches = _quant_token_re().findall(filename)
    return matches[-1].upper() if matches else ""


def ggml_bytes_per_param(quant: str) -> float | None:
    """Bytes per weight of the ggml type *quant* names or is built on, or None.

    A published label appends segments the type table does not name: ``Q2_K_L``
    and ``Q3_K_XL`` are Q2_K and Q3_K with a promoted head, and ``Q4_0_4_8`` is
    Q4_0 repacked. Trailing segments drop one at a time until a ggml type
    answers, so the most-pulled names on the Hub price against the type they are
    built on instead of going unpriced.
    """
    segments = quant.split("_")
    for end in range(len(segments), 0, -1):
        name = "_".join(segments[:end])
        if name in FLOAT_BYTES_PER_PARAM:
            return FLOAT_BYTES_PER_PARAM[name]
        sizes = ggml_quant_block_sizes().get(name)
        if sizes is not None:
            block, type_size = sizes
            return type_size / block
    return None


def _shard_name(base: str, index: int, total: int) -> str:
    """Render one part of a split GGUF's ``<base>-<i>-of-<n>.gguf`` naming."""
    return f"{base}-{index:0{_SHARD_NUMBER_WIDTH}d}-of-{total:0{_SHARD_NUMBER_WIDTH}d}{GGUF_SUFFIX}"


def split_shard_filenames(filename: str) -> list[str]:
    """Return every shard of a split GGUF in order, or ``[filename]`` if it isn't split.

    A split GGUF names its parts ``<base>-00001-of-0000N.gguf`` through
    ``<base>-0000N-of-0000N.gguf``. llama.cpp loads the whole set from the first
    shard but needs every part on disk, so the catalog must fetch all of them and
    only consider the model installed once the full set is present.
    """
    match = SPLIT_GGUF_NAME.match(filename)
    if match is None:
        return [filename]
    base = match.group("prefix")
    total = int(match.group("total"))
    return [_shard_name(base, index, total) for index in range(_FIRST_SHARD_INDEX, total + 1)]


def _first_shard(filename: str) -> str:
    """The shard llama.cpp loads a split GGUF from, or *filename* when it isn't split.

    Only the first shard carries the full metadata header, so it is the one a
    header probe can read and the only part worth ranking as a candidate.
    """
    match = SPLIT_GGUF_NAME.match(filename)
    if match is None:
        return filename
    return _shard_name(match.group("prefix"), _FIRST_SHARD_INDEX, int(match.group("total")))


def _rank_key(filename: str) -> tuple[int, int, str]:
    """Sort key placing the best-quantized candidate first, ties broken by name."""
    quant = quant_label(filename)
    preference = _PREFERENCE_INDEX.get(quant)
    if preference is not None:
        return (_QuantTier.PREFERRED, preference, filename)
    tier = _QuantTier.FLOAT if quant in FLOAT_QUANTS else _QuantTier.UNRANKED
    return (tier, 0, filename)


def rank_gguf_candidates(filenames: Iterable[str]) -> list[str]:
    """A repo's GGUF files in the order a pull should try them, best quant first.

    Split shards collapse to their first part. An unrecognized quant outranks an
    unquantized copy, so a repo that publishes only exotic packs beside an F16
    still resolves to a pack rather than the full-precision weights.

    Hand-rolled because neither huggingface_hub nor gguf-py exposes a
    "choose a file from this repo" API; both stop at listing and reading.
    """
    candidates = {_first_shard(name) for name in filenames if name.endswith(GGUF_SUFFIX)}
    return sorted(candidates, key=_rank_key)


def largest_gguf(files: Iterable[tuple[str, int]]) -> str:
    """The first file of the largest whole GGUF in *files* (name, bytes); empty with none."""
    sizes: dict[str, int] = {}
    for name, size in files:
        if name.endswith(GGUF_SUFFIX):
            first = _first_shard(name)
            sizes[first] = sizes.get(first, 0) + size
    return max(sizes, key=sizes.__getitem__, default="")


def invalid_repo_id_message(value: str) -> str:
    """The error text for a rejected repo id: the value, the form, and an example."""
    return f"Invalid repo id {value!r}. {REPO_ID_HINT}"


def is_gguf_filename(name: str) -> bool:
    """True when *name* ends with the GGUF suffix (case-sensitive)."""
    return name.endswith(GGUF_SUFFIX)


def _has_native_shape(ref: str) -> bool:
    return is_gguf_filename(ref) and ref.count("/") >= NATIVE_GGUF_REF_MIN_SLASHES


def is_native_gguf_shape(ref: str) -> bool:
    """True when *ref* has the ``<org>/<repo>/<file>.gguf`` shape; ``#gguf`` reads as plain."""
    return _has_native_shape(canonical_ref(ref))


def is_bare_hf_repo(ref: str) -> bool:
    """True if *ref* has the bare ``<org>/<repo>`` shape (no filename segment)."""
    ref = canonical_ref(ref)
    return ref.count("/") == 1 and not is_gguf_filename(ref)


@dataclass(frozen=True)
class ModelRef:
    """A model reference split into repo, entry file and weight format."""

    hf_repo: str
    filename: str
    format: ModelFormat

    @property
    def canonical(self) -> str:
        """The one string form: ``<repo>/<file>.gguf``, a bare repo, or ``<repo>#<format>``."""
        if self.format != ModelFormat.GGUF:
            return f"{self.hf_repo}{FORMAT_SEPARATOR}{self.format}"
        return f"{self.hf_repo}/{self.filename}" if self.filename else self.hf_repo


def parse_model_ref(raw: str) -> ModelRef:
    """Parse *raw* into a :class:`ModelRef`; raise ``ValueError`` on a malformed format.

    ``<org>/<repo>/<file>.gguf`` and a bare ``<org>/<repo>`` read GGUF.
    ``<org>/<repo>#<format>`` reads that format. Any other string reads GGUF
    with the whole string as the repo, as provider-prefixed refs always did.
    """
    base, separator, tail = raw.partition(FORMAT_SEPARATOR)
    if not separator:
        return _gguf_ref(raw)
    try:
        fmt = ModelFormat(tail)
    except ValueError:
        formats = ", ".join(f.value for f in ModelFormat)
        raise for_client(
            ValueError(f"Model ref '{raw}' names format {tail!r}. Use one of: {formats}.")
        ) from None
    if fmt == ModelFormat.GGUF:
        return _gguf_ref(base)
    if fmt == ModelFormat.XDNA:
        if not XDNA_TAG_RE.fullmatch(base):
            raise for_client(ValueError(f"Model ref '{raw}' must be '<name>:<tag>#{fmt}'."))
        return ModelRef(base, "", fmt)
    if base.count("/") != 1:
        raise for_client(ValueError(f"Model ref '{raw}' must be '<org>/<repo>#{fmt}'."))
    return ModelRef(base, "", fmt)


def model_format(ref: str) -> ModelFormat:
    """The weight format of *ref*; GGUF for any string that names no other format.

    Total: a malformed format qualifier reads as GGUF here, and the code
    that parses the ref for use refuses it.
    """
    try:
        return parse_model_ref(ref).format
    except ValueError:
        return ModelFormat.GGUF


def without_format(ref: str) -> str:
    """*ref* without a non-GGUF format qualifier: ``org/repo#mlx`` reads ``org/repo``."""
    if model_format(ref) is ModelFormat.GGUF:
        return ref
    return parse_model_ref(ref).hf_repo


def names_gguf(ref: str) -> bool:
    """True when *ref* spells out the GGUF format, which the canonical form drops."""
    return ref.endswith(f"{FORMAT_SEPARATOR}{ModelFormat.GGUF}")


def canonical_ref(ref: str) -> str:
    """The one string form of *ref*; a malformed qualifier reads as written.

    Total, like :func:`model_format`: the code that uses the ref refuses it.
    """
    try:
        return parse_model_ref(ref).canonical
    except ValueError:
        return ref


def _gguf_ref(raw: str) -> ModelRef:
    if _has_native_shape(raw):
        parts = raw.split("/")
        return ModelRef(
            "/".join(parts[:NATIVE_GGUF_REF_MIN_SLASHES]),
            "/".join(parts[NATIVE_GGUF_REF_MIN_SLASHES:]),
            ModelFormat.GGUF,
        )
    return ModelRef(raw, "", ModelFormat.GGUF)


def hf_repo_from_ref(ref: str) -> str:
    """Return the ``<org>/<repo>`` portion of a native GGUF ref.

    Native GGUF refs have the form ``<org>/<repo>/<filename>.gguf``, where the
    filename may itself include repo subdirectories (unsloth stores quants under
    e.g. ``Q4_K_M/...gguf``). The repo is always the first two segments.
    Provider-prefixed refs (``openai/gpt-4``, ``ollama/llama3:8b``) and bare
    repos lack the ``.gguf`` suffix and are returned unchanged.
    """
    return _gguf_ref(canonical_ref(ref)).hf_repo


def repo_key(hf_repo: str) -> str:
    """The form of a repo id to compare by; the Hub ignores letter case."""
    return hf_repo.lower()


def hub_spelling(hf_repo: str, hub_id: str) -> str:
    """*hub_id* when it names *hf_repo* in any letter case, else *hf_repo*: a renamed repo."""
    return hub_id if repo_key(hub_id) == repo_key(hf_repo) else hf_repo


def _model_key(ref: str) -> tuple[str, str, ModelFormat] | None:
    """What two refs of one model share; None for a ref that names no repo file or format."""
    try:
        parsed = parse_model_ref(ref)
    except ValueError:
        return None
    if parsed.format is ModelFormat.XDNA:
        return None
    if parsed.format is ModelFormat.GGUF and not parsed.filename:
        return None
    return repo_key(parsed.hf_repo), parsed.filename, parsed.format


def matching_ref(ref: str, refs: Collection[str]) -> str | None:
    """The one of *refs* that names the model of *ref*, the exact string first.

    The repo id matches in any letter case, the file name and the format exactly. A bare
    name and an NPU tag match only as the exact string.
    """
    if ref in refs:
        return ref
    key = _model_key(ref)
    if key is None:
        return None
    return min((held for held in refs if _model_key(held) == key), default=None)


def first_file_ref(hf_repo: str, refs: Iterable[str]) -> str | None:
    """The first of *refs* that names a file of *hf_repo*, the exact spelling of the repo first."""
    prefix = f"{hf_repo}/"
    held = [ref for ref in refs if repo_key(ref).startswith(repo_key(prefix))]
    return min(held, key=lambda ref: (not ref.startswith(prefix), ref), default=None)


def installed_keys(refs: Iterable[str]) -> frozenset[tuple[str, ModelFormat]]:
    """The ``(repo_key, format)`` of each installed ref; a bad format qualifier reads as GGUF."""
    keys: set[tuple[str, ModelFormat]] = set()
    for ref in refs:
        try:
            parsed = parse_model_ref(ref)
        except ValueError:
            parsed = _gguf_ref(ref)
        keys.add((repo_key(parsed.hf_repo), parsed.format))
    return frozenset(keys)


def gguf_filename_from_ref(ref: str) -> str:
    """Return the filename portion of a native GGUF ref (after ``<org>/<repo>/``).

    The filename may include repo subdirectories (a quant stored under e.g.
    ``Q4_K_M/``), so everything past the first two segments is kept.
    Returns empty string for non-native refs (bare repos, provider-prefixed).
    """
    return _gguf_ref(canonical_ref(ref)).filename


def format_native_gguf_ref(hf_repo: str, gguf_filename: str) -> str:
    """Render the canonical ``<hf_repo>/<gguf_filename>`` native GGUF ref."""
    return f"{hf_repo}/{gguf_filename}"

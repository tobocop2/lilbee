"""What the engine actually allocated, read back from its own report.

Compares the planner's estimate against reality per device, and warns naming the
role, the estimate and the reality when they diverge.

Two sources, picked per engine binary. An engine that advertises ``--memory``
in its ``--help`` (llama.cpp PR 26130; the bundled engine is built from that
fork) serves ``GET /memory``: per-device rows carrying model, context, compute
and mmproj bytes under the same device names ``--device`` takes. That is the
preferred source -- a promised JSON shape, the vision projector reported on its
real device, and no trace-level log required.

An engine without the flag falls back to its startup log, which is then the
only place these numbers exist: ``llama_model_size`` is the whole model's
weights and nothing per device, and a stock server's HTTP surface carries none
of it (``/props`` is metadata, ``/metrics`` is token counters; both checked
against a running server).

The log format, from upstream source:

    src/llama-model.cpp     "%s: %12s model buffer size = %8.2f MiB"
    src/llama-kv-cache.cpp  "%s: %10s KV buffer size = %8.2f MiB"
    src/llama-context.cpp   "%s: %10s compute buffer size = %8.2f MiB"

These are format strings, not a promised interface. A bundled-engine version bump
can break this: re-capture the fixture and confirm :func:`parse_device_buffers`
still finds every line. A build that stops matching is reported, not swallowed
(see :func:`check_launch`).
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING

from lilbee.core.health_warnings import HealthWarning, WarningCode
from lilbee.providers.fleet.binary import engine_help, help_lists_option
from lilbee.providers.fleet.devices import FleetDevice
from lilbee.providers.fleet.model_memory import memory_size_text
from lilbee.providers.fleet.vram import usable_vram_fraction
from lilbee.providers.roles import WorkerRole

if TYPE_CHECKING:
    from lilbee.providers.fleet.engines.base import EngineAdapter
    from lilbee.providers.fleet.launch import InstanceLaunch

log = logging.getLogger(__name__)

MIB = 1024 * 1024

# The build the checked-in fixture was captured from, named in the drift warning
# so a report says what to compare with. Tracks the fixture, not the shipped
# engine. A landmark, not a gate: drift is detected by the parse coming back
# empty on a load that finished, not by a version comparison.
VERIFIED_ENGINE_BUILD = "9310 (e2ef8fe42)"

# "load_tensors:  MTL0_Mapped model buffer size =    82.41 MiB", and its siblings.
#
# Matches the shape rather than a list of buffer kinds, so LoRA, RS and the
# DeepSeek V4 state buffer parse without being enumerated here.
#
# The "= N MiB" is load-bearing: it excludes the three lines carrying these words
# that are not allocations -- the self-check pair ("compute buffer size is N MiB,
# matches expectation" / "... does not match expectation") and ggml-opencl's
# "buffer size reduced from A to B". None uses "=".
#
# The device label is whatever the backend calls itself: CUDA0, MTL0, Vulkan1,
# CPU. A timestamp and level prefix the line under --log-file, so the match is
# not anchored to the start.
_BUFFER_RE = re.compile(
    r"\S+:\s+(?P<device>\S+)\s+(?P<kind>.*?)buffer size\s*=\s*(?P<mib>[\d.]+)\s*MiB"
)
# The buffer kind of a weight allocation: "model" in "CPU_Mapped model buffer size".
_MODEL_BUFFER_RE = re.compile(r"\bmodel\b")
# The engine names an mmapped weight buffer "<device>_Mapped" beside the same
# device's other buffers. Same memory, so the suffix is folded away rather than
# splitting one card's total across two keys.
_MAPPED_SUFFIX = "_Mapped"
# ggml names a row-split buffer "<backend>_Split", one allocation shared by every
# card in the split rather than a device of its own.
_SPLIT_SUFFIX = "_Split"
# Host memory rather than a GPU, in these shapes: the CPU backend's own
# buffers (CPU, CPU_Mapped, CPU_REPACK, and AMX, which is a CPU extension),
# every GPU backend's pinned-host allocator, named "<backend>_Host" by
# ggml-cuda, -sycl, -vulkan, -cann and -hip alike (observed as CUDA_Host,
# Vulkan_Host, ROCm_Host), OpenVINO's "<device>_HOST", and the single "Host"
# row GET /memory aggregates them into. None of it occupies VRAM; charging it
# to a card reports a phantom overrun on every partially offloaded model.
_HOST_PREFIXES = ("CPU", "AMX", "Host")
_HOST_SUFFIXES = ("_Host", "_HOST")


def _is_host_device(device: str) -> bool:
    """Whether *device* names host memory rather than a GPU."""
    return device.startswith(_HOST_PREFIXES) or device.endswith(_HOST_SUFFIXES)


def parse_device_buffers(text: str) -> dict[str, int]:
    """Bytes the engine reported allocating, per device label, from *text*.

    Sums the model, KV, compute and output buffers, which is the same total the
    estimate predicts. Empty when the text carries no buffer report: a load that
    failed before allocating, a log that has rotated past it, or an engine whose
    verbosity is below the level that prints it.
    """
    totals: dict[str, int] = {}
    for match in _BUFFER_RE.finditer(text):
        device = match.group("device")
        if device.endswith(_SPLIT_SUFFIX):
            # A row-split buffer is spread across every card in the split, so it
            # belongs to no single one. Keeping it would invent a device that the
            # per-device comparison then reports as an unplanned allocation.
            continue
        device = device.removesuffix(_MAPPED_SUFFIX)
        totals[device] = totals.get(device, 0) + int(float(match.group("mib")) * MIB)
    return totals


# Printed once the weights are in and slots are being wired up, so its presence
# separates "the report is not written yet" from "this engine writes none here".
#
# Matches only the word the engine has kept: "initializing slots" through b9665,
# "initializing, n_slots = N" from b9829. This gate arms the format-drift
# warning, so pinning either exact phrase would silence the warning on the other.
# The buffer lines held identical across all three builds; only the prose moved.
_LOAD_FINISHED_RE = re.compile(r"load_model:\s+initializing\b")
# "common_params_print_info: build 9310 (e2ef8fe42) with AppleClang ...", the
# engine's own first line. Carried into the format-drift warning so the report
# names the exact build to re-verify against.
_BUILD_RE = re.compile(r"build\s+(?P<build>\d+)\s+\((?P<commit>[0-9a-f]+)\)")


# "load_tensors: offloaded 29/29 layers to GPU".
_OFFLOADED_RE = re.compile(r"\boffloaded (?P<done>\d+)/(?P<total>\d+) layers\b")
# "llama_prepare_model_devices: using device CUDA0 (NVIDIA GeForce RTX 3090)" names the label.
# The engine opens the device even when no layer goes on it, so this names, and never proves.
_USING_DEVICE_RE = re.compile(r"(?<!OpenVINO: )\busing device (?P<label>\S+)")
# "OpenVINO: using device CPU" names the device an OpenVINO build runs on. Its layer count is
# of that device, and its CPU is listed as OPENVINO0, so the line outranks both.
_OPENVINO_DEVICE_RE = re.compile(r"\bOpenVINO: using device (?P<device>\S+)")
_OPENVINO_CPU = "CPU"
# "Layers 0-27: cuda[0] (23 GB)" is a placement line that names kind and index.
_PLACED_LAYERS_RE = re.compile(r"\bLayers \d+-\d+: (?P<kind>[A-Za-z]+)\[(?P<index>\d+)\]")
# "Starting ... model on Cuda(CudaDevice(DeviceId(1)))" names the device kind. The number is a
# counter of the runtime, not the index of the GPU, so only the kind is read.
_MODEL_ON_RE = re.compile(r"\bmodel on (?P<kind>[A-Za-z]+)\(\w+\(DeviceId\(\d+\)\)\)")
_MODEL_ON_CPU_RE = re.compile(r"\bmodel on Cpu\b")
# "Layers 0-29: cpu" is the placement line of a CPU run; it has no index.
_PLACED_ON_CPU_RE = re.compile(r"\bLayers \d+-\d+: cpu\b")
# "mlx device: Device(gpu, 0) (Apple M3 Pro)". The Apple GPU is named "gpu" and runs on Metal.
_MLX_DEVICE_RE = re.compile(r"\bmlx device: Device\((?P<kind>gpu|cpu), (?P<index>\d+)\)")
_MLX_LABELS = {"gpu": "Metal", "cpu": "CPU"}


class DeviceUse(StrEnum):
    """Where an engine says it put the weights of one model."""

    GPU = "gpu"
    PARTIAL = "partial"
    CPU = "cpu"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class DeviceEvidence:
    """What one engine reported about the device of a model, and the line that says it."""

    use: DeviceUse
    devices: tuple[str, ...] = ()
    layers: tuple[int, int] | None = None
    line: str = ""
    device_named: bool = False
    """True when the log names the device, so no other reading overrides it."""


def logged_devices(text: str) -> list[str]:
    """The device labels that the startup lines in *text* name."""
    labels = {m["kind"] for m in _MODEL_ON_RE.finditer(text)}
    labels.update(m["label"] for m in _USING_DEVICE_RE.finditer(text))
    labels.update(f"{m['kind']}{m['index']}" for m in _PLACED_LAYERS_RE.finditer(text))
    labels.update(f"{_MLX_LABELS[m['kind']]}{m['index']}" for m in _MLX_DEVICE_RE.finditer(text))
    return sorted(labels)


def _gpu_labels(labels: list[str]) -> tuple[str, ...]:
    return tuple(label for label in labels if not _is_host_device(label.upper()))


def _line_at(text: str, match: re.Match[str]) -> str:
    start = text.rfind("\n", 0, match.start()) + 1
    end = text.find("\n", match.end())
    return text[start : end if end >= 0 else len(text)].strip()


def _layer_evidence(text: str) -> DeviceEvidence | None:
    """The evidence of the last layer count in *text*, or None when it has none."""
    matches = list(_OFFLOADED_RE.finditer(text))
    if not matches:
        return None
    done, total = int(matches[-1]["done"]), int(matches[-1]["total"])
    offloaded = DeviceUse.GPU if done >= total else DeviceUse.PARTIAL
    use = offloaded if done else DeviceUse.CPU
    devices = () if use is DeviceUse.CPU else _gpu_labels(logged_devices(text))
    return DeviceEvidence(use, devices, (done, total), _line_at(text, matches[-1]))


def _placement_evidence(text: str) -> DeviceEvidence | None:
    """The evidence of the placement lines of an engine that counts no layers."""
    placed = [(m["kind"].lower(), m) for m in _PLACED_LAYERS_RE.finditer(text)]
    placed += [(m["kind"].lower(), m) for m in _MODEL_ON_RE.finditer(text)]
    placed += [("cpu", m) for m in _MODEL_ON_CPU_RE.finditer(text)]
    placed += [("cpu", m) for m in _PLACED_ON_CPU_RE.finditer(text)]
    placed += [(m["kind"], m) for m in _MLX_DEVICE_RE.finditer(text)]
    if not placed:
        return None
    kinds = {kind == "cpu" for kind, _ in placed}
    if kinds == {True}:
        return DeviceEvidence(DeviceUse.CPU, line=_line_at(text, placed[0][1]))
    use = DeviceUse.PARTIAL if True in kinds else DeviceUse.GPU
    return DeviceEvidence(use, _gpu_labels(logged_devices(text)), line=_line_at(text, placed[0][1]))


def _buffer_evidence(text: str) -> DeviceEvidence:
    """The evidence of the weight buffers; compute and KV buffers say nothing about weights."""
    weights = [
        m
        for m in _BUFFER_RE.finditer(text)
        if _MODEL_BUFFER_RE.search(m["kind"]) and float(m["mib"]) > 0
    ]
    on_gpu = [m for m in weights if not _is_host_device(m["device"])]
    if on_gpu:
        labels = {m["device"].removesuffix(_MAPPED_SUFFIX) for m in on_gpu}
        return DeviceEvidence(DeviceUse.GPU, tuple(sorted(labels)), line=_line_at(text, on_gpu[0]))
    if weights:
        return DeviceEvidence(DeviceUse.CPU, line=_line_at(text, weights[0]))
    return DeviceEvidence(DeviceUse.UNKNOWN)


def _named_cpu_evidence(text: str) -> DeviceEvidence | None:
    """The evidence of a log that names the CPU as the device, or None."""
    named = list(_OPENVINO_DEVICE_RE.finditer(text))
    if not named or named[-1]["device"] != _OPENVINO_CPU:
        return None
    return DeviceEvidence(DeviceUse.CPU, line=_line_at(text, named[-1]), device_named=True)


def log_evidence(text: str) -> DeviceEvidence:
    """What an engine's own output says about the device: its name, layers, placement, weights."""
    return (
        _named_cpu_evidence(text)
        or _layer_evidence(text)
        or _placement_evidence(text)
        or _buffer_evidence(text)
    )


def memory_evidence(payload: object) -> DeviceEvidence:
    """What a ``GET /memory`` payload says about the device, from the weight bytes alone."""
    weights = parse_memory_rows(payload, fields=_MEMORY_WEIGHT_FIELDS)
    held = {label: size for label, size in weights.items() if size > 0}
    if not held:
        return DeviceEvidence(DeviceUse.UNKNOWN)
    line = "memory model bytes: " + ", ".join(f"{k}={v}" for k, v in sorted(held.items()))
    on_gpu = tuple(sorted(label for label in held if not _is_host_device(label)))
    return DeviceEvidence(DeviceUse.GPU if on_gpu else DeviceUse.CPU, on_gpu, line=line)


def merge_evidence(logged: DeviceEvidence, served: DeviceEvidence) -> DeviceEvidence:
    """A named device or a layer count wins; otherwise the served weights win."""
    if logged.device_named or logged.layers is not None or served.use is DeviceUse.UNKNOWN:
        return logged
    return served


def cpu_run_warning(role: WorkerRole, model: str) -> HealthWarning:
    """Log and return the warning for a model that runs on the CPU on a computer with a GPU."""
    warning = HealthWarning(
        code=WarningCode.GPU_NOT_SERVED,
        message=f"The {role.value} model {model} runs on the CPU, not on the GPU.",
        remedy=(
            "Check the GPU driver, that the engine pack matches this GPU and that the GPU "
            "memory is not full, or set n_gpu_layers to 0 to run on the CPU on purpose."
        ),
    )
    log.warning("%s", warning.line)
    return warning


def engine_build(text: str) -> str:
    """The engine build the log was written by, or empty when it does not say."""
    match = _BUILD_RE.search(text)
    return f"{match.group('build')} ({match.group('commit')})" if match else ""


def load_finished(text: str) -> bool:
    """Whether the engine got far enough to have reported its buffers."""
    return _LOAD_FINISHED_RE.search(text) is not None


def device_label(device: FleetDevice) -> str:
    """The name the engine prints for *device*, and the join between the two sides.

    ``ggml_backend_dev_name`` produces ``CUDA0`` / ``MTL0`` / ``Vulkan1``, which is
    the same token ``--device`` and ``--tensor-split`` take and the same one the
    buffer report is keyed by. Joining on it keeps the check out of the index-space
    ambiguity that ``FleetDevice.from_loader`` exists to mark.
    """
    return f"{device.backend}{device.index}"


def divergence_warning(
    role: WorkerRole,
    model: str,
    estimated_bytes: int,
    actual_bytes: int,
    *,
    tolerance: float,
) -> HealthWarning | None:
    """The placement warning when the engine's footprint diverges from the estimate."""
    if estimated_bytes <= 0 or actual_bytes <= 0:
        return None
    ratio = actual_bytes / estimated_bytes
    limit = min(tolerance, _absorbable_overrun()) if ratio > 1.0 else tolerance
    if abs(ratio - 1.0) <= limit:
        return None
    return HealthWarning(
        code=WarningCode.PLACEMENT_DIVERGED,
        message=(
            f"The {role.value} model {model} allocated {memory_size_text(actual_bytes)} "
            f"of GPU memory but was planned for {memory_size_text(estimated_bytes)} "
            f"({(ratio - 1.0) * 100:+.0f}%). Placement decisions for this model were "
            f"made on the smaller figure; if it fails to load or runs slowly, that "
            f"gap is why."
        ),
        remedy="Free up GPU memory or use a smaller model." if ratio > 1.0 else None,
    )


def report_divergence(
    role: WorkerRole,
    model: str,
    estimated_bytes: int,
    actual_bytes: int,
    *,
    tolerance: float,
) -> HealthWarning | None:
    """Warn when the engine's real footprint diverges materially from the estimate.

    Returns the warning when one was emitted, so a caller can surface it and not
    repeat the check on every request.

    Both directions are worth saying. An under-estimate is how a plan that fit on
    paper OOMs, and it is the one that ends in a failed load. A large
    over-estimate is quieter but costs capacity: it is why a role gets fewer
    slots, a narrower context, or a split it did not need.
    """
    warning = divergence_warning(role, model, estimated_bytes, actual_bytes, tolerance=tolerance)
    if warning is not None:
        log.warning("%s", warning.message)
    return warning


# The engine's own log, one per instance, beside the swap process's log. Named
# by model id so a role's replicas do not overwrite each other.
_ENGINE_LOG_TEMPLATE = "engine-{model_id}.log"
# Env the engine reads for its log destination and threshold. Set through the
# environment rather than argv: the launch is planned before the data directory
# holding these logs is chosen, and neither affects sizing.
#
# Both spellings, because the engine renamed them. common/arg.cpp registers
# LLAMA_ARG_LOG_FILE / LLAMA_ARG_LOG_VERBOSITY on master; builds around 9310 read
# LLAMA_LOG_FILE / LLAMA_LOG_VERBOSITY. Verified against both. An unread variable
# costs nothing; picking one produced no log at all on half the builds in use.
ENV_LOG_FILE = "LLAMA_LOG_FILE"
ENV_LOG_VERBOSITY = "LLAMA_LOG_VERBOSITY"
ENV_ARG_LOG_FILE = "LLAMA_ARG_LOG_FILE"
ENV_ARG_LOG_VERBOSITY = "LLAMA_ARG_LOG_VERBOSITY"
# Level 4 ("trace") is where the per-device buffer report appears. Measured
# against the bundled engine: the default 3 omits it entirely, and 5 adds a
# per-layer and per-slot flood for the same six lines.
LOAD_REPORT_VERBOSITY = "4"


def engine_log_path(log_dir: Path, model_id: str) -> Path:
    """Where the engine serving *model_id* writes its own log."""
    return log_dir / _ENGINE_LOG_TEMPLATE.format(model_id=model_id)


def engine_log_of(engine: EngineAdapter, launch: InstanceLaunch, log_dir: Path) -> Path | None:
    """The file *launch*'s engine writes its own output to, or None when it writes none.

    Only an engine that reads the log variables writes one. A launch carrying
    ``--memory`` writes one too, at the engine's default verbosity: it serves its
    numbers over HTTP, so it needs no load report, but its boot errors still
    need a file (:func:`engine_log_env`).
    """
    if not engine.writes_own_log:
        return None
    return engine_log_path(log_dir, launch.model_id)


def load_report_env() -> dict[str, str]:
    """Environment that makes the engine log the device it loads each model on."""
    return {
        ENV_LOG_VERBOSITY: LOAD_REPORT_VERBOSITY,
        ENV_ARG_LOG_VERBOSITY: LOAD_REPORT_VERBOSITY,
    }


def engine_log_env(log_path: Path, *, load_report: bool = True) -> dict[str, str]:
    """Environment that makes the engine write its output to *log_path*.

    With *load_report* the engine also logs at the verbosity that reports what it
    allocated. Without it the engine keeps its default verbosity.
    """
    path = str(log_path)
    env = {ENV_LOG_FILE: path, ENV_ARG_LOG_FILE: path}
    if load_report:
        env.update(load_report_env())
    return env


def check_launch(
    log_dir: Path,
    model_id: str,
    role: WorkerRole,
    model: str,
    estimated_bytes: int,
    est_by_device: dict[str, int] | None = None,
    unreported_bytes: int = 0,
    est_host_bytes: int = 0,
    spills: list[HealthWarning] | None = None,
    share_bound: bool = False,
) -> HealthWarning | None:
    """Compare the engine's own report for *model_id* against the estimate.

    A host spill found in the report is appended to *spills* when the caller
    passes a list, because it is a second finding beside the placement one.

    Checked per device when *est_by_device* says what each card was planned for,
    because per device is the only dimension the planner decides in: a split is a
    ratio, a placement is a card, and a shortfall is recorded against a role on a
    card. Two cards planned 50/50 that land 80/20 sum to exactly the planned
    total, so a scalar comparison sees nothing while card 0 is the one that runs
    out. Falls back to the total for a model the estimator could only size as one
    number.

    Three outcomes, and the third is the one that matters. The engine has no API
    for any of this: /props carries no memory keys and /metrics is token
    counters, both checked against a running server, so its log is the only
    place these numbers exist. That makes this the one part of the fleet whose
    input is a format nobody promises to keep.

    So a load that finished without a readable report is reported, not swallowed.
    Left silent it would look exactly like a correct estimate, and the check
    would quietly become decoration the first time llama.cpp renames a line or
    renumbers its verbosity levels. Loud, it names itself as the thing to fix.
    """
    try:
        text = engine_log_path(log_dir, model_id).read_text(encoding="utf-8", errors="replace")
    except OSError:
        # No log at all. Usually the engine simply has not written one yet, so
        # this is silent by default. It is also exactly what a wrong environment
        # variable name looks like, which is how an earlier spelling went
        # unnoticed: the check returned None forever and read as "estimate fine".
        # report_missing_log is how a caller that knows the engine is up says so.
        return None
    if log_evidence(text).use is DeviceUse.CPU:
        return cpu_run_warning(role, model)
    buffers = parse_device_buffers(text)
    host_bytes = _host_weight_bytes(text)
    spill = report_host_spill(role, model, host_bytes, est_host_bytes, share_bound=share_bound)
    if spill is not None and spills is not None:
        spills.append(spill)
    per_device = {label: size for label, size in buffers.items() if not _is_host_device(label)}
    actual = sum(per_device.values())
    if actual > 0 and est_by_device:
        return _report_per_device(
            role, model, _without_unreported(est_by_device, unreported_bytes), per_device
        )
    if actual <= 0:
        if load_finished(text):
            log.warning(
                "The %s engine (build %s) finished loading but reported no memory usage where "
                "lilbee reads it, so its estimate could not be checked. The engine's log format "
                "or verbosity levels have most likely changed since build %s, which lilbee's "
                "parser was written against; placement estimates are unverified until it is "
                "updated to match.",
                role.value,
                engine_build(text) or "unknown",
                VERIFIED_ENGINE_BUILD,
            )
        return None
    return report_divergence(
        role, model, estimated_bytes - unreported_bytes, actual, tolerance=_TOLERANCE
    )


def _host_weight_bytes(text: str) -> int:
    """The model-weight bytes the engine log puts in host memory.

    KV, compute and output buffers on the host are not weights, so they do not count.
    """
    return sum(
        int(float(match.group("mib")) * MIB)
        for match in _BUFFER_RE.finditer(text)
        if _is_host_device(match.group("device")) and _MODEL_BUFFER_RE.search(match.group("kind"))
    )


def report_host_spill(
    role: WorkerRole, model: str, host_bytes: int, est_host_bytes: int, *, share_bound: bool = False
) -> HealthWarning | None:
    """Warn when the engine's fit left more of *model* in system memory than estimated.

    *est_host_bytes* is what the host holds with every layer on the card; 0
    means the engine's fit does not run for this launch, and nothing is said.
    *share_bound* names the usable share in the remedy.
    The warning goes to the log and is returned for the health warnings.
    """
    if est_host_bytes <= 0 or host_bytes <= est_host_bytes * (1.0 + _TOLERANCE):
        return None
    remedy = "Raise usable_vram_fraction" if share_bound else "Free GPU memory"
    room = "the GPU memory that usable_vram_fraction allows" if share_bound else "GPU memory"
    warning = HealthWarning(
        code=WarningCode.HOST_SPILL,
        message=(
            f"The {role.value} model {model} does not fit in {room}: the engine keeps "
            f"{memory_size_text(host_bytes)} of it in system memory, where it runs slower."
        ),
        remedy=f"{remedy} or use a smaller model.",
    )
    log.warning("%s", warning.line)
    return warning


def _without_unreported(est_by_device: dict[str, int], unreported: int) -> dict[str, int]:
    """*est_by_device* less the bytes the engine allocates without reporting them.

    Charged to the busiest device, which is where the planner put them: a vision
    projector loads on the main GPU rather than across a split. Comparing the
    full estimate against a report that structurally cannot contain these bytes
    warns on every correctly sized vision load.
    """
    if unreported <= 0 or not est_by_device:
        return est_by_device
    main = max(est_by_device, key=lambda label: est_by_device[label])
    adjusted = dict(est_by_device)
    adjusted[main] = max(0, adjusted[main] - unreported)
    return adjusted


# How far the engine may land from the estimate before it is worth saying. Wide
# enough that the estimator's normal error is quiet, narrow enough to catch the
# whole-slot and whole-cache mistakes this exists to surface.
_TOLERANCE = 0.25

# Share of the card's remaining margin an overrun may eat before it is worth
# saying, leaving the operator a gap between the warning and the overflow.
_MARGIN_WARN_FRACTION = 0.75


def _absorbable_overrun() -> float:
    """How far past its estimate a load may land while the card still holds it.

    Placement packs a card up to ``cfg.usable_vram_fraction`` and a single-card
    chat sizes its cache against ``cfg.gpu_memory_fraction``; the binding one is
    whichever leaves less room, since either can be raised past the other. A load
    filling that share overflows once it exceeds its estimate by the remainder,
    so the warning has to come before that, which makes the threshold a function
    of the margin rather than a constant. At the stock 0.9 usable fraction the
    room is 11%, well inside the flat 25% this replaces.
    """
    from lilbee.core.config import active_config

    committed = max(active_config().gpu_memory_fraction, usable_vram_fraction())
    return max(0.0, 1.0 / committed - 1.0) * _MARGIN_WARN_FRACTION


def _per_device_warning(
    role: WorkerRole,
    model: str,
    estimated: dict[str, int],
    actual: dict[str, int],
) -> HealthWarning | None:
    """The placement warning for the card that diverged worst, naming both figures."""
    worst_label, worst_gap, worst_over = "", 0.0, False
    for label in set(estimated) | set(actual):
        planned, landed = estimated.get(label, 0), actual.get(label, 0)
        gap = abs(landed - planned) / planned if planned else float(landed)
        over = landed > planned
        # An overrun outranks an equal shortfall: a card holding more than it was
        # planned for is the one that fails to load, while its partner holding
        # less is only the symptom of the same skew.
        if (over, gap) > (worst_over, worst_gap):
            worst_label, worst_gap, worst_over = label, gap, over
    limit = min(_TOLERANCE, _absorbable_overrun()) if worst_over else _TOLERANCE
    if not worst_label or (estimated.get(worst_label) and worst_gap <= limit):
        return None
    return HealthWarning(
        code=WarningCode.PLACEMENT_DIVERGED,
        message=(
            f"The {role.value} model {model} did not land where it was planned: "
            f"{worst_label} holds {memory_size_text(actual.get(worst_label, 0))} but was "
            f"planned for {memory_size_text(estimated.get(worst_label, 0))}. Placement, "
            f"the tensor split and the context were all decided per card, so a total "
            f"that looks right can still overrun one of them."
        ),
        remedy="Free up GPU memory or use a smaller model." if worst_over else None,
    )


def _report_per_device(
    role: WorkerRole,
    model: str,
    estimated: dict[str, int],
    actual: dict[str, int],
) -> HealthWarning | None:
    """Warn about the card that diverged worst, naming both figures.

    One warning rather than one per card: the operator needs to know the plan did
    not hold and which card to look at, and a split that skews puts every card out
    at once by construction.
    """
    warning = _per_device_warning(role, model, estimated, actual)
    if warning is not None:
        log.warning("%s", warning.message)
    return warning


# llama-server flag (llama.cpp PR 26130) that both enables GET /memory and
# marks, via --help, an engine that has it. Launch argv and the swap config key
# the readback mode off its presence.
MEMORY_FLAG = "--memory"


def supports_memory_readback(binary: Path) -> bool:
    """Whether *binary* serves ``GET /memory`` when launched with ``--memory``.

    Read from the binary's own ``--help``: a stock llama-server exits with
    "unknown argument" when handed a flag it lacks, so the launch must never
    carry it on advertisement it did not see. A binary that cannot run or answer
    reads as unsupported, which degrades to the log path rather than a failed launch.
    """
    return engine_advertises(binary, MEMORY_FLAG)


def engine_advertises(binary: Path, flag: str) -> bool:
    """Whether an option line of *binary*'s ``--help`` names *flag*."""
    return help_lists_option(engine_help(binary), flag)


# The per-device byte fields of one GET /memory row. Summed because the total
# they form is the same one the estimate predicts and the log path sums from
# its buffer lines; mmproj is the projector the log path could never see.
_MEMORY_ROW_FIELDS = ("model", "context", "compute", "mmproj")


_MEMORY_WEIGHT_FIELDS = ("model",)


def _host_weights(rows: dict[str, int]) -> int:
    """The weight bytes of *rows* that sit in host memory."""
    return sum(size for label, size in rows.items() if _is_host_device(label))


def parse_memory_rows(
    payload: object, fields: tuple[str, ...] = _MEMORY_ROW_FIELDS
) -> dict[str, int]:
    """Bytes the engine reported allocating per device, from a /memory payload.

    *fields* picks which byte fields of a row are summed; the default is all of them.

    Empty for anything that is not the endpoint's ``{"data": [rows]}`` shape,
    and per row for junk within it: this crosses a process boundary, and the
    caller says "unverified" for an empty parse rather than crashing readiness.
    """
    rows = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(rows, list):
        return {}
    totals: dict[str, int] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        name = row.get("name")
        if not isinstance(name, str) or not name:
            continue
        size = 0
        for field in fields:
            value = row.get(field, 0)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                size += int(value)
        totals[name] = totals.get(name, 0) + size
    return totals


def check_memory_report(
    role: WorkerRole,
    model: str,
    estimated_bytes: int,
    est_by_device: dict[str, int] | None,
    payload: object,
    est_host_bytes: int = 0,
    spills: list[HealthWarning] | None = None,
    share_bound: bool = False,
) -> HealthWarning | None:
    """Compare a ``GET /memory`` payload against the estimate; the API-mode twin
    of :func:`check_launch`, with the same *spills* list.

    No ``unreported_bytes`` adjustment exists here on purpose: the endpoint
    reports the vision projector per device in its ``mmproj`` field, so the
    quantity that adjustment approximates is in the rows themselves and the
    comparison is exact where the log path had to guess.

    An engine that took the flag but produced no usable rows is reported, not
    swallowed, for the same reason a finished load with an unreadable log is:
    silent, it looks exactly like a correct estimate.
    """
    rows = parse_memory_rows(payload)
    weight_rows = parse_memory_rows(payload, fields=_MEMORY_WEIGHT_FIELDS)
    host_bytes = _host_weights(weight_rows)
    spill = report_host_spill(role, model, host_bytes, est_host_bytes, share_bound=share_bound)
    if spill is not None and spills is not None:
        spills.append(spill)
    per_device = {label: size for label, size in rows.items() if not _is_host_device(label)}
    if not per_device:
        log.warning(
            "The %s engine answered /memory without any per-device rows, so its "
            "estimate is unverified. The endpoint's response shape has most likely "
            "changed since the build lilbee's reader was written against.",
            role.value,
        )
        return None
    if est_by_device:
        return _report_per_device(role, model, est_by_device, per_device)
    return report_divergence(
        role, model, estimated_bytes, sum(per_device.values()), tolerance=_TOLERANCE
    )


def report_missing_log(log_dir: Path, model_id: str, role: WorkerRole) -> bool:
    """Warn when a ready engine wrote no log where lilbee told it to.

    Separate from :func:`check_launch` because only the caller knows the engine
    finished loading; an absent file before that is ordinary. After it, the file
    should exist, and its absence means the engine never accepted the settings
    that produce it. That is a silent no-op rather than a wrong answer, which is
    the harder kind to notice, so it is stated.
    """
    if engine_log_path(log_dir, model_id).exists():
        return False
    log.warning(
        "The %s engine is running but wrote no log to %s, so its memory use could not "
        "be checked against the estimate. The engine build most likely does not read "
        "the variables lilbee sets to ask for one (%s or %s); placement estimates are "
        "unverified until that is updated.",
        role.value,
        engine_log_path(log_dir, model_id),
        ENV_LOG_FILE,
        ENV_ARG_LOG_FILE,
    )
    return True

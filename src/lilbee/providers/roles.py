"""Engine-neutral role identifiers shared across the provider stack.

``WorkerRole`` names the four inference roles a local engine serves; the fleet
maps each to one llama-server instance.
``EngineBackend`` names the compute backend the engine serves those roles on.
These outlive any particular engine, so they live here rather than inside an
engine-specific module.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from enum import StrEnum

# Names a loaded chat model (first argument) on the config when the second argument
# still answers true, and returns whether it did.
ChatModelAdopt = Callable[[str, Callable[[], bool]], bool]


class WorkerRole(StrEnum):
    """Inference role identifier; addresses one llama-server in the fleet."""

    EMBED = "embed"
    RERANK = "rerank"
    CHAT = "chat"
    VISION = "vision"


class RoleState(StrEnum):
    """Where one role stands: its server is up, not up yet, failed, or has no engine.

    A remote model has no server here, so it is only known as remote.
    """

    RUNNING = "running"
    NOT_STARTED = "not_started"
    FAILED = "failed"
    NO_ENGINE = "no_engine"
    REMOTE = "remote"


class EngineBackend(StrEnum):
    """The compute backend the engine selected on this host.

    ``CPU`` and ``UNKNOWN`` are separate answers on purpose. An empty device list
    has two causes a client cannot tell apart: a host that has no usable GPU, and
    a host whose device probe never answered. Only the first is CPU. Reporting
    ``CPU`` for the second misidentifies a CUDA or Metal host in the diagnostics
    a user pastes into a bug report.
    """

    CUDA = "cuda"
    ROCM = "rocm"
    METAL = "metal"
    SYCL = "sycl"
    OPENVINO = "openvino"
    VULKAN = "vulkan"
    CPU = "cpu"
    UNKNOWN = "unknown"


class Phase(StrEnum):
    """A run phase whose roles are loaded together on demand.

    Ingest OCRs and embeds (vision + embed); a query embeds, reranks, and generates
    (embed + rerank + chat). Roles sharing no phase are never co-resident, so on a
    tight host they may share one swap group instead of both reserving VRAM.
    """

    INGEST = "ingest"
    QUERY = "query"


class RoleTarget(StrEnum):
    """The kind of device a user names for one role."""

    AUTO = "auto"
    CPU = "cpu"
    GPU = "gpu"
    NPU = "npu"


class RunsOn(StrEnum):
    """Where the placement runs one instance."""

    CARDS = "cards"
    OWN_GPU = "own_gpu"
    SHARED_POOL = "shared_pool"
    CPU = "cpu"
    NPU = "npu"


class RerankMode(StrEnum):
    """Resolved reranker serving mode for one RERANK server.

    ``CROSS_ENCODER`` serves an encoder GGUF with rank-pooling embeddings;
    ``LLM`` serves a decoder GGUF generatively and scores yes/no logprobs.
    """

    CROSS_ENCODER = "cross_encoder"
    LLM = "llm"


@dataclass(frozen=True)
class RoleInfo:
    """The per-role knowledge the fleet needs to configure one llama-server.

    One row per ``WorkerRole``, so adding a role is a single registry entry and the
    scattered planning/placement/replica tuples all derive from here.
    """

    role: WorkerRole
    config_field: str  # the cfg ``*_model`` field whose value this role serves
    replicated: bool  # runs N data-parallel replicas (embed/vision)
    replica_knob: str | None  # cfg int field scaling replicas, None when not replicated
    one_server_per_card: bool  # never two instances on one card; replicas stop at the cards
    offload_all_layers: bool  # loader offloads every layer, ignoring cfg.n_gpu_layers
    flash_attn: bool  # runs with flash attention (chat/vision)
    pooled: bool  # pooled single-slot search role (embed/cross-encoder rerank)
    placement_rank: int  # placement order; the elastic chat model is charged last
    phases: frozenset[Phase]  # run phases that load this role (co-residency model)


ROLE_REGISTRY: dict[WorkerRole, RoleInfo] = {
    WorkerRole.CHAT: RoleInfo(
        role=WorkerRole.CHAT,
        config_field="chat_model",
        replicated=False,
        replica_knob=None,
        one_server_per_card=False,
        offload_all_layers=False,
        flash_attn=True,
        pooled=False,
        placement_rank=2,
        phases=frozenset({Phase.QUERY}),
    ),
    WorkerRole.EMBED: RoleInfo(
        role=WorkerRole.EMBED,
        config_field="embedding_model",
        replicated=True,
        replica_knob="embed_replicas",
        one_server_per_card=False,
        offload_all_layers=True,
        flash_attn=False,
        pooled=True,
        placement_rank=0,
        phases=frozenset({Phase.INGEST, Phase.QUERY}),
    ),
    WorkerRole.RERANK: RoleInfo(
        role=WorkerRole.RERANK,
        config_field="reranker_model",
        replicated=False,
        replica_knob=None,
        one_server_per_card=False,
        offload_all_layers=True,
        flash_attn=False,
        pooled=True,
        placement_rank=0,
        phases=frozenset({Phase.QUERY}),
    ),
    WorkerRole.VISION: RoleInfo(
        role=WorkerRole.VISION,
        config_field="vision_model",
        replicated=True,
        replica_knob="vision_replicas",
        one_server_per_card=True,
        offload_all_layers=True,
        flash_attn=True,
        pooled=False,
        placement_rank=1,
        phases=frozenset({Phase.INGEST}),
    ),
}
"""Single source of truth for per-role fleet configuration, ordered chat/embed/rerank/vision."""


MODEL_FIELD_TO_ROLE: dict[str, WorkerRole] = {
    info.config_field: role for role, info in ROLE_REGISTRY.items()
}
"""Config model-role field name -> the worker whose server serves it.

A model-role setting change reloads just that role's server (off-thread) rather
than dropping the whole fleet, so unrelated roles keep serving uninterrupted.
"""


MODEL_ROLE_FIELDS: frozenset[str] = frozenset(MODEL_FIELD_TO_ROLE)
"""The cfg ``*_model`` field names, as a set (settings overlay + reload routing)."""


ROLE_GATE_FIELD_TO_ROLE: dict[str, WorkerRole] = {"ocr": WorkerRole.VISION}
"""Non-model settings that decide whether a role is planned; a change reloads that role."""


REPLICATED_ROLES: tuple[WorkerRole, ...] = tuple(
    role for role, info in ROLE_REGISTRY.items() if info.replicated
)
"""Roles whose ``*_replicas`` knob scales data-parallel instances; others run one."""


def configured_model_message(role: WorkerRole, configured: str, requested: str) -> str:
    """User-facing rejection for a per-call model that differs from the configured one."""
    return (
        f"This engine serves the configured {role} model ({configured}). "
        f"To use '{requested}', set it as the {role} model in lilbee settings "
        f"(TUI /settings), then retry; the engine reloads automatically."
    )


def not_a_chat_model_message(requested: str) -> str:
    """User-facing refusal for a chat request that names an installed model of another task."""
    return f"'{requested}' is not a chat model. Name an installed chat model."


def chat_switch_refused_message(requested: str, previous: str, reason: str) -> str:
    """User-facing refusal for a chat model that could not replace the served one."""
    return (
        f"The chat model '{requested}' could not start ("
        + reason.rstrip(".")
        + f"). The chat model stays '{previous}'."
    )


def chat_model_kept_message(written: str, kept: str, reason: str) -> str:
    """User-facing notice for a saved chat model that could not start; *kept* runs in its place."""
    return (
        f"The chat model '{written}' is saved in the settings and could not start ("
        + reason.rstrip(".")
        + f"). The chat model '{kept}' keeps running. Set a chat model that can start."
    )


def unserved_role_message(engine: str, role: WorkerRole, served: Iterable[WorkerRole]) -> str:
    """User-facing refusal for a role that *engine* does not serve; names the roles it serves."""
    names = sorted(served)
    listed = names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"
    return f"Engine {engine} does not serve {role}. It serves {listed}."

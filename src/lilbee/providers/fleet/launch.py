"""The launch spec for one llama-server instance, shared by planning and llama-swap."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from lilbee.providers.fleet.rerank_pair import RerankPair
from lilbee.providers.roles import RerankMode, WorkerRole

# Separator between a role and its replica index in a llama-swap model id.
_REPLICA_SEP = "-"
# Stand-in for the binary of a record whose argv arrived empty (a foreign state file).
_UNKNOWN_BINARY = "an unrecorded binary"
# State keys that record a measurement, not a plan choice. Two readings of one
# volume differ, so a reload compares launches without them.
MEASURED_STATE_KEYS: frozenset[str] = frozenset({"read_bytes_per_s"})


def role_model_prefix(role: WorkerRole) -> str:
    """Prefix shared by every replica model id of *role* (``<role>-``)."""
    return f"{role.value}{_REPLICA_SEP}"


class CtxLimit(StrEnum):
    """A step that lowers a chat launch below the context its settings ask for."""

    TRAINED_WINDOW = "trained_window"
    CEILING = "num_ctx_max"
    LOAD_RETRY = "load_retry"
    NPU_CAP = "npu_cap"


@dataclass(frozen=True)
class CtxStep:
    """One lowering step: the trained or ceiling window it set, or the halvings of a retry."""

    limit: CtxLimit
    value: int

    def to_state(self) -> dict[str, Any]:
        return {"limit": self.limit.value, "value": self.value}

    @classmethod
    def from_state(cls, payload: dict[str, Any]) -> CtxStep:
        return cls(CtxLimit(payload["limit"]), int(payload["value"]))

    @property
    def text(self) -> str:
        """The sentence that tells an operator what this step did."""
        if self.limit is CtxLimit.TRAINED_WINDOW:
            return f"The model was trained for a {self.value}-token window."
        if self.limit is CtxLimit.CEILING:
            return f"The num_ctx_max setting caps the context at {self.value}."
        if self.limit is CtxLimit.NPU_CAP:
            return f"The NPU engine runs a {self.value}-token context, its own limit."
        return (
            "The engine ran out of device memory on load, so the context was halved "
            f"{self.value} time(s) to retry."
        )


def ctx_steps_text(steps: tuple[CtxStep, ...]) -> str | None:
    """The steps as one sentence per step, or ``None`` when no step lowered the window."""
    return " ".join(step.text for step in steps) or None


@dataclass
class InstanceLaunch:
    """Everything needed to run one llama-server, minus the port (claimed at spawn)."""

    role: WorkerRole
    argv: list[str]  # llama-server command WITHOUT --port; the runner appends it
    env_overrides: dict[str, str]  # backend-specific device-pinning env
    model: str
    token_cap: int | None = None  # per-slot ctx for embed/rerank input truncation
    weights_bytes: int = 0  # model file size on disk; scales the cold-load timeout
    slots: int = 1  # --parallel continuous-batching slots; chat concurrency capacity
    ctx: int = 0  # per-slot context the server runs with; what a client should fit to
    # The chat ctx target the builder planned against (num_ctx pin else
    # chat_n_ctx_target); 0 for non-chat roles and pre-field records. A
    # co-tenant whose target this covers adopts the engine even when the
    # served window is smaller: the same planner aiming at least as high
    # already achieved this window, so a rebuild cannot beat it.
    built_ctx_target: int = 0
    # The context length the model's header says it was trained for; 0 for non-chat
    # roles and when the header gives none. Plan-time only: not written to state.
    trained_ctx: int = 0
    # The steps that lowered a chat window below built_ctx_target, in the order they
    # applied; empty when none did. A window a memory fit lowered names no step.
    ctx_steps: tuple[CtxStep, ...] = ()
    # The vision slot ceiling the builder fitted against (vision_ocr_concurrency);
    # 0 for other roles and pre-field records.
    built_slots_target: int = 0
    replica: int = 0  # index within the role's data-parallel pool (0 = single server)
    rerank_mode: RerankMode | None = None  # set only for RERANK; picks the client scoring path
    # The special tokens a cross-encoder reranker reads around a query and a
    # document, from its GGUF; None for every other launch and pre-field records.
    rerank_pair: RerankPair | None = None
    # GPU bytes placement charged this instance. Carried so the engine's own
    # startup report can be checked against it once the server is up; 0 for a
    # model the estimator could not size, where there is nothing to compare.
    est_vram_bytes: int = 0
    # What placement charged each card this instance runs on, keyed by the name
    # the engine prints for it. The scalar above cannot distinguish a split that
    # landed 50/50 from one that landed 80/20, and the second is the one that
    # overruns a card.
    est_vram_by_device: dict[str, int] = field(default_factory=dict)
    est_unreported_bytes: int = 0
    """Estimated bytes the engine allocates but never reports in its buffer lines.

    A vision projector's weights are the case: llama.cpp allocates them without
    emitting a "buffer size" line, so the readback total is short by exactly this
    much and the self-check would warn on a load that was sized correctly.

    Log-mode readback only. An engine serving GET /memory reports the projector
    per device in its mmproj field, so that path compares the full estimate and
    ignores this.
    """
    settings: str = ""
    est_host_bytes: int = 0
    """Host bytes the estimate expects chat to hold when the engine fits its layers.

    The readback says the engine left chat weights in system memory when the
    host holds more than this. 0 where the engine's fit does not run.
    """
    est_host_cache_bytes: int = 0
    """System memory the plan grants the engine's prompt cache and context checkpoints.

    The ``--cache-ram`` limit plus every slot's checkpoints. Apart from
    ``est_host_bytes``: the readback compares that with the engine's buffers, and
    these caches are not buffers.
    """
    share_bound: bool = field(default=False, repr=False)
    """Whether the engine's fit moves chat layers only because of the usable share."""
    card_free_bytes: int = field(default=0, repr=False)
    """The free memory of the chat card that the launch check read; 0 with no check."""
    swap_extras: Mapping[str, Any] = field(default_factory=dict)
    """Keys the engine adds to its llama-swap model entry; empty for llama.cpp."""
    server_binary: str = ""
    """The server executable the launch runs; argv may start with a wrapper such as env.

    Empty in a record written before the field existed.
    """
    swap_class: str = ""
    """The residency class this launch stays loaded with; empty means a class of its own."""
    engine: str = ""
    """The engine the plan chose for this launch; empty in a record from before the field.

    Adoption reads the engine from here, so it never asks the engine book again.
    """
    read_bytes_per_s: int = field(default=0, repr=False)
    """The measured read rate of the volume that holds the weights; 0 when not measured.

    A volume slower than the conservative disk rate stretches the cold-load timeout.
    The value is a reading of this host's disk, not a plan decision, so the repr
    that pins a plan leaves it out.
    """

    def to_state(self) -> dict:
        """JSON-safe form written into every engine state file so a guest lilbee
        can read the serving contract and bind."""
        return {
            "role": self.role.value,
            "argv": list(self.argv),
            "env_overrides": dict(self.env_overrides),
            "model": self.model,
            "token_cap": self.token_cap,
            "weights_bytes": self.weights_bytes,
            "slots": self.slots,
            "ctx": self.ctx,
            "built_ctx_target": self.built_ctx_target,
            "ctx_steps": [step.to_state() for step in self.ctx_steps],
            "built_slots_target": self.built_slots_target,
            "replica": self.replica,
            "rerank_mode": self.rerank_mode.value if self.rerank_mode else None,
            "rerank_pair": self.rerank_pair.to_state() if self.rerank_pair else None,
            "est_vram_bytes": self.est_vram_bytes,
            "est_vram_by_device": dict(self.est_vram_by_device),
            "est_unreported_bytes": self.est_unreported_bytes,
            "est_host_bytes": self.est_host_bytes,
            "est_host_cache_bytes": self.est_host_cache_bytes,
            "share_bound": self.share_bound,
            "card_free_bytes": self.card_free_bytes,
            "settings": self.settings,
            "swap_extras": dict(self.swap_extras),
            "server_binary": self.server_binary,
            "swap_class": self.swap_class,
            "engine": self.engine,
            "read_bytes_per_s": self.read_bytes_per_s,
        }

    @classmethod
    def from_state(cls, payload: dict) -> InstanceLaunch:
        """Rebuild a launch from :meth:`to_state` output; raises on a foreign shape."""
        raw_mode = payload.get("rerank_mode")
        raw_pair = payload.get("rerank_pair")
        return cls(
            role=WorkerRole(payload["role"]),
            argv=list(payload["argv"]),
            env_overrides=dict(payload.get("env_overrides") or {}),
            model=str(payload["model"]),
            token_cap=payload.get("token_cap"),
            weights_bytes=int(payload.get("weights_bytes") or 0),
            slots=int(payload.get("slots") or 1),
            est_vram_bytes=int(payload.get("est_vram_bytes") or 0),
            est_unreported_bytes=int(payload.get("est_unreported_bytes") or 0),
            est_host_bytes=int(payload.get("est_host_bytes") or 0),
            est_host_cache_bytes=int(payload.get("est_host_cache_bytes") or 0),
            share_bound=bool(payload.get("share_bound")),
            card_free_bytes=int(payload.get("card_free_bytes") or 0),
            est_vram_by_device={
                str(k): int(v) for k, v in (payload.get("est_vram_by_device") or {}).items()
            },
            ctx=int(payload.get("ctx") or 0),
            built_ctx_target=int(payload.get("built_ctx_target") or 0),
            ctx_steps=tuple(CtxStep.from_state(step) for step in payload.get("ctx_steps") or ()),
            built_slots_target=int(payload.get("built_slots_target") or 0),
            replica=int(payload.get("replica") or 0),
            rerank_mode=RerankMode(raw_mode) if raw_mode else None,
            rerank_pair=RerankPair.from_state(raw_pair) if raw_pair else None,
            settings=str(payload.get("settings") or ""),
            swap_extras=dict(payload.get("swap_extras") or {}),
            server_binary=str(payload.get("server_binary") or ""),
            swap_class=str(payload.get("swap_class") or ""),
            engine=str(payload.get("engine") or ""),
            read_bytes_per_s=int(payload.get("read_bytes_per_s") or 0),
        )

    @property
    def binary(self) -> str:
        """The llama-server this instance runs: the argv's first word."""
        return next(iter(self.argv), _UNKNOWN_BINARY)

    @property
    def model_id(self) -> str:
        """The llama-swap model id for this instance: ``<role>-<replica>``."""
        return f"{role_model_prefix(self.role)}{self.replica}"

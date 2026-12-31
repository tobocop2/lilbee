"""The planner's answer for a model that is not configured: does it serve this file?"""

from __future__ import annotations

import functools
import logging
from collections.abc import Mapping
from dataclasses import dataclass

from lilbee.core.config.context import active_config, config_scope
from lilbee.providers.base import ProviderError
from lilbee.providers.fleet.engines.base import EngineAdapter
from lilbee.providers.fleet.planning import (
    ResolvedPlacement,
    resolve_placement_plan,
    role_unplaceable_reason,
)
from lilbee.providers.roles import ROLE_REGISTRY, WorkerRole

log = logging.getLogger(__name__)

_ANY_MODEL = "<model>"


@dataclass(frozen=True)
class Judgement:
    """Whether the planner serves a model on this computer."""

    served: bool
    tight: bool = False
    reason: str = ""
    """The planner's sentence for a refusal."""


def judge_file(
    model: str, role: WorkerRole, *, engines: Mapping[WorkerRole, EngineAdapter]
) -> Judgement | None:
    """Plan the fleet with *model*, a ref or a file path, as the *role* model.

    None when the planner has no answer.
    The other roles stay as configured, so the answer counts the models that run beside it.
    """
    field = ROLE_REGISTRY[role].config_field
    candidate = active_config().model_copy(update={field: model})
    try:
        with config_scope(candidate):
            plan = resolve_placement_plan(None, engines=engines)
            return _read_plan(plan, role, model, engines)
    except (ProviderError, OSError, ValueError) as exc:
        log.debug("No judgement for %s: %s", model, exc)
        _warn_no_judgement(str(exc).replace(model, _ANY_MODEL))
        return None


@functools.cache
def _warn_no_judgement(cause: str) -> None:
    """Log once per cause that the planner could not judge a model."""
    log.warning("lilbee could not check whether a model fits this computer: %s", cause)


def _read_plan(
    plan: ResolvedPlacement,
    role: WorkerRole,
    model: str,
    engines: Mapping[WorkerRole, EngineAdapter],
) -> Judgement | None:
    """The answer for *role* on *model* in *plan*."""
    skipped = role in plan.skipped_not_installed or role not in engines
    if skipped or role in plan.size_unknown_roles:
        return None
    reason = plan.unlaunched_roles.get(role) or plan.unplaceable_reasons.get(role)
    if not reason:
        if any(instance.role is role for instance in plan.instances):
            return Judgement(served=True, tight=role in plan.tight_roles)
        # The plan leaves out a model that is past all the memory, and names no reason.
        total_vram = sum(device.total_bytes for device in plan.devices)
        reason = role_unplaceable_reason(role, model, total_vram, engine=engines[role])
    return Judgement(served=False, reason=reason)

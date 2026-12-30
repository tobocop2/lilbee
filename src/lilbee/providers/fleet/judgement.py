"""The planner's answer for a model that is not configured: does it serve this file?"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass

from lilbee.core.config.context import active_config, config_scope
from lilbee.providers.base import ProviderError
from lilbee.providers.fleet.engines.base import EngineAdapter
from lilbee.providers.fleet.planning import ResolvedPlacement, resolve_placement_plan
from lilbee.providers.roles import ROLE_REGISTRY, WorkerRole

log = logging.getLogger(__name__)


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
    except (ProviderError, OSError, ValueError) as exc:
        log.debug("No judgement for %s: %s", model, exc)
        return None
    return _read_plan(plan, role)


def _read_plan(plan: ResolvedPlacement, role: WorkerRole) -> Judgement | None:
    """The answer for *role* in *plan*."""
    if role in plan.size_unknown_roles:
        return None
    reason = plan.unlaunched_roles.get(role) or plan.unplaceable_reasons.get(role)
    if reason:
        return Judgement(served=False, reason=reason)
    if not any(instance.role is role for instance in plan.instances):
        return None
    return Judgement(served=True, tight=role in plan.tight_roles)

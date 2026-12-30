"""The planner's answer for a chat model that is not configured: does it serve this file?"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from lilbee.core.config.context import active_config, config_scope
from lilbee.providers.base import ProviderError
from lilbee.providers.fleet.engines.base import EngineAdapter
from lilbee.providers.fleet.planning import ResolvedPlacement, resolve_placement_plan
from lilbee.providers.roles import WorkerRole

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Judgement:
    """Whether the planner serves a chat model on this computer."""

    served: bool
    tight: bool = False
    reason: str = ""
    """The planner's sentence for a refusal."""


def judge_chat_file(
    model_path: Path, *, engines: Mapping[WorkerRole, EngineAdapter]
) -> Judgement | None:
    """Plan the fleet with *model_path* as the chat model; None when the planner has no answer.

    The other roles stay as configured, so the answer counts the models that run beside it.
    """
    candidate = active_config().model_copy(update={"chat_model": str(model_path)})
    try:
        with config_scope(candidate):
            plan = resolve_placement_plan(None, engines=engines)
    except (ProviderError, OSError, ValueError) as exc:
        log.debug("No judgement for %s: %s", model_path.name, exc)
        return None
    return _read_plan(plan)


def _read_plan(plan: ResolvedPlacement) -> Judgement | None:
    """The chat role's answer in *plan*."""
    chat = WorkerRole.CHAT
    if chat in plan.size_unknown_roles:
        return None
    reason = plan.unlaunched_roles.get(chat) or plan.unplaceable_reasons.get(chat)
    if reason:
        return Judgement(served=False, reason=reason)
    if not any(instance.role is chat for instance in plan.instances):
        return None
    return Judgement(served=True, tight=chat in plan.tight_roles)

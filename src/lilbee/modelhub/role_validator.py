"""Role-slot assignment validation for the four model config fields."""

import logging
import os
import sys
from collections.abc import Callable
from typing import cast

from lilbee.catalog import CatalogModel, find_pick
from lilbee.catalog.content import helper_refusal
from lilbee.catalog.hf_client import HfClient
from lilbee.catalog.refs import canonical_ref, is_bare_hf_repo
from lilbee.catalog.types import ModelTask
from lilbee.core.client_text import ClientFacing, for_client
from lilbee.core.config import Config, cfg
from lilbee.core.remedy import Step, remedy
from lilbee.modelhub.install_state import InstallState, install_state
from lilbee.modelhub.registry import ModelRegistry
from lilbee.providers.config_rules import model_field_refusal
from lilbee.providers.model_ref import is_native_gguf_ref
from lilbee.providers.roles import MODEL_ROLE_FIELDS
from lilbee.providers.server_registry import BUILTIN_PREFIXES, route_for

log = logging.getLogger(__name__)

# Test-only bypass. Both the env var and pytest must be present so a
# leaked env var cannot disable validation in production.
_SKIP_MODEL_TASK_VALIDATION_ENV = "LILBEE_SKIP_MODEL_TASK_VALIDATION"

MODEL_FIELD_TO_TASK: dict[str, str] = {
    "chat_model": "chat",
    "embedding_model": "embedding",
    "vision_model": "vision",
    "reranker_model": "rerank",
}


class TaskMismatchError(ClientFacing, ValueError):
    """A role slot was assigned a model whose catalog task does not match.

    Carries the structured fields so each surface (HTTP, CLI, TUI, MCP)
    can format its own user-facing message. The default ``str()`` form is
    surface-neutral so it is safe to surface unmodified.
    """

    def __init__(self, ref: str, entry_task: ModelTask, expected_task: ModelTask) -> None:
        self.ref = ref
        self.entry_task = entry_task
        self.expected_task = expected_task
        super().__init__(f"Model '{ref}' is a {entry_task} model, not {expected_task}.")


def _model_task_validation_bypassed() -> bool:
    if not os.environ.get(_SKIP_MODEL_TASK_VALIDATION_ENV):
        return False
    return sys.modules.get("pytest") is not None


def _resolve_installed_task(registry: ModelRegistry, ref: str) -> ModelTask | None:
    """Return the manifest's ``ModelTask`` for *ref*, or ``None``.

    Raises ``ValueError`` when the manifest names a task this lilbee does not know.
    """
    manifest = registry.get_manifest(ref)
    if manifest is None:
        return None
    if manifest.task is None:
        raise for_client(ValueError(helper_refusal(ref)))
    if manifest.task not in tuple(ModelTask):
        raise for_client(
            ValueError(
                f"Model '{ref}' has an unknown task '{manifest.task}', so it cannot be "
                "assigned to a role. Update lilbee, or remove the model with "
                + remedy(Step.REMOVE_MODEL, "'lilbee model rm <ref>'", model="<ref>")
                + "."
            )
        )
    return ModelTask(manifest.task)


def _is_registry_ref(ref: str) -> bool:
    """Whether *ref* names something the model registry can hold."""
    if not ref or not ref.strip():
        return False
    prefix, slash, _ = ref.partition("/")
    return prefix not in BUILTIN_PREFIXES and not (slash and route_for(prefix))


def _skips_catalog_check(ref: str, *, allow_bypass: bool) -> bool:
    """Whether *ref* skips the catalog check."""
    if not _is_registry_ref(ref):
        return True
    return allow_bypass and _model_task_validation_bypassed()


def needs_server_check(ref: str) -> bool:
    """Whether only a model server or a provider can say that *ref* is a model."""
    if not ref.strip() or _is_registry_ref(ref):
        return False
    return not _model_task_validation_bypassed()


def _canonical_pick_ref(ref: str, entry: CatalogModel, want: ModelTask) -> str:
    """Role-check a current pick and choose the canonical ref to persist."""
    if entry.task != want:
        raise TaskMismatchError(ref, ModelTask(entry.task), want)
    # Keep a full ``<repo>/<file>.gguf`` so resolve_model_path lands on the
    # exact installed quant; fall back to the pick's own ref otherwise.
    if is_native_gguf_ref(ref):
        return ref
    canonical: str = entry.ref
    return canonical


def _installed_ref_and_task(ref: str, want: ModelTask) -> tuple[str, str | None]:
    """Canonical installed ref for *ref* and its role-relevant task, task None if absent.

    A bare ``<org>/<repo>`` ref canonicalizes to its installed quant's full ref
    so the persisted value always names the exact GGUF file. A chat model with
    an mmproj projector is a vision model, the same rule the vision picker
    uses, so it reports the vision task when *want* is vision.
    """
    registry = ModelRegistry(cfg.models_dir)
    ref = registry.installed_ref(ref)
    if is_bare_hf_repo(ref):
        ref = registry.installed_ref_for_repo(ref) or ref
    task = _resolve_installed_task(registry, ref)
    if want is ModelTask.VISION and task is ModelTask.CHAT and registry.has_vision_projector(ref):
        task = ModelTask.VISION
    return ref, task


def _not_installed(ref: str) -> ValueError:
    """The error for a ref that is neither a current pick nor installed."""
    return for_client(
        ValueError(
            f"Model '{ref}' is not installed. "
            + remedy(
                Step.INSTALL_FROM_CATALOG,
                "Install it with 'lilbee model pull <ref>' (or POST /api/models/pull)",
            )
            + " before assigning it to a role."
        )
    )


def validate_model_task_assignment(
    field_name: str, ref: str, *, hf_client_for: Callable[[], HfClient], allow_bypass: bool = True
) -> str:
    """Check *ref* is assignable to *field_name*; return the canonical ref.

    *hf_client_for* gives the HF client. It runs only when the ref needs a remote
    lookup, so an installed or bypass ref never builds the client's owner.

    A current pick carries its own task, so it can be role-checked before it is
    installed, which is what the catalog UI offers. Anything else is checked
    against the installed manifest, the only other thing that can vouch for a
    model's role. Raises ``TaskMismatchError`` on role mismatch and
    ``ValueError`` when the model is neither a pick nor installed, or when the mlx
    engine cannot run it for that role.
    """
    refusal = model_field_refusal(field_name, ref)
    if refusal is not None:
        raise for_client(ValueError(refusal))
    if _skips_catalog_check(ref, allow_bypass=allow_bypass):
        return ref
    ref = canonical_ref(ref)
    want = ModelTask(MODEL_FIELD_TO_TASK[field_name])
    # The manifest is consulted first because it answers without touching the
    # network. This runs on the TUI main thread from /model and the model-bar
    # picker, where resolving picks would block the UI.
    installed_ref, installed_task = _installed_ref_and_task(ref, want)
    if installed_task is not None:
        if installed_task != want:
            raise TaskMismatchError(installed_ref, ModelTask(installed_task), want)
        return installed_ref
    entry = find_pick(ref, hf_client=hf_client_for())
    if entry is not None:
        return _canonical_pick_ref(ref, entry, want)
    raise _not_installed(installed_ref)


_MISSING_ROLE_WARNING = (
    "%s is set to '%s', which the model registry does not hold. No model listing "
    "shows it and the HTTP chat route cannot resolve it. Install a model with "
    "'lilbee model pull <ref>' (or POST /api/models/pull), then set the role to that ref."
)

_LOOSE_FILE_ROLE_WARNING = (
    "%s is set to '%s', a GGUF file outside the model registry. The TUI and CLI load it, "
    "but no model listing shows it. Install a catalog ref with 'lilbee model pull <ref>' "
    "(or POST /api/models/pull) to list it."
)


def configured_role_refs(config: Config) -> dict[str, str]:
    """The model-role fields of *config*, keyed by field name.

    The field set comes from the role registry, so a new role is reported
    without editing this module.
    """
    return cast("dict[str, str]", config.model_dump(include=set(MODEL_ROLE_FIELDS)))


def unregistered_role_refs(config: Config, registry: ModelRegistry) -> dict[str, str]:
    """Role fields of *config* naming a ref *registry* does not hold.

    Blank and provider-prefixed refs are excluded; neither belongs to the
    registry. Reporting refuses nothing, so it runs on every start.
    """
    return {
        field_name: ref
        for field_name, ref in configured_role_refs(config).items()
        if _is_registry_ref(ref) and install_state(ref, registry) is not InstallState.REGISTERED
    }


def warn_unregistered_role_refs(config: Config, registry: ModelRegistry) -> None:
    """Log one warning per role field of *config* that *registry* does not hold.

    A ref that names a GGUF file on disk gets its own message: it loads, so
    telling it to pull that path would prescribe a command that cannot run.
    The chat role gets none: the chat routes and the model listings serve a
    GGUF path through the same install-state check, so nothing is missing.
    """
    for field_name, ref in sorted(unregistered_role_refs(config, registry).items()):
        loose = install_state(ref, registry) is InstallState.LOOSE_FILE
        if loose and MODEL_FIELD_TO_TASK[field_name] == ModelTask.CHAT:
            continue
        template = _LOOSE_FILE_ROLE_WARNING if loose else _MISSING_ROLE_WARNING
        log.warning(template, field_name, ref)

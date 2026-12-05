"""Which models the mlx engine runs for each role.

The config validators call this module while ``lilbee.core.config`` loads, so it imports
neither the config nor the engines package.
"""

from __future__ import annotations

from lilbee.catalog.refs import model_format, parse_model_ref
from lilbee.catalog.types import ModelFormat
from lilbee.providers.model_ref import routes_to_native_model
from lilbee.providers.roles import WorkerRole

SERVED_FAMILIES: dict[WorkerRole, tuple[str, str]] = {
    WorkerRole.EMBED: ("Qwen3-Embedding", "mlx-community/Qwen3-Embedding-0.6B-8bit#mlx"),
    WorkerRole.RERANK: ("Qwen3-Reranker", "mlx-community/Qwen3-Reranker-0.6B-4bit#mlx"),
}
"""The one model family that the embed server runs for each of its roles, and an example ref.

The server implements the pooling of Qwen3-Embedding and the prompt of Qwen3-Reranker only.
"""


def role_refusal(role: WorkerRole, ref: str) -> str | None:
    """Why the mlx engine cannot serve *ref* for *role*, in plain words, or ``None``.

    Only a ``#mlx`` ref that routes to the mlx engine is checked, and only for a role that
    the embed server serves. The family is read from the repo name.
    """
    served = SERVED_FAMILIES.get(role)
    if (
        served is None
        or model_format(ref) is not ModelFormat.MLX
        or not routes_to_native_model(ref)
    ):
        return None
    family, example = served
    repo = parse_model_ref(ref).hf_repo
    if family.lower() in repo.rsplit("/", 1)[-1].lower():
        return None
    return (
        f"The mlx engine runs the {role.value} role only for {family} models, and {repo} is "
        f"not one. Choose a {family} model, for example {example}."
    )

"""What a user reads when the rerank step of a search fails.

A leaf module: the searcher and the reranker both need it, and the reranker
imports the query package that holds the searcher.
"""

from __future__ import annotations

from lilbee.core.health_warnings import HealthWarning, WarningCode
from lilbee.core.remedy import Step, remedy
from lilbee.providers.base import (
    PROVIDER_CLOSED_MESSAGE,
    SERVER_STOPPING_MESSAGE,
    ProviderError,
    ProviderErrorKind,
)

_STATUS_COMMAND = remedy(Step.STATUS, "lilbee status")

# The cause and remedy a user reads for each error kind. The error text never reaches a client:
# it can hold a server address with credentials, so the full error goes to the log only.
_FAILURE_TEXTS: dict[ProviderErrorKind, tuple[str, str]] = {
    ProviderErrorKind.AUTH: (
        "The reranker refused the credentials.",
        "Check the API key of the reranker preset.",
    ),
    ProviderErrorKind.RATE_LIMIT: ("The reranker is rate limited.", "Wait, then search again."),
    ProviderErrorKind.NOT_FOUND: (
        "The reranker model or preset was not found.",
        "Check reranker_model and the preset with " + _STATUS_COMMAND + ".",
    ),
    ProviderErrorKind.BAD_REQUEST: (
        "The reranker refused the request.",
        "Check reranker_model with " + _STATUS_COMMAND + ".",
    ),
    ProviderErrorKind.CONNECTION: (
        "The reranker did not answer.",
        "Check that the reranker server runs, then search again.",
    ),
    ProviderErrorKind.SERVER: (
        "The reranker reported a server error.",
        "Search again, or check the reranker server log.",
    ),
    ProviderErrorKind.CONTEXT_OVERFLOW: (
        "A candidate is longer than the reranker window.",
        "Use a reranker with a longer window.",
    ),
    ProviderErrorKind.CAPACITY: (
        "The reranker has no free capacity.",
        "Search again when other work ends.",
    ),
    ProviderErrorKind.STARTING: (
        "The reranker is still starting.",
        "Search again in a moment.",
    ),
    ProviderErrorKind.WARM_TIMEOUT: (
        "The reranker did not finish starting in time.",
        "Run the reranker on a GPU, or clear the reranker_model setting.",
    ),
    ProviderErrorKind.ENGINE_MISSING: (
        "The reranker engine is not installed.",
        "Run " + _STATUS_COMMAND + " to see which engine is missing.",
    ),
}
# A stop or a close ends the call with STARTING; its sentence is the cause.
_STOP_REMEDIES = {
    SERVER_STOPPING_MESSAGE: "Search again when the server runs again.",
    PROVIDER_CLOSED_MESSAGE: "Search again.",
}
_UNKNOWN_TEXT = (
    "The reranker raised an error.",
    "Search again, or clear the reranker_model setting. Run "
    + _STATUS_COMMAND
    + " to check the reranker.",
)


class RerankScoreError(ValueError):
    """A provider returned no scores, or a count that cannot pair with the candidates."""

    def __init__(self, returned: int | None, expected: int) -> None:
        got = "no scores" if returned is None else f"{returned} scores"
        self.detail = f"returned {got} for {expected} candidates"
        super().__init__(f"Reranker {self.detail}")


def rerank_failure(exc: Exception) -> HealthWarning:
    """The warning for a failed rerank: a fixed cause and remedy for the kind of *exc*."""
    if isinstance(exc, RerankScoreError):
        cause: str = f"The reranker {exc.detail}."
        fix: str = _UNKNOWN_TEXT[1]
    else:
        if isinstance(exc, ProviderError):
            kind = exc.kind
        elif isinstance(exc, OSError):
            kind = ProviderErrorKind.CONNECTION
        else:
            kind = ProviderErrorKind.UNKNOWN
        cause, fix = _FAILURE_TEXTS.get(kind, _UNKNOWN_TEXT)
        if isinstance(exc, ProviderError) and exc.public_message in _STOP_REMEDIES:
            cause, fix = exc.public_message, _STOP_REMEDIES[exc.public_message]
    return HealthWarning(
        code=WarningCode.RERANK_FAILED,
        message=f"Reranking failed: results are in retrieval order. {cause}",
        remedy=fix,
    )

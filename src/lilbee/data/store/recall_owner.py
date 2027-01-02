"""Which memories an owner recalls, saves, lists and removes."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

from .lance_helpers import agent_recall_predicate, human_recall_predicate, owned_predicate
from .types import LOCAL_OWNER

_ANSWERING_FOR: ContextVar[str] = ContextVar("lilbee_answering_for", default=LOCAL_OWNER)


@contextmanager
def answering_for(owner: str) -> Iterator[None]:
    """Make the answers started in this context recall and save memories as *owner*."""
    token = _ANSWERING_FOR.set(owner)
    try:
        yield
    finally:
        _ANSWERING_FOR.reset(token)


def answer_owner() -> str:
    """The owner of the answer in this context."""
    return _ANSWERING_FOR.get()


def recall_predicate(owner: str) -> str:
    """SQL predicate for the memories *owner* recalls."""
    return human_recall_predicate() if owner == LOCAL_OWNER else agent_recall_predicate(owner)


def listed_predicate(owner: str) -> str:
    """SQL predicate for the memories *owner* lists and removes.

    The person, and so each program with the server token, gets what their answers
    recall. An agent over MCP gets only its own.
    """
    return recall_predicate(owner) if owner == LOCAL_OWNER else owned_predicate(owner)

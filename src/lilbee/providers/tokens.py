"""One token count: the engine's own answer, else one byte-based fallback."""

from __future__ import annotations

import hashlib
import logging
import math
import threading
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from lilbee.core.config import cfg
from lilbee.providers.base import ProviderError
from lilbee.providers.roles import WorkerRole

if TYPE_CHECKING:
    from lilbee.providers.base import LLMProvider

log = logging.getLogger(__name__)

# The one fallback rule. Bytes over-count CJK and emoji, the safe side of a context budget.
FALLBACK_BYTES_PER_TOKEN = 3

_CACHE_SIZE = 256


def fallback_tokens(text: str) -> int:
    """Token estimate of *text*: 0 for empty text, else ceil(UTF-8 bytes / 3)."""
    if not text:
        return 0
    return max(1, math.ceil(len(text.encode("utf-8")) / FALLBACK_BYTES_PER_TOKEN))


def fallback_chars(tokens: int) -> int:
    """Characters that *tokens* tokens hold under the fallback rule."""
    return tokens * FALLBACK_BYTES_PER_TOKEN


def fallback_cut(text: str, tokens: int) -> str:
    """The longest prefix of *text* that the fallback rule counts as at most *tokens* tokens."""
    room = tokens * FALLBACK_BYTES_PER_TOKEN
    return text.encode("utf-8")[:room].decode("utf-8", errors="ignore")


def scaled_tokens(text: str, ratio: float) -> int:
    """The fallback estimate of *text* times *ratio*, at least 1 for non-empty text."""
    base = fallback_tokens(text)
    return max(1, math.ceil(base * ratio)) if base else 0


@dataclass(frozen=True)
class TokenCount:
    """A token count and whether the engine produced it."""

    tokens: int
    exact: bool


class _TokenCache:
    """A bounded LRU of engine answers, keyed by provider, role, model and text hash."""

    def __init__(self, size: int = _CACHE_SIZE) -> None:
        self._size = size
        self._entries: OrderedDict[tuple[int, WorkerRole, str, str], int] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: tuple[int, WorkerRole, str, str]) -> int | None:
        with self._lock:
            tokens = self._entries.get(key)
            if tokens is not None:
                self._entries.move_to_end(key)
            return tokens

    def put(self, key: tuple[int, WorkerRole, str, str], tokens: int) -> None:
        with self._lock:
            self._entries[key] = tokens
            self._entries.move_to_end(key)
            while len(self._entries) > self._size:
                self._entries.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()


token_cache = _TokenCache()


def _ask_engine(provider: LLMProvider, text: str, role: WorkerRole) -> int | None:
    """The engine's count of *text* for *role*, or None when it gives no usable answer."""
    try:
        if role is WorkerRole.EMBED:
            tokens: int | None = provider.count_tokens(text)
        else:
            tokens = provider.count_chat_text_tokens(text)
    except (NotImplementedError, ProviderError):
        log.debug("Engine token count failed; using the fallback.", exc_info=True)
        return None
    return tokens if tokens and tokens > 0 else None


def count_text(
    text: str, *, role: WorkerRole = WorkerRole.CHAT, provider: LLMProvider | None = None
) -> TokenCount:
    """Count *text* with the engine of *role*; fall back when it cannot answer.

    Empty text is 0 with no engine call. *provider* defaults to the active one.
    """
    if not text:
        return TokenCount(0, True)
    if provider is None:
        from lilbee.app.services import get_services

        provider = get_services().provider
    model = str(cfg.embedding_model if role is WorkerRole.EMBED else cfg.chat_model)
    key = (id(provider), role, model, hashlib.sha256(text.encode("utf-8")).hexdigest())
    cached = token_cache.get(key)
    if cached is not None:
        return TokenCount(cached, True)
    tokens = _ask_engine(provider, text, role)
    if tokens is None:
        return TokenCount(fallback_tokens(text), False)
    token_cache.put(key, tokens)
    return TokenCount(tokens, True)


def calibrated_cost(
    sample: str, *, role: WorkerRole = WorkerRole.CHAT, provider: LLMProvider | None = None
) -> Callable[[str], int]:
    """A per-text cost scaled so *sample* costs what the engine counts, from one engine call.

    The cost is the fallback itself when the engine gives no answer.
    """
    counted = count_text(sample, role=role, provider=provider)
    base = fallback_tokens(sample)
    ratio = counted.tokens / base if counted.exact and base else 1.0
    return lambda text: scaled_tokens(text, ratio)

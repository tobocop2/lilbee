"""One token count: the engine's own answer, else one byte-based fallback."""

from __future__ import annotations

import hashlib
import logging
import math
import threading
import weakref
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from lilbee.core.config import cfg
from lilbee.providers.base import ProviderError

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
    """Characters of a full *tokens*-token text, never fewer: a floor, not a cap.

    A character holds at least one byte, so a text of *tokens* tokens has at most
    this many characters. Cut with :func:`fallback_cut` where the cap must hold.
    """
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
    """A bounded LRU of engine answers, keyed by model and text hash.

    Each entry holds a weak reference to the provider that answered. A lookup
    from any other provider misses, so a new provider at a reused address never
    reads the count of an old one.
    """

    def __init__(self, size: int = _CACHE_SIZE) -> None:
        self._size = size
        self._entries: OrderedDict[tuple[str, str], tuple[weakref.ref[LLMProvider], int]] = (
            OrderedDict()
        )
        self._lock = threading.Lock()

    def get(self, key: tuple[str, str], provider: LLMProvider) -> int | None:
        with self._lock:
            entry = self._entries.get(key)
            if entry is None or entry[0]() is not provider:
                return None
            self._entries.move_to_end(key)
            return entry[1]

    def put(self, key: tuple[str, str], provider: LLMProvider, tokens: int) -> None:
        with self._lock:
            self._entries[key] = (weakref.ref(provider), tokens)
            self._entries.move_to_end(key)
            while len(self._entries) > self._size:
                self._entries.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()


token_cache = _TokenCache()


def _ask_engine(provider: LLMProvider, text: str) -> int | None:
    """The chat engine's count of *text*, or None when it gives no usable answer."""
    try:
        tokens = provider.count_chat_text_tokens(text)
    except (NotImplementedError, ProviderError):
        log.debug("Engine token count failed; using the fallback.", exc_info=True)
        return None
    return tokens if tokens and tokens > 0 else None


def count_text(
    text: str, *, provider: LLMProvider | None = None, model: str | None = None
) -> TokenCount:
    """Count *text* with the chat engine; fall back when it cannot answer.

    Empty text is 0 with no engine call. *provider* defaults to the active one,
    and *model* to the configured chat model; the answer is cached per model.
    """
    if not text:
        return TokenCount(0, True)
    if provider is None:
        from lilbee.app.services import get_services

        provider = get_services().provider
    key = (model or str(cfg.chat_model), hashlib.sha256(text.encode("utf-8")).hexdigest())
    cached = token_cache.get(key, provider)
    if cached is not None:
        return TokenCount(cached, True)
    tokens = _ask_engine(provider, text)
    if tokens is None:
        return TokenCount(fallback_tokens(text), False)
    token_cache.put(key, provider, tokens)
    return TokenCount(tokens, True)


def calibrated_cost(sample: str, *, provider: LLMProvider | None = None) -> Callable[[str], int]:
    """A per-text cost scaled so *sample* costs what the engine counts, from one engine call.

    The cost is the fallback itself when the engine gives no answer.
    """
    counted = count_text(sample, provider=provider)
    base = fallback_tokens(sample)
    ratio = counted.tokens / base if counted.exact and base else 1.0
    return lambda text: scaled_tokens(text, ratio)

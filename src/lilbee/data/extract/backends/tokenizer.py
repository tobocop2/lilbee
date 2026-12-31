"""lilbee's embedder tokenizer exposed as a xberg plugin tokenizer backend.

xberg's chunk sizer can budget in tokens, but only with tokenizers it loads itself;
lilbee's embedder is a GGUF model whose vocab isn't published that way. This lets
``chunk_size`` be a real token ceiling instead of a chars-per-token guess (off by
2-4x on token-dense text).
"""

from __future__ import annotations

import hashlib
import logging
import threading
import weakref
from typing import TYPE_CHECKING

from cachetools import LRUCache, cached

from lilbee.core.tokens import sizing_tokens
from lilbee.data.types import TokenizerBackendName
from lilbee.providers.base import ProviderError, ProviderErrorKind

from .caller import CallerKey, bind_caller, caller_key, caller_services
from .released import ReleasedNames, drop_names, is_name, next_serial

if TYPE_CHECKING:
    from collections.abc import Callable, Hashable

    from lilbee.providers.base import LLMProvider

log = logging.getLogger(__name__)

# The ChunkSizing type that routes chunk sizing to a registered tokenizer backend.
TOKENIZER_SIZING_TYPE = "tokenizer"

# Exact counts kept for each provider; one file repeats its counts many times.
_CACHED_COUNTS = 4096

# The text xberg's registration probe counts. Its bridge reports an exception as a zero count.
_XBERG_PROBE_TEXT = "a"


def _count_key(_provider: LLMProvider, served: Hashable, text: str) -> tuple[Hashable, bytes]:
    """The cache key of a count: what counts it, and a digest so the cache holds no text."""
    return served, hashlib.sha256(text.encode("utf-8", "surrogatepass")).digest()


class LilbeeTokenizerBackend:
    """Counts chunk-sizing tokens with lilbee's embedder tokenizer.

    ``count_fn`` is read live (an embedding-model swap needs no re-registration).
    Only a backend without a local tokenizer degrades to ``fallback`` (the sizing
    estimate by default); any other failure raises to the caller. xberg requires a
    non-zero count for non-empty text, so a zero count degrades to it as well.
    After :meth:`probe`, xberg's registration probe is answered once without a
    provider call, so a provider that stops after the probe cannot fail the
    registration. Later counts of the same text go to the provider.
    """

    def __init__(
        self,
        *,
        count_fn: Callable[[str], int],
        name: str = TokenizerBackendName.LILBEE,
        fallback: Callable[[str], int] = sizing_tokens,
    ) -> None:
        self._count_fn = count_fn
        self._name = name
        self._fallback = fallback
        self._probe_count: int | None = None

    def name(self) -> str:
        return self._name

    def initialize(self) -> None: ...

    def shutdown(self) -> None: ...

    def probe(self) -> None:
        """Count xberg's probe text through the provider; a count failure raises here."""
        self._probe_count = self._count(_XBERG_PROBE_TEXT)

    def count_tokens(self, text: str) -> int:
        if not text:
            return 0
        if text == _XBERG_PROBE_TEXT:
            answer, self._probe_count = self._probe_count, None
            if answer is not None:
                return answer
        return self._count(text)

    def _count(self, text: str) -> int:
        try:
            count = self._count_fn(text)
        except NotImplementedError:  # SDK embedders expose no local tokenizer
            log.debug("exact token count failed; using the fallback estimate", exc_info=True)
            return self._fallback(text)
        return count if count > 0 else self._fallback(text)


class TokenCountError(ProviderError):
    """The embedder failed to count tokens while chunks were sized."""

    def __init__(self) -> None:
        message = (
            "The embedding model failed to count tokens while sizing chunks, so the text "
            "was not indexed. Check that the embedding model is running, then try again."
        )
        super().__init__(message, kind=ProviderErrorKind.CONNECTION, public_message=message)


class _ProviderTokenizers:
    """One registered tokenizer backend per provider and library instance, with its failures.

    A name stays registered while its provider and library instance live, so a config
    built for one keeps its tokenizer while another registers its own. Each backend
    holds its provider weakly. A closed instance unregisters its names at once. The
    name of a collected provider or instance is unregistered by the next
    registration, and its configs fail their counts.
    """

    def __init__(self) -> None:
        self._names: weakref.WeakKeyDictionary[LLMProvider, dict[CallerKey | None, str]] = (
            weakref.WeakKeyDictionary()
        )
        self._failures: dict[str, int] = {}
        self._released = ReleasedNames()
        self._lock = threading.Lock()

    def name_for(self, provider: LLMProvider) -> str:
        """The tokenizer name for *provider* and the calling instance, registered on first use.

        Two first uses at once both register; the first name stored wins, the other is released.
        """
        self._unregister_released()
        key = caller_key()
        with self._lock:
            name = self._names.get(provider, {}).get(key)
            if name is not None:
                return name
            name = f"{TokenizerBackendName.LILBEE}-{next_serial()}"
        backend = LilbeeTokenizerBackend(count_fn=self._counter(provider, name), name=name)
        backend.probe()
        _register(backend)
        with self._lock:
            stored = self._names.setdefault(provider, {}).setdefault(key, name)
            if stored != name:
                self._released.release(name)
                return stored
            self._failures[name] = 0
        self._released.release_when_collected(provider, name)
        services = caller_services()
        if services is not None:
            self._released.release_when_collected(services, name)
        return name

    def release_instance(self, serial: int) -> None:
        """Unregister each backend of the library instance whose Services hold *serial*."""
        with self._lock:
            names = drop_names(
                self._names.values(), lambda key, _: key is not None and key.services == serial
            )
        for name in names:
            self._released.release(name)
        self._unregister_released()

    def failures(self, name: str) -> int | None:
        """How many counts of *name* have failed, or None when the name is unregistered."""
        with self._lock:
            return self._failures.get(name)

    def _unregister_released(self) -> None:
        """Unregister each released name and drop its count."""
        for name in self._released.take():
            with self._lock:
                drop_names(self._names.values(), is_name(name))
                self._failures.pop(name, None)
            _unregister(name)

    def _counter(self, provider: LLMProvider, name: str) -> Callable[[str], int]:
        """A count through *provider*, held weakly, that records each failure against *name*.

        While chunks are sized, the last 4096 distinct texts are not counted again.
        """
        ref = weakref.ref(provider)

        @cached(LRUCache(maxsize=_CACHED_COUNTS), key=_count_key, lock=threading.Lock())
        def counted(live: LLMProvider, served: Hashable, text: str) -> int:
            return live.count_tokens(text)

        def count(text: str) -> int:
            live = ref()
            try:
                if live is None:
                    raise ReferenceError("the provider of this tokenizer no longer exists")
                served = live.embed_count_key()
                if served is None:
                    return live.count_tokens(text)
                return counted(live, served, text)
            except NotImplementedError:
                raise
            except Exception:
                log.debug("token count for chunk sizing failed", exc_info=True)
                with self._lock:
                    if name in self._failures:
                        self._failures[name] += 1
                raise

        return bind_caller(count)


def _register(backend: LilbeeTokenizerBackend) -> None:
    """Add *backend* to xberg's tokenizer registry."""
    import xberg

    xberg.register_tokenizer_backend(backend)


def _unregister(name: str) -> None:
    """Remove the backend *name* from xberg's tokenizer registry."""
    import xberg

    xberg.unregister_tokenizer_backend(name)


provider_tokenizers = _ProviderTokenizers()

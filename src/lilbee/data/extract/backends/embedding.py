"""lilbee's embedder exposed as a xberg plugin embedding backend.

xberg's semantic chunker needs embeddings to detect topic boundaries. This routes
them to lilbee's own embedder, so the same model vectorizes and splits chunks;
without it xberg falls back to its bundled ONNX preset.
"""

from __future__ import annotations

import threading
import weakref
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from lilbee.core.client_text import split_text
from lilbee.core.config import active_config
from lilbee.data.types import EmbeddingBackendName
from lilbee.providers.base import ProviderError

from .caller import CallerKey, bind_caller, caller_key, caller_services
from .released import ReleasedNames, drop_names, is_name, next_serial

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from lilbee.core.vectors import Vector
    from lilbee.providers.base import LLMProvider


@dataclass(frozen=True)
class EmbedFailure:
    """One failed embed of a provider: its words for a user and the texts it was given."""

    words: str
    texts: tuple[str, ...]


@dataclass(eq=False)
class FailedEmbeds:
    """The embeds that failed while one extraction ran."""

    seen: list[EmbedFailure] = field(default_factory=list)

    def words_about(self, content: str) -> str | None:
        """The provider's words about *content*; None without one answer.

        Extractions that run together see each other's failures, so a failure counts
        only when *content* holds every text it was given.
        """
        text = _one_line(content)
        words = {f.words for f in self.seen if all(_one_line(t) in text for t in f.texts)}
        return words.pop() if len(words) == 1 else None


def _one_line(text: str) -> str:
    """*text* with each run of white space as one space."""
    return " ".join(text.split())


class LilbeeEmbeddingBackend:
    """Routes xberg's boundary-detection embeddings to lilbee's embedder.

    ``embed_fn``/``dim_fn`` are read live, so an embedding-model swap needs no
    re-registration. xberg calls these sync methods on its own worker threads.
    """

    def __init__(
        self,
        *,
        name: str,
        embed_fn: Callable[[list[str]], list[Vector]],
        dim_fn: Callable[[], int],
    ) -> None:
        self._name = name
        self._embed_fn = embed_fn
        self._dim_fn = dim_fn

    def name(self) -> str:
        return self._name

    def initialize(self) -> None: ...

    def shutdown(self) -> None: ...

    def dimensions(self) -> int:
        return self._dim_fn()

    def embed(self, texts: list[str]) -> list[Vector]:
        return self._embed_fn(texts)


class _ProviderEmbedders:
    """One registered embedding backend per provider and library instance.

    A name stays registered while its provider and library instance live, so a config
    built for one keeps its embedder while another registers its own. A closed
    instance unregisters its names at once. The name of a collected provider or
    instance is unregistered by the next name lookup. Each backend holds its provider
    weakly; an embed already in flight when its provider is gone fails.
    """

    def __init__(self) -> None:
        self._names: weakref.WeakKeyDictionary[LLMProvider, dict[CallerKey | None, str]] = (
            weakref.WeakKeyDictionary()
        )
        self._released = ReleasedNames()
        self._watching: dict[CallerKey | None, set[FailedEmbeds]] = {}
        self._lock = threading.Lock()

    @contextmanager
    def failures(self) -> Iterator[FailedEmbeds]:
        """Collect each failed embed of the calling instance while the block runs."""
        key = caller_key()
        failed = FailedEmbeds()
        with self._lock:
            self._watching.setdefault(key, set()).add(failed)
        try:
            yield failed
        finally:
            with self._lock:
                watching = self._watching[key]
                watching.discard(failed)
                if not watching:
                    del self._watching[key]

    def name_for(self, provider: LLMProvider) -> str:
        """The embedding name for *provider* and the calling instance, registered on first use.

        The lock guards the name table only, so a slow registration never blocks the
        name of a provider that is already registered. Two first uses at once both
        register; the first name stored wins, the other is released.
        """
        self._unregister_released()
        key = caller_key()
        with self._lock:
            name = self._names.get(provider, {}).get(key)
            if name is not None:
                return name
            name = f"{EmbeddingBackendName.LILBEE}-{next_serial()}"
        _register(
            LilbeeEmbeddingBackend(
                name=name,
                embed_fn=bind_caller(self._embedder(provider, key)),
                dim_fn=bind_caller(lambda: active_config().embedding_dim),
            )
        )
        with self._lock:
            stored = self._names.setdefault(provider, {}).setdefault(key, name)
        if stored != name:
            self._released.release(name)
        else:
            self._released.release_when_collected(provider, name)
            services = caller_services()
            if services is not None:
                self._released.release_when_collected(services, name)
        return stored

    def release_instance(self, serial: int) -> None:
        """Unregister each backend of the library instance whose Services hold *serial*."""
        with self._lock:
            names = drop_names(
                self._names.values(), lambda key, _: key is not None and key.services == serial
            )
        for name in names:
            self._released.release(name)
        self._unregister_released()

    def _unregister_released(self) -> None:
        """Unregister each released name."""
        for name in self._released.take():
            with self._lock:
                drop_names(self._names.values(), is_name(name))
            _unregister(name)

    def _embedder(
        self, provider: LLMProvider, key: CallerKey | None
    ) -> Callable[[list[str]], list[Vector]]:
        """An embed through *provider*, held weakly."""
        ref = weakref.ref(provider)

        def embed(texts: list[str]) -> list[Vector]:
            live = ref()
            if live is None:
                raise ReferenceError("the provider of this embedding backend no longer exists")
            try:
                return live.embed(texts)
            except ProviderError as exc:
                # Words only: the error holds frames that would keep the provider alive.
                words = split_text(exc.public_message or str(exc), exc.client_message)
                failure = EmbedFailure(words, tuple(texts))
                with self._lock:
                    for failed in self._watching.get(key, ()):
                        failed.seen.append(failure)
                raise

        return embed


def _register(backend: LilbeeEmbeddingBackend) -> None:
    """Add *backend* to xberg's embedding registry."""
    import xberg

    xberg.register_embedding_backend(backend)


def _unregister(name: str) -> None:
    """Remove the backend *name* from xberg's embedding registry; a no-op when absent."""
    import xberg

    xberg.unregister_embedding_backend(name)


provider_embedders = _ProviderEmbedders()

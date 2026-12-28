"""Releases the xberg backends that a library instance registered."""

from __future__ import annotations

from .embedding import provider_embedders
from .tokenizer import provider_tokenizers


def release_instance_backends(serial: int) -> None:
    """Unregister the chunking backends of the library instance whose Services hold *serial*."""
    provider_tokenizers.release_instance(serial)
    provider_embedders.release_instance(serial)

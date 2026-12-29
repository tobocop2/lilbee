"""Plugin backends that bind lilbee's providers into xberg's global registries.

:mod:`.tokenizer` and :mod:`.embedding` register one backend per provider and library
instance on the chunker's first use. :mod:`.vision_ocr` registers one backend per
process, which reads each page under the instance that asked for it.
"""

from __future__ import annotations

from .registry import release_instance_backends

__all__ = ["release_instance_backends"]

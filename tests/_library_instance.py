"""Library instances with their own providers, for tests that run a real sync."""

from __future__ import annotations

from pathlib import Path
from unittest import mock

import numpy as np

from lilbee.core.config import Config, cfg

EMBEDDING_MODEL = "nomic-ai/nomic-embed-text-v1.5-GGUF/nomic-embed-text-v1.5.Q4_K_M.gguf"


def fake_vectors(texts: list[str]) -> list[np.ndarray]:
    return [np.full(768, 0.1, dtype=np.float32) for _ in texts]


def instance_config(root: Path, **update: object) -> Config:
    """A library instance Config rooted at *root*, with its own data folders."""
    return cfg.model_copy(
        update={
            "data_root": root,
            "documents_dir": root / "documents",
            "data_dir": root / "data",
            "lancedb_dir": root / "data" / "lancedb",
            "embedding_model": EMBEDDING_MODEL,
            "concept_graph": False,
            **update,
        }
    )


def instance_provider(label: str = "unused") -> mock.MagicMock:
    """A provider of one instance that answers vision OCR with *label*."""
    provider = mock.MagicMock()
    provider.embed.side_effect = fake_vectors
    provider.list_models.return_value = [EMBEDDING_MODEL]
    provider.embed_token_cap.return_value = None
    provider.embed_train_window.return_value = None
    provider.count_tokens.side_effect = lambda text: max(1, len(text) // 4)
    provider.vision_slot_capacity.return_value = 1
    provider.vision_ocr.return_value = f"Words that the {label} model read on the page."
    return provider


def write_note(docs_dir: Path, name: str, content: str) -> Path:
    path = docs_dir / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path

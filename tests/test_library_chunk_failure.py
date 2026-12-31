"""A library sync names a chunking failure instead of reporting a file with no text."""

from __future__ import annotations

from lilbee.core.client_text import full_text
from lilbee.core.config import cfg
from lilbee.providers.base import ProviderError
from tests._library_instance import (
    fake_vectors,
    instance_config,
    instance_provider,
    write_note,
)

_PARAGRAPHS = "\n\n".join(f"Paragraph {i} is about subject {i}." for i in range(8))


def test_a_file_whose_boundary_embed_fails_is_failed_and_indexed_by_the_next_sync(
    tmp_path, monkeypatch
):
    from lilbee import Lilbee

    def failing(texts):
        if len(texts) > 1:
            raise ProviderError("The embedding server is gone.")
        return fake_vectors(texts)

    monkeypatch.setattr(cfg, "semantic_chunking", True)
    provider = instance_provider()
    provider.embed.side_effect = failing
    bee = Lilbee(config=instance_config(tmp_path / "bee"), provider=provider)
    write_note(bee.config.documents_dir, "other.txt", _PARAGRAPHS)
    write_note(bee.config.documents_dir, "notes.txt", _PARAGRAPHS)

    first = bee.sync()

    assert sorted(first.failed) == ["notes.txt", "other.txt"]
    assert first.skipped == []
    assert all("could not be split into chunks" in why for why in first.reasons.values())
    assert all("The embedding server is gone." in full_text(why) for why in first.reasons.values())

    provider.embed.side_effect = fake_vectors
    assert sorted(bee.sync().added) == ["notes.txt", "other.txt"]
    bee.close()

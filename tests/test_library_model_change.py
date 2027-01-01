"""A library instance applies a change of its model settings before it uses a model."""

from __future__ import annotations

import threading
from collections.abc import Callable
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

from lilbee.core.config import active_config
from lilbee.providers.base import (
    ChatResult,
    EmbeddingModelChangedError,
    FinishReason,
    ProviderError,
)
from lilbee.providers.roles import MODEL_FIELD_TO_ROLE, WorkerRole
from tests._library_instance import (
    EMBEDDING_MODEL,
    instance_config,
    instance_provider,
    write_note,
)

OTHER_MODEL = "acme/other-GGUF/other.gguf"


def _engine(label: str = "unused") -> mock.MagicMock:
    """A provider whose embed server keeps its start model until its role is reloaded."""
    provider = instance_provider(label)
    provider.embed_count_key.return_value = None
    provider.chat.return_value = ChatResult(
        text='{"kind": "topical"}', tool_calls=(), finish_reason=FinishReason.STOP
    )
    provider.served = EMBEDDING_MODEL
    provider.embedded_with = []
    provider.reloads = []

    def embed(texts):
        if active_config().embedding_model != provider.served:
            raise EmbeddingModelChangedError("the engine serves another model")
        provider.embedded_with.append(provider.served)
        width = active_config().embedding_dim
        return [np.full(width, 0.1, dtype=np.float32) for _ in texts]

    def reload_role(role, *, wait=False):
        provider.reloads.append((role, wait))
        if role is WorkerRole.EMBED:
            provider.served = active_config().embedding_model

    provider.embed.side_effect = embed
    provider.reload_role.side_effect = reload_role
    provider.list_models.return_value = [EMBEDDING_MODEL, OTHER_MODEL]
    return provider


def _instance(root: Path, provider: mock.MagicMock):
    from lilbee import Lilbee

    bee = Lilbee(config=instance_config(root, query_expansion_count=0), provider=provider)
    write_note(bee.config.documents_dir, "note.md", "A lantern by the river.")
    return bee


def test_a_rebuild_after_a_change_of_model_embeds_with_the_new_model(tmp_path):
    provider = _engine()
    bee = _instance(tmp_path, provider)
    assert bee.sync().added == ["note.md"]
    provider.embedded_with.clear()

    bee.config.embedding_model = OTHER_MODEL
    result = bee.rebuild()

    assert result.added == ["note.md"]
    assert result.failed == []
    assert set(provider.embedded_with) == {OTHER_MODEL}
    bee.close()


def _use_sync(bee) -> None:
    write_note(bee.config.documents_dir, "more.md", "A meadow by the harbor.")
    assert bee.sync().failed == []


def _use_add(bee) -> None:
    extra = write_note(bee.config.data_root / "outside", "extra.md", "Copper in the orbit.")
    assert bee.add([extra]).failed == []


def _use_rebuild(bee) -> None:
    assert bee.rebuild().failed == []


USES: dict[str, Callable] = {
    "sync": _use_sync,
    "add": _use_add,
    "rebuild": _use_rebuild,
    "search": lambda bee: bee.search("river"),
    "remember": lambda bee: bee.remember("the harbor is north"),
    "recall": lambda bee: bee.recall("harbor"),
}


@pytest.mark.parametrize("use", USES.values(), ids=USES)
def test_each_call_that_uses_a_model_applies_the_change(tmp_path, use):
    provider = _engine()
    bee = _instance(tmp_path, provider)

    bee.config.embedding_model = OTHER_MODEL
    use(bee)

    assert provider.reloads == [(WorkerRole.EMBED, True)]
    assert provider.served == OTHER_MODEL
    bee.close()


CALL_FOR_SETTING = {
    "chat_model": "search",
    "embedding_model": "recall",
    "vision_model": "sync",
    "reranker_model": "search",
}


@pytest.mark.parametrize("field", MODEL_FIELD_TO_ROLE)
def test_each_model_setting_reloads_its_own_server_once(tmp_path, field):
    provider = _engine()
    bee = _instance(tmp_path, provider)
    use = USES[CALL_FOR_SETTING[field]]
    bee.recall("harbor")
    assert provider.reloads == []

    setattr(bee.config, field, OTHER_MODEL)
    use(bee)
    bee.search("river")
    bee.sync()

    assert provider.reloads == [(MODEL_FIELD_TO_ROLE[field], True)]
    bee.close()


@pytest.mark.parametrize(
    ("settings", "reloads"),
    [
        ({}, []),
        ({"contextual_enrichment": True}, [(WorkerRole.CHAT, True)]),
        ({"wiki": True, "wiki_auto_update": True}, [(WorkerRole.CHAT, True)]),
        ({"wiki": True, "wiki_auto_update": False}, []),
    ],
    ids=["plain", "enrichment", "wiki-update", "wiki-only"],
)
def test_a_sync_takes_a_new_chat_model_only_when_it_calls_it(tmp_path, settings, reloads):
    provider = _engine()
    bee = _instance(tmp_path, provider)
    for name, value in settings.items():
        setattr(bee.config, name, value)

    bee.config.chat_model = OTHER_MODEL
    bee.sync()

    assert provider.reloads == reloads
    bee.close()


def _fail_chat_reload(provider: mock.MagicMock) -> None:
    reload_role = provider.reload_role.side_effect

    def reload_all_but_chat(role, *, wait=False):
        if role is WorkerRole.CHAT:
            raise ProviderError("the chat model did not start")
        reload_role(role, wait=wait)

    provider.reload_role.side_effect = reload_all_but_chat


def test_a_failed_chat_reload_does_not_stop_calls_without_chat(tmp_path):
    provider = _engine()
    bee = _instance(tmp_path, provider)
    _fail_chat_reload(provider)

    bee.config.chat_model = OTHER_MODEL
    bee.recall("harbor")
    bee.remember("the harbor is north")

    assert bee.sync().added == ["note.md"]
    with pytest.raises(ProviderError, match="did not start"):
        bee.search("river")
    bee.close()


def test_a_failed_chat_reload_does_not_hold_back_the_later_models(tmp_path):
    provider = _engine()
    bee = _instance(tmp_path, provider)
    _fail_chat_reload(provider)

    bee.config.chat_model = OTHER_MODEL
    bee.config.embedding_model = OTHER_MODEL
    with pytest.raises(ProviderError, match="did not start"):
        bee.search("river")

    assert provider.served == OTHER_MODEL
    bee.close()


def test_a_rebuild_that_waits_for_a_sync_takes_the_new_model(tmp_path):
    provider = _engine()
    bee = _instance(tmp_path, provider)
    embed = provider.embed.side_effect
    blocked, release = threading.Event(), threading.Event()
    results: list = []

    def block_after_the_first_embed(texts):
        vectors = embed(texts)
        if not blocked.is_set():
            blocked.set()
            release.wait(30)
        return vectors

    provider.embed.side_effect = block_after_the_first_embed
    first = threading.Thread(target=bee.sync, daemon=True)
    first.start()
    assert blocked.wait(30)

    bee.config.embedding_model = OTHER_MODEL
    second = threading.Thread(target=lambda: results.append(bee.rebuild()), daemon=True)
    second.start()
    # The rebuild must be in its wait before the first sync ends.
    second.join(1)
    assert second.is_alive()
    release.set()
    first.join(30)
    second.join(30)

    assert [result.added for result in results] == [["note.md"]]
    assert results[0].failed == []
    assert provider.served == OTHER_MODEL
    bee.close()


def test_a_change_of_embedding_model_takes_the_width_of_the_new_model(tmp_path, monkeypatch):
    from lilbee import Lilbee

    widths = {EMBEDDING_MODEL: 768, OTHER_MODEL: 384}
    monkeypatch.setattr("lilbee.app.settings._embedder_dim", lambda ref, *_a, **_kw: widths[ref])
    provider = _engine()
    monkeypatch.setattr("lilbee.providers.factory.create_provider", lambda *_a, **_kw: provider)
    bee = Lilbee(config=instance_config(tmp_path, query_expansion_count=0))
    assert bee.config.embedding_dim == 768

    bee.config.embedding_model = OTHER_MODEL
    bee.recall("harbor")

    assert bee.config.embedding_dim == 384
    bee.close()


def test_a_provider_of_the_caller_keeps_the_width_of_the_config(tmp_path, monkeypatch):
    monkeypatch.setattr("lilbee.app.settings._embedder_dim", lambda *_a, **_kw: 384)
    bee = _instance(tmp_path, _engine())
    width = bee.config.embedding_dim

    bee.config.embedding_model = OTHER_MODEL
    bee.recall("harbor")

    assert bee.config.embedding_dim == width
    bee.close()


def test_two_calls_at_the_same_time_reload_once(tmp_path):
    provider = _engine()
    bee = _instance(tmp_path, provider)
    reload_role = provider.reload_role.side_effect
    reloading, second_ran = threading.Event(), threading.Event()

    def slow_reload(role, *, wait=False):
        if not reloading.is_set():
            reloading.set()
            # The second call must not get past the reload that is under way.
            second_ran.wait(1)
        reload_role(role, wait=wait)

    def second_call() -> None:
        if reloading.wait(30):
            bee.recall("harbor")
            second_ran.set()

    provider.reload_role.side_effect = slow_reload
    bee.config.embedding_model = OTHER_MODEL
    second = threading.Thread(target=second_call, daemon=True)
    second.start()
    bee.recall("harbor")
    second.join(30)

    assert second_ran.is_set()
    assert provider.reloads == [(WorkerRole.EMBED, True)]
    bee.close()


def test_a_call_that_uses_no_model_reloads_nothing(tmp_path):
    provider = _engine()
    bee = _instance(tmp_path, provider)

    bee.config.embedding_model = OTHER_MODEL
    bee.status()
    bee.documents()
    bee.memories()

    assert provider.reloads == []
    bee.close()


def test_a_change_during_a_sync_waits_for_the_end_of_the_sync(tmp_path):
    provider = _engine()
    bee = _instance(tmp_path, provider)
    embed = provider.embed.side_effect
    during: list[list] = []

    def change_then_recall(texts):
        if not during and bee.config.embedding_model == EMBEDDING_MODEL:
            bee.config.embedding_model = OTHER_MODEL
            with pytest.raises(EmbeddingModelChangedError):
                bee.recall("harbor")
            during.append(list(provider.reloads))
        return embed(texts)

    provider.embed.side_effect = change_then_recall
    bee.sync()

    assert during == [[]]
    provider.embed.side_effect = embed
    assert bee.rebuild().failed == []
    assert provider.served == OTHER_MODEL
    bee.close()


def test_a_failed_reload_is_raised_and_tried_again(tmp_path):
    provider = _engine()
    bee = _instance(tmp_path, provider)
    reload_role = provider.reload_role.side_effect
    provider.reload_role.side_effect = ProviderError("the model is not installed")

    bee.config.embedding_model = OTHER_MODEL
    with pytest.raises(ProviderError, match="not installed"):
        bee.recall("harbor")
    # The same value is asked again.
    with pytest.raises(ProviderError, match="not installed"):
        bee.recall("harbor")
    assert provider.reload_role.call_count == 2

    provider.reload_role.side_effect = reload_role
    bee.config.embedding_model = EMBEDDING_MODEL
    bee.recall("harbor")

    assert (WorkerRole.EMBED, True) in provider.reloads
    assert provider.served == EMBEDDING_MODEL
    bee.close()

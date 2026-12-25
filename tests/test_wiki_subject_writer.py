"""Which source writes a declared subject when an ``llm_tagged`` build covers several."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from lilbee.core.config import WikiEntityMode, cfg
from lilbee.core.text import make_slug
from lilbee.data.store import SearchChunk
from lilbee.providers.base import ChatResult, FinishReason
from lilbee.runtime.progress import EventType
from lilbee.wiki.entity_extractor import ChunkRef, EntityKind, ExtractedEntity
from lilbee.wiki.entity_extractor.llm_tagged import LlmTaggedExtractor
from lilbee.wiki.generation import build_wiki
from lilbee.wiki.shared import WikiSubdir
from tests.test_wiki_llm_tagged import _chunk, _json_answer

PERSON = "Ada Lovelace"
INSTITUTE = "Ada Lovelace Institute"
EXCERPT = "joined the"
SENTENCE = f"{PERSON} joined the society."


class _Provider:
    """Answers each call by the source its prompt names."""

    def __init__(self, answers: dict[str, str]) -> None:
        self.calls: list[str] = []
        self.prompts: list[str] = []
        self.failing: set[int] = set()
        self._answers = answers

    def get_capabilities(self, *_a: Any, **_kw: Any) -> list[str]:
        return []

    def chat(self, messages: list[dict[str, str]], **_kw: Any) -> ChatResult:
        prompt = "\n".join(m["content"] for m in messages)
        source = next(name for name in self._answers if name in prompt)
        self.calls.append(source)
        self.prompts.append(prompt)
        if len(self.calls) in self.failing:
            raise RuntimeError("model offline")
        return ChatResult(
            text=self._answers[source], tool_calls=(), finish_reason=FinishReason.STOP
        )


def _store(corpus: dict[str, list[str]]) -> MagicMock:
    store = MagicMock()
    store.get_sources.return_value = [
        {"filename": name, "chunk_count": len(texts)} for name, texts in corpus.items()
    ]
    store.get_chunks_by_source.side_effect = lambda name, *_a: _chunks(name, corpus[name])
    store.wiki_mention_rows.return_value = []
    store.wiki_mentions_cleared_token.return_value = "token"
    store.source_ids.return_value = {}
    return store


def _keep_rows(store: MagicMock) -> None:
    """Make *store* return the mention rows that were written to it."""
    rows: dict[str, list[dict[str, Any]]] = {}
    store.wiki_mention_rows.side_effect = lambda: [row for kept in rows.values() for row in kept]
    store.replace_wiki_mentions_for_sources.side_effect = lambda changed, **_kw: rows.update(
        changed
    )


def _chunks(name: str, texts: list[str]) -> list[SearchChunk]:
    return [_chunk(text, index, name) for index, text in enumerate(texts)]


def _answer(declared: list[str], sections: list[str] | None = None) -> str:
    return _json_answer(declared if sections is None else sections, declared, EXCERPT, concepts=[])


@pytest.fixture(autouse=True)
def isolated(wiki_isolated_env: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    cfg.wiki = True
    cfg.wiki_batch_min_chunks = 1
    cfg.wiki_entity_min_mentions = 1
    cfg.wiki_entity_mode = WikiEntityMode.LLM_TAGGED
    services = MagicMock()
    services.embedder.embed_batch.side_effect = lambda texts, **kw: [
        [0.1] * cfg.embedding_dim for _ in texts
    ]
    monkeypatch.setattr("lilbee.wiki.page.get_services", lambda: services)
    monkeypatch.setattr("lilbee.wiki.quality.get_services", lambda: services)
    return wiki_isolated_env


def _wiki(subdir: WikiSubdir) -> Path:
    return cfg.data_root / cfg.wiki_dir / subdir


def _page(label: str) -> str:
    return (_wiki(WikiSubdir.ENTITIES) / f"{make_slug(label)}.md").read_text(encoding="utf-8")


def _cited_by(label: str, store: MagicMock) -> set[str]:
    (records,) = [
        call.args[1]
        for call in store.replace_citations_for_wiki.mock_calls
        if call.args[0].endswith(f"{make_slug(label)}.md")
    ]
    return {record["source_filename"] for record in records}


def _events(events: list[Any]) -> list[tuple[str, int, int]]:
    return [(e.label, e.current, e.total) for kind, e in events if kind == EventType.WIKI_PAGE]


def _build(
    provider: _Provider,
    store: MagicMock,
    entities: list[ExtractedEntity] | None = None,
    **kwargs: Any,
) -> list[Path]:
    return build_wiki(entities or [], provider, store, cfg, **kwargs)  # type: ignore[arg-type]


class TestTheWriterOfADeclaredSubject:
    def test_the_later_source_that_names_it_most_writes_the_only_section(self) -> None:
        store = _store({"a.txt": [SENTENCE], "b.txt": [SENTENCE, SENTENCE]})
        provider = _Provider({"a.txt": _answer([PERSON]), "b.txt": _answer([PERSON])})
        pages = _build(provider, store)
        assert provider.calls == ["a.txt", "b.txt"]
        assert [p.stem for p in pages] == [make_slug(PERSON)]
        assert _cited_by(PERSON, store) == {"b.txt"}
        assert not list(_wiki(WikiSubdir.DRAFTS).glob("*.md"))

    def test_two_spellings_of_a_subject_keep_one_writer_over_two_builds(self) -> None:
        spaced, hyphened = "Buckfast Queen", "Buckfast-Queen"
        corpus = {
            "a.txt": [f"{spaced} joined the hive.", f"{hyphened} joined the hive."],
            "b.txt": [f"{hyphened} joined the hive."] * 6,
        }
        store = _store(corpus)
        _keep_rows(store)
        provider = _Provider(
            {"a.txt": _answer([spaced, hyphened], []), "b.txt": _answer([], [spaced])}
        )
        _build(provider, store)
        assert _cited_by(spaced, store) == {"b.txt"}
        assert {row["source"] for row in store.wiki_mention_rows()} == {"a.txt", "b.txt"}
        store.replace_citations_for_wiki.reset_mock()
        chunks = [chunk for name, texts in corpus.items() for chunk in _chunks(name, texts)]
        _build(provider, store, LlmTaggedExtractor(cfg, store).extract(chunks))
        assert _cited_by(spaced, store) == {"b.txt"}
        assert not list(_wiki(WikiSubdir.DRAFTS).glob("*.md"))

    def test_a_writer_that_already_ran_gets_one_late_call(self) -> None:
        store = _store({"a.txt": [SENTENCE, SENTENCE], "b.txt": [SENTENCE]})
        provider = _Provider({"a.txt": _answer([], [PERSON]), "b.txt": _answer([PERSON])})
        events: list[Any] = []
        _build(provider, store, on_progress=lambda kind, event: events.append((kind, event)))
        assert provider.calls == ["a.txt", "b.txt", "a.txt"]
        assert _cited_by(PERSON, store) == {"a.txt"}
        assert _events(events) == [("a.txt", 1, 2), ("b.txt", 2, 3), ("a.txt", 3, 3)]

    def test_a_cancelled_build_keeps_the_rows_of_the_calls_it_made(self) -> None:
        store = _store({"a.txt": [SENTENCE], "b.txt": [SENTENCE]})
        provider = _Provider({"a.txt": _answer([PERSON]), "b.txt": _answer([])})
        cancel = threading.Event()

        def stop(kind: EventType, _data: Any) -> None:
            if kind == EventType.WIKI_PAGE:
                cancel.set()

        _build(provider, store, cancel=cancel, on_progress=stop)
        assert provider.calls == ["a.txt"]
        ((args, _),) = store.replace_wiki_mentions_for_sources.call_args_list
        assert set(args[0]) == {"a.txt", "b.txt"}

    def test_a_build_that_raises_keeps_the_rows_of_the_calls_it_made(self) -> None:
        store = _store({"a.txt": [SENTENCE]})
        provider = _Provider({"a.txt": _answer([PERSON])})

        def fail(kind: EventType, _data: Any) -> None:
            if kind == EventType.WIKI_PAGE:
                raise OSError("disk full")

        with pytest.raises(OSError, match="disk full"):
            _build(provider, store, on_progress=fail)
        store.replace_wiki_mentions_for_sources.assert_called_once()

    def test_a_late_call_asks_only_for_the_subject_it_is_owed(self) -> None:
        sentence = f"{PERSON} joined the {INSTITUTE}."
        store = _store({"a.txt": [sentence, sentence], "b.txt": [sentence]})
        written = ExtractedEntity(
            slug=make_slug(INSTITUTE),
            kind=EntityKind.ENTITY,
            label=INSTITUTE,
            type_hint="SUBJECT",
            chunk_refs=(ChunkRef("a.txt", 0),),
        )
        provider = _Provider(
            {"a.txt": _answer([], [INSTITUTE, PERSON]), "b.txt": _answer([PERSON], [])}
        )
        _build(provider, store, [written])
        assert provider.calls == ["a.txt", "b.txt", "a.txt"]
        assert _cited_by(INSTITUTE, store) == {"a.txt"}
        assert "identify 3-5 CONCEPTS" in provider.prompts[0]
        assert "identify 3-5 CONCEPTS" not in provider.prompts[2]

    def test_a_writer_below_the_concept_floor_gets_a_late_call(self) -> None:
        cfg.wiki_batch_min_chunks = 2
        store = _store({"a.txt": [SENTENCE, "none."], "b.txt": [f"{SENTENCE} {PERSON}."]})
        store.get_chunks_by_source.side_effect = lambda name, *_a: _chunks(
            name, {"a.txt": [SENTENCE, "none."], "b.txt": [SENTENCE] * 3}[name]
        )
        store.get_sources.return_value = [
            {"filename": "a.txt", "chunk_count": 2},
            {"filename": "b.txt", "chunk_count": 1},
        ]
        provider = _Provider({"a.txt": _answer([PERSON]), "b.txt": _answer([PERSON])})
        _build(provider, store)
        assert provider.calls == ["a.txt", "b.txt"]
        assert _cited_by(PERSON, store) == {"b.txt"}

    def test_a_cancelled_build_makes_no_late_call(self) -> None:
        store = _store({"a.txt": [SENTENCE, SENTENCE], "b.txt": [SENTENCE]})
        provider = _Provider({"a.txt": _answer([]), "b.txt": _answer([PERSON])})
        cancel = MagicMock()
        cancel.is_set.side_effect = [False, False, True]
        pages = _build(provider, store, cancel=cancel)
        assert provider.calls == ["a.txt", "b.txt"]
        assert pages == []
        store.replace_wiki_mentions_for_sources.assert_called_once()

    def test_a_late_call_that_fails_keeps_the_rows_and_marks_the_subject(self) -> None:
        store = _store({"a.txt": [SENTENCE, SENTENCE], "b.txt": [SENTENCE]})
        provider = _Provider({"a.txt": _answer([]), "b.txt": _answer([PERSON])})
        provider.failing = {3}
        pages = _build(provider, store)
        assert pages == []
        ((rows,),) = [c.args for c in store.replace_wiki_mentions_for_sources.mock_calls]
        assert set(rows) == {"a.txt", "b.txt"}
        marker = (_wiki(WikiSubdir.DRAFTS) / f"{make_slug(PERSON)}.md").read_text(encoding="utf-8")
        assert "pending_source: a.txt" in marker

    def test_a_subject_another_source_writes_does_not_take_a_longer_labels_section(self) -> None:
        sentence = f"{PERSON} joined the {INSTITUTE}."
        store = _store({"a.txt": [sentence, sentence], "b.txt": [sentence]})
        owned = ExtractedEntity(
            slug=make_slug(INSTITUTE),
            kind=EntityKind.ENTITY,
            label=INSTITUTE,
            type_hint="SUBJECT",
            chunk_refs=(ChunkRef("b.txt", 0),),
        )
        provider = _Provider({"a.txt": _answer([]), "b.txt": _answer([PERSON], [PERSON])})
        _build(provider, store, [owned])
        assert not (_wiki(WikiSubdir.ENTITIES) / f"{make_slug(INSTITUTE)}.md").exists()
        draft = _wiki(WikiSubdir.DRAFTS) / f"{make_slug(INSTITUTE)}.md"
        marker = draft.read_text(encoding="utf-8")
        assert "joined the[^src1]" not in marker

    def test_the_old_page_keeps_its_citations_when_the_new_writer_drifts(self) -> None:
        old = f"---\ntitle: {PERSON}\n---\n\n# {PERSON}\n\nAn older page about somebody else.\n"
        published = _wiki(WikiSubdir.ENTITIES) / f"{make_slug(PERSON)}.md"
        published.parent.mkdir(parents=True)
        published.write_text(old, encoding="utf-8")
        cfg.wiki_drift_threshold = 0.1
        store = _store({"a.txt": [SENTENCE], "b.txt": [SENTENCE, SENTENCE]})
        provider = _Provider({"a.txt": _answer([PERSON]), "b.txt": _answer([PERSON])})
        _build(provider, store)
        assert _page(PERSON) == old
        store.replace_citations_for_wiki.assert_not_called()
        draft = (_wiki(WikiSubdir.DRAFTS) / f"{make_slug(PERSON)}.md").read_text(encoding="utf-8")
        assert "b.txt" in draft
        assert "a.txt" not in draft

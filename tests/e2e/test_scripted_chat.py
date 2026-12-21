"""The scripted chat server answers a wiki page prompt with its chunks, cited by source."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest

from lilbee.core.config.model import Config
from lilbee.wiki.grammar import CITATION_BLOCK_COMMENT, CITATION_BLOCK_SEP
from tests.e2e.scripted_chat import (
    CITATION_RULE,
    MODEL,
    ChatMode,
    ScriptedChat,
    first_sentence,
    page_for,
)

PIER = "Greywick pier opens at dawn. The harbor master logs every ship."
FERRY = "The ferry leaves at noon. Tickets cost two coins."


def _prompt(
    chunks: list[str],
    sources: list[str],
    *,
    field: str = "wiki_entity_page_prompt",
    topic: str = "Greywick",
) -> str:
    template = Config.model_fields[field].default
    body = "\n\n".join(f"[Chunk {i}]:\n{text}" for i, text in enumerate(chunks, start=1))
    return template.format(
        topic=topic, source_list="\n".join(f"- {n}" for n in sources), chunks_text=body
    )


@pytest.fixture
def corpus(tmp_path: Path) -> Path:
    (tmp_path / "inbox").mkdir()
    (tmp_path / "inbox" / "pier.md").write_text(PIER, encoding="utf-8")
    (tmp_path / "inbox" / "ferry.md").write_text(FERRY, encoding="utf-8")
    return tmp_path


def test_the_first_sentence_of_a_chunk_is_one_line() -> None:
    sentence = first_sentence("Greywick pier\nopens at dawn.  More text.")
    assert sentence == "Greywick pier opens at dawn."


@pytest.mark.parametrize("field", ["wiki_entity_page_prompt", "wiki_synthesis_prompt"])
def test_a_cited_answer_quotes_each_chunk_and_cites_the_file_that_holds_it(
    corpus: Path, field: str
) -> None:
    prompt = _prompt([PIER, FERRY], ["pier.md", "ferry.md"], field=field)
    text, facts = page_for(prompt, corpus, ChatMode.CITED)
    assert "Greywick pier opens at dawn. [^src1]" in text
    assert "The ferry leaves at noon. [^src2]" in text
    assert '[^src1]: pier.md, excerpt: "Greywick pier opens at dawn."' in text
    assert '[^src2]: ferry.md, excerpt: "The ferry leaves at noon."' in text
    assert facts == {
        "kind": "page",
        "label": "Greywick",
        "sources": ["pier.md", "ferry.md"],
        "chunks": 2,
        "cited": 2,
    }


def test_an_uncited_answer_quotes_the_chunks_and_cites_nothing(corpus: Path) -> None:
    text, facts = page_for(_prompt([PIER], ["pier.md"]), corpus, ChatMode.UNCITED)
    assert "Greywick pier opens at dawn." in text
    assert "[^src" not in text
    assert facts["cited"] == 0


def test_a_chunk_that_no_listed_source_holds_is_not_cited(corpus: Path) -> None:
    text, facts = page_for(_prompt(["Nobody wrote this."], ["pier.md"]), corpus, ChatMode.CITED)
    assert "Nobody wrote this." not in text
    assert "[^src" not in text
    assert CITATION_BLOCK_COMMENT not in text
    assert facts["cited"] == 0


def test_the_citation_rule_of_the_server_is_the_one_the_product_writes() -> None:
    assert f"{CITATION_BLOCK_SEP}\n{CITATION_BLOCK_COMMENT}" == CITATION_RULE


def test_a_cited_page_holds_the_citation_rule_and_an_uncited_page_does_not(corpus: Path) -> None:
    prompt = _prompt([PIER], ["pier.md"])
    cited, _ = page_for(prompt, corpus, ChatMode.CITED)
    uncited, _ = page_for(prompt, corpus, ChatMode.UNCITED)
    assert CITATION_RULE in cited
    assert CITATION_RULE not in uncited


def test_a_chunk_that_repeats_a_sentence_is_cited_once(corpus: Path) -> None:
    _, facts = page_for(_prompt([PIER, PIER], ["pier.md"]), corpus, ChatMode.CITED)
    assert facts["chunks"] == 2
    assert facts["cited"] == 1


def test_a_prompt_that_is_not_a_wiki_page_prompt_gets_a_plain_answer(corpus: Path) -> None:
    text, facts = page_for("What is the capital of France?", corpus, ChatMode.CITED)
    assert text == "scripted chat server: not a wiki page prompt"
    assert facts == {"kind": "other"}


@pytest.mark.parametrize(
    "prompt",
    [
        "Subject: Greywick\nSources:\n- pier.md\n",
        "Subject: Greywick",
        "Sources:\n- pier.md\n\nChunks:\n[Chunk 1]:\nText.\n\nWrite the page.",
        "Chunks:\n[Chunk 1]:\nText.\n\nWrite the page.",
    ],
)
def test_a_prompt_that_holds_only_part_of_a_wiki_page_prompt_gets_a_plain_answer(
    corpus: Path, prompt: str
) -> None:
    text, facts = page_for(prompt, corpus, ChatMode.CITED)
    assert text == "scripted chat server: not a wiki page prompt"
    assert facts == {"kind": "other"}


@pytest.fixture
def served(corpus: Path) -> Iterator[ScriptedChat]:
    chat = ScriptedChat(corpus / "inbox", corpus / "log.jsonl", ChatMode.CITED)
    chat.start()
    yield chat
    chat.stop()


def test_the_config_points_the_chat_model_at_the_server(served: ScriptedChat) -> None:
    config = served.config
    assert config["chat_model"] == f"lm_studio/{MODEL}"
    assert config["lm_studio_base_url"].startswith("http://127.0.0.1:")
    assert config["lm_studio_base_url"].endswith("/v1")
    reply = httpx.get(f"{config['lm_studio_base_url']}/models")
    assert reply.json()["data"] == [{"id": MODEL, "object": "model"}]
    assert httpx.get(f"{config['lm_studio_base_url']}/health").json() == {"status": "ok"}


def _ask(chat: ScriptedChat, topic: str) -> dict[str, Any]:
    prompt = _prompt([PIER], ["pier.md"], topic=topic)
    body = {"messages": [{"role": "user", "content": prompt}]}
    reply = httpx.post(f"{chat.config['lm_studio_base_url']}/chat/completions", json=body)
    return dict(reply.json())


def test_a_chat_request_gets_a_cited_page_in_an_assistant_completion(served: ScriptedChat) -> None:
    choice = _ask(served, "Greywick")["choices"][0]
    assert choice["message"]["role"] == "assistant"
    assert choice["finish_reason"] == "stop"
    page = choice["message"]["content"]
    assert '[^src1]: pier.md, excerpt: "Greywick pier opens at dawn."' in page


def test_a_streamed_chat_request_gets_the_answer_as_server_sent_events(
    served: ScriptedChat,
) -> None:
    body = {"stream": True, "messages": [{"role": "user", "content": "hello there"}]}
    reply = httpx.post(f"{served.config['lm_studio_base_url']}/chat/completions", json=body)
    assert reply.headers["content-type"].startswith("text/event-stream")
    events = [line.removeprefix("data: ") for line in reply.text.splitlines() if line]
    assert events[-1] == "[DONE]"
    deltas = [json.loads(event)["choices"][0] for event in events[:-1]]
    assert deltas[0]["delta"]["content"] == "scripted chat server: not a wiki page prompt"
    assert deltas[-1]["finish_reason"] == "stop"


def test_every_chat_request_adds_one_line_to_the_log(served: ScriptedChat, corpus: Path) -> None:
    _ask(served, "Greywick")
    _ask(served, "Tidehaven")
    lines = (corpus / "log.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["label"] for line in lines] == ["Greywick", "Tidehaven"]
    assert json.loads(lines[0])["path"].endswith("/chat/completions")

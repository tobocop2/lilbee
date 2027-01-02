"""A sync step that a stop refuses ends without a warning and without a traceback."""

from __future__ import annotations

import logging
from unittest.mock import MagicMock

import pytest

from lilbee.app.services import ServicesStoppingError
from lilbee.core.config import cfg
from lilbee.data.ingest import pipeline


@pytest.fixture(autouse=True)
def stopping(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the service container refuse, as it does once a stop has begun."""

    def refuse() -> None:
        raise ServicesStoppingError

    monkeypatch.setattr(pipeline, "get_services", refuse)
    monkeypatch.setattr(cfg, "concept_graph", True)
    monkeypatch.setattr("lilbee.retrieval.concepts.concepts_available", lambda: True)


def _result(**fields: object) -> MagicMock:
    return MagicMock(**fields)


def test_a_stopped_concept_write_says_nothing(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, logger=pipeline.__name__):
        records = pipeline.ConceptRecords(nodes=[], edges=[], chunk_concepts=[])
        pipeline._flush_concept_records([_result(concept_records=records)])
    assert caplog.records == []


def test_a_stopped_entity_write_says_so_in_one_line(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, logger=pipeline.__name__):
        pipeline._flush_entity_rows([_result(entity_rows=[{"name": "kiln"}])])
    (said,) = caplog.records
    assert "1 entity rows" in said.getMessage()
    assert "lilbee rebuild" in said.getMessage()
    assert said.exc_info is None


async def test_a_stopped_concept_extraction_says_nothing(
    caplog: pytest.LogCaptureFixture,
) -> None:
    records = [{"chunk": "A kiln.", "chunk_index": 0}]
    with caplog.at_level(logging.WARNING, logger=pipeline.__name__):
        built = await pipeline.build_concept_records(records, "kiln.txt")  # type: ignore[arg-type]
    assert built is None
    assert caplog.records == []


async def test_a_stopped_graph_update_says_nothing(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, logger=pipeline.__name__):
        await pipeline._update_concept_graph(["kiln.txt"], on_progress=MagicMock())
    assert caplog.records == []


def _break_the_services(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pipeline, "get_services", MagicMock(side_effect=OSError("disk gone")))


async def test_a_failed_graph_update_still_warns(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    _break_the_services(monkeypatch)
    with caplog.at_level(logging.WARNING, logger=pipeline.__name__):
        await pipeline._update_concept_graph(["kiln.txt"], on_progress=MagicMock())
    assert "Concept graph update failed" in caplog.text


async def test_a_failed_concept_extraction_still_warns(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    _break_the_services(monkeypatch)
    records = [{"chunk": "A kiln.", "chunk_index": 0}]
    with caplog.at_level(logging.WARNING, logger=pipeline.__name__):
        built = await pipeline.build_concept_records(records, "kiln.txt")  # type: ignore[arg-type]
    assert built is None
    assert "Concept extraction failed for kiln.txt" in caplog.text


def test_a_failed_concept_write_still_warns(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    _break_the_services(monkeypatch)
    records = pipeline.ConceptRecords(nodes=[], edges=[], chunk_concepts=[])
    with caplog.at_level(logging.WARNING, logger=pipeline.__name__):
        pipeline._flush_concept_records([_result(concept_records=records)])
    assert "Concept indexing failed" in caplog.text

"""The catalog screen takes one read of the engines and gives it to each row it builds."""

from __future__ import annotations

from unittest import mock

import pytest

from conftest import make_test_catalog_model
from lilbee.app import engine_service
from lilbee.catalog.types import ModelTask
from lilbee.cli.tui.screens import catalog as catalog_screen
from lilbee.cli.tui.screens.catalog import CatalogScreen

READS = object()


class _Stop(Exception):
    """Raised by the row spy once it has seen the engine read."""


@pytest.fixture
def screen(monkeypatch: pytest.MonkeyPatch) -> CatalogScreen:
    monkeypatch.setattr(engine_service, "read_engines", lambda: READS)
    s = CatalogScreen()
    monkeypatch.setattr(s, "_note_hidden", lambda result: None)
    monkeypatch.setattr(s, "_is_installed", lambda *a, **k: False)
    return s


def _spy(monkeypatch: pytest.MonkeyPatch) -> list[object]:
    seen: list[object] = []

    def _row(model, installed, reads=None):
        seen.append(reads)
        raise _Stop

    monkeypatch.setattr(catalog_screen, "catalog_to_row", _row)
    return seen


def _page() -> mock.Mock:
    return mock.Mock(models=[], has_more=False, truncated=False)


def test_a_page_fetch_reads_the_engines_once(
    monkeypatch: pytest.MonkeyPatch, screen: CatalogScreen
) -> None:
    monkeypatch.setattr(catalog_screen, "get_catalog", lambda **_: _page())
    screen._fetch_hf_page_for_task(ModelTask.CHAT, 0)
    assert screen._engine_reads is READS


def test_a_search_fetch_reads_the_engines_once(
    monkeypatch: pytest.MonkeyPatch, screen: CatalogScreen
) -> None:
    monkeypatch.setattr(catalog_screen, "get_catalog", lambda **_: _page())
    # The method is a thread worker: call the function under the decorator.
    CatalogScreen._fetch_hf_search.__wrapped__(screen, "qwen", ModelTask.CHAT, 0)
    assert screen._engine_reads is READS


def test_the_hub_rows_get_the_engine_read(
    monkeypatch: pytest.MonkeyPatch, screen: CatalogScreen
) -> None:
    seen = _spy(monkeypatch)
    screen._hf_models = [make_test_catalog_model()]
    screen._engine_reads = READS
    with pytest.raises(_Stop):
        screen._all_hf_rows()
    assert seen == [READS]


def test_the_rows_of_a_later_page_get_the_engine_read(
    monkeypatch: pytest.MonkeyPatch, screen: CatalogScreen
) -> None:
    seen = _spy(monkeypatch)
    model = make_test_catalog_model()
    monkeypatch.setattr(screen, "_active_task", lambda: model.task)
    screen._engine_reads = READS
    with pytest.raises(_Stop):
        screen._append_more_hf_to_list([model])
    assert seen == [READS]

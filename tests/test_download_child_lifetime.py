"""A download child dies with lilbee, the way an ingest shard worker does."""

from __future__ import annotations

import multiprocessing
import os
from pathlib import Path
from typing import Any

import pytest

from lilbee.catalog import download_process as dp
from lilbee.catalog.models import CatalogModel
from lilbee.catalog.types import ModelTask
from lilbee.providers.fleet.engines import LLAMA

pytestmark = pytest.mark.download_child


def _entry() -> CatalogModel:
    return CatalogModel(
        hf_repo="acme/x-GGUF",
        gguf_filename="x.gguf",
        size_gb=1.0,
        min_ram_gb=2.0,
        description="",
        featured=False,
        downloads=0,
        task=ModelTask.CHAT,
    )


def test_the_child_binds_its_life_to_the_parent_before_it_downloads(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    order: list[str] = []
    monkeypatch.setattr(
        "lilbee.providers.fleet.child_guard.bind_lifetime_to_parent",
        lambda pid: order.append(f"bind {pid}"),
    )
    monkeypatch.setattr(dp, "_run_download_child", lambda *args: order.append("download"))

    dp._run_bound_download_child(4242, None, _entry(), str(tmp_path), None, LLAMA)

    assert order == ["bind 4242", "download"]


def test_the_spawned_child_is_told_the_pid_of_this_process(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    started: list[dict[str, Any]] = []

    class _Recorder:
        def __init__(self, **kwargs: Any) -> None:
            started.append(kwargs)

        def start(self) -> None:
            return None

    real_context = multiprocessing.get_context("spawn")

    class _Context:
        Process = _Recorder

        @staticmethod
        def Pipe(duplex: bool) -> Any:
            return real_context.Pipe(duplex=duplex)

    monkeypatch.setattr(dp.multiprocessing, "get_context", lambda method: _Context)

    dp._start_worker(_entry(), tmp_path, None, engine=LLAMA)

    assert started[0]["target"] is dp._run_bound_download_child
    assert started[0]["args"][0] == os.getpid()

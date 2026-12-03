"""The native libraries load before the first screen, not on a worker thread under it (#1790)."""

from __future__ import annotations

import builtins
from unittest import mock

import pytest

from lilbee.cli.tui.screens.startup_gate import StartupGate, preload_native_modules
from lilbee.data.extract.backends.registry import preload_extraction_native
from lilbee.data.store.core import preload_store_native


@pytest.fixture
def imported_names(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Record every module name the code under test imports."""
    names: list[str] = []
    real_import = builtins.__import__

    def recording_import(name, *args, **kwargs):
        names.append(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", recording_import)
    return names


def test_store_preload_imports_the_vector_library(imported_names: list[str]) -> None:
    preload_store_native()
    assert "lancedb.db" in imported_names


def test_extraction_preload_imports_the_extraction_engine(imported_names: list[str]) -> None:
    preload_extraction_native()
    assert "xberg" in imported_names


def test_gate_preload_loads_both_libraries(imported_names: list[str]) -> None:
    preload_native_modules()
    assert "lancedb.db" in imported_names
    assert "xberg" in imported_names


def test_boot_worker_preloads_before_it_prepares_the_app() -> None:
    order: list[str] = []
    gate = mock.MagicMock()
    gate._ui_app.settle_landing.side_effect = lambda: order.append("settle")
    with (
        mock.patch(
            "lilbee.cli.tui.screens.startup_gate.preload_native_modules",
            side_effect=lambda: order.append("preload"),
        ),
        mock.patch("lilbee.cli.tui.screens.startup_gate.peek_services", return_value=object()),
        mock.patch("lilbee.cli.tui.screens.startup_gate.get_services"),
        mock.patch("lilbee.cli.tui.screens.startup_gate.report_library_upgrade"),
    ):
        StartupGate._boot_worker.__wrapped__(gate)
    assert order == ["preload", "settle"]

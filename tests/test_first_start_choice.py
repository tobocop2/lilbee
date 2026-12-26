"""The first start adopts a model that runs on this computer and says what it chose."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest import mock

import pytest

from lilbee.catalog.types import ModelTask
from lilbee.cli.tui.app import LilbeeApp
from lilbee.modelhub.install_state import InstallState
from lilbee.modelhub.model_manager import CanonicalRef, ValidationResult, validation
from lilbee.runtime.hardware import FitChip, FitLevel

_SMALL = 1
_MIDDLE = 2
_TOO_LARGE = 8
_TOO_LARGER = 9
_LIMIT = 4


class _Budget:
    def pool(self, one_card: bool, layout: object) -> int:
        return _LIMIT


def _installed(monkeypatch: pytest.MonkeyPatch, *sizes: int, budget: object | None) -> None:
    manifests = [
        SimpleNamespace(task=ModelTask.CHAT, ref=f"org/size-{size}", disk_size_bytes=size)
        for size in sizes
    ]
    monkeypatch.setattr(
        validation, "ModelRegistry", lambda *_: mock.Mock(list_installed=lambda: manifests)
    )
    monkeypatch.setattr(validation, "install_state", lambda *_: InstallState.REGISTERED)
    monkeypatch.setattr("lilbee.app.engine_choice.has_engine", lambda *_: True)
    monkeypatch.setattr(validation, "fit_budget", lambda: budget)
    monkeypatch.setattr(
        validation,
        "compute_fit",
        lambda size, pool: FitChip(FitLevel.FITS if size <= pool else FitLevel.WONT_RUN, 0.0),
    )


@pytest.mark.parametrize(
    ("sizes", "expected"),
    [
        pytest.param((_SMALL, _MIDDLE, _TOO_LARGE), _MIDDLE, id="the-largest-that-fits"),
        pytest.param((_TOO_LARGER, _TOO_LARGE), _TOO_LARGE, id="the-smallest-when-none-fits"),
    ],
)
def test_the_substitute_is_chosen_by_fit_and_size(
    monkeypatch: pytest.MonkeyPatch, sizes: tuple[int, ...], expected: int
) -> None:
    _installed(monkeypatch, *sizes, budget=_Budget())
    assert validation._best_installed_local_ref(ModelTask.CHAT) == f"org/size-{expected}"


def test_an_unmeasured_computer_takes_the_largest(monkeypatch: pytest.MonkeyPatch) -> None:
    _installed(monkeypatch, _SMALL, _TOO_LARGE, budget=None)
    assert validation._best_installed_local_ref(ModelTask.CHAT) == f"org/size-{_TOO_LARGE}"


def _adopted(effective: str) -> CanonicalRef:
    return CanonicalRef(original="", effective=effective, status=ValidationResult.NOT_INSTALLED)


def _toasts(chat: CanonicalRef, embed: CanonicalRef) -> list[str]:
    app = LilbeeApp()
    shown: list[str] = []
    with (
        mock.patch("lilbee.modelhub.model_manager.canonicalize_chat_model", return_value=chat),
        mock.patch(
            "lilbee.modelhub.model_manager.canonicalize_embedding_model", return_value=embed
        ),
        mock.patch(
            "lilbee.cli.tui.app.apply_settings_update",
            return_value=SimpleNamespace(warnings=[]),
        ),
        mock.patch.object(app, "notify", side_effect=lambda text, **_: shown.append(text)),
        mock.patch(
            "lilbee.cli.tui.app.call_from_thread",
            side_effect=lambda _node, fn, *a, **k: fn(*a, **k),
        ),
        mock.patch.object(app, "_refresh_title"),
    ):
        app.canonicalize_persisted_models()
    return shown


def test_the_first_start_says_in_one_message_what_it_chose() -> None:
    shown = _toasts(_adopted("org/chat-model"), _adopted("org/embed-model"))
    assert len(shown) == 1
    assert "chat-model" in shown[0]
    assert "embed-model" in shown[0]
    assert "Settings" in shown[0]


def test_a_start_that_chooses_nothing_says_nothing() -> None:
    nothing: Any = CanonicalRef(original="", effective="", status=ValidationResult.NOT_INSTALLED)
    assert _toasts(nothing, nothing) == []

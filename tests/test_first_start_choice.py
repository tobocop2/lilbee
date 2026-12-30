"""The first start adopts a model that runs on this computer and says what it chose."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest import mock

import pytest

from lilbee.catalog.types import ModelTask
from lilbee.cli.tui.app import LilbeeApp
from lilbee.modelhub.fit_judge import FitJudge
from lilbee.modelhub.install_state import InstallState
from lilbee.modelhub.model_manager import CanonicalRef, ValidationResult, validation
from lilbee.runtime.hardware import FitChip, FitLevel

_SMALL = 1
_MIDDLE = 2
_TOO_LARGE = 8
_TOO_LARGER = 9
_LIMIT = 4


def _installed(
    monkeypatch: pytest.MonkeyPatch, *sizes: int, unjudged: tuple[int, ...] = ()
) -> None:
    manifests = [
        SimpleNamespace(task=ModelTask.CHAT, ref=f"org/size-{size}", disk_size_bytes=size)
        for size in sizes
    ]
    monkeypatch.setattr(
        validation, "ModelRegistry", lambda *_: mock.Mock(list_installed=lambda: manifests)
    )
    monkeypatch.setattr(validation, "install_state", lambda *_: InstallState.REGISTERED)
    monkeypatch.setattr("lilbee.app.engine_choice.has_engine", lambda *_: True)

    def _check(_judge: object, ref: str, _role: object) -> FitChip | None:
        size = int(ref.rpartition("-")[2])
        if size in unjudged:
            return None
        return FitChip(FitLevel.FITS if size <= _LIMIT else FitLevel.WONT_RUN)

    monkeypatch.setattr(FitJudge, "check_installed", _check)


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
    _installed(monkeypatch, *sizes)
    assert validation._best_installed_local_ref(ModelTask.CHAT) == f"org/size-{expected}"


@pytest.mark.parametrize(
    ("unjudged", "expected"),
    [
        pytest.param((_SMALL, _TOO_LARGE), _TOO_LARGE, id="the-largest-when-none-was-judged"),
        pytest.param((_SMALL,), _SMALL, id="the-unjudged-before-the-refused"),
        pytest.param((_TOO_LARGE,), _SMALL, id="the-one-that-fits-before-the-unjudged"),
    ],
)
def test_a_model_without_an_answer_comes_after_one_that_fits(
    monkeypatch: pytest.MonkeyPatch, unjudged: tuple[int, ...], expected: int
) -> None:
    sizes = (_SMALL, _TOO_LARGE)
    if expected == _SMALL and unjudged == (_SMALL,):
        sizes = (_SMALL, _TOO_LARGE, _TOO_LARGER)
    _installed(monkeypatch, *sizes, unjudged=unjudged)
    assert validation._best_installed_local_ref(ModelTask.CHAT) == f"org/size-{expected}"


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

"""adopt_embedder checks the ref install state and leaves the no-engine report to the update."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from lilbee.app import models as app_models
from lilbee.catalog.types import ModelSource
from lilbee.core.config import cfg
from lilbee.core.config.enums import SettingCaller

_REF = "org/repo/f.gguf"
_OTHER_REF = "org/other/g.gguf"


def _adopt(
    monkeypatch: pytest.MonkeyPatch, *, installed: bool, active: str
) -> tuple[app_models.AdoptResult, MagicMock, MagicMock]:
    """Adopt _REF with *installed* as the manager's answer; return the result, manager and pull."""
    manager = MagicMock()
    manager.is_installed.return_value = installed
    monkeypatch.setattr(app_models, "get_services", lambda: SimpleNamespace(model_manager=manager))
    monkeypatch.setattr(cfg, "embedding_model", active)
    update = SimpleNamespace(reindex_required=False, warnings=())
    pulled = SimpleNamespace(model=_REF, warning="Pulled slowly.")
    with (
        patch("lilbee.app.settings.apply_settings_update", return_value=update),
        patch.object(app_models, "pull_model_data", return_value=pulled) as pull,
    ):
        result = app_models.adopt_embedder(_REF)
    return result, manager, pull


def test_the_install_check_asks_for_the_native_copy_of_the_ref(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, manager, _ = _adopt(monkeypatch, installed=True, active=_REF)
    manager.is_installed.assert_called_once_with(_REF, ModelSource.NATIVE)


def test_an_installed_embedder_is_not_pulled(monkeypatch: pytest.MonkeyPatch) -> None:
    result, _, pull = _adopt(monkeypatch, installed=True, active=_OTHER_REF)
    pull.assert_not_called()
    assert result.warning is None


def test_a_missing_embedder_is_pulled_without_its_own_no_engine_report(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result, _, pull = _adopt(monkeypatch, installed=False, active=_OTHER_REF)
    pull.assert_called_once_with(_REF, ModelSource.NATIVE, report_no_engine=False)
    assert result.warning == "Pulled slowly."


def test_the_saved_embedder_is_the_model_the_pull_installed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager = MagicMock()
    manager.is_installed.return_value = False
    monkeypatch.setattr(app_models, "get_services", lambda: SimpleNamespace(model_manager=manager))
    update = SimpleNamespace(reindex_required=False, warnings=())
    pulled = SimpleNamespace(model=_OTHER_REF, warning=None)
    with (
        patch("lilbee.app.settings.apply_settings_update", return_value=update) as apply,
        patch.object(app_models, "pull_model_data", return_value=pulled),
    ):
        result = app_models.adopt_embedder(_REF)
    apply.assert_called_once_with({"embedding_model": _OTHER_REF}, caller=SettingCaller.AGENT)
    assert result.model == _OTHER_REF


@pytest.mark.parametrize(
    ("installed", "active", "status"),
    [
        (True, _REF, app_models.AdoptStatus.ALREADY_ACTIVE),
        (True, _OTHER_REF, app_models.AdoptStatus.ADOPTED),
        (False, _REF, app_models.AdoptStatus.ADOPTED),
        (False, _OTHER_REF, app_models.AdoptStatus.ADOPTED),
    ],
)
def test_the_status_is_already_active_only_for_an_installed_active_embedder(
    monkeypatch: pytest.MonkeyPatch, installed: bool, active: str, status: app_models.AdoptStatus
) -> None:
    result, _, _ = _adopt(monkeypatch, installed=installed, active=active)
    assert result.status == status
    assert result.model == _REF

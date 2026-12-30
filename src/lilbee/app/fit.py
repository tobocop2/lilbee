"""The fit judge of this data folder, with the engines that the config chooses."""

from __future__ import annotations

from lilbee.app.engine_choice import EngineBook
from lilbee.core.config.context import active_config
from lilbee.modelhub.fit_judge import FitJudge

_FOLDER = "fit"


def fit_judge() -> FitJudge:
    """The one judge that every surface asks whether a model runs on this computer."""
    config = active_config()
    book = EngineBook(config)
    return FitJudge(config.data_root / _FOLDER, engines=book.adapters, engine_of=book.for_ref)

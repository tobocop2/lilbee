"""Judge the models that lilbee shows first, and each model before its download."""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable
from dataclasses import dataclass

from lilbee.catalog.header_standin import ByteBudget
from lilbee.catalog.hf_client import HfClient
from lilbee.catalog.models import CatalogModel
from lilbee.catalog.picks import find_candidate, peek_pick, record_load_answer
from lilbee.catalog.types import LoadAnswer, ModelFormat
from lilbee.modelhub.fit_judge import FileAnswer, FitJudge
from lilbee.runtime.hardware import FitChip, FitLevel

log = logging.getLogger(__name__)

# Headers that one opening of the catalog reads unasked; the file probes take the rest of 60 MB.
AUTOMATIC_HEADER_BYTES = 56_000_000
_REFUSAL = (
    "The engine cannot load {repo}. The file is incomplete or made for another engine, "
    "so lilbee did not download it. Pick another model."
)
_DOES_NOT_FIT = "{repo} does not run on this computer. {reason}"
_CHECKING = "Checking that the engine can load this model."


class ModelNotLoadableError(RuntimeError):
    """A pull of a model that the engine refuses to load."""


@dataclass(frozen=True)
class Walk:
    """Models in the order they are shown, judged until *wanted* of them run here."""

    models: tuple[CatalogModel, ...]
    wanted: int


def judge_models(
    walks: Iterable[Walk],
    judge: FitJudge,
    on_answer: Callable[[CatalogModel, FileAnswer], None],
    *,
    budget: ByteBudget | None = None,
    stopped: Callable[[], bool] = lambda: False,
) -> None:
    """Judge each of *walks* in turn, one model at a time.

    *on_answer* gets each answer. Stops when *stopped* is true; a model whose header passes
    what is left of *budget* gets no answer.
    """
    chips: dict[tuple[str, str], FitChip | None] = {}
    for walk in walks:
        running = 0
        for model in walk.models:
            spent = budget is not None and budget.remaining <= 0
            if stopped() or spent or running >= walk.wanted:
                break
            key = (model.hf_repo, model.task)
            if key not in chips:
                answer = judge.check(model, budget=budget)
                chips[key] = None if answer is None else answer.fit
                if answer is not None:
                    _record(model, answer)
                    on_answer(model, answer)
            running += runs(chips[key])


def runs(chip: FitChip | None) -> bool:
    """True for a chip that says the model runs on this computer."""
    return chip is not None and chip.level is not FitLevel.WONT_RUN


def is_refused_pick(model: CatalogModel, answer: FileAnswer, *, hf_client: HfClient) -> bool:
    """True for a pick that the engine refuses: such a model is never downloaded.

    Reads the picks through *hf_client* when this process has not read them.
    """
    if answer.load.answer is not LoadAnswer.REFUSED:
        return False
    return find_candidate(model.hf_repo, hf_client=hf_client) is not None


def require_loadable(
    entry: CatalogModel,
    judge: FitJudge,
    on_notice: Callable[[str], None] | None = None,
    *,
    hf_client: HfClient,
) -> None:
    """Judge *entry* before its download; one that does not run here gives a notice.

    Raises ``ModelNotLoadableError`` for a refused pick. A pull that starts before the
    background check reaches the model waits for it here.
    """

    def _say(text: str) -> None:
        if on_notice is not None:
            on_notice(text)

    if entry.format is not ModelFormat.GGUF:
        return
    answer = judge.check(entry, on_fetch=lambda: _say(_CHECKING))
    if answer is None or answer.fit is None or runs(answer.fit):
        return
    if is_refused_pick(entry, answer, hf_client=hf_client):
        _record(entry, answer)
        raise ModelNotLoadableError(_REFUSAL.format(repo=entry.hf_repo))
    _say(_DOES_NOT_FIT.format(repo=entry.hf_repo, reason=answer.fit.reason).strip())


def _record(model: CatalogModel, answer: FileAnswer) -> None:
    """Tell the picks what the engine said, so that a refused one loses its place."""
    if peek_pick(model.hf_repo) is None:
        return
    record_load_answer(model.hf_repo, answer.load.answer, answer.load.reason)
    if answer.load.answer is LoadAnswer.REFUSED:
        log.warning(
            "%s is not offered, the engine refuses it: %s", model.hf_repo, answer.load.reason
        )

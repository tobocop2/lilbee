"""Check that the engine loads each model lilbee offers first."""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Callable, Sequence

from huggingface_hub import hf_hub_url
from huggingface_hub.utils import build_hf_headers

from lilbee.catalog.compat import UnsupportedQuantError
from lilbee.catalog.download import engine_load_check, resolve_filename
from lilbee.catalog.header_probe import UnsoundHeaderError
from lilbee.catalog.header_standin import ByteBudget, fetch_header, sparse_standin
from lilbee.catalog.hf_client import HUB_READ_ERRORS, hf_token
from lilbee.catalog.models import CatalogModel
from lilbee.catalog.picks import peek_pick, record_load_answer, unchecked_picks
from lilbee.catalog.types import LoadAnswer, ModelFormat
from lilbee.core.config.context import active_config
from lilbee.modelhub.fit_judge import listed_file
from lilbee.modelhub.kept_answers import KeptAnswers
from lilbee.providers.base import ProviderError
from lilbee.providers.fleet.binary import installed_llama_server
from lilbee.providers.fleet.engines.base import EngineAdapter
from lilbee.providers.fleet.engines.choice import NoEngineError
from lilbee.providers.fleet.load_check import LoadVerdict, check_load
from lilbee.providers.fleet.planning import size_alone_refuses
from lilbee.providers.fleet.vram import engine_build_identity

log = logging.getLogger(__name__)

_ANSWER_FILE = "loads.json"
# Headers that one opening of the catalog reads unasked; the file probes take the rest of 60 MB.
AUTOMATIC_HEADER_BYTES = 56_000_000
_UNANSWERED = LoadVerdict(LoadAnswer.NO_ANSWER)
_REFUSAL = (
    "The engine cannot load {repo}. The file is incomplete or made for another engine, "
    "so lilbee did not download it. Pick another model."
)

EngineOf = Callable[[str], EngineAdapter]


class ModelNotLoadableError(RuntimeError):
    """A pull of a model that the engine refuses to load."""


def check_file(
    repo: str,
    filename: str,
    *,
    on_fetch: Callable[[], None] | None = None,
    budget: ByteBudget | None = None,
) -> LoadVerdict | None:
    """Whether the engine loads *filename* of *repo*, read from its header alone.

    An accepted or refused answer is kept for the file revision and the engine build.
    *on_fetch* runs when the answer is not kept and the header must be read. None when
    *budget* ended first. A file past all memory, or in parts, is not read.
    """
    listed = listed_file(repo, filename)
    if listed is None or listed.split or size_alone_refuses(listed.size):
        return _UNANSWERED
    folder = active_config().data_root / "fit"
    answers = KeptAnswers(folder / _ANSWER_FILE)
    facts = [repo, filename, listed.revision, listed.size, engine_build_identity()]
    key = hashlib.sha256(json.dumps(facts).encode()).hexdigest()
    kept = answers.get(key)
    if kept is not None:
        return LoadVerdict(LoadAnswer(kept["answer"]), kept["reason"])
    if on_fetch is not None:
        on_fetch()
    try:
        binary = installed_llama_server()
        url = hf_hub_url(repo, filename)
        wanted = build_hf_headers(token=hf_token())
        header = fetch_header(url, listed.size, headers=wanted, budget=budget)
        if header is None:
            return None if budget is not None and budget.remaining <= 0 else _UNANSWERED
        with sparse_standin(header, listed.size, folder) as path:
            if path is None:
                return _UNANSWERED
            verdict = check_load(path, binary=binary)
    except (ProviderError, UnsoundHeaderError, OSError) as exc:
        log.debug("No load answer for %s: %s", repo, exc)
        return _UNANSWERED
    if verdict.answer is not LoadAnswer.NO_ANSWER:
        answers.keep(key, {"answer": verdict.answer, "reason": verdict.reason})
    return verdict


def check_pick(
    model: CatalogModel, engine_of: EngineOf, budget: ByteBudget | None = None
) -> LoadVerdict | None:
    """Whether the engine loads the file that a pull of *model* fetches."""
    if model.format is not ModelFormat.GGUF:
        return _UNANSWERED
    try:
        # First, so that a look at the catalog never installs an engine.
        installed_llama_server()
        engine = engine_of(model.hf_repo)
        can_load = engine_load_check(engine, hf_token())
        filename = resolve_filename(model, engine, can_load=can_load)
    except UnsupportedQuantError as exc:
        return LoadVerdict(LoadAnswer.REFUSED, str(exc))
    except (*HUB_READ_ERRORS, ProviderError, NoEngineError, RuntimeError, OSError) as exc:
        log.debug("No file to check for %s: %s", model.hf_repo, exc)
        return _UNANSWERED
    return check_file(model.hf_repo, filename, budget=budget)


def check_picks(
    repos: Sequence[str],
    engine_of: EngineOf,
    on_answer: Callable[[CatalogModel, LoadVerdict], None],
    *,
    budget: ByteBudget | None = None,
    stopped: Callable[[], bool] = lambda: False,
) -> None:
    """Check the offered picks among *repos* that have no answer, one at a time.

    *on_answer* gets each answer. Stops when *stopped* is true; a pick whose header passes
    what is left of *budget* stays unchecked.
    """
    for repo in repos:
        if stopped():
            return
        model = next((m for m in unchecked_picks() if m.hf_repo == repo), None)
        if model is None:
            continue
        verdict = check_pick(model, engine_of, budget)
        if verdict is None:
            continue
        record_load_answer(model.hf_repo, verdict.answer, verdict.reason)
        if verdict.answer is LoadAnswer.REFUSED:
            log.warning("%s is not offered, the engine refuses it: %s", repo, verdict.reason)
        on_answer(model, verdict)


def require_loadable(entry: CatalogModel, on_notice: Callable[[str], None] | None = None) -> None:
    """Raise ``ModelNotLoadableError`` when *entry* is a pick that the engine refuses.

    A pull that starts before the background check reaches the model waits for it here.
    """
    if entry.format is not ModelFormat.GGUF or peek_pick(entry.hf_repo) is None:
        return

    def _say() -> None:
        if on_notice is not None:
            on_notice("Checking that the engine can load this model.")

    verdict = check_file(entry.hf_repo, entry.gguf_filename, on_fetch=_say)
    if verdict is not None and verdict.answer is LoadAnswer.REFUSED:
        record_load_answer(entry.hf_repo, verdict.answer, verdict.reason)
        log.warning("Refused the pull of %s: %s", entry.hf_repo, verdict.reason)
        raise ModelNotLoadableError(_REFUSAL.format(repo=entry.hf_repo))

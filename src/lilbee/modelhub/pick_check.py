"""Check that the engine loads each model lilbee offers first."""

from __future__ import annotations

import hashlib
import json
import logging
import threading
from collections.abc import Callable

from huggingface_hub import hf_hub_url
from huggingface_hub.utils import build_hf_headers

from lilbee.catalog.compat import UnsupportedQuantError
from lilbee.catalog.download import engine_load_check, resolve_filename
from lilbee.catalog.header_probe import UnsoundHeaderError
from lilbee.catalog.header_standin import fetch_header, sparse_standin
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
from lilbee.providers.fleet.vram import engine_build_identity

log = logging.getLogger(__name__)

_ANSWER_FILE = "loads.json"
_UNANSWERED = LoadVerdict(LoadAnswer.NO_ANSWER)
_REFUSAL = (
    "The engine cannot load {repo}. The file is incomplete or made for another engine, "
    "so lilbee did not download it. Pick another model."
)

EngineOf = Callable[[str], EngineAdapter]


class ModelNotLoadableError(RuntimeError):
    """A pull of a model that the engine refuses to load."""


def check_file(
    repo: str, filename: str, *, on_fetch: Callable[[], None] | None = None
) -> LoadVerdict:
    """Whether the engine loads *filename* of *repo*, read from its header alone.

    An accepted or refused answer is kept for the file revision and the engine build.
    *on_fetch* runs when the answer is not kept and the header must be read.
    """
    listed = listed_file(repo, filename)
    if listed is None or listed.split:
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
        header = fetch_header(url, listed.size, headers=build_hf_headers(token=hf_token()))
        if header is None:
            return _UNANSWERED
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


def check_pick(model: CatalogModel, engine_of: EngineOf) -> LoadVerdict:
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
    return check_file(model.hf_repo, filename)


def check_offered(
    engine_of: EngineOf,
    on_refused: Callable[[CatalogModel], None],
    *,
    stopped: Callable[[], bool] = lambda: False,
) -> bool:
    """Check each offered pick that has no answer, one at a time, until *stopped*.

    A refused pick is replaced by the next candidate, which is checked in turn. True when
    the offered picks or their order changed.
    """
    changed = False
    while not stopped():
        pending = unchecked_picks()
        if not pending:
            break
        model = pending[0]
        verdict = check_pick(model, engine_of)
        record_load_answer(model.hf_repo, verdict.answer, verdict.reason)
        changed = changed or verdict.answer is not LoadAnswer.ACCEPTED
        if verdict.answer is LoadAnswer.REFUSED:
            log.warning(
                "%s is not offered, the engine refuses it: %s", model.hf_repo, verdict.reason
            )
            on_refused(model)
    return changed


class _Background:
    """At most one background check of the offered picks."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None

    def start(self, engine_of: EngineOf) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            if not unchecked_picks():
                return
            self._thread = threading.Thread(
                target=check_offered, args=(engine_of, lambda _: None), daemon=True
            )
            self._thread.start()


_BACKGROUND = _Background()


def start_checking(engine_of: EngineOf) -> None:
    """Check the offered picks in the background, for a caller that does not wait."""
    _BACKGROUND.start(engine_of)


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
    if verdict.answer is LoadAnswer.REFUSED:
        record_load_answer(entry.hf_repo, verdict.answer, verdict.reason)
        log.warning("Refused the pull of %s: %s", entry.hf_repo, verdict.reason)
        raise ModelNotLoadableError(_REFUSAL.format(repo=entry.hf_repo))

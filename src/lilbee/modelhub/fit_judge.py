"""Whether a model file loads and fits on this computer, answered by the engine and the planner."""

from __future__ import annotations

import hashlib
import json
import logging
import tempfile
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from importlib.metadata import version
from pathlib import Path

import httpx2
from huggingface_hub import HfApi, hf_hub_url
from huggingface_hub.errors import HfHubHTTPError
from huggingface_hub.utils import build_hf_headers

from lilbee.catalog.compat import UnsupportedQuantError
from lilbee.catalog.download import (
    ListingFailedError,
    NoModelFileError,
    engine_load_check,
    pick_projector,
    resolve_filename,
)
from lilbee.catalog.header_probe import SPLIT_GGUF_NAME, UnsoundHeaderError
from lilbee.catalog.header_standin import (
    PROJECTOR_SUFFIX,
    ByteBudget,
    fetch_header,
    sparse_standin,
)
from lilbee.catalog.hf_client import HUB_READ_ERRORS, hf_token
from lilbee.catalog.models import CatalogModel
from lilbee.catalog.refs import first_file_ref
from lilbee.catalog.runnable import TASK_ROLE
from lilbee.catalog.types import LoadAnswer, ModelFormat, status_can_pass
from lilbee.core.config.context import active_config
from lilbee.modelhub.kept_answers import KeptAnswers
from lilbee.providers.base import ProviderError
from lilbee.providers.engine_params import resolve_model_path
from lilbee.providers.fleet.binary import installed_llama_server
from lilbee.providers.fleet.engines.base import EngineAdapter
from lilbee.providers.fleet.engines.choice import NoEngineError
from lilbee.providers.fleet.judgement import Judgement, judge_file
from lilbee.providers.fleet.load_check import LoadVerdict, check_load
from lilbee.providers.fleet.planning import largest_file_bytes, size_alone_refuses
from lilbee.providers.fleet.vram import engine_build_identity
from lilbee.providers.roles import ROLE_REGISTRY, WorkerRole
from lilbee.runtime.hardware import FitChip, FitLevel, fit_budget

log = logging.getLogger(__name__)

_ANSWER_FILE = "answers.json"
_LISTING_TIMEOUT_S = 10.0
_INSTALLED = "installed"
_BYTES_PER_GB = 1024**3
_PROJECTOR_ROLES = frozenset({WorkerRole.CHAT, WorkerRole.VISION})
# The settings that change the engine, what the planner charges, or what runs beside a model.
_PLANNER_SETTINGS = (
    "chat_model",
    "embedding_model",
    "reranker_model",
    "vision_model",
    "num_ctx",
    "num_ctx_max",
    "chat_n_ctx_target",
    "chunk_size",
    "gpu_devices",
    "gpu_memory_fraction",
    "usable_vram_fraction",
    "system_memory_reserve_gb",
    "n_gpu_layers",
    "flash_attention",
    "kv_cache_type",
    "cpu_moe",
    "n_cpu_moe",
    "mtp_speculation",
    "ngram_speculation",
    "ocr",
    "placement",
    "reranker_type",
    "vision_ocr_concurrency",
    "preferred_engine",
    "engine_choices",
)
_ENGINE_REFUSES = "The engine cannot load this model."
_TOO_LARGE = "The model is larger than all the memory of this computer."
_READ_ERRORS = (*HUB_READ_ERRORS, ProviderError, NoEngineError, RuntimeError, OSError)
# The errors without an HTTP status that a later check can get past.
_PASSING_ERRORS = (httpx2.TransportError, OSError, ProviderError, NoEngineError, RuntimeError)
# Final although their base types pass: a gated repo, and a repo without a model file.
_FINAL_ERRORS = (PermissionError, NoModelFileError)

EngineOf = Callable[[str], EngineAdapter]
Engines = Callable[[], Mapping[WorkerRole, EngineAdapter]]


@dataclass(frozen=True)
class FileAnswer:
    """What the engine says about loading a file, and what the planner says about its fit."""

    load: LoadVerdict
    fit: FitChip | None = None
    # True when there is no answer for a reason that can pass, so a later check can get one.
    retry: bool = False


NO_ANSWER = FileAnswer(LoadVerdict(LoadAnswer.NO_ANSWER))
NO_ANSWER_YET = replace(NO_ANSWER, retry=True)


@dataclass(frozen=True)
class ListedFile:
    """One model file of a repo as the Hub lists it, all its parts counted."""

    revision: str
    size: int
    split: bool


@dataclass(frozen=True)
class RepoListing:
    """The files of one repo revision, with their sizes."""

    revision: str
    sizes: Mapping[str, int]

    def file(self, filename: str) -> ListedFile | None:
        """The bytes of all parts of *filename*, or None when a part has no size."""
        parts = _parts(filename, self.sizes)
        if not parts or not all(self.sizes.get(name) for name in parts):
            return None
        return ListedFile(self.revision, sum(self.sizes[name] for name in parts), len(parts) > 1)


@dataclass(frozen=True)
class KeptFits:
    """The answers kept for this memory, these settings and this engine, read without a network."""

    facts: Mapping[WorkerRole, str]
    answers: Mapping[str, Mapping[str, str]]
    largest_file: int | None = None

    def of_model(self, model: CatalogModel) -> FitChip | None:
        """The kept fit of the file that a pull of *model* fetches; None when it was not judged.

        A model that was not judged still does not run when its size alone is too large.
        """
        kept = None
        if model.format is ModelFormat.GGUF:
            key = _model_key(self.facts[TASK_ROLE[model.task]], model)
            kept = _chip_of(self.answers.get(key))
        return kept or self.of_size(int(model.size_gb * _BYTES_PER_GB))

    def of_row(self, model: CatalogModel, installed: Iterable[str]) -> FitChip | None:
        """The kept fit of *model*: of its own file when a ref in *installed* names one."""
        ref = first_file_ref(model.hf_repo, installed)
        if ref is None:
            return self.of_model(model)
        return self.of_installed(ref, TASK_ROLE[model.task])

    def of_size(self, size: int) -> FitChip | None:
        """A refusal when no file of *size* bytes runs here, else None: a size alone never fits."""
        if self.largest_file is None or size <= self.largest_file:
            return None
        return FitChip(FitLevel.WONT_RUN, _TOO_LARGE)

    def of_installed(self, ref: str, role: WorkerRole) -> FitChip | None:
        """The kept fit of the installed model *ref*; None when it was not judged."""
        return _chip_of(self.answers.get(_key(self.facts[role], _INSTALLED, ref, role)))


class FitJudge:
    """Asks the engine and the planner about one model file, and keeps the answers.

    *engines* gives the engine of each configured role; *engine_of* the engine of one model.
    """

    def __init__(self, folder: Path, *, engines: Engines, engine_of: EngineOf) -> None:
        self._folder = folder
        self._engines = engines
        self._engine_of = engine_of
        self._answers = KeptAnswers(folder / _ANSWER_FILE)

    def kept(self) -> KeptFits:
        """Every kept answer, with the facts that hold now."""
        facts = {role: _facts(role) for role in TASK_ROLE.values()}
        return KeptFits(facts, self._answers.all(), _largest_file())

    def check(
        self,
        model: CatalogModel,
        *,
        budget: ByteBudget | None = None,
    ) -> FileAnswer | None:
        """The answer for the file that a pull of *model* fetches; None when *budget* ended first.

        A look at a model never installs an engine: without one there is no answer.
        """
        if model.format is not ModelFormat.GGUF:
            return NO_ANSWER
        try:
            listing = repo_listing(model.hf_repo)
        except HUB_READ_ERRORS as exc:
            log.debug("No file listing for %s: %s", model.hf_repo, type(exc).__name__)
            return _failed(exc)
        key = _model_key(_facts(TASK_ROLE[model.task]), model)
        kept = self._answers.get(key)
        if kept is not None and kept["revision"] == listing.revision:
            return _answer_of(kept)
        try:
            installed_llama_server()
            engine = self._engine_of(model.hf_repo)
            can_load = engine_load_check(engine, hf_token())
            filename = resolve_filename(model, engine, can_load=can_load)
            answer = self._read(model, filename, listing, engine, budget)
        except UnsupportedQuantError as exc:
            refusal = LoadVerdict(LoadAnswer.REFUSED, str(exc))
            answer = FileAnswer(refusal, FitChip(FitLevel.WONT_RUN, _ENGINE_REFUSES))
        except UnsoundHeaderError as exc:
            log.debug("No sound header for %s: %s", model.hf_repo, exc)
            self._keep(key, listing.revision, NO_ANSWER)
            return NO_ANSWER
        except _READ_ERRORS as exc:
            log.debug("No answer for %s: %s", model.hf_repo, exc)
            return _failed(exc)
        if answer is not None and answer.fit is not None:
            self._keep(key, listing.revision, answer)
        return answer

    def check_installed(self, ref: str, role: WorkerRole) -> FitChip | None:
        """The fit of the installed model *ref*, read from its own file."""
        try:
            path = resolve_model_path(ref)
            revision = f"{path}:{path.stat().st_size}"
            key = _key(_facts(role), _INSTALLED, ref, role)
            kept = self._answers.get(key)
            if kept is not None and kept["revision"] == revision:
                return _chip_of(kept)
            engines = {**self._engines(), role: self._engine_of(ref)}
        except _READ_ERRORS as exc:
            log.debug("No answer for the installed %s: %s", ref, exc)
            return None
        chip = _chip_for(judge_file(ref, role, engines=engines))
        if chip is not None:
            self._keep(key, revision, FileAnswer(LoadVerdict(LoadAnswer.ACCEPTED), chip))
        return chip

    def _read(
        self,
        model: CatalogModel,
        filename: str,
        listing: RepoListing,
        engine: EngineAdapter,
        budget: ByteBudget | None,
    ) -> FileAnswer | None:
        """Read the header of *filename* and ask the engine, then the planner."""
        unread = _unread_answer(listing.file(filename))
        if unread is not None:
            return unread
        role = TASK_ROLE[model.task]
        with self._standin(model.hf_repo, filename, role, listing, budget) as path:
            if path is None:
                ended = budget is not None and budget.remaining <= 0
                return None if ended else NO_ANSWER
            load = check_load(path, binary=installed_llama_server())
            if load.answer is LoadAnswer.REFUSED:
                return FileAnswer(load, FitChip(FitLevel.WONT_RUN, _ENGINE_REFUSES))
            engines = {**self._engines(), role: engine}
            judged = judge_file(str(path), role, engines=engines)
            if judged is not None:
                reason = judged.reason.replace(str(path), model.hf_repo)
                judged = replace(judged, reason=reason)
            chip = _chip_for(judged)
        if load.answer is LoadAnswer.NO_ANSWER and _runs(chip):
            return NO_ANSWER_YET
        return FileAnswer(load, chip)

    @contextmanager
    def _standin(
        self,
        repo: str,
        filename: str,
        role: WorkerRole,
        listing: RepoListing,
        budget: ByteBudget | None,
    ) -> Iterator[Path | None]:
        """A stand-in of *filename*, beside one of the projector that a pull fetches with it.

        Both lie as a pull lays them out, so the planner finds the projector by its own rule.
        """
        projector = pick_projector(listing.sizes) if role in _PROJECTOR_ROLES else None
        header = _header(repo, filename, listing, budget)
        beside = None if projector is None else _header(repo, projector, listing, budget)
        if header is None or (projector is not None and beside is None):
            yield None
            return
        self._folder.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=self._folder, ignore_cleanup_errors=True) as own:
            blobs, snapshot = Path(own) / "blobs", Path(own) / "snapshots" / "main"
            with sparse_standin(header, listing.sizes[filename], blobs) as path:
                if projector is None or beside is None:
                    yield path
                    return
                size = listing.sizes[projector]
                with sparse_standin(beside, size, snapshot, suffix=PROJECTOR_SUFFIX) as other:
                    yield path if other is not None else None

    def _keep(self, key: str, revision: str, answer: FileAnswer) -> None:
        kept = {"revision": revision, "load": str(answer.load.answer), "why": answer.load.reason}
        if answer.fit is not None:
            kept |= {"level": str(answer.fit.level), "reason": answer.fit.reason}
        self._answers.keep(key, kept)


def repo_listing(repo: str) -> RepoListing:
    """The revision and the file sizes of *repo*; raises when the Hub gives no answer."""
    info = HfApi().model_info(
        repo, files_metadata=True, timeout=_LISTING_TIMEOUT_S, token=hf_token()
    )
    return RepoListing(info.sha or "", {s.rfilename: s.size or 0 for s in info.siblings or []})


def _can_pass(exc: BaseException | None) -> bool:
    """True when a later read can get past *exc*."""
    # isinstance: a failed listing keeps the answer of the Hub as its cause
    if isinstance(exc, ListingFailedError):
        return _can_pass(exc.__cause__)
    # isinstance: only an answered request carries a status
    if isinstance(exc, HfHubHTTPError):
        return status_can_pass(exc.response.status_code)
    return isinstance(exc, _PASSING_ERRORS) and not isinstance(exc, _FINAL_ERRORS)


def _failed(exc: Exception) -> FileAnswer:
    """The answer for a read that raised *exc*."""
    return NO_ANSWER_YET if _can_pass(exc) else NO_ANSWER


def _unread_answer(listed: ListedFile | None) -> FileAnswer | None:
    """The answer for a file whose header is never read; None when the header decides."""
    if listed is not None and size_alone_refuses(listed.size):
        return replace(NO_ANSWER, fit=FitChip(FitLevel.WONT_RUN, _TOO_LARGE))
    return NO_ANSWER if listed is None or listed.split else None


def _header(
    repo: str, filename: str, listing: RepoListing, budget: ByteBudget | None
) -> bytes | None:
    """The header of *filename*, read from the Hub."""
    headers = build_hf_headers(token=hf_token())
    url = hf_hub_url(repo, filename)
    return fetch_header(url, listing.sizes[filename], headers=headers, budget=budget)


def _parts(filename: str, sizes: Mapping[str, int]) -> list[str]:
    """The files that make up the model that *filename* starts."""
    split = SPLIT_GGUF_NAME.match(filename)
    if split is None:
        return [filename] if filename in sizes else []
    total = int(split["total"])
    return [f"{split['prefix']}-{i:05d}-of-{split['total']}.gguf" for i in range(1, total + 1)]


def _chip_for(judged: Judgement | None) -> FitChip | None:
    """The chip of the planner's judgement."""
    if judged is None:
        return None
    if not judged.served:
        return FitChip(FitLevel.WONT_RUN, judged.reason)
    return FitChip(FitLevel.TIGHT if judged.tight else FitLevel.FITS)


def _runs(chip: FitChip | None) -> bool:
    return chip is not None and chip.level is not FitLevel.WONT_RUN


def _chip_of(kept: Mapping[str, str] | None) -> FitChip | None:
    """The chip in a kept answer."""
    if kept is None or "level" not in kept:
        return None
    return FitChip(FitLevel(kept["level"]), kept["reason"])


def _answer_of(kept: Mapping[str, str]) -> FileAnswer:
    """The whole answer in a kept answer."""
    return FileAnswer(LoadVerdict(LoadAnswer(kept["load"]), kept["why"]), _chip_of(kept))


def _largest_file() -> int | None:
    """The size limit of the planner; None when the memory cannot be read."""
    return None if fit_budget() is None else largest_file_bytes()


def _facts(role: WorkerRole) -> str:
    """The memory, the two builds and the settings that an answer for *role* depends on.

    The model that *role* has now is not one of them: the judged model takes its place.
    """
    config = active_config()
    budget = fit_budget()
    memory = None if budget is None else asdict(budget)
    facts = [memory, engine_build_identity(), version("lilbee")]
    own = ROLE_REGISTRY[role].config_field
    facts += [str(getattr(config, name)) for name in _PLANNER_SETTINGS if name != own]
    return json.dumps(facts)


def _model_key(facts: str, model: CatalogModel) -> str:
    return _key(facts, model.hf_repo, model.gguf_filename, TASK_ROLE[model.task])


def _key(facts: str, *names: str) -> str:
    return hashlib.sha256(json.dumps([facts, *names]).encode()).hexdigest()

"""The fit of a chat model that is not installed, kept per file revision, memory and settings."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
import threading
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_url
from huggingface_hub.utils import build_hf_headers

from lilbee.catalog.header_probe import SPLIT_GGUF_NAME, UnsoundHeaderError
from lilbee.catalog.header_standin import fetch_header, sparse_standin
from lilbee.catalog.hf_client import HUB_READ_ERRORS, hf_token
from lilbee.core.config.context import active_config
from lilbee.providers.fleet.engines.base import EngineAdapter
from lilbee.providers.fleet.judgement import judge_chat_file
from lilbee.providers.fleet.planning import size_alone_refuses
from lilbee.providers.fleet.vram import engine_build_identity
from lilbee.providers.roles import WorkerRole
from lilbee.runtime.hardware import FitBudget, FitLevel, fit_budget

log = logging.getLogger(__name__)

_ANSWER_FILE = "answers.json"
_LISTING_TIMEOUT_S = 10.0
_JUDGED_AT_ONCE = 3
# The settings that change what the planner charges a chat model, or what runs beside it.
_PLANNER_SETTINGS = (
    "embedding_model",
    "reranker_model",
    "vision_model",
    "num_ctx",
    "num_ctx_max",
    "chat_n_ctx_target",
    "gpu_memory_fraction",
    "system_memory_reserve_gb",
    "n_gpu_layers",
    "flash_attention",
    "kv_cache_type",
    "cpu_moe",
    "n_cpu_moe",
)

Row = tuple[str, str]
"""A repo and the file of it that a pull fetches."""


@dataclass(frozen=True)
class FitAnswer:
    """The fit level of one model file, with the planner's sentence for a refusal."""

    level: FitLevel
    reason: str = ""


@dataclass(frozen=True)
class _Listed:
    revision: str
    size: int
    split: bool


class FitJudge:
    """Answers "does this model fit", reading a header only when no cheaper answer exists."""

    def __init__(
        self, folder: Path, *, engines: Callable[[], Mapping[WorkerRole, EngineAdapter]]
    ) -> None:
        self._folder = folder
        self._engines = engines
        self._lock = threading.Lock()

    def answer_each(
        self,
        rows: Sequence[Row],
        deliver: Callable[[Row, FitAnswer | None], None],
        *,
        stopped: Callable[[], bool] = lambda: False,
    ) -> None:
        """Judge the first of *rows* alone, then the others a few at a time.

        *deliver* gets each answer when it is ready. No new row starts once *stopped* is true.
        """

        def one(row: Row) -> None:
            if not stopped():
                deliver(row, self.answer(*row))

        if not rows:
            return
        first, *others = rows
        one(first)
        with ThreadPoolExecutor(max_workers=_JUDGED_AT_ONCE) as pool:
            list(pool.map(one, others))

    def answer(self, repo: str, filename: str) -> FitAnswer | None:
        """The fit of *filename* of *repo*, or None when it cannot be judged."""
        budget = fit_budget()
        listed = _listed(repo, filename)
        if budget is None or listed is None:
            return None
        if size_alone_refuses(listed.size):
            return FitAnswer(FitLevel.WONT_RUN)
        if listed.split:
            return None
        key = _answer_key(repo, filename, listed, budget)
        kept = self._kept().get(key)
        if kept is not None:
            return FitAnswer(FitLevel(kept["level"]), kept["reason"]) if kept else None
        try:
            answer = self._judge(repo, filename, listed.size)
        except UnsoundHeaderError:
            self._keep(key, None)
            return None
        if answer is not None:
            self._keep(key, answer)
        return answer

    def _judge(self, repo: str, filename: str, size: int) -> FitAnswer | None:
        """Fetch the header and let the planner judge its stand-in."""
        url = hf_hub_url(repo, filename)
        header = fetch_header(url, size, headers=build_hf_headers(token=hf_token()))
        if header is None:
            return None
        with sparse_standin(header, size, self._folder) as path:
            if path is None:
                return None
            judged = judge_chat_file(path, engines=self._engines())
        if judged is None:
            return None
        if not judged.served:
            return FitAnswer(FitLevel.WONT_RUN, judged.reason)
        return FitAnswer(FitLevel.TIGHT if judged.tight else FitLevel.FITS)

    def _kept(self) -> dict[str, dict[str, str]]:
        """Every kept answer; none when the file is missing or damaged."""
        try:
            return dict(json.loads((self._folder / _ANSWER_FILE).read_text(encoding="utf-8")))
        except (OSError, ValueError, TypeError):
            return {}

    def _keep(self, key: str, answer: FitAnswer | None) -> None:
        """Add one answer, or the mark of a header that no reader can size.

        The file is replaced whole, so a second process never reads half of it.
        """
        with self._lock:
            answers = {**self._kept(), key: asdict(answer) if answer else {}}
            try:
                self._folder.mkdir(parents=True, exist_ok=True)
                handle, name = tempfile.mkstemp(suffix=".tmp", dir=self._folder)
                os.close(handle)
                partial = Path(name)
                try:
                    partial.write_text(json.dumps(answers), encoding="utf-8")
                    os.replace(partial, self._folder / _ANSWER_FILE)
                finally:
                    partial.unlink(missing_ok=True)
            except OSError as exc:
                log.debug("Could not keep a fit answer: %s", exc)


def _listed(repo: str, filename: str) -> _Listed | None:
    """The revision of *repo* and the bytes of all parts of *filename*, or None."""
    try:
        info = HfApi().model_info(
            repo, files_metadata=True, timeout=_LISTING_TIMEOUT_S, token=hf_token()
        )
    except HUB_READ_ERRORS as exc:
        log.debug("No file listing for %s: %s", repo, type(exc).__name__)
        return None
    sizes = {s.rfilename: s.size or 0 for s in info.siblings or []}
    parts = _parts(filename, sizes)
    if not parts or not all(sizes.get(name) for name in parts):
        return None
    return _Listed(info.sha or "", sum(sizes[name] for name in parts), len(parts) > 1)


def _parts(filename: str, sizes: Mapping[str, int]) -> list[str]:
    """The files that make up the model that *filename* starts."""
    split = SPLIT_GGUF_NAME.match(filename)
    if split is None:
        return [filename] if filename in sizes else []
    total = int(split["total"])
    return [f"{split['prefix']}-{i:05d}-of-{split['total']}.gguf" for i in range(1, total + 1)]


def _answer_key(repo: str, filename: str, listed: _Listed, budget: FitBudget) -> str:
    """A key over the file revision, the memory figures and the planner's settings."""
    config = active_config()
    facts = [repo, filename, listed.revision, listed.size, asdict(budget), engine_build_identity()]
    facts += [str(getattr(config, name)) for name in _PLANNER_SETTINGS]
    return hashlib.sha256(json.dumps(facts).encode()).hexdigest()

"""GGUF download, mmproj resolution, post-download hooks."""

from __future__ import annotations

import contextlib
import fnmatch
import logging
import ntpath
import os
import shutil
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from http import HTTPStatus
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any, NamedTuple, TypeVar
from urllib.parse import urlparse
from uuid import uuid4

import httpx2
from filelock import FileLock, Timeout
from pydantic import BaseModel

from lilbee.catalog import runnable
from lilbee.catalog.compat import UnsupportedQuantError, classify, file_header
from lilbee.catalog.content import is_drafter_file
from lilbee.catalog.download_progress import (
    ProgressCallback,
    TransferWatch,
    _ProgressTracker,
)
from lilbee.catalog.formats import (
    SAFETENSORS_INDEX,
    formats_from_tags,
    require_declared_shards,
    select_files,
)
from lilbee.catalog.hf_client import (
    DEFAULT_TIMEOUT,
    HUB_READ_ERRORS,
    HfToken,
    hf_token,
    hub_call_started,
)
from lilbee.catalog.models import CatalogModel
from lilbee.catalog.refs import (
    DEFAULT_MMPROJ_PATTERN,
    FLOAT_QUANTS,
    WILDCARD,
    ModelRef,
    quant_label,
    rank_gguf_candidates,
    split_shard_filenames,
)
from lilbee.catalog.transfers import note_transfer
from lilbee.catalog.types import DeclaredArch, ModelCompat, ModelFormat
from lilbee.catalog.xdna import write_ticket
from lilbee.core.client_text import for_client, joined, split_text, without_period
from lilbee.core.remedy import Step, remedy
from lilbee.runtime.cancellation import CancelSignal, TaskCancelledError

if TYPE_CHECKING:
    from huggingface_hub.hf_api import ModelInfo

    from lilbee.providers.fleet.engines.base import EngineAdapter
    from lilbee.providers.roles import WorkerRole

_T = TypeVar("_T")

CompleteCallback = Callable[[CatalogModel, Path], None]
# Raises UnsupportedQuantError when the engine cannot decode the named file.
LoadCheck = Callable[[str, str], None]
# Called once per file resolved with the Hub, before any bytes transfer, with
# the cache blob that file occupies (None when the Hub reports no blob).
ProbeCallback = Callable[[str | None], None]

log = logging.getLogger(__name__)

# Seconds the projector check waits on the Hub listing; a hung Hub must not stall a re-pull.
PROJECTOR_LISTING_TIMEOUT = 3.0


def gated_repo_message(hf_repo: str, *, token_set: bool = False) -> str:
    """The one text every surface shows when a HuggingFace repo refuses the caller.

    With a token set, a login is no help: the token has no access, so the text
    sends the user to the repo page instead.
    """
    from huggingface_hub import constants

    if token_set:
        return (
            f"{hf_repo} is gated, and your HuggingFace token has no access to it. "
            "Request access on the repo page."
        )
    if constants.HF_HUB_DISABLE_IMPLICIT_TOKEN:
        return (
            f"{hf_repo} requires HuggingFace authentication. "
            "HF_HUB_DISABLE_IMPLICIT_TOKEN is set, so the token stored in the "
            "Hugging Face folder is not sent. Set the HF_TOKEN variable or the "
            "hf_token setting, or unset HF_HUB_DISABLE_IMPLICIT_TOKEN. "
            "Then request access on the repo page."
        )
    return (
        f"{hf_repo} requires HuggingFace authentication. "
        + remedy(
            Step.LOGIN,
            "Run `lilbee login`, run `/login` in the TUI, or set the HF_TOKEN variable. "
            "A running TUI must restart to read HF_TOKEN.",
        )
        + " Then request access on the repo page."
    )


def network_error_message(hf_repo: str, cause: object) -> str:
    """The one text a failed or resumed transfer of *hf_repo* shows for a network error."""
    return f"Network error downloading {hf_repo}: {cause}"


class RemoteFile(NamedTuple):
    """The Hub's answer about one repo file.

    *blob* is the name the file takes in the cache's blob directory, and it is
    None when the Hub reports no entity tag for the file.
    """

    size: int
    blob: str | None


def _models_dir() -> Path:
    """Deferred cfg read: a module-level cfg import is circular via Config()'s
    model-ref validator (config -> model_ref -> catalog -> here -> config)."""
    from lilbee.core.config.model import cfg

    return cfg.models_dir


class DownloadConfig(BaseModel):
    model_config = {"arbitrary_types_allowed": True}

    repo_id: str
    filename: str
    token: HfToken
    cache_dir: str | None = None
    tqdm_class: Any = None


_BYTES_PER_GB = 1024**3


def _free_bytes(path: Path) -> int | None:
    """Free space on the volume that will hold *path*, which need not exist yet.

    Measured at the nearest existing ancestor, since shutil.disk_usage raises on
    a missing path.
    """
    probe = path.resolve()
    while True:
        try:
            return shutil.disk_usage(probe).free
        except OSError:
            if probe.parent == probe:
                return None
            probe = probe.parent


def _size_text(size: int) -> str:
    """*size* in GB, or in MB when GB would read as zero."""
    if size >= _BYTES_PER_GB / 10:
        return f"{size / _BYTES_PER_GB:.1f} GB"
    return f"{size / (_BYTES_PER_GB / 1024):.1f} MB"


def disk_shortfall(models_dir: Path, hf_repo: str, needed: int) -> str | None:
    """Describe why *needed* bytes will not fit, or None when they will.

    A partial blob from an interrupted attempt is not counted: huggingface_hub
    writes each transfer to a fresh temporary file, so those bytes are spent.
    """
    if needed == _SIZE_UNKNOWN:
        return None  # offline or unresolvable; nothing to compare against
    free = _free_bytes(models_dir)
    if free is None:
        return None  # unmeasurable volume; let the download report the truth
    if needed <= free:
        return None
    return (
        f"Not enough disk space for {hf_repo}: needs {_size_text(needed)}, {_size_text(free)} free."
    )


def pack_shortfall(dest: Path, url: str, size: int) -> str | None:
    """Like ``disk_shortfall`` for a pack, counting only the bytes the partial file lacks."""
    name = url_filename(url)
    held = dest / name
    have = held.stat().st_size if held.is_file() else 0
    return disk_shortfall(dest, name, size - (have if have <= size else 0))


def discard_partial_blobs(models_dir: Path, hf_repo: str, blobs: Iterable[str]) -> None:
    """Delete the temporary files of *blobs*, which no later download reads.

    huggingface_hub writes every transfer to a fresh ``<blob>.<unique>.incomplete``
    name and unlinks it on the way out, so a leftover belongs to an attempt that
    never unwound: a terminated child, a power loss, a build that predates this
    sweep. Left alone the bytes are lost for the life of the cache.

    Scoped to the blobs the caller resolved, because another quant of the same
    repo downloads into the same directory at the same time and its temporary
    file is live.

    A blob whose huggingface_hub lock another process holds is skipped: that
    process is mid-transfer and the partial in the folder is its own. The hub
    holds the lock for the whole transfer, and the OS frees it when the holder
    dies, so a terminated child never blocks its own cleanup.

    Raises RuntimeError naming the folder when the cache cannot be listed.
    """
    from huggingface_hub.file_download import repo_folder_name

    repo_folder = repo_folder_name(repo_id=hf_repo, repo_type="model")
    repo_dir = models_dir / repo_folder
    for blob in blobs:
        lock_path = _repo_locks_dir(models_dir, repo_folder) / f"{blob}.lock"
        try:
            lock_path.parent.mkdir(parents=True, exist_ok=True)
            try:
                with FileLock(extended_path(lock_path), timeout=0):
                    _unlink_partials(repo_dir, blob)
            except NotImplementedError:
                # The filesystem has no flock, so the hub uses a soft lock that
                # this check cannot see: clean this blob as before the lock check.
                _unlink_partials(repo_dir, blob)
        except Timeout:
            log.info("Kept the partial download of %s: another transfer holds it.", blob)
        except OSError as exc:
            raise _unreadable_cache(repo_dir, exc) from exc


_LOCKS_DIR = ".locks"
_PULL_LOCK_PREFIX = "lilbee-pull-"
# No ``.lock`` suffix: repo_is_downloading must not read a removal as a download.
_REMOVAL_GUARD = "lilbee-removal-guard"


def _repo_locks_dir(models_dir: Path, repo_folder: str) -> Path:
    return models_dir / _LOCKS_DIR / repo_folder


def _acquire_if_possible(path: Path) -> FileLock:
    """The lock at *path*, held unless the file system gives none; release it either way."""
    lock = FileLock(extended_path(path))
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        lock.acquire()
    except (OSError, NotImplementedError):
        log.debug("No lock at %s", path, exc_info=True)
    return lock


@contextmanager
def removal_guard(models_dir: Path, repo_folder: str) -> Iterator[None]:
    """Hold back new pulls of the repo while the caller checks for one and deletes files."""
    path = _repo_locks_dir(models_dir, repo_folder) / _REMOVAL_GUARD
    guard = _acquire_if_possible(path)
    try:
        yield
    finally:
        # Unlinked while held: a waiter on the old file sees that and opens a new one.
        with contextlib.suppress(OSError):
            path.unlink(missing_ok=True)
        guard.release()


@contextmanager
def _pull_lock(models_dir: Path, hf_repo: str) -> Iterator[None]:
    """Mark the repo as downloading, for every process, until the block ends.

    The hub locks one file only while it transfers it. This lock also covers the
    time before, between and after the transfers.
    """
    from huggingface_hub.file_download import repo_folder_name

    repo_folder = repo_folder_name(repo_id=hf_repo, repo_type="model")
    path = _repo_locks_dir(models_dir, repo_folder) / f"{_PULL_LOCK_PREFIX}{uuid4().hex}.lock"
    with removal_guard(models_dir, repo_folder):
        pull = _acquire_if_possible(path)
    try:
        yield
    finally:
        pull.release()
        with contextlib.suppress(OSError):
            path.unlink(missing_ok=True)


def repo_is_downloading(repo_dir: Path) -> bool:
    """True while a download holds one of the file locks for *repo_dir*."""
    for lock in _repo_locks_dir(repo_dir.parent, repo_dir.name).glob("*.lock"):
        try:
            with FileLock(extended_path(lock), timeout=0):
                pass
        except (OSError, NotImplementedError):  # held (Timeout), or the file system cannot say
            return True
    return False


_WINDOWS_PATH_LIMIT = 255


def extended_path(path: Path, *, windows: bool = os.name == "nt") -> str:
    r"""Return *path* with the ``\\?\`` prefix when Windows would refuse its length.

    huggingface_hub does the same for its lock path above 255 characters, so the
    hub and this check open one file. A path that already has the prefix, or is
    short, stays as it is; a network share takes the ``\\?\UNC`` form.
    """
    text = str(path)
    if not windows:
        return text
    absolute = ntpath.abspath(text)
    if len(absolute) <= _WINDOWS_PATH_LIMIT or absolute.startswith("\\\\?\\"):
        return text
    if absolute.startswith("\\\\"):
        return "\\\\?\\UNC\\" + absolute[2:]
    return "\\\\?\\" + absolute


def _unreadable_cache(repo_dir: Path, exc: OSError) -> RuntimeError:
    return for_client(
        RuntimeError(
            f"Cannot read the model cache folder {repo_dir}: {exc.strerror or exc}. "
            "Check that lilbee can read and write that folder."
        ),
        "Cannot read the model cache folder. Check that lilbee can read and write that folder.",
    )


def _unlink_partials(repo_dir: Path, blob: str) -> None:
    """Delete the temporary files of one blob; a failed delete is logged."""
    try:
        partials = list(repo_dir.glob(f"blobs/{blob}.*.incomplete"))
    except OSError as exc:
        raise _unreadable_cache(repo_dir, exc) from exc
    for partial in partials:
        try:
            partial.unlink()
        except OSError:
            log.warning("Left a partial download behind: %s", partial)


_LOW_DISK_FLOOR = 512 * 1024**2
"""Free bytes below which a failed download is reported as a full disk.

Catches a volume that filled mid-transfer, which the pre-flight cannot see."""


def _raise_if_disk_exhausted(
    entry: CatalogModel, config: DownloadConfig, cause: BaseException
) -> None:
    """Re-raise a failed download as a disk problem when the volume is full.

    Low free space is a heuristic, not a diagnosis, so *cause* stays in the
    message.
    """
    if config.cache_dir is None:
        return
    try:
        free = shutil.disk_usage(config.cache_dir).free
    except OSError:
        return  # the path went away with the failure; leave the original error
    if free >= _LOW_DISK_FLOOR:
        return
    raise for_client(
        RuntimeError(
            f"Ran out of disk space downloading {entry.hf_repo}: "
            f"{_size_text(free)} free. {type(cause).__name__}: {cause}"
        ),
        f"Ran out of disk space downloading {entry.hf_repo}: {_size_text(free)} free.",
    ) from None


_TRANSFER_RETRIES = 2
_RETRY_BACKOFF_SECONDS = 5
_CANCEL_POLL_SECONDS = 0.2


class _TransientDownloadError(RuntimeError):
    """A transfer fault another attempt can clear: a network or an I/O error."""


class OfflineDownloadError(RuntimeError):
    """The hub's offline switch refused a download before any request was sent."""


OFFLINE_SWITCHES = ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")
"""The environment variables that turn the hub's offline mode on."""

_OFFLINE_FOR_CLIENT = "Downloads are switched off, so lilbee did not fetch the file."

_SWITCH_ON_VALUES = frozenset({"1", "ON", "YES", "TRUE"})


def offline_switches_set() -> tuple[str, ...]:
    """The offline variables that are on now, or the first one when none reads as on."""
    on = tuple(
        name for name in OFFLINE_SWITCHES if os.environ.get(name, "").upper() in _SWITCH_ON_VALUES
    )
    return on or OFFLINE_SWITCHES[:1]


def refused_by_offline_mode(refusal: BaseException) -> bool:
    """True when *refusal* was raised from an ``OfflineDownloadError``."""
    return isinstance(refusal.__cause__, OfflineDownloadError)


RetryCallback = Callable[[int, int, str], None]
"""Receives (attempt, attempts, cause) when a failed attempt is about to repeat."""

_RETRY_TEXT = ". Attempt {attempt} of {attempts} failed; trying again."
_RETRY_CAUSE_FOR_CLIENT = "The transfer failed"


def retry_reporter(on_retry: Callable[[str], None] | None) -> RetryCallback | None:
    """Turn each failed attempt into the sentence *on_retry* shows; None when nobody listens."""
    if on_retry is None:
        return None

    def report(attempt: int, attempts: int, cause: str) -> None:
        on_retry(joined(cause, _RETRY_TEXT.format(attempt=attempt, attempts=attempts)))

    return report


def _backoff(seconds: float, cancel: CancelSignal | None) -> None:
    """Wait *seconds*; a set *cancel* ends the wait at once with ``TaskCancelledError``."""
    if cancel is None:
        time.sleep(seconds)
        return
    deadline = time.monotonic() + seconds
    while True:
        if cancel.is_set():
            raise TaskCancelledError
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return
        time.sleep(min(_CANCEL_POLL_SECONDS, remaining))


def _retry_transient(
    work: Callable[[], _T],
    on_retry: RetryCallback | None = None,
    cancel: CancelSignal | None = None,
) -> _T:
    """Run *work*, retrying only the faults another attempt can clear.

    *on_retry* hears each failed attempt that another attempt follows. A set
    *cancel* ends the wait between attempts with ``TaskCancelledError``.

    Every other error propagates on the first attempt, cancellation included,
    so a defect or a configuration error is never hidden behind a retry. A
    model transfer that goes quiet raises nothing here, so it is the parent
    process that ends it, not this loop.
    """
    last_error: Exception | None = None
    for attempt in range(_TRANSFER_RETRIES + 1):
        try:
            return work()
        except _TransientDownloadError as exc:
            last_error = exc
            log.warning("%s (attempt %d/%d)", exc, attempt + 1, _TRANSFER_RETRIES + 1)
        if attempt < _TRANSFER_RETRIES:
            if on_retry is not None:
                cause = split_text(str(last_error), _RETRY_CAUSE_FOR_CLIENT)
                on_retry(attempt + 1, _TRANSFER_RETRIES + 1, cause)
            _backoff(_RETRY_BACKOFF_SECONDS * (attempt + 1), cancel)
    raise for_client(
        RuntimeError(
            f"{last_error}. The transfer failed {_TRANSFER_RETRIES + 1} times. Check the "
            "network connection and retry; the files that finished are kept."
        ),
        "The download failed after retries. Check the network connection and retry; the files "
        "that finished are kept.",
    ) from last_error


def url_filename(url: str) -> str:
    """The last path segment of *url*."""
    return PurePosixPath(urlparse(url).path).name


_PERMANENT_STATUSES = frozenset(
    {HTTPStatus.UNAUTHORIZED, HTTPStatus.FORBIDDEN, HTTPStatus.NOT_FOUND, HTTPStatus.GONE}
)
_BUSY_STATUSES = (HTTPStatus.REQUEST_TIMEOUT, HTTPStatus.TOO_MANY_REQUESTS)


def download_url(
    url: str,
    dest: Path,
    size: int,
    *,
    on_progress: ProgressCallback | None = None,
    on_retry: RetryCallback | None = None,
    cancel: CancelSignal | None = None,
) -> Path:
    """Download *url* into *dest*, resuming a partial file; return the file path.

    Network and I/O faults retry. A refusal the server will repeat, and the hub's
    offline switch, end the transfer at once.
    *on_progress* receives byte counts and *on_retry* each failed attempt. A set
    *cancel* ends the wait between attempts with ``TaskCancelledError``.

    A network error ends an attempt at once, so a server that goes quiet is
    reported after one read timeout.
    """
    from huggingface_hub.errors import HfHubHTTPError, OfflineModeIsEnabled

    dest.mkdir(parents=True, exist_ok=True)
    target = dest / url_filename(url)

    def fetch() -> Path:
        done = target.stat().st_size if target.exists() else 0
        if done > size:
            target.unlink()
            done = 0
        if done == size:
            return target
        try:
            done = _stream_into(url, target, done, size, on_progress)
        except HfHubHTTPError as exc:
            if exc.response.status_code == HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE:
                target.unlink(missing_ok=True)
            if exc.response.status_code in _PERMANENT_STATUSES:
                raise for_client(
                    RuntimeError(
                        f"The server cannot give the file at {url} (HTTP "
                        f"{exc.response.status_code})."
                    ),
                    f"The server cannot give the file (HTTP {exc.response.status_code}).",
                ) from exc
            raise _TransientDownloadError(f"Transfer failed: {exc}") from None
        except OfflineModeIsEnabled as exc:
            raise for_client(
                OfflineDownloadError(f"Downloads are switched off, so {url} was not fetched."),
                _OFFLINE_FOR_CLIENT,
            ) from exc
        except (httpx2.RequestError, OSError) as exc:
            raise _TransientDownloadError(f"Transfer failed: {exc}") from None
        if done != size:
            raise _TransientDownloadError(
                f"Transfer failed: {url} should be {size} bytes, but {done} arrived."
            )
        return target

    return _retry_transient(fetch, on_retry, cancel)


def _stream_into(
    url: str, target: Path, done: int, size: int, on_progress: ProgressCallback | None
) -> int:
    """Append *url* to *target* from byte *done*; return the bytes on disk.

    Only a busy answer (408, 429) is retried here, after the wait the server asks
    for; every network error ends the call at once.
    """
    from huggingface_hub import constants as hub_constants
    from huggingface_hub.utils import hf_raise_for_status, http_stream_backoff

    headers = {"Range": f"bytes={done}-"} if done else {}
    with (
        http_stream_backoff(
            "GET",
            url,
            headers=headers,
            timeout=hub_constants.HF_HUB_DOWNLOAD_TIMEOUT,
            retry_on_exceptions=(),
            retry_on_status_codes=_BUSY_STATUSES,
        ) as response,
        target.open("ab") as handle,
    ):
        hf_raise_for_status(response)
        if response.status_code == HTTPStatus.OK:
            handle.truncate(0)  # the server sent the whole file, not the range
            done = 0
        for chunk in response.iter_bytes(chunk_size=hub_constants.DOWNLOAD_CHUNK_SIZE):
            handle.write(chunk)
            done += len(chunk)
            if on_progress is not None:
                on_progress(done, size)
    return done


def _download_with_retry(
    entry: CatalogModel,
    config: DownloadConfig,
    cancel: CancelSignal | None = None,
    *,
    on_retry: RetryCallback | None = None,
) -> Path:
    """Run one file's transfer, retrying the faults another attempt can clear.

    *on_retry* hears each failed attempt that another attempt follows. A set
    *cancel* ends the wait between attempts with ``TaskCancelledError``.
    """
    return _retry_transient(lambda: _hf_download_or_translate(entry, config), on_retry, cancel)


def _status_error(hf_repo: str, filename: str, status: int, *, token_set: bool) -> Exception:
    """The error for an HTTP status that HuggingFace gave in place of the file."""
    message = f"HuggingFace did not give {filename!r} of {hf_repo} (HTTP {status})."
    if status == HTTPStatus.UNAUTHORIZED and token_set:
        message += " It did not accept your HuggingFace token."
    elif status == HTTPStatus.UNAUTHORIZED:
        message = (
            message
            + " It asks for a sign-in. "
            + remedy(Step.LOGIN, "Run `lilbee login`, run `/login` in the TUI, or set HF_TOKEN.")
        )
    elif status == HTTPStatus.PROXY_AUTHENTICATION_REQUIRED:
        message += " The proxy asks for a sign-in."
    elif status == HTTPStatus.TOO_MANY_REQUESTS or status >= HTTPStatus.INTERNAL_SERVER_ERROR:
        message += " Try again later."
    return for_client(RuntimeError(message))


def _unreachable_error(entry: CatalogModel, config: DownloadConfig, exc: Exception) -> Exception:
    """The error for a file the hub library could not look up, worded by its cause."""
    from huggingface_hub.errors import FileMetadataError, HfHubHTTPError, OfflineModeIsEnabled

    cause = exc.__cause__
    # The library raises one class for all of these; only the cause tells them apart.
    if isinstance(cause, OfflineModeIsEnabled):
        return for_client(
            OfflineDownloadError(
                f"Downloads are switched off, so {entry.hf_repo} was not fetched."
            ),
            _OFFLINE_FOR_CLIENT,
        )
    if isinstance(cause, HfHubHTTPError):
        return _status_error(
            entry.hf_repo,
            config.filename,
            cause.response.status_code,
            token_set=bool(config.token),
        )
    if isinstance(cause, FileMetadataError):
        answer = (
            f"The answer for {entry.hf_repo} is not what HuggingFace sends. Something between, "
            "for example a proxy or a sign-in page, changes it."
        )
        return for_client(RuntimeError(f"{answer} {cause}"), answer)
    advice = "Check your connection and try again."
    detail = without_period(str(cause)) or type(cause).__name__
    return for_client(
        RuntimeError(f"{network_error_message(entry.hf_repo, detail)}. {advice}"),
        f"lilbee could not connect to HuggingFace for {entry.hf_repo}. {advice}",
    )


def _os_error(entry: CatalogModel, config: DownloadConfig, exc: OSError) -> Exception:
    """The error for an OSError of a transfer: a refused sign-in ends, the rest retries."""
    from huggingface_hub.errors import HfHubHTTPError

    # A refused status is an OSError too, and another attempt cannot sign in.
    if isinstance(exc, HfHubHTTPError) and exc.response.status_code == HTTPStatus.UNAUTHORIZED:
        return _status_error(
            entry.hf_repo, config.filename, HTTPStatus.UNAUTHORIZED, token_set=bool(config.token)
        )
    return _TransientDownloadError(f"I/O error downloading {entry.hf_repo}: {exc}")


def _hf_download_or_translate(entry: CatalogModel, config: DownloadConfig) -> Path:
    """Run the HF download, record a file it transferred, and translate every error."""
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import LocalEntryNotFoundError
    from huggingface_hub.utils import EntryNotFoundError, GatedRepoError, RepositoryNotFoundError
    from huggingface_hub.utils import tqdm as hub_bar

    hub_call_started()
    watch = TransferWatch()
    bar_class = watch.bar_class(config.tqdm_class or hub_bar)
    watched = config.model_copy(update={"tqdm_class": bar_class})
    try:
        path = Path(hf_hub_download(**watched.model_dump(exclude_none=True)))
        if watch.received and config.cache_dir is not None:
            note_transfer(Path(config.cache_dir), path)
        return path
    except TaskCancelledError:
        raise
    except GatedRepoError:
        raise for_client(
            PermissionError(gated_repo_message(entry.hf_repo, token_set=bool(config.token)))
        ) from None
    except RepositoryNotFoundError:
        raise for_client(
            RuntimeError(f"Repository {entry.hf_repo!r} not found on HuggingFace.")
        ) from None
    except LocalEntryNotFoundError as exc:
        raise _unreachable_error(entry, config, exc) from exc
    except EntryNotFoundError:
        raise for_client(
            RuntimeError(_missing_file_message(entry.hf_repo, config.filename))
        ) from None
    except httpx2.TransportError as exc:
        raise _TransientDownloadError(network_error_message(entry.hf_repo, exc)) from None
    except OSError as exc:
        raise _os_error(entry, config, exc) from None
    except Exception as exc:
        _raise_if_disk_exhausted(entry, config, exc)
        raise for_client(
            RuntimeError(f"Failed to download {entry.hf_repo}: {type(exc).__name__}: {exc}"),
            f"Failed to download {entry.hf_repo}.",
        ) from None


class _NeverCancelled:
    """Cancel signal for a caller that has no way to stop the download."""

    def is_set(self) -> bool:
        """Always False; nothing holds a handle that could set this."""
        return False


_NEVER_CANCELLED = _NeverCancelled()


def download_model(
    entry: CatalogModel,
    engine: EngineAdapter | None,
    *,
    on_progress: ProgressCallback | None = None,
    on_complete: CompleteCallback | None = None,
    on_retry: RetryCallback | None = None,
    cancel: CancelSignal | None = None,
) -> Path:
    """Download a GGUF model from HuggingFace to the models dir.
    Uses huggingface_hub for caching and auth; a stalled file starts again
    from the top, and files already finished are kept.
    The optional *on_progress(downloaded, total)* callback receives byte counts.
    The optional *on_retry(attempt, attempts, cause)* callback hears each
    failed attempt while the download runs: a resume the hub makes in place, a
    transfer started again, and a stalled child process started again.
    The optional *on_complete(entry, file_path)* callback runs after every file
    is on disk; modelhub uses it to write a registry manifest. For vision
    models, also downloads the mmproj (CLIP projection) file.

    The transfer always runs in its own child process, because terminating that
    process is the only stop a wedged transfer cannot refuse. A caller that
    passes no *cancel* signal gets one that is never set, so the watchdog that
    ends a quiet child covers every download.

    A split GGUF has every shard fetched before the model is finalized, so the
    registry manifest (and thus "installed") only lands once the full set is on
    disk; an interrupted multi-part pull leaves the model not-installed and
    re-pullable rather than registered-but-unloadable.

    Raises:
        PermissionError: gated repo requiring authentication
        RuntimeError: repo not found or download failure with details
        TaskCancelledError: the cancel signal was set
    """
    models_dir = _models_dir()
    if entry.format is ModelFormat.XDNA:
        return write_ticket(
            models_dir, entry.hf_repo, entry.task, entry.footprint_gb, entry.context_length
        )
    models_dir.mkdir(parents=True, exist_ok=True)
    token = hf_token()
    # circular: download -> download_process via fetch_model_files
    from lilbee.catalog.download_process import download_in_subprocess

    with _pull_lock(models_dir, entry.hf_repo):
        dest = download_in_subprocess(
            entry,
            models_dir,
            token,
            engine,
            on_progress=on_progress,
            on_retry=on_retry,
            cancel=_NEVER_CANCELLED if cancel is None else cancel,
        )
        if on_complete is not None:
            on_complete(entry, dest)
    return dest


@dataclass(frozen=True)
class PlannedFile:
    """One repo file a pull fetches.

    *size* is the byte count the Hub reports, or the size on disk for a file
    the cache layout holds. *blob* is the cache blob the Hub names, None when it
    names none or was not asked. *held* is the copy on disk the pull reuses,
    None while the pull still has to fetch the file.
    """

    name: str
    size: int
    blob: str | None
    held: Path | None


@dataclass(frozen=True)
class PullPlan:
    """Every file a pull of *hf_repo* fetches.

    *files* are the model files, entry file first; the projector of a vision
    GGUF is fetched last. An XDNA pull has no repo files, so its plan is empty.
    """

    hf_repo: str
    files: tuple[PlannedFile, ...] = ()
    projector: PlannedFile | None = None

    @property
    def missing(self) -> list[PlannedFile]:
        """The files of the plan that the disk does not hold yet."""
        every = [*self.files, *([self.projector] if self.projector is not None else [])]
        return [file for file in every if file.held is None]


def plan_pull(
    entry: CatalogModel,
    models_dir: Path,
    engine: EngineAdapter | None,
    token: HfToken,
    *,
    on_probe: ProbeCallback | None = None,
    on_retry: RetryCallback | None = None,
) -> PullPlan:
    """The files a pull of *entry* fetches, and which of them the disk already holds.

    This is the one selection of a pull's files: the download and the TUI check
    before the enqueue both call it, then ``preflight``. A safetensors index is
    fetched here, after its own space check, because only its content says
    which shards the model needs. *on_probe* hears the cache blob of each file
    resolved with the Hub, and *on_retry* each failed transfer of the index.

    Raises:
        PermissionError: the repo is gated and needs authentication.
        ListingOfflineError: the Hub cannot be reached to list the repo.
        ListingFailedError: the Hub did not give the repo listing.
        UnsupportedQuantError: the engine can load no GGUF file of the repo.
        RuntimeError: the repo holds no files of the format, a named file is
            missing, or the index does not fit on the disk.
        ValueError: the index declares a shard the repo lacks.
    """
    if entry.format is ModelFormat.XDNA:
        return PullPlan(entry.hf_repo)  # an engine tag, not a repo: its engine downloads it
    if entry.format is not ModelFormat.GGUF:
        files = _format_files(entry, models_dir, token, on_probe, on_retry)
        return PullPlan(entry.hf_repo, files)
    if engine is None:
        raise for_client(
            RuntimeError(f"A GGUF download needs an engine to pick the file: {entry.hf_repo}")
        )
    filename = resolve_filename(entry, engine, can_load=engine_load_check(engine, token))
    files = _gguf_files(entry.hf_repo, models_dir, filename, on_probe)
    return PullPlan(
        entry.hf_repo, files, _vision_projector(entry, models_dir, files[0].held, on_probe)
    )


def preflight(plan: PullPlan, models_dir: Path) -> str | None:
    """Reclaim the leftover partials of the files *plan* still fetches, then check they fit.

    Returns the shortfall text, or None when the files fit or a size is
    unknown. The reclaim comes first: a leftover partial is unreadable bytes
    that still occupy the volume the check measures. An empty plan touches
    nothing.

    Raises RuntimeError naming the folder when the cache cannot be listed.
    """
    missing = plan.missing
    if not missing:
        return None
    discard_partial_blobs(
        models_dir, plan.hf_repo, [file.blob for file in missing if file.blob is not None]
    )
    sizes = [file.size for file in missing]
    needed = _SIZE_UNKNOWN if _SIZE_UNKNOWN in sizes else sum(sizes)
    return disk_shortfall(models_dir, plan.hf_repo, needed)


def _require_room(plan: PullPlan, models_dir: Path) -> None:
    """Refuse a transfer the disk cannot hold, naming the shortfall.

    huggingface_hub only warns, and the xet path reports a full disk as a
    reconstruction error naming neither the disk nor the file.
    """
    message = preflight(plan, models_dir)
    if message is not None:
        raise for_client(RuntimeError(message))


def fetch_model_files(
    entry: CatalogModel,
    models_dir: Path,
    token: HfToken,
    engine: EngineAdapter | None,
    *,
    on_progress: ProgressCallback | None = None,
    on_probe: ProbeCallback | None = None,
    on_retry: RetryCallback | None = None,
) -> Path:
    """Fetch the files of *entry*'s pull plan, the projector last; return the entry file.

    Takes the models dir and token as arguments so a download child process
    can run it without reading cfg. Writes no registry state. The whole plan,
    projector included, is checked against the free space before the transfer;
    only a safetensors index, which the plan fetches after its own check, moves
    before that. *on_probe* fires once per file resolved with the Hub, which is the
    only sign of life a caller gets before the first bytes, and it names the
    cache blob so the caller can clear that file's leftovers. *on_retry* hears
    each failed transfer that another attempt follows.
    """
    plan = plan_pull(entry, models_dir, engine, token, on_probe=on_probe, on_retry=on_retry)
    _require_room(plan, models_dir)
    if not plan.missing:
        log.info("Model already downloaded: %s", plan.files[0].held)
    dest = _transfer(entry, models_dir, token, plan.files, on_progress, on_retry)[0]
    if plan.projector is not None and plan.projector.held is None:
        _transfer(entry, models_dir, token, (plan.projector,), on_progress, on_retry)
    return dest


def _transfer(
    entry: CatalogModel,
    models_dir: Path,
    token: HfToken,
    files: Sequence[PlannedFile],
    on_progress: ProgressCallback | None,
    on_retry: RetryCallback | None,
    cancel: CancelSignal | None = None,
) -> list[Path]:
    """Fetch the files of *files* the disk lacks, in order; return the path of every file.

    The files share one 0 to 100 percent progress run, which ends at the total.
    *on_retry* hears each failed transfer that another attempt follows, and a
    set *cancel* ends the wait between attempts with ``TaskCancelledError``.
    """
    # Sum the sizes up front so a multi-file pull reports one monotonic 0->100%
    # against the real total, not N separate per-file cycles. Only use the sum
    # when every size is known (0 = unresolved/offline); a partial sum would
    # undercount the total and let progress run past 100%.
    sizes_known = all(file.size != _SIZE_UNKNOWN for file in files)
    grand_total = sum(file.size for file in files) if len(files) > 1 and sizes_known else 0
    tracker = _ProgressTracker(on_progress, grand_total=grand_total) if on_progress else None
    paths: list[Path] = []
    for file in files:
        path = file.held
        if path is None:
            log.info("Downloading %s/%s → %s", entry.hf_repo, file.name, models_dir)
            config = DownloadConfig(
                repo_id=entry.hf_repo,
                filename=file.name,
                token=token,
                cache_dir=str(models_dir),
                tqdm_class=tracker.make_tqdm_class() if tracker else None,
            )
            path = _download_with_retry(entry, config, cancel, on_retry=on_retry)
        paths.append(path)
        if tracker is not None:
            tracker.shard_done(path.stat().st_size)
    if on_progress is not None:
        total = sum(path.stat().st_size for path in paths)
        on_progress(total, total)
    return paths


def cached_file_path(hf_repo: str, name: str, models_dir: Path) -> Path | None:
    """The snapshot path of *name* when the cache holds the whole file under it, else None."""
    from huggingface_hub import try_to_load_from_cache

    found = try_to_load_from_cache(hf_repo, name, cache_dir=str(models_dir))
    return Path(found) if isinstance(found, str) else None


def _resolved(hf_repo: str, name: str, on_probe: ProbeCallback | None) -> RemoteFile:
    """The Hub's answer about *name*, reported to *on_probe* as it arrives."""
    file = fetch_remote_file(hf_repo, name)
    if on_probe is not None:
        on_probe(file.blob)
    return file


def _hub_file(
    hf_repo: str, models_dir: Path, name: str, on_probe: ProbeCallback | None
) -> PlannedFile:
    """*name* as the cache layout holds it, or as the Hub reports it when the cache lacks it."""
    held = cached_file_path(hf_repo, name, models_dir)
    if held is not None:
        return PlannedFile(name, held.stat().st_size, None, held)
    remote = _resolved(hf_repo, name, on_probe)
    return PlannedFile(name, remote.size, remote.blob, None)


def _format_files(
    entry: CatalogModel,
    models_dir: Path,
    token: HfToken,
    on_probe: ProbeCallback | None,
    on_retry: RetryCallback | None,
) -> tuple[PlannedFile, ...]:
    """The selected file set of a non-GGUF *entry*, entry file first."""
    selected = select_files(entry.format, _repo_sibling_files(entry.hf_repo))
    if not selected:
        raise for_client(RuntimeError(f"No {entry.format} model files found in {entry.hf_repo}"))
    if SAFETENSORS_INDEX in selected:
        index = _hub_file(entry.hf_repo, models_dir, SAFETENSORS_INDEX, on_probe)
        # Its own check first: a held index has nothing to fetch, so both steps pass it through.
        _require_room(PullPlan(entry.hf_repo, (index,)), models_dir)
        index_path = _transfer(entry, models_dir, token, (index,), None, on_retry)[0]
        require_declared_shards(index_path.read_text(encoding="utf-8"), selected)
    return tuple(_hub_file(entry.hf_repo, models_dir, name, on_probe) for name in selected)


def _gguf_files(
    hf_repo: str, models_dir: Path, filename: str, on_probe: ProbeCallback | None
) -> tuple[PlannedFile, ...]:
    """Every shard of *filename*; held only when the disk holds every shard at the Hub's size."""
    shards = [
        (shard, _resolved(hf_repo, shard, on_probe)) for shard in split_shard_filenames(filename)
    ]
    held = [_held_shard(hf_repo, models_dir, shard, remote.size) for shard, remote in shards]
    whole = None not in held
    return tuple(
        PlannedFile(shard, remote.size, remote.blob, path if whole else None)
        for (shard, remote), path in zip(shards, held, strict=True)
    )


def _held_shard(hf_repo: str, models_dir: Path, shard: str, size: int) -> Path | None:
    """The on-disk copy of *shard* at *size*, or None.

    Looks in the Hub cache layout first, then at the flat path an older
    install used.
    """
    hit = cached_file_path(hf_repo, shard, models_dir)
    for path in (hit, models_dir / shard):
        if path is not None and path.exists() and _size_matches(path, size):
            return path
    return None


def _projector_on_disk(model_path: Path) -> bool:
    """True when the engine launch finds a projector beside *model_path*."""
    from lilbee.providers.base import ProviderError
    from lilbee.providers.gguf_meta import find_mmproj_for_model

    try:
        find_mmproj_for_model(model_path)
    except ProviderError:
        return False
    return True


def _vision_projector(
    entry: CatalogModel, models_dir: Path, model_path: Path | None, on_probe: ProbeCallback | None
) -> PlannedFile | None:
    """The projector a GGUF pull fetches, or None when one sits beside the held *model_path*.

    The Hub listing alone says whether the repo ships one, so dual-use VL repos
    (Qwen-VL, InternVL, SmolVLM, gemma-3), which classify as chat, get theirs.
    An unreadable listing is no answer: the pull of the model stands and the
    caller re-checks the listing and warns.
    """
    if model_path is not None and _projector_on_disk(model_path):
        return None
    try:
        return _projector_file(entry.hf_repo, models_dir, on_probe)
    except ProjectorListingError as exc:
        log.info("Could not check %s for a projector: %s", entry.hf_repo, exc)
        return None


def _projector_file(
    hf_repo: str, models_dir: Path, on_probe: ProbeCallback | None
) -> PlannedFile | None:
    """The projector the Hub lists for *hf_repo*, or None when it lists none.

    Raises ``ProjectorListingError`` when the repo listing cannot be read.
    """
    name = _resolve_mmproj_filename(hf_repo, DEFAULT_MMPROJ_PATTERN)
    if not name:
        log.info("%s lists no mmproj file", hf_repo)
        return None
    return _hub_file(hf_repo, models_dir, name, on_probe)


def download_mmproj(
    entry: CatalogModel,
    *,
    on_progress: ProgressCallback | None = None,
    cancel: CancelSignal | None = None,
) -> Path | None:
    """Download the mmproj (CLIP projection) file for a vision model.
    Returns the path to the downloaded file, or None if the repo lists none.
    Raises ``ProjectorListingError`` when the repo listing cannot be read.
    A set *cancel* ends the wait between attempts with ``TaskCancelledError``.
    The optional ``on_progress`` callback receives ``(downloaded, total)`` byte
    counts and is wired through the same tqdm hook used by the main download.
    """
    models_dir = _models_dir()
    projector = _projector_file(entry.hf_repo, models_dir, None)
    if projector is None:
        return None
    _require_room(PullPlan(entry.hf_repo, projector=projector), models_dir)
    with _pull_lock(models_dir, entry.hf_repo):
        return _transfer(entry, models_dir, hf_token(), (projector,), on_progress, None, cancel)[0]


class ListingOfflineError(RuntimeError):
    """The Hub cannot be reached: offline mode is on, or the network is down."""


class ListingFailedError(RuntimeError):
    """The Hub answered, or failed in transit, without giving the repo listing."""


class NoModelFileError(RuntimeError):
    """The repo lists no file that a pull can fetch as the model."""


def _model_info(hf_repo: str, timeout: float) -> ModelInfo:
    """The Hub record of *hf_repo*; a gated repo, an unreachable Hub and a failed read are typed."""
    from huggingface_hub import HfApi
    from huggingface_hub.errors import (
        GatedRepoError,
        HfHubHTTPError,
        OfflineModeIsEnabled,
        RepositoryNotFoundError,
    )

    token = hf_token()
    try:
        return HfApi().model_info(hf_repo, timeout=timeout, token=token)
    except GatedRepoError as exc:
        raise for_client(
            PermissionError(gated_repo_message(hf_repo, token_set=bool(token)))
        ) from exc
    except RepositoryNotFoundError as exc:
        if token:
            reason = (
                f"Repository {hf_repo!r} not found on HuggingFace, or your token has no access."
            )
        else:
            reason = (
                f"Repository {hf_repo!r} is missing, private or gated on HuggingFace. "
                "Set HF_TOKEN to get access if it exists."
            )
        raise for_client(ListingFailedError(reason)) from exc
    except HfHubHTTPError as exc:
        raise for_client(ListingFailedError(f"Cannot query files for {hf_repo}: {exc}")) from exc
    except (OfflineModeIsEnabled, httpx2.TransportError) as exc:
        raise for_client(
            ListingOfflineError(
                f"Cannot reach HuggingFace to list the files of {hf_repo}. "
                f"Connect to the network, or turn offline mode off, and pull again. ({exc})"
            )
        ) from exc
    except Exception as exc:
        raise for_client(ListingFailedError(f"Cannot query files for {hf_repo}: {exc}")) from exc


def repo_role(hf_repo: str) -> WorkerRole | None:
    """The role of *hf_repo* as the catalog lists it, or ``None`` when the Hub gives no record."""
    # circular: query -> picks -> download
    from lilbee.catalog.query import pipeline_to_task

    try:
        info = _model_info(hf_repo, DEFAULT_TIMEOUT)
    except (PermissionError, RuntimeError):
        return None
    return runnable.TASK_ROLE[pipeline_to_task(info.pipeline_tag or "")]


def _repo_sibling_files(hf_repo: str, *, timeout: float = DEFAULT_TIMEOUT) -> list[str]:
    """Every filename the HuggingFace Hub lists for *hf_repo*.

    Raises:
        PermissionError: the repo is gated and needs authentication.
        ListingOfflineError: the Hub cannot be reached, or offline mode is on.
        ListingFailedError: the Hub did not give the listing.
    """
    return [s.rfilename for s in _model_info(hf_repo, timeout).siblings or []]


def _repo_tags(hf_repo: str, *, timeout: float = DEFAULT_TIMEOUT) -> list[str]:
    """The Hub tags of *hf_repo*.

    Raises:
        PermissionError: the repo is gated and needs authentication.
        ListingOfflineError: the Hub cannot be reached, or offline mode is on.
        ListingFailedError: the Hub did not give the record.
    """
    return list(_model_info(hf_repo, timeout).tags or [])


def _mmproj_rank(filename: str) -> tuple[bool, str]:
    """Sort key preferring an unquantized projector, ties broken by name."""
    return (quant_label(filename) not in FLOAT_QUANTS, filename)


def pick_projector(names: Iterable[str], pattern: str = DEFAULT_MMPROJ_PATTERN) -> str | None:
    """The projector among the repo files *names* that a pull fetches; None without one."""
    matches = [name for name in names if fnmatch.fnmatch(name, pattern)]
    return min(matches, key=_mmproj_rank) if matches else None


class ProjectorListingError(RuntimeError):
    """The Hub listing that names a repo's projector could not be read."""


def _resolve_mmproj_filename(hf_repo: str, pattern: str) -> str | None:
    """Resolve an mmproj filename pattern via the HF API; None when the repo lists none."""
    if WILDCARD not in pattern:
        return pattern
    try:
        names = _repo_sibling_files(hf_repo, timeout=PROJECTOR_LISTING_TIMEOUT)
    except (PermissionError, RuntimeError) as exc:
        raise for_client(
            ProjectorListingError(
                f"Could not look for the vision projector of {hf_repo}: "
                + str(exc).rstrip(".")
                + ". Run the pull again to fetch it."
            )
        ) from exc
    return pick_projector(names, pattern)


def engine_load_check(engine: EngineAdapter, token: HfToken) -> LoadCheck:
    """*engine*'s verdict on one repo file, in the form ``resolve_filename`` asks it."""

    def _can_load(hf_repo: str, filename: str) -> None:
        engine.assert_loadable(hf_repo, filename, token)

    return _can_load


def _load_refusal(
    repo_id: str, filename: str, can_load: LoadCheck | None
) -> UnsupportedQuantError | None:
    """The engine's refusal of one file, or None when it loads or nothing checks it."""
    if can_load is None:
        return None
    try:
        can_load(repo_id, filename)
    except UnsupportedQuantError as exc:
        return exc
    return None


def _is_full_model(hf_repo: str, filename: str) -> bool:
    """Whether the header of *filename* is that of a model that answers on its own."""
    header = file_header(hf_repo, filename)
    return header.is_model and not is_drafter_file(header, filename)


def resolve_filename(
    entry: CatalogModel, engine: EngineAdapter, *, can_load: LoadCheck | None = None
) -> str:
    """The repo file a pull of *entry* fetches, gated on each candidate's GGUF header.

    Quant labels only order the candidates. A file whose header calls it a
    projector or an adapter is never the model, so a repo that labels its
    projector ``Q8_0`` cannot install it as one. Nor is a drafter, so a repo that
    holds only drafters is refused.

    *can_load* is the engine's verdict on one file, supplied by the layer that
    owns the engine. It runs last because it is the expensive question, and it
    decides between candidates rather than judging the one already chosen: a
    repo publishing the same weights in several packings holds files the engine
    reads and files it cannot, and only one of them is worth downloading.

    Where no architecture is supported the best-ranked weights still come back.
    Refusing here would report a generic error and disable ``--allow-unsupported``,
    so that verdict belongs to the architecture guard.

    Raises:
        PermissionError: the repo is gated and needs authentication.
        UnsupportedQuantError: every candidate carries weights the engine cannot
            decode; the first such refusal is re-raised, naming its file.
        ListingOfflineError: the Hub cannot be reached to list the repo.
        ListingFailedError: the Hub did not give the repo listing.
        NoModelFileError: the repo holds no full model.
    """
    named = entry.gguf_filename
    if WILDCARD not in named and _is_full_model(entry.hf_repo, named):
        return named
    unsupported: str | None = None
    refused: UnsupportedQuantError | None = None
    drafter = False
    siblings = _repo_sibling_files(entry.hf_repo)
    host = runnable.session_host()
    engines = runnable.verdict_engines(host, engine)
    role = repo_role(entry.hf_repo)
    for candidate in rank_gguf_candidates(siblings):
        header = file_header(entry.hf_repo, candidate)
        if not header.is_model:
            continue
        if is_drafter_file(header, candidate):
            drafter = True
            continue
        declared = DeclaredArch(gguf=header.architecture)
        if classify(declared, role, engines, host) is ModelCompat.UNSUPPORTED:
            unsupported = unsupported or candidate
            continue
        refusal = _load_refusal(entry.hf_repo, candidate, can_load)
        if refusal is None:
            return candidate
        refused = refused or refusal
    if unsupported is not None:
        return unsupported
    if refused is not None:
        raise refused
    if drafter:
        raise for_client(NoModelFileError(_drafter_only_message(entry.hf_repo)))
    raise for_client(NoModelFileError(_no_gguf_message(entry.hf_repo, siblings)))


_ADAPTER_BASE_TAG = "base_model:adapter:"
_ADAPTER_CONFIG = "adapter_config.json"
_ADAPTER_WEIGHTS_PREFIX = "adapter_model"


def _holds_weights(siblings: list[str]) -> bool:
    """Whether the listing holds safetensors weight files, complete or not."""
    try:
        return bool(select_files(ModelFormat.SAFETENSORS, siblings))
    except ValueError:
        # An incomplete shard set still means weights; the folder pull names the missing part.
        return True


def _is_adapter_only(siblings: list[str]) -> bool:
    """Whether every root safetensors file of the listing is a LoRA adapter's weights."""
    weights = [n for n in siblings if "/" not in n and n.endswith(".safetensors")]
    return _ADAPTER_CONFIG in siblings and all(
        name.startswith(_ADAPTER_WEIGHTS_PREFIX) for name in weights
    )


def _adapter_message(message: str, tags: list[str]) -> str:
    """The refusal for a LoRA adapter repo, naming each base model the Hub tags give."""
    named = [t.removeprefix(_ADAPTER_BASE_TAG) for t in tags if t.startswith(_ADAPTER_BASE_TAG)]
    target = " or ".join(named) or "the base model it was trained from"
    return f"{message}. It holds a LoRA adapter, not a model. Pull {target} instead."


def _drafter_only_message(hf_repo: str) -> str:
    """The refusal for a repo whose only model files are drafters."""
    return (
        f"{hf_repo} holds only a drafter, a file that speeds up another model and cannot "
        "answer alone. Pick a repository with a full model."
    )


def _no_gguf_message(hf_repo: str, siblings: list[str]) -> str:
    """The refusal for a repo with no GGUF weights, naming the ref that pulls its folder."""
    message = f"No GGUF model weights found in {hf_repo}"
    if not _holds_weights(siblings):
        return message
    try:
        tags = _repo_tags(hf_repo)
    except (RuntimeError, PermissionError):
        # Without the tags an MLX repo reads as plain safetensors, so name nothing.
        tags = None
    if _is_adapter_only(siblings):
        return _adapter_message(message, tags or [])
    if tags is None:
        return message
    fmt = ModelFormat.MLX if ModelFormat.MLX in formats_from_tags(tags) else ModelFormat.SAFETENSORS
    ref = ModelRef(hf_repo, "", fmt).canonical
    return (
        f"{message}. It holds {fmt} weights: "
        + remedy(
            Step.DOWNLOAD_WEIGHTS,
            f"pull them with 'lilbee model pull {ref}' (or POST /api/models/pull)",
            ref=ref,
        )
        + "."
    )


_SIZE_UNKNOWN = 0


def _size_matches(dest: Path, expected: int) -> bool:
    """Whether *dest* holds the *expected* byte count, accepting an unknown one.

    An unknown size is accepted because there is nothing to verify against and
    refusing would block every offline reuse. A size that disagrees is a
    truncated or corrupt file, so the caller fetches it again.
    """
    if expected == _SIZE_UNKNOWN:
        return True
    actual = dest.stat().st_size
    if actual == expected:
        return True
    log.warning(
        "Cached %s is %d bytes but HuggingFace reports %d; re-downloading",
        dest,
        actual,
        expected,
    )
    return False


def _hf_file_metadata(hf_repo: str, filename: str, token: HfToken) -> tuple[int | None, str | None]:
    """Byte size and cache blob huggingface_hub resolves for *filename*."""
    from huggingface_hub import get_hf_file_metadata, hf_hub_url

    metadata = get_hf_file_metadata(hf_hub_url(hf_repo, filename), token=token)
    return metadata.size, metadata.etag


def _missing_file_message(hf_repo: str, filename: str) -> str:
    """User-facing error for a file the Hub reports as nonexistent."""
    return (
        f"File {filename!r} does not exist in {hf_repo} on HuggingFace. "
        "Check the filename on the repo page."
    )


def fetch_remote_file(hf_repo: str, filename: str) -> RemoteFile:
    """Return the size and cache blob huggingface_hub reports for *filename*.

    Resolves via hf_hub's own file metadata (correct revision, redirects, and
    LFS/Xet handled uniformly) instead of scraping the repo tree. Reports an
    unknown size when offline or unresolvable, in which case the caller keeps
    the cached file. A file the Hub reports as nonexistent raises instead: that
    answer is definitive, and treating it as unknown let a pull of a mistyped
    filename accept a stale local file and report success without downloading
    anything. A gated repo raises ``PermissionError`` with the login text for
    the same reason: the transfer would be refused.
    """
    from huggingface_hub.errors import GatedRepoError, RemoteEntryNotFoundError

    token = hf_token()
    try:
        size, blob = _hf_file_metadata(hf_repo, filename, token)
    except RemoteEntryNotFoundError:
        raise for_client(RuntimeError(_missing_file_message(hf_repo, filename))) from None
    except GatedRepoError:
        raise for_client(
            PermissionError(gated_repo_message(hf_repo, token_set=bool(token)))
        ) from None
    except HUB_READ_ERRORS:
        return RemoteFile(size=_SIZE_UNKNOWN, blob=None)
    return RemoteFile(size=size or _SIZE_UNKNOWN, blob=blob)

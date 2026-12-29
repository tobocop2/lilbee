"""HuggingFace API client with TTL cache."""

from __future__ import annotations

import fnmatch
import functools
import logging
import os
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from http import HTTPStatus
from typing import TYPE_CHECKING, Any, Literal, Protocol
from urllib.parse import urlsplit

import httpx
import httpx2
import msgspec
from cachetools import TTLCache
from huggingface_hub import HfApi, constants, hf_hub_url
from huggingface_hub.errors import (
    EntryNotFoundError,
    GatedRepoError,
    HfHubHTTPError,
    OfflineModeIsEnabled,
)
from huggingface_hub.repocard import REGEX_YAML_BLOCK
from huggingface_hub.utils import build_hf_headers, get_session, hf_raise_for_status

from lilbee._hub_load import HubSettingError, hub_load
from lilbee.catalog.compat import file_header
from lilbee.catalog.content import is_helper_model, is_safety_stripped
from lilbee.catalog.formats import formats_from_tags, hf_listing_params, select_files
from lilbee.catalog.header_probe import ExpertLayout, hub_address_problem, is_web_address
from lilbee.catalog.models import (
    CatalogModel,
    HfGgufMeta,
    HfPage,
    ListsModels,
    estimate_min_ram_gb,
    estimate_size_gb,
)
from lilbee.catalog.refs import (
    DEFAULT_MMPROJ_PATTERN,
    GGUF_GLOB,
    largest_gguf,
    rank_gguf_candidates,
)
from lilbee.catalog.types import (
    DescriptionState,
    HubReadError,
    ModelFormat,
    ReadFailure,
    read_failure_text,
)
from lilbee.core.client_text import split_text
from lilbee.providers.base import is_header_safe
from lilbee.runtime.cancellation import STOP_POLL_S
from lilbee.runtime.daemon_call import DaemonCall

if TYPE_CHECKING:
    from huggingface_hub.hf_api import ModelInfo

    from lilbee.core.config import Config

log = logging.getLogger(__name__)

_HF_TOKEN_ENV = ("LILBEE_HF_TOKEN", "HF_TOKEN")

# Substrings dropped from huggingface_hub's request / file-download loggers.
# These advisories aren't actionable in a local TUI: HF prints an
# unauthenticated-requests notice on every public pull, and the file_download
# logger re-warns on every retry the library schedules. The catalog surfaces
# the final download failure with a clear message, so per-attempt warnings
# are noise.
_HUB_RESUME_TEXT = "Trying to resume download"
# Seconds an expert layout read from a GGUF header stays cached, unreadable answers too.
_LAYOUT_TTL_S = 600
_LAYOUT_CACHE_SIZE = 512

_HF_SUPPRESS_SUBSTRINGS = (
    "unauthenticated requests to the HF Hub",
    "Error while downloading from",
    _HUB_RESUME_TEXT,
)

_HF_FILTERED_LOGGER_NAMES = (
    "huggingface_hub.utils._http",
    "huggingface_hub.file_download",
)


_NO_CAUSE = "the connection broke"
"""The cause of a resume record whose error text is empty."""


class HubResumeSink(Protocol):
    """Hears the hub's in-place resumes while ``hub_resumes_to`` holds it open."""

    def call_started(self) -> None:
        """A new hub download call starts, so the hub's own resume count restarts."""

    def resumed(self, cause: str) -> None:
        """The hub resumes a stalled transfer in place after the network error *cause*."""


_hub_resume_sink: ContextVar[HubResumeSink | None] = ContextVar("hub_resume_sink", default=None)


class _HfSubstringFilter(logging.Filter):
    """Drop huggingface_hub log records whose message contains a suppressed substring.

    A resume record first goes to the sink that ``hub_resumes_to`` opened, if any.
    """

    def __init__(self, needles: tuple[str, ...]) -> None:
        super().__init__()
        self._needles = needles

    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        sink = _hub_resume_sink.get()
        if sink is not None and _HUB_RESUME_TEXT in message:
            sink.resumed(_resume_cause(message))
        return not any(n in message for n in self._needles)


def _resume_cause(message: str) -> str:
    """The network error in the hub's resume record, without the URL before it.

    The record reads ``Error while downloading from <url>: <cause>``, then the
    resume line. An empty cause becomes ``_NO_CAUSE``, so the URL never shows.
    """
    first_line = message.split("\n", 1)[0]
    return first_line.partition(": ")[2].strip() or _NO_CAUSE


@contextmanager
def hub_resumes_to(sink: HubResumeSink) -> Iterator[None]:
    """Give *sink* the cause of each in-place resume the hub logs while the block runs.

    huggingface_hub resumes a stalled file transfer itself and says so only in
    its log, which this module drops. The record stays dropped.
    """
    token = _hub_resume_sink.set(sink)
    try:
        yield
    finally:
        _hub_resume_sink.reset(token)


def hub_call_started() -> None:
    """Tell the sink that ``hub_resumes_to`` opened, if any, that a hub download call starts."""
    sink = _hub_resume_sink.get()
    if sink is not None:
        sink.call_started()


def install_hf_log_filter() -> None:
    """Attach the substring filter to huggingface_hub's chatty loggers.

    Called automatically when this module is imported (see the module-top
    invocation below) so the filter is in place before any catalog HTTP
    call can emit a warning. Exposed as a function so tests can re-apply.
    """
    hf_filter = _HfSubstringFilter(_HF_SUPPRESS_SUBSTRINGS)
    for name in _HF_FILTERED_LOGGER_NAMES:
        logging.getLogger(name).addFilter(hf_filter)


# Install the filter at module import. All HF HTTP traffic in lilbee
# routes through this module, so installing here always beats the first
# huggingface_hub warning to the punch.
install_hf_log_filter()

DEFAULT_TIMEOUT = 30.0

# Fields requested from the HF listing API via ``?expand=``. Without this
# expand, the default response omits siblings, cardData, and gguf.
_HF_EXPAND_FIELDS: list[Any] = [
    "gguf",
    "siblings",
    "downloads",
    "pipeline_tag",
    "cardData",
    "tags",
    "safetensors",
    "config",
]

_CONFIG_FILE = "config.json"
_CARD_FILE = "README.md"
# A description is cut here, so that a huge file cannot stall a screen.
CARD_BYTE_LIMIT = 100_000
# Seconds for one network step of a description read, and for the whole read.
_CARD_STEP_TIMEOUT_S = 10.0
_CARD_DEADLINE_S = 20.0
_WEIGHT_FORMATS = frozenset({ModelFormat.SAFETENSORS, ModelFormat.MLX})
"""The formats whose size a listing row reads from the safetensors tensor counts."""
_BYTES_PER_GIB = 1024**3

# Query parameter carrying the listing position in the ``Link rel=next`` URL.
_HF_CURSOR_PARAM = "cursor"


# A resolved token: the token text, None when the library may look for one, or False
# when a refused token must make the library send none (it re-reads HF_TOKEN on None).
HfToken = str | Literal[False] | None


def hf_token() -> HfToken:
    """Resolve the HuggingFace token in priority order: env > cfg > hub cache.

    HF_HUB_DISABLE_IMPLICIT_TOKEN leaves out the hub cache. A token that cannot travel
    in a header resolves to False, which the library reads as anonymous. None means no
    token was found.
    """
    # circular: a module-level cfg import makes Config()'s model-ref validator
    # circular (config -> model_ref -> catalog -> here -> config).
    from lilbee.core.config import cfg

    token: str | None
    env_name = next((n for n in _HF_TOKEN_ENV if os.environ.get(n)), None)
    if env_name is not None:
        token, source = os.environ[env_name], f"the {env_name} environment variable"
    elif cfg.hf_token:
        token, source = cfg.hf_token, "the hf_token setting"
    elif constants.HF_HUB_DISABLE_IMPLICIT_TOKEN:
        return None
    else:
        try:
            from huggingface_hub import get_token

            token = get_token()
        except Exception:
            return None
        source = "the Hugging Face token file"
    if token is not None and not is_hf_token_sendable(token):
        _warn_unsendable_token(source)
        return False
    return token


def is_hf_token_sendable(token: str) -> bool:
    """True when *token* can travel in a header and holds no space."""
    return is_header_safe(token) and " " not in token


@functools.cache
def _warn_unsendable_token(source: str) -> None:
    """Tell the user once per source that the token is not sent."""
    log.warning(
        "The token from %s holds a character that cannot be sent, "
        "so requests run without a token. Set it again.",
        source,
    )


def hf_headers() -> dict[str, str]:
    """Build HTTP headers for HuggingFace API requests."""
    token = hf_token()
    if token:
        return {"Authorization": f"Bearer {token}"}
    return {}


def hub_page_url(repo: str) -> str:
    """The web page of *repo* on the configured Hub; empty when that is no web address."""
    endpoint = urlsplit(constants.ENDPOINT)
    if endpoint.scheme not in ("http", "https"):
        return ""
    host = endpoint.netloc.rpartition("@")[2]  # a user or password is never shown
    return f"{endpoint.scheme}://{host}{endpoint.path.rstrip('/')}/{repo}"


def hf_models_url() -> str:
    """The model listing address of the configured Hub."""
    return f"{constants.ENDPOINT}/api/models"


def _next_cursor(resp: httpx.Response) -> str | None:
    """The cursor of the page after *resp*; None on the last page or an unusable next link."""
    link = resp.links.get("next")
    if link is None:
        return None
    try:
        cursor: str | None = httpx.URL(link["url"]).params.get(_HF_CURSOR_PARAM)
    except httpx.InvalidURL:
        log.debug("Ignoring an unparseable HuggingFace next link: %s", link["url"])
        return None
    return cursor or None


def _decode_rows(body: bytes) -> list[dict[str, Any]]:
    """Decode a listing body; one multi-megabyte page holds the GIL for under 30 ms, not 100 ms."""
    rows: list[dict[str, Any]] = msgspec.json.decode(body)
    return rows


def _safetensors_counts(raw: dict[str, Any]) -> dict[str, int]:
    """The tensor counts of a listing entry; an entry with a partial safetensors record raises."""
    info = raw.get("safetensors")
    if not info:
        return {}
    missing = [key for key in ("parameters", "total") if key not in info]
    if missing:
        raise KeyError(f"The safetensors record of {raw['id']} lacks {', '.join(missing)}")
    counts: dict[str, int] = info["parameters"]
    return counts


def config_identifiers(config: object) -> tuple[str, tuple[str, ...]]:
    """``model_type`` and ``architectures`` of a ``config.json`` object; empty when absent."""
    # isinstance: config.json is publisher input, so every value can have any type
    if not isinstance(config, dict):
        return "", ()
    model_type = config.get("model_type")
    classes = config.get("architectures")
    return (
        model_type if isinstance(model_type, str) else "",
        tuple(c for c in classes if isinstance(c, str)) if isinstance(classes, list) else (),
    )


def _hf_search_value(search: str, fmt: ModelFormat = ModelFormat.GGUF) -> str:
    """Build the HF ``search=`` value: the format's search word plus the user's tokens."""
    return hf_listing_params(fmt, search)["search"]


@functools.lru_cache(maxsize=64)
def repo_has_mmproj(hf_repo: str) -> bool:
    """True when *hf_repo* ships a multimodal projector (``mmproj*.gguf`` sibling).

    A projector sibling marks the repo's model as a vision loader regardless of
    its text architecture or name; mainstream VL repos (Qwen-VL, InternVL,
    gemma-3) match no vision name pattern. A good answer is kept for the process.
    A failed Hub read raises, so the cache keeps nothing for it and the caller
    decides what an unreadable repo means.
    """
    from huggingface_hub import HfApi

    siblings = HfApi(token=hf_token()).model_info(hf_repo, timeout=DEFAULT_TIMEOUT).siblings or []
    return any(fnmatch.fnmatch(s.rfilename, DEFAULT_MMPROJ_PATTERN) for s in siblings)


HUB_READ_ERRORS = (
    httpx2.HTTPError,
    OSError,
    ValueError,
    KeyError,
)


def read_parameter_count(repo: str, *, token: HfToken = None) -> dict[str, int]:
    """The per-dtype tensor count of a Hub repo, from one request for its safetensors figures.

    Returns an empty dict when the repo has no figures or the Hub cannot be read, so the
    caller reaches the unknown-size reserve instead of an error.
    """
    token = hf_token() if token is None else token
    try:
        info = HfApi().model_info(
            repo, expand=["safetensors"], token=token, timeout=DEFAULT_TIMEOUT
        )
    except HUB_READ_ERRORS as exc:
        log.debug("No safetensors figures for %s: %s", repo, exc)
        return {}
    counts = info.safetensors.parameters if info.safetensors else None
    if not isinstance(counts, dict):
        return {}
    return {str(dtype): count for dtype, count in counts.items()}


def read_model_config(repo: str, *, token: HfToken = None) -> dict[str, Any] | None:
    """The ``config.json`` of a Hub repo, or None when it is missing, unreadable or no mapping."""
    token = hf_token() if token is None else token
    try:
        resp = get_session().get(
            hf_hub_url(repo, _CONFIG_FILE),
            headers=build_hf_headers(token=token),
            follow_redirects=True,
            timeout=DEFAULT_TIMEOUT,
        )
        hf_raise_for_status(resp)
        config = resp.json()
    except HUB_READ_ERRORS as exc:
        log.debug("No config.json for %s: %s", repo, exc)
        return None
    return config if isinstance(config, dict) else None


@dataclass(frozen=True)
class CardRead:
    """The description file of a Hub repo: what the read gave, and the text without its header."""

    state: DescriptionState
    text: str = ""
    truncated: bool = False


def _never() -> bool:
    return False


def read_model_card(repo: str, *, cancelled: Callable[[], bool] = _never) -> CardRead:
    """The description of *repo*, at most ``CARD_BYTE_LIMIT`` bytes, read into memory only.

    Writes no file, so a description never makes a model look downloaded. A read that
    *cancelled* ends, or that takes too long, reads as ``TOO_SLOW``.
    """
    deadline = time.monotonic() + _CARD_DEADLINE_S
    # The wait for the response headers has no bound of its own, so the read runs aside.
    call = DaemonCall(functools.partial(_fetch_card, repo, deadline, cancelled), name="model-card")
    while not call.wait(STOP_POLL_S):
        if cancelled() or time.monotonic() > deadline:
            return CardRead(DescriptionState.TOO_SLOW)
    return call.result()


def _fetch_card(repo: str, deadline: float, cancelled: Callable[[], bool]) -> CardRead:
    """The read behind :func:`read_model_card`."""
    body = bytearray()
    try:
        with get_session().stream(
            "GET",
            hf_hub_url(repo, _CARD_FILE),
            # Uncompressed, so each piece that arrives is one that the deadline sees.
            headers={**build_hf_headers(token=hf_token()), "Accept-Encoding": "identity"},
            follow_redirects=True,
            timeout=_CARD_STEP_TIMEOUT_S,
        ) as response:
            hf_raise_for_status(response)
            if response.headers.get("Content-Encoding", "identity") != "identity":
                return CardRead(DescriptionState.OFFLINE)
            for chunk in response.iter_bytes():
                body.extend(chunk)
                if len(body) > CARD_BYTE_LIMIT:
                    break
                if cancelled() or time.monotonic() > deadline:
                    return CardRead(DescriptionState.TOO_SLOW)
    except (httpx2.HTTPError, OSError, ValueError, EntryNotFoundError) as exc:
        # The type only: the text of an error can hold an address with a password.
        log.debug("No description for %s: %s", repo, type(exc).__name__)
        return CardRead(_card_failure(exc))
    truncated = len(body) > CARD_BYTE_LIMIT
    text = bytes(body[:CARD_BYTE_LIMIT]).decode("utf-8-sig", errors="replace")
    header = REGEX_YAML_BLOCK.match(text)
    text = (text[header.end() :] if header else text).strip()
    if not text:
        return CardRead(DescriptionState.NONE)
    return CardRead(DescriptionState.AVAILABLE, text, truncated)


def _card_failure(exc: Exception) -> DescriptionState:
    """The state a failed description read leaves."""
    if isinstance(exc, GatedRepoError):  # ahead of the status: a gated repo can answer 404
        return DescriptionState.ACCOUNT_NEEDED
    if isinstance(exc, EntryNotFoundError):
        return DescriptionState.NONE
    if isinstance(exc, httpx2.TimeoutException):
        return DescriptionState.TOO_SLOW
    if isinstance(exc, OfflineModeIsEnabled) or not isinstance(exc, HfHubHTTPError):
        return DescriptionState.OFFLINE
    status = exc.response.status_code
    if status in (HTTPStatus.UNAUTHORIZED, HTTPStatus.FORBIDDEN):
        return DescriptionState.ACCOUNT_NEEDED
    return DescriptionState.NONE if status == HTTPStatus.NOT_FOUND else DescriptionState.OFFLINE


def _listing_entry(info: ModelInfo) -> dict[str, Any]:
    """A ``model_info`` answer in the shape of a listing entry."""
    weights = info.safetensors
    return {
        "id": info.id,
        "siblings": [{"rfilename": s.rfilename} for s in info.siblings or []],
        "downloads": info.downloads,
        "pipeline_tag": info.pipeline_tag,
        "cardData": info.card_data.to_dict() if info.card_data else None,
        "tags": info.tags,
        "gguf": info.gguf,
        "config": info.config,
        "safetensors": (
            {"parameters": weights.parameters, "total": weights.total} if weights else None
        ),
    }


def _weights_gb(counts: dict[str, int]) -> float:
    """The weight size in GiB, to 0.1, of the listing's tensor counts; 0.0 when unknown."""
    # circular: model_memory imports lilbee.catalog.types, whose package imports this module.
    from lilbee.providers.fleet.model_memory import weights_from_header

    weights = weights_from_header(counts)
    return round(weights / _BYTES_PER_GIB, 1) if weights is not None else 0.0


_REFUSED_STATUSES = frozenset(
    {HTTPStatus.UNAUTHORIZED, HTTPStatus.FORBIDDEN, HTTPStatus.TOO_MANY_REQUESTS}
)


def _status_failure(status: int) -> ReadFailure:
    """Why a read that HuggingFace answered with the error *status* failed."""
    return ReadFailure.REFUSED if status in _REFUSED_STATUSES else ReadFailure.UNREACHABLE


def _resolve_sibling_gguf(filenames: Iterable[str]) -> str:
    """Best-guess GGUF filename among a repo's file names, or ``GGUF_GLOB``.

    Ranks by quant label alone: a listing covers up to a full page of repos and
    cannot afford a header probe per row. A pull re-checks the choice against the
    file's header, so a row may name a file the pull then rejects in favour of a
    better one.
    """
    ranked = rank_gguf_candidates(filenames)
    return next(iter(ranked), GGUF_GLOB)


def _resolve_sibling_file(fmt: ModelFormat, filenames: list[str]) -> str:
    """The entry file a row of *fmt* names, or an empty string when the repo has none."""
    if fmt == ModelFormat.GGUF:
        return _resolve_sibling_gguf(filenames)
    try:
        selected = select_files(fmt, filenames)
    except ValueError:  # an unusable file set: the row has no entry file to name
        return ""
    return selected[0] if selected else ""


class HfClient:
    """HuggingFace catalog API client with a per-instance TTL cache.

    Holds the per-process cache of catalog pages keyed by query
    parameters. The cache TTL and capacity are class-level so tests can
    override them via subclassing if needed; the cache state itself is
    per-instance so ``reset_services()`` discards a stale instance
    along with its cache.
    """

    CACHE_TTL: float = 300.0
    CACHE_MAX_ENTRIES: int = 50
    # Rate-limit the "Failed to fetch models" warning so an offline user
    # doesn't see one line per UI tick. First failure surfaces immediately;
    # repeats within the window stay at DEBUG.
    FETCH_FAILURE_WARN_INTERVAL_S: float = 300.0

    def __init__(
        self,
        config: Config,
    ) -> None:
        self._config = config
        self._cache: dict[str, tuple[float, HfPage]] = {}
        self._cache_lock = threading.Lock()
        self._arch_cache: dict[str, str] = {}
        self._layout_cache: TTLCache[tuple[str, str], ExpertLayout] = TTLCache(
            maxsize=_LAYOUT_CACHE_SIZE, ttl=_LAYOUT_TTL_S
        )
        self._engine_cache: dict[str, tuple[float, list[CatalogModel]]] = {}
        self._repo_cache: dict[tuple[str, ModelFormat], tuple[float, CatalogModel | None]] = {}
        self._card_cache: TTLCache[str, CardRead] = TTLCache(
            maxsize=self.CACHE_MAX_ENTRIES, ttl=self.CACHE_TTL
        )
        # A source that never warned reads as -inf, not 0.0: on a freshly booted machine
        # ``time.monotonic()`` can be smaller than the window, which would push the first
        # failure to DEBUG.
        self._last_fetch_failure_warn: dict[str, float] = {}

    def get_cached_arch(self, ref: str) -> str | None:
        """Return the cached `general.architecture` for *ref*, or None if not cached."""
        return self._arch_cache.get(ref)

    def cache_arch(self, ref: str, architecture: str) -> None:
        """Record *architecture* for *ref* in the per-instance cache."""
        self._arch_cache[ref] = architecture

    def get_cached_layout(self, repo: str, filename: str) -> ExpertLayout | None:
        """The cached expert layout of *filename* in *repo*, or None if not cached."""
        with self._cache_lock:
            return self._layout_cache.get((repo, filename))

    def cache_layout(self, repo: str, filename: str, layout: ExpertLayout) -> None:
        """Record the expert *layout* of *filename* in *repo* for ten minutes."""
        with self._cache_lock:
            self._layout_cache[(repo, filename)] = layout

    def fetch_models(
        self,
        pipeline_tag: str = "text-generation",
        sort: str = "downloads",
        limit: int = 50,
        library: str | None = None,
        search: str = "",
        cursor: str | None = None,
        fmt: ModelFormat = ModelFormat.GGUF,
    ) -> HfPage:
        """Fetch one page of *fmt* models from the HuggingFace API with TTL cache.

        *cursor* names the page to fetch (None is the first). The returned page
        carries the next page's cursor from the ``Link: <...>; rel="next"``
        response header (RFC 5988), the pagination the HuggingFace API documents.
        A failed read (HTTP error, network error, bad JSON) gives an empty page that names
        the failure. It is not cached, so the next browse reads again.
        """
        search_value = _hf_search_value(search, fmt)
        cache_key = f"{pipeline_tag}:{sort}:{limit}:{cursor}:{library}:{search_value}:{fmt}"
        now = time.monotonic()
        with self._cache_lock:
            expired = [k for k, (ts, _) in self._cache.items() if now - ts >= self.CACHE_TTL]
            for k in expired:
                del self._cache[k]

            cached = self._cache.get(cache_key)
            if cached and now - cached[0] < self.CACHE_TTL:
                return cached[1]

        params = httpx.QueryParams(
            pipeline_tag=pipeline_tag,
            filter=fmt.value,
            search=search_value,
            sort=sort,
            limit=limit,
            expand=_HF_EXPAND_FIELDS,
        )
        if library:
            params = params.add("library", library)
        if cursor:
            params = params.add(_HF_CURSOR_PARAM, cursor)
        read = self._read_listing(params)
        # A failed read is a reason, not a response to parse.
        if isinstance(read, ReadFailure):
            return HfPage(models=[], next_cursor=None, failure=read)
        page = self._parse_page(*read, fmt)
        with self._cache_lock:
            self._cache[cache_key] = (now, page)
            if len(self._cache) > self.CACHE_MAX_ENTRIES:
                oldest_key = min(self._cache, key=lambda k: self._cache[k][0])
                del self._cache[oldest_key]
        return page

    def _read_listing(
        self, params: httpx.QueryParams
    ) -> tuple[httpx.Response, list[dict[str, Any]]] | ReadFailure:
        """The listing response and its decoded rows, or why the read failed."""
        url = hf_models_url()
        if not is_web_address(url):
            log.warning("Cannot list models: %s", hub_address_problem())
            return ReadFailure.BAD_SETTING if hub_load.refusal else ReadFailure.UNREACHABLE
        try:
            resp = httpx.get(
                url,
                params=params,
                timeout=DEFAULT_TIMEOUT,
                headers=hf_headers(),
                follow_redirects=True,
            )
            if resp.status_code >= HTTPStatus.BAD_REQUEST:
                log.warning("HuggingFace API returned HTTP %d", resp.status_code)
                return _status_failure(resp.status_code)
            return resp, _decode_rows(resp.content)
        except (httpx.HTTPError, ValueError) as exc:
            self._log_fetch_failure(exc)
            return ReadFailure.UNREACHABLE

    def _parse_page(
        self, resp: httpx.Response, data: list[dict[str, Any]], fmt: ModelFormat
    ) -> HfPage:
        """The page that the decoded rows of a successful listing response hold."""
        models: list[CatalogModel] = []
        for raw in data:
            model = self._catalog_row(raw, fmt)
            if model is not None:
                models.append(model)
        return HfPage(models=models, next_cursor=_next_cursor(resp))

    def model_card(self, repo: str, *, cancelled: Callable[[], bool] = _never) -> CardRead:
        """:func:`read_model_card`; a card that was read is cached for ``CACHE_TTL``."""
        with self._cache_lock:
            cached = self._card_cache.get(repo)
        if cached is not None:
            return cached
        card = read_model_card(repo, cancelled=cancelled)
        if card.state is DescriptionState.AVAILABLE:
            with self._cache_lock:
                self._card_cache[repo] = card
        return card

    def fetch_model(self, repo: str, fmt: ModelFormat) -> CatalogModel | None:
        """The listing row of one repo, or None when the read fails or it ships no *fmt* file.

        Cached for ``CACHE_TTL``, a failed read included.
        """
        key = (repo, fmt)
        now = time.monotonic()
        with self._cache_lock:
            cached = self._repo_cache.get(key)
            if cached and now - cached[0] < self.CACHE_TTL:
                return cached[1]
        row = self._read_model(repo, fmt)
        with self._cache_lock:
            self._repo_cache[key] = (now, row)
        return row

    def _read_model(self, repo: str, fmt: ModelFormat) -> CatalogModel | None:
        # model_info follows the Hub's redirect from another spelling or an old name.
        try:
            info = HfApi(token=hf_token()).model_info(
                repo, expand=_HF_EXPAND_FIELDS, timeout=DEFAULT_TIMEOUT
            )
            return self._catalog_row(_listing_entry(info), fmt)
        except HUB_READ_ERRORS as exc:
            self._log_fetch_failure(exc)
            return None

    def weights_arch(self, repo: str) -> str:
        """The architecture that the header of the largest weights file of *repo* states.

        Reads one header. Raises ``HubReadError`` with the reason when none can be read.
        """
        try:
            info = HfApi(token=hf_token()).model_info(
                repo, files_metadata=True, timeout=DEFAULT_TIMEOUT
            )
        except HUB_READ_ERRORS as exc:
            self._log_fetch_failure(exc)
            failure = ReadFailure.UNREACHABLE
            # isinstance: only an answered request carries a status
            if isinstance(exc, HfHubHTTPError):
                failure = _status_failure(exc.response.status_code)
            # isinstance: a refused setting stops the request before it leaves
            elif isinstance(exc, HubSettingError):
                failure = ReadFailure.BAD_SETTING
            raise HubReadError(read_failure_text(failure)) from exc
        name = largest_gguf(
            (s.rfilename, s.size or 0)
            for s in info.siblings or []
            if not fnmatch.fnmatch(s.rfilename, DEFAULT_MMPROJ_PATTERN)
        )
        architecture = file_header(repo, name).architecture if name else ""
        if not architecture:
            unread = "The header of its model file could not be read."
            raise HubReadError(split_text(unread, f"{unread} Try again, or pick another model."))
        return architecture

    def fetch_engine_models(self, engine: ListsModels) -> list[CatalogModel]:
        """The rows of the model list that *engine* publishes, cached for ``CACHE_TTL``.

        A failed read (HTTP error, network error, bad JSON, wrong shape) gives no rows, and
        the empty answer is cached too, so a browse in the same window makes no request.
        """
        key = engine.models_url
        now = time.monotonic()
        with self._cache_lock:
            cached = self._engine_cache.get(key)
            if cached and now - cached[0] < self.CACHE_TTL:
                return cached[1]
        try:
            resp = httpx.get(key, timeout=DEFAULT_TIMEOUT)
            if resp.status_code >= HTTPStatus.BAD_REQUEST:
                raise ValueError(f"HTTP {resp.status_code}")
            rows = engine.parse_models(resp.json())
        except (httpx.HTTPError, ValueError) as exc:
            self._log_fetch_failure(exc, source=f"the {engine.name} model list")
            rows = []
        with self._cache_lock:
            self._engine_cache[key] = (now, rows)
        return rows

    def _catalog_row(self, raw: dict[str, Any], fmt: ModelFormat) -> CatalogModel | None:
        """One catalog row for a Hub repo, or None when it has no id or no file of *fmt*."""
        # Local import to avoid a cycle: query imports hf_client (this
        # module), and hf_client uses pipeline_to_task from query.
        from lilbee.catalog.query import pipeline_to_task

        if not raw.get("id"):
            return None
        tensor_counts = _safetensors_counts(raw)
        names = [s["rfilename"] for s in raw.get("siblings") or []]
        filename = _resolve_sibling_file(fmt, names)
        if not filename:
            return None
        card = raw.get("cardData")
        card_desc = card.get("description", "") if isinstance(card, dict) else ""
        gguf_meta = HfGgufMeta(**(raw.get("gguf") or {}))
        size_gb = (
            _weights_gb(tensor_counts)
            if fmt in _WEIGHT_FORMATS
            else estimate_size_gb(gguf_meta.total, filename)
        )
        self.cache_arch(raw["id"], gguf_meta.architecture)
        model_type, classes = config_identifiers(raw.get("config"))
        tags = raw.get("tags") or []
        return CatalogModel(
            hf_repo=raw["id"],
            gguf_filename=filename,
            size_gb=size_gb,
            min_ram_gb=estimate_min_ram_gb(size_gb),
            description=card_desc[:120] if card_desc else "",
            featured=False,
            downloads=raw.get("downloads") or 0,
            trending_score=raw.get("trendingScore") or 0,
            task=pipeline_to_task(raw.get("pipeline_tag") or ""),
            architecture=gguf_meta.architecture,
            params=gguf_meta.total,
            safety_stripped=is_safety_stripped(tags),
            helper=is_helper_model(
                raw["id"],
                arch=gguf_meta.architecture,
                model_type=model_type,
                classes=classes,
            ),
            format=fmt,
            formats=formats_from_tags(tags) | {fmt},
            model_type=model_type,
            classes=classes,
        )

    def _log_fetch_failure(self, exc: Exception, source: str = "HuggingFace") -> None:
        """Log a fetch failure from *source*, rate-limited so offline use doesn't spam.

        First failure of each ``FETCH_FAILURE_WARN_INTERVAL_S`` window logs
        at WARNING; repeats within the window log at DEBUG. The interval
        starts from the last WARNING so a flapping network produces one
        line every five minutes, not one per UI tick. Each source has its
        own window, so one source's warning never hides another's.
        """
        now = time.monotonic()
        last = self._last_fetch_failure_warn.get(source, float("-inf"))
        if now - last >= self.FETCH_FAILURE_WARN_INTERVAL_S:
            log.warning("Failed to fetch models from %s: %s", source, exc)
            self._last_fetch_failure_warn[source] = now
        else:
            log.debug("Suppressed repeat fetch failure from %s: %s", source, exc)

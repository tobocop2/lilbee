"""Whether the bundled engine can decode a remote GGUF, answered by gguf-parser."""

from __future__ import annotations

import logging
import os
import re
import subprocess

from huggingface_hub import get_hf_file_metadata, hf_hub_url
from huggingface_hub.utils import build_hf_headers

from lilbee.catalog.compat import UnsupportedQuantError
from lilbee.catalog.header_standin import CutShortHeaderError, fetch_header
from lilbee.catalog.hf_client import HUB_READ_ERRORS, HfToken
from lilbee.catalog.refs import split_shard_filenames
from lilbee.providers.base import ProviderError
from lilbee.providers.fleet.binary import resolve_gguf_parser
from lilbee.providers.fleet.proc import run_bounded
from lilbee.providers.fleet.redact import redact_output

log = logging.getLogger(__name__)

_FLAG_HF_REPO = "--hf-repo"
_FLAG_HF_FILE = "--hf-file"
# The parser reads the HuggingFace token from this variable. An argument would put the
# token in the process list.
_AUTH_ENV = "HF_TOKEN"
_FLAG_JSON = "--json"
_FLAG_SKIP_ESTIMATE = "--skip-estimate"

_PARSER_LABEL = "gguf-parser"

# A non-zero exit means the parser could not read the file as a model, which is
# the engine's verdict, unless it never got to read it. Listing what a failure to
# reach the file looks like is narrower and ages better than listing every way a
# file can be rejected: a new rejection reason should count as a verdict, and a
# new transport error should not.
_ACCESS_FAILURE_MARKERS = (
    "open http file:",
    "no such host",
    "status code 4",
    "status code 5",
    "connection refused",
    "context deadline exceeded",
    "no such file or directory",
    # A range read that fails in the connection names its request: EOF, a reset, a timeout.
    'Get "',
    # A connection that fails in an answer body names the socket read, on every system.
    "read tcp ",
)
# A file cut short and a body cut short both end in this, so the text alone says neither.
_EARLY_END = "unexpected EOF"
# A server that refuses a read after the file is open: the HTTP status and its reason.
_HTTP_ERROR_RE = re.compile(r": [45]\d\d [A-Z]")
_QUANT_TYPE_RE = re.compile(r"GGMLType\(\d+\)")

# Header range-reads only, but a large tokenizer pushes the tensor table past
# 10 MB, so the ceiling is generous next to the download it guards.
_PROBE_TIMEOUT_S = 120
_PROBE_KILL_WAIT_S = 5.0


def _run_parser(argv: list[str], env: dict[str, str] | None) -> tuple[str, int] | None:
    """(merged output, exit code) from one parser run, or None if it would not run."""
    try:
        return run_bounded(
            argv,
            timeout_s=_PROBE_TIMEOUT_S,
            kill_wait_s=_PROBE_KILL_WAIT_S,
            merge_stderr=True,
            label=_PARSER_LABEL,
            env=env,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        log.debug("Loadability probe did not run: %s", exc)
        return None


def _is_access_failure(detail: str) -> bool:
    """True when gguf-parser could not read the file, so *detail* says nothing about it."""
    if any(marker in detail for marker in _ACCESS_FAILURE_MARKERS):
        return True
    return _HTTP_ERROR_RE.search(detail) is not None


def _file_is_cut_short(hf_repo: str, filename: str, token: HfToken) -> bool:
    """True when the Hub serves the whole file and it holds no whole header."""
    url = hf_hub_url(hf_repo, filename)
    try:
        size = get_hf_file_metadata(url, token=token).size
        fetch_header(url, size or 0, headers=build_hf_headers(token=token))
    except CutShortHeaderError:
        return True
    except HUB_READ_ERRORS as exc:
        log.debug("No length check of %s/%s: %s", hf_repo, filename, type(exc).__name__)
    return False


def _named_quant(detail: str) -> str:
    """The quantization gguf-parser named in *detail*, or the reason it gave."""
    match = _QUANT_TYPE_RE.search(detail)
    if match:
        return match.group(0)
    return detail.split(": ", 1)[-1] if ": " in detail else detail


def assert_engine_can_load(hf_repo: str, filename: str, token: HfToken = None) -> None:
    """Raise :class:`UnsupportedQuantError` when the engine cannot decode *filename*.

    gguf-parser is a pinned release, so lilbee keeps no table of tensor types of
    its own. It range-reads the header and downloads none of the weights.

    Anything that is not a tensor failure (a 404, DNS, an expired token) is not a
    verdict: the probe stays quiet and lets the download report the real problem,
    which is how the architecture probe already degrades. An install with no
    engine yet has no parser to ask, and must still be able to pull.
    """
    try:
        parser = resolve_gguf_parser()
    except ProviderError as exc:
        log.debug("No gguf-parser to check %s/%s against: %s", hf_repo, filename, exc)
        return
    argv = [
        str(parser),
        _FLAG_HF_REPO,
        hf_repo,
        _FLAG_HF_FILE,
        filename,
        _FLAG_JSON,
        _FLAG_SKIP_ESTIMATE,
    ]
    env = {**os.environ, _AUTH_ENV: token} if token else None
    first = _run_parser(argv, env)
    if first is None:
        return
    output, returncode = first
    if returncode == 0:
        return
    detail = output.strip()
    if _is_access_failure(detail):
        log.debug(
            "Loadability probe could not reach %s/%s: %s", hf_repo, filename, redact_output(detail)
        )
        return
    # A header runs to megabytes and a read cut short partway through reports as
    # a parse failure, indistinguishable by its wording from a real refusal. A
    # verdict is a property of the file and repeats; a truncated read does not.
    second = _run_parser(argv, env)
    if second is None or second[1] == 0:
        log.debug(
            "Loadability probe failed once for %s/%s: %s", hf_repo, filename, redact_output(detail)
        )
        return
    verdict = second[0].strip()
    # The parser does not say which shard of a split model it read, so each one is judged.
    broke = _EARLY_END in verdict and not any(
        _file_is_cut_short(hf_repo, shard, token) for shard in split_shard_filenames(filename)
    )
    if broke or _is_access_failure(verdict):
        log.debug("Loadability probe lost %s/%s: %s", hf_repo, filename, redact_output(verdict))
        return
    raise UnsupportedQuantError(f"{hf_repo}/{filename}", redact_output(_named_quant(verdict)))

"""A JSON document published at a URL: fetch it, keep a copy on disk, check the copy's age."""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

import httpx

log = logging.getLogger(__name__)

T = TypeVar("T")


def fetch_json(
    url: str, validate: Callable[[object], T | None], *, label: str, timeout: float
) -> T | None:
    """The validated JSON at *url*, or ``None`` when it cannot be read or used."""
    try:
        response = httpx.get(url, timeout=timeout, follow_redirects=True)
        response.raise_for_status()
        data = response.json()
    # ImportError: a SOCKS proxy in the environment without the package that speaks it.
    except (httpx.HTTPError, httpx.InvalidURL, ImportError, OSError, ValueError) as error:
        log.debug("The %s at %s cannot be read: %s", label, url, error)
        return None
    return validate(data)


def read_cache(cache: Path, validate: Callable[[object], T | None]) -> T | None:
    """The validated JSON in *cache*, or ``None`` when there is no usable copy."""
    try:
        data = json.loads(cache.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return validate(data)


def is_fresh(cache: Path, moment: float, ttl_s: float) -> bool:
    """True while *cache* was written less than *ttl_s* seconds before *moment*."""
    try:
        return moment - cache.stat().st_mtime < ttl_s
    except OSError:
        return False


def write_cache(cache: Path, data: object, *, label: str) -> bool:
    """Replace *cache* with *data* as JSON; False when the folder cannot be written."""
    scratch = cache.with_name(f"{cache.name}.{os.getpid()}.tmp")
    try:
        cache.parent.mkdir(parents=True, exist_ok=True)
        scratch.write_text(json.dumps(data), encoding="utf-8")
        scratch.replace(cache)
    except OSError as error:
        log.debug("The %s cache %s cannot be written: %s", label, cache, error)
        return False
    return True

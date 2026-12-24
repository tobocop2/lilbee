"""Figures of an extracted PDF: pick them and get the text of each from the vision model."""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from typing import Protocol, TypeVar

from lilbee.data.extract.vision_gate import vision_gate, vision_slot_limit
from lilbee.providers.base import LLMProvider, ProviderError
from lilbee.runtime.cancellation import CancelSignal, TaskCancelledError
from lilbee.vision import FIGURE_CAPTION_PROMPT

log = logging.getLogger(__name__)


class _Box(Protocol):
    """The corners of an image's bounding box."""

    @property
    def x0(self) -> float: ...
    @property
    def y0(self) -> float: ...
    @property
    def x1(self) -> float: ...
    @property
    def y1(self) -> float: ...


class FigureImage(Protocol):
    """The parts of an extracted image that the figure passes read."""

    @property
    def data(self) -> bytes: ...
    @property
    def page_number(self) -> int | None: ...
    @property
    def image_index(self) -> int: ...
    @property
    def bounding_box(self) -> _Box | None: ...
    @property
    def width(self) -> int | None: ...
    @property
    def height(self) -> int | None: ...


_T = TypeVar("_T", bound=FigureImage)

# An image with at least this share of its page's area is the scan of that page.
_COVERS_PAGE_FRACTION = 0.5

# From this share of its page, xberg's image OCR skips a picture on a page that has text.
_PAGE_SIZED_FRACTION = 0.85

# An image whose shorter side is under this many pixels is an icon or a rule, not a figure.
_MIN_FIGURE_SIDE_PX = 32


@dataclass(frozen=True)
class Figure:
    """One figure: its page, its picture, and the text the vision model gave for it."""

    page: int
    text: str
    picture: bytes


def _covers(box: _Box, page_size: tuple[float, float], fraction: float) -> bool:
    """Whether a box holds at least *fraction* of the area of its page."""
    return (box.x1 - box.x0) * (box.y1 - box.y0) >= fraction * (page_size[0] * page_size[1])


def _covers_page(box: _Box | None, page_size: tuple[float, float] | None) -> bool:
    """Whether an image fills the page, so that it is a scan and not a figure.

    An image whose box or page size is unknown counts as covering the page.
    """
    if box is None or page_size is None:
        return True
    return _covers(box, page_size, _COVERS_PAGE_FRACTION)


def _too_small(image: FigureImage) -> bool:
    """Whether an image with known pixel sizes has a side under the figure floor."""
    sides = [side for side in (image.width, image.height) if side is not None]
    return bool(sides) and min(sides) < _MIN_FIGURE_SIDE_PX


def pick_figures(
    images: Sequence[_T],
    scanned_pages: Sequence[int],
    page_sizes: Mapping[int, tuple[float, float]],
) -> list[_T]:
    """The images to caption: one per bounding box and one per distinct picture, no scans.

    A figure comes back with a small duplicate in the same box, so each box keeps its
    largest image. On a scanned page, the image that covers that page is the scan that OCR
    reads; a smaller image on that page is a figure. An image with no page number cannot
    be placed, so it is dropped, as is an image under the figure floor. A picture that
    repeats, such as a logo on every page, comes back once, on the first page it appears on.
    """
    scanned = set(scanned_pages)
    best: dict[tuple[int, object], _T] = {}
    for image in images:
        page = image.page_number
        if page is None or _too_small(image):
            continue
        box = image.bounding_box
        if page in scanned and _covers_page(box, page_sizes.get(page)):
            continue
        # An image with no box cannot be matched to a duplicate, so it stands alone.
        where = image.image_index if box is None else (box.x0, box.y0, box.x1, box.y1)
        key = (page, where)
        if key not in best or len(image.data) > len(best[key].data):
            best[key] = image
    first_of_each: dict[bytes, _T] = {}
    for image in sorted(best.values(), key=lambda picked: picked.page_number or 0):
        first_of_each.setdefault(hashlib.sha256(image.data).digest(), image)
    return list(first_of_each.values())


def _ask_vision(
    data: bytes,
    page: int,
    prompt: str,
    *,
    provider: LLMProvider,
    model: str,
    timeout: float,
    cancel: CancelSignal | None,
) -> str:
    """One vision request for a picture; empty text when the model fails."""
    try:
        with vision_gate.slot(lambda: vision_slot_limit(provider), cancel):
            text = provider.vision_ocr(data, model, prompt, timeout=timeout, cancel=cancel)
    except ProviderError as exc:
        log.warning("Vision request failed for a figure on page %d: %s", page, exc)
        return ""
    return text.strip()


def _is_skipped_by_image_ocr(
    image: FigureImage,
    text_pages: Collection[int],
    page_sizes: Mapping[int, tuple[float, float]],
) -> bool:
    """Whether xberg's image OCR would leave this picture out: page-sized, on a page with text."""
    box, page = image.bounding_box, image.page_number
    if box is None or page is None or page not in text_pages or page not in page_sizes:
        return False
    return _covers(box, page_sizes[page], _PAGE_SIZED_FRACTION)


def _uncaptioned_pictures(
    images: Sequence[FigureImage],
    captioned: Collection[bytes],
    text_pages: Collection[int],
    page_sizes: Mapping[int, tuple[float, float]],
) -> dict[bytes, set[int]]:
    """Each distinct picture with no caption that image OCR reads, with the pages that show it."""
    pictures: dict[bytes, set[int]] = {}
    for image in images:
        page = image.page_number
        if page is None or image.data in captioned:
            continue
        if not _is_skipped_by_image_ocr(image, text_pages, page_sizes):
            pictures.setdefault(image.data, set()).add(page)
    return pictures


def _ocr_picture(ask: Callable[[bytes, int, str], str], data: bytes, page: int, prompt: str) -> str:
    """OCR one picture; a failure leaves it out, as in xberg's image OCR."""
    try:
        return ask(data, page, prompt)
    except TaskCancelledError:
        raise
    except Exception:
        log.warning("Could not read a picture on page %d", page, exc_info=True)
        return ""


def texts_by_page(images: Sequence[FigureImage], figures: Sequence[Figure]) -> dict[int, list[str]]:
    """The text of each figure picture, on each page that shows the picture."""
    text_of = {figure.picture: figure.text for figure in figures}
    shown: dict[int, dict[bytes, str]] = {}
    for image in images:
        if image.page_number is not None and image.data in text_of:
            shown.setdefault(image.page_number, {})[image.data] = text_of[image.data]
    return {page: list(texts.values()) for page, texts in shown.items()}


def _caption(
    picked: Sequence[FigureImage], ask: Callable[[bytes, int, str], str]
) -> tuple[list[Figure], set[bytes]]:
    """The captioned figures, and the pictures that got a caption."""
    figures: list[Figure] = []
    captioned: set[bytes] = set()
    for image in picked:
        page = image.page_number
        if page is None:
            continue
        text = ask(image.data, page, FIGURE_CAPTION_PROMPT)
        if text:
            figures.append(Figure(page=page, text=text, picture=image.data))
            captioned.add(image.data)
    return figures, captioned


def read_figures(
    picked: Sequence[FigureImage],
    images: Sequence[FigureImage],
    provider: LLMProvider,
    model: str,
    *,
    ocr_prompt: str | None,
    text_pages: Collection[int],
    page_sizes: Mapping[int, tuple[float, float]],
    timeout: float,
    cancel: CancelSignal | None,
) -> list[Figure]:
    """Caption each picked figure; with *ocr_prompt*, OCR each other picture of *images*.

    A picture is read once, and its OCR text is placed on each page that shows it.
    """
    ask = partial(_ask_vision, provider=provider, model=model, timeout=timeout, cancel=cancel)
    figures, captioned = _caption(picked, ask)
    if ocr_prompt is None:
        return figures
    pictures = _uncaptioned_pictures(images, captioned, text_pages, page_sizes)
    for data, pages in pictures.items():
        text = _ocr_picture(ask, data, min(pages), ocr_prompt)
        if text:
            figures.extend(Figure(page=page, text=text, picture=data) for page in sorted(pages))
    return figures

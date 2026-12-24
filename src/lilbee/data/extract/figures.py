"""Figures of an extracted PDF: pick them and get the text of each from the vision model."""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol, TypeVar

from lilbee.data.extract.vision_gate import vision_gate, vision_slot_limit
from lilbee.providers.base import LLMProvider, ProviderError
from lilbee.runtime.cancellation import CancelSignal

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

# An image whose shorter side is under this many pixels is an icon or a rule, not a figure.
_MIN_FIGURE_SIDE_PX = 32


@dataclass(frozen=True)
class Figure:
    """One figure: the page it sits on and the text the vision model gave for it."""

    page: int
    text: str


def _covers_page(box: _Box | None, page_size: tuple[float, float] | None) -> bool:
    """Whether an image fills the page, so that it is a scan and not a figure.

    An image whose box or page size is unknown counts as covering the page.
    """
    if box is None or page_size is None:
        return True
    return (box.x1 - box.x0) * (box.y1 - box.y0) >= _COVERS_PAGE_FRACTION * (
        page_size[0] * page_size[1]
    )


def _too_small(image: FigureImage) -> bool:
    """Whether an image with known pixel sizes has a side under the figure floor."""
    sides = [side for side in (image.width, image.height) if side is not None]
    return bool(sides) and min(sides) < _MIN_FIGURE_SIDE_PX


def _place(image: FigureImage) -> object:
    """Where an image sits on its page. One with no box cannot match another, so it stands alone."""
    box = image.bounding_box
    return image.image_index if box is None else (box.x0, box.y0, box.x1, box.y1)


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
        key = (page, _place(image))
        if key not in best or len(image.data) > len(best[key].data):
            best[key] = image
    first_of_each: dict[bytes, _T] = {}
    for image in sorted(best.values(), key=lambda picked: picked.page_number or 0):
        first_of_each.setdefault(hashlib.sha256(image.data).digest(), image)
    return list(first_of_each.values())


def small_figures(
    images: Sequence[_T], picked: Sequence[FigureImage], read_pages: Collection[int]
) -> list[_T]:
    """The images under the figure floor that no picked figure stands for, one per picture.

    An image in the box of a picked figure is a duplicate of it. A page in
    ``read_pages`` is a scan that page OCR reads, so its images are left out.
    """
    taken = {(image.page_number, _place(image)) for image in picked}
    first_of_each: dict[bytes, _T] = {}
    for image in images:
        page = image.page_number
        if page is None or page in read_pages or not _too_small(image):
            continue
        if (page, _place(image)) not in taken:
            first_of_each.setdefault(hashlib.sha256(image.data).digest(), image)
    return list(first_of_each.values())


def read_figures(
    jobs: Sequence[tuple[FigureImage, Sequence[str]]],
    provider: LLMProvider,
    model: str,
    *,
    timeout: float,
    cancel: CancelSignal | None,
) -> list[Figure]:
    """One figure per ``(image, prompts)`` job: the text of the first prompt that yields any."""
    figures: list[Figure] = []
    for image, prompts in jobs:
        page = image.page_number
        if page is None:
            continue
        for prompt in prompts:
            try:
                with vision_gate.slot(lambda: vision_slot_limit(provider), cancel):
                    text = provider.vision_ocr(
                        image.data, model, prompt, timeout=timeout, cancel=cancel
                    )
            except ProviderError as exc:
                log.warning("Vision request failed for a figure on page %d: %s", page, exc)
                continue
            if text.strip():
                figures.append(Figure(page=page, text=text.strip()))
                break
    return figures

"""Figure captions: pick the figures of an extracted PDF and caption each with the vision model."""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol, TypeVar

from lilbee.data.extract.vision_gate import vision_gate, vision_slot_limit
from lilbee.providers.base import LLMProvider, ProviderError
from lilbee.runtime.cancellation import CancelSignal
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
    """The parts of an extracted image that figure captions read."""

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
    """One captioned figure: the page it sits on and the vision model's description."""

    page: int
    caption: str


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


def caption_figures(
    images: Sequence[FigureImage],
    provider: LLMProvider,
    model: str,
    *,
    timeout: float,
    cancel: CancelSignal | None,
) -> list[Figure]:
    """Caption each image through the provider's vision call; skip a figure the model fails on."""
    figures: list[Figure] = []
    for image in images:
        page = image.page_number
        if page is None:
            continue
        try:
            with vision_gate.slot(lambda: vision_slot_limit(provider), cancel):
                caption = provider.vision_ocr(
                    image.data, model, FIGURE_CAPTION_PROMPT, timeout=timeout, cancel=cancel
                )
        except ProviderError as exc:
            log.warning("Skipped a figure on page %d: %s", page, exc)
            continue
        if caption.strip():
            figures.append(Figure(page=page, caption=caption.strip()))
    return figures

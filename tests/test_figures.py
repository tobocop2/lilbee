"""Picking and captioning the figures of an extracted PDF."""

from __future__ import annotations

from unittest import mock

import pytest

from lilbee.data.extract.figures import Figure, caption_figures, pick_figures
from lilbee.providers.base import ProviderError
from lilbee.runtime.cancellation import TaskCancelledError

PAGE = (595.0, 842.0)
PAGES = {1: PAGE, 2: PAGE, 3: PAGE}


def _provider(slots=2):
    provider = mock.MagicMock()
    provider.vision_slot_capacity.return_value = slots
    return provider


def _image(page, box, data, index=0, size=(100, 100)):
    bounding_box = (
        None if box is None else mock.MagicMock(x0=box[0], y0=box[1], x1=box[2], y1=box[3])
    )
    return mock.MagicMock(
        page_number=page,
        bounding_box=bounding_box,
        data=data,
        image_index=index,
        width=size[0],
        height=size[1],
    )


class TestPickFigures:
    def test_keeps_the_largest_image_of_each_bounding_box(self):
        small = _image(1, (0, 0, 5, 5), b"s", index=0)
        large = _image(1, (0, 0, 5, 5), b"large", index=1)
        other_page = _image(2, (0, 0, 5, 5), b"o", index=2)
        assert pick_figures([small, large, other_page], [], PAGES) == [large, other_page]

    def test_the_larger_image_first_stays_and_the_smaller_duplicate_is_dropped(self):
        large = _image(1, (0, 0, 5, 5), b"large", index=0)
        small = _image(1, (0, 0, 5, 5), b"s", index=1)
        assert pick_figures([large, small], [], PAGES) == [large]

    def test_images_with_no_box_each_stand_alone(self):
        first = _image(1, None, b"a", index=0)
        second = _image(1, None, b"b", index=1)
        assert pick_figures([first, second], [], PAGES) == [first, second]

    def test_drops_the_image_that_covers_a_scanned_page(self):
        scan = _image(1, (40, 60, 540, 760), b"scan")
        figure = _image(2, (40, 60, 540, 760), b"fig")
        assert pick_figures([scan, figure], [1], PAGES) == [figure]

    def test_keeps_a_figure_smaller_than_its_scanned_page(self):
        chart = _image(2, (90, 504, 506, 764), b"chart")
        scan = _image(2, (0, 0, 595, 842), b"scan")
        assert pick_figures([chart, scan], [2], PAGES) == [chart]

    def test_an_image_on_a_scanned_page_with_no_box_or_page_size_is_a_scan(self):
        boxless = _image(1, None, b"a")
        sized = _image(1, (90, 504, 506, 764), b"b")
        assert pick_figures([boxless], [1], PAGES) == []
        assert pick_figures([sized], [1], {}) == []
        assert pick_figures([sized], [1], {2: PAGE}) == []

    def test_a_scan_is_judged_by_the_size_of_its_own_page(self):
        big_page_figure = _image(1, (100, 800, 500, 1100), b"chart")
        small_page_scan = _image(2, (5, 5, 295, 395), b"scan")
        sizes = {1: (1200.0, 1600.0), 2: (300.0, 400.0)}
        assert pick_figures([big_page_figure, small_page_scan], [1, 2], sizes) == [big_page_figure]

    def test_an_image_with_a_box_off_the_page_origin_is_measured_by_its_width(self):
        # 200 x 800 on a 600 x 800 page is a third of it, and 300 + 500 would be more than all.
        strip = _image(1, (300, 0, 500, 800), b"strip")
        assert pick_figures([strip], [1], {1: (600.0, 800.0)}) == [strip]

    def test_an_image_with_exactly_half_the_page_is_a_scan(self):
        half = _image(1, (0, 0, 300, 800), b"half")
        under = _image(1, (0, 0, 299, 800), b"under")
        sizes = {1: (600.0, 800.0)}
        assert pick_figures([half], [1], sizes) == []
        assert pick_figures([under], [1], sizes) == [under]

    def test_an_image_with_no_page_number_is_dropped(self):
        placed = _image(1, (0, 0, 9, 9), b"fig")
        unplaced = _image(None, (0, 0, 9, 9), b"fig")
        assert pick_figures([unplaced, placed], [], PAGES) == [placed]

    def test_no_images_give_no_figures(self):
        assert pick_figures([], [1, 2], PAGES) == []

    def test_a_picture_that_repeats_on_many_pages_comes_back_once_on_its_first_page(self):
        logos = [_image(page, (400, 700, 520, 780), b"logo") for page in (3, 1, 2)]
        picked = pick_figures(logos, [], PAGES)
        assert [(image.page_number, image.data) for image in picked] == [(1, b"logo")]

    def test_distinct_pictures_all_stay(self):
        a = _image(1, (0, 0, 9, 9), b"a")
        b = _image(1, (20, 20, 30, 30), b"b")
        c = _image(2, (0, 0, 9, 9), b"a")
        assert pick_figures([a, b, c], [], PAGES) == [a, b]

    def test_an_image_under_the_floor_on_either_side_is_not_a_figure(self):
        icon = _image(1, (0, 0, 8, 8), b"icon", size=(8, 8))
        narrow = _image(1, (20, 0, 520, 8), b"rule", size=(500, 31))
        flat = _image(1, (0, 20, 8, 520), b"bar", size=(31, 500))
        edge = _image(1, (40, 40, 90, 90), b"edge", size=(32, 32))
        assert pick_figures([icon, narrow, flat, edge], [], PAGES) == [edge]

    def test_an_image_with_unknown_pixel_sizes_stays(self):
        unknown = _image(1, (0, 0, 9, 9), b"a", size=(None, None))
        half_known = _image(1, (20, 20, 29, 29), b"b", size=(None, 400))
        assert pick_figures([unknown, half_known], [], PAGES) == [unknown, half_known]


class TestCaptionFigures:
    def test_an_image_with_no_page_number_gets_no_vision_call(self):
        provider = _provider()
        figures = caption_figures(
            [_image(None, (0, 0, 1, 1), b"png")], provider, "m", timeout=7.0, cancel=None
        )
        assert figures == []
        provider.vision_ocr.assert_not_called()

    def test_captions_each_image_and_strips_the_text(self):
        provider = _provider()
        provider.vision_ocr.return_value = "  a bar chart \n"
        figures = caption_figures(
            [_image(3, (0, 0, 1, 1), b"png")], provider, "m", timeout=7.0, cancel=None
        )
        assert figures == [Figure(page=3, caption="a bar chart")]
        assert provider.vision_ocr.call_args.kwargs == {"timeout": 7.0, "cancel": None}

    def test_a_provider_failure_skips_that_figure_and_goes_on(self, caplog):
        provider = _provider()
        provider.vision_ocr.side_effect = [ProviderError("server down"), "a map"]
        images = [_image(1, (0, 0, 1, 1), b"a"), _image(2, (0, 0, 2, 2), b"b")]
        with caplog.at_level("WARNING"):
            figures = caption_figures(images, provider, "m", timeout=0.0, cancel=None)
        assert figures == [Figure(page=2, caption="a map")]
        assert "Skipped a figure on page 1: server down" in caplog.text

    def test_a_blank_caption_gives_no_figure(self):
        provider = _provider()
        provider.vision_ocr.return_value = "   "
        assert (
            caption_figures([_image(1, None, b"a")], provider, "m", timeout=0.0, cancel=None) == []
        )

    def test_a_cancel_stops_the_run(self):
        provider = _provider()
        provider.vision_ocr.side_effect = TaskCancelledError
        with pytest.raises(TaskCancelledError):
            caption_figures([_image(1, None, b"a")], provider, "m", timeout=0.0, cancel=None)

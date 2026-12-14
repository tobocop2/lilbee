"""Picking and captioning the figures of an extracted PDF."""

from __future__ import annotations

from unittest import mock

import pytest

from lilbee.data.extract.figures import Figure, caption_figures, pick_figures
from lilbee.providers.base import ProviderError
from lilbee.runtime.cancellation import TaskCancelledError

PAGE = (595.0, 842.0)


def _image(page, box, data, index=0):
    bounding_box = (
        None if box is None else mock.MagicMock(x0=box[0], y0=box[1], x1=box[2], y1=box[3])
    )
    return mock.MagicMock(page_number=page, bounding_box=bounding_box, data=data, image_index=index)


class TestPickFigures:
    def test_keeps_the_largest_image_of_each_bounding_box(self):
        small = _image(1, (0, 0, 5, 5), b"s", index=0)
        large = _image(1, (0, 0, 5, 5), b"large", index=1)
        other_page = _image(2, (0, 0, 5, 5), b"o", index=2)
        assert pick_figures([small, large, other_page], [], PAGE) == [large, other_page]

    def test_the_larger_image_first_stays_and_the_smaller_duplicate_is_dropped(self):
        large = _image(1, (0, 0, 5, 5), b"large", index=0)
        small = _image(1, (0, 0, 5, 5), b"s", index=1)
        assert pick_figures([large, small], [], PAGE) == [large]

    def test_images_with_no_box_each_stand_alone(self):
        first = _image(1, None, b"a", index=0)
        second = _image(1, None, b"b", index=1)
        assert pick_figures([first, second], [], PAGE) == [first, second]

    def test_drops_the_image_that_covers_a_scanned_page(self):
        scan = _image(1, (40, 60, 540, 760), b"scan")
        figure = _image(2, (40, 60, 540, 760), b"fig")
        assert pick_figures([scan, figure], [1], PAGE) == [figure]

    def test_keeps_a_figure_smaller_than_its_scanned_page(self):
        chart = _image(2, (90, 504, 506, 764), b"chart")
        scan = _image(2, (0, 0, 595, 842), b"scan")
        assert pick_figures([chart, scan], [2], PAGE) == [chart]

    def test_an_image_on_a_scanned_page_with_no_box_or_page_size_is_a_scan(self):
        boxless = _image(1, None, b"a")
        sized = _image(1, (90, 504, 506, 764), b"b")
        assert pick_figures([boxless], [1], PAGE) == []
        assert pick_figures([sized], [1], None) == []

    def test_an_image_with_no_page_number_is_dropped(self):
        placed = _image(1, (0, 0, 9, 9), b"fig")
        unplaced = _image(None, (0, 0, 9, 9), b"fig")
        assert pick_figures([unplaced, placed], [], PAGE) == [placed]

    def test_no_images_give_no_figures(self):
        assert pick_figures([], [1, 2], PAGE) == []


class TestCaptionFigures:
    def test_an_image_with_no_page_number_gets_no_vision_call(self):
        provider = mock.MagicMock()
        figures = caption_figures(
            [_image(None, (0, 0, 1, 1), b"png")], provider, "m", timeout=7.0, cancel=None
        )
        assert figures == []
        provider.vision_ocr.assert_not_called()

    def test_captions_each_image_and_strips_the_text(self):
        provider = mock.MagicMock()
        provider.vision_ocr.return_value = "  a bar chart \n"
        figures = caption_figures(
            [_image(3, (0, 0, 1, 1), b"png")], provider, "m", timeout=7.0, cancel=None
        )
        assert figures == [Figure(page=3, caption="a bar chart")]
        assert provider.vision_ocr.call_args.kwargs == {"timeout": 7.0, "cancel": None}

    def test_a_provider_failure_skips_that_figure_and_goes_on(self, caplog):
        provider = mock.MagicMock()
        provider.vision_ocr.side_effect = [ProviderError("server down"), "a map"]
        images = [_image(1, (0, 0, 1, 1), b"a"), _image(2, (0, 0, 2, 2), b"b")]
        with caplog.at_level("WARNING"):
            figures = caption_figures(images, provider, "m", timeout=0.0, cancel=None)
        assert figures == [Figure(page=2, caption="a map")]
        assert "Skipped a figure on page 1: server down" in caplog.text

    def test_a_blank_caption_gives_no_figure(self):
        provider = mock.MagicMock()
        provider.vision_ocr.return_value = "   "
        assert (
            caption_figures([_image(1, None, b"a")], provider, "m", timeout=0.0, cancel=None) == []
        )

    def test_a_cancel_stops_the_run(self):
        provider = mock.MagicMock()
        provider.vision_ocr.side_effect = TaskCancelledError
        with pytest.raises(TaskCancelledError):
            caption_figures([_image(1, None, b"a")], provider, "m", timeout=0.0, cancel=None)

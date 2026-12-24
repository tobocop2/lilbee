"""Picking and reading the figures of an extracted PDF."""

from __future__ import annotations

from unittest import mock

import pytest

from lilbee.data.extract.figures import Figure, pick_figures, read_figures, texts_by_page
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


def _read(
    provider, picked, images=None, *, ocr="ocr", text_pages=(1, 2, 3), sizes=PAGES, timeout=0.0
):
    return read_figures(
        picked,
        picked if images is None else images,
        provider,
        "m",
        ocr_prompt=ocr,
        text_pages=set(text_pages),
        page_sizes=sizes,
        timeout=timeout,
        cancel=None,
    )


def _requests(provider):
    return [(c.args[0], c.args[2]) for c in provider.vision_ocr.call_args_list]


def _answers(provider, captions):
    """Answer each caption request from *captions* by picture, and each OCR request with words."""

    def answer(data, model, prompt, **kwargs):
        if prompt == "ocr":
            return f"words of {data.decode()}"
        result = captions[data]
        if isinstance(result, Exception):
            raise result
        return result

    provider.vision_ocr.side_effect = answer


class TestTextsByPage:
    def test_each_page_that_shows_a_picture_gets_its_text_once(self):
        images = [_image(page, (0, 0, 9, 9), b"logo") for page in (1, 1, 2)]
        images += [_image(2, (0, 0, 9, 9), b"unread"), _image(None, (0, 0, 9, 9), b"logo")]
        figures = [Figure(1, "a logo", b"logo")]
        assert texts_by_page(images, figures) == {1: ["a logo"], 2: ["a logo"]}


class TestReadFigures:
    def test_a_failed_ocr_request_of_any_kind_leaves_the_picture_out(self, caplog):
        provider = _provider()
        provider.vision_ocr.side_effect = [RuntimeError("broken reply"), "words"]
        images = [_image(1, (0, 0, 1, 1), b"a"), _image(2, (0, 0, 2, 2), b"b")]
        with caplog.at_level("WARNING"):
            figures = _read(provider, [], images)
        assert figures == [Figure(2, "words", b"b")]
        assert "Could not read a picture on page 1" in caplog.text

    def test_a_cancel_from_an_ocr_request_stops_the_run(self):
        provider = _provider()
        provider.vision_ocr.side_effect = TaskCancelledError
        with pytest.raises(TaskCancelledError):
            _read(provider, [], [_image(1, (0, 0, 1, 1), b"a")])

    def test_an_image_with_no_page_number_gets_no_vision_call(self):
        provider = _provider()
        assert _read(provider, [_image(None, (0, 0, 1, 1), b"png")]) == []
        provider.vision_ocr.assert_not_called()

    def test_reads_each_image_and_strips_the_text(self):
        provider = _provider()
        provider.vision_ocr.return_value = "  a bar chart \n"
        figures = _read(provider, [_image(3, (0, 0, 1, 1), b"png")], timeout=7.0)
        assert figures == [Figure(3, "a bar chart", b"png")]
        assert provider.vision_ocr.call_count == 1
        assert provider.vision_ocr.call_args.args[:2] == (b"png", "m")
        assert provider.vision_ocr.call_args.kwargs == {"timeout": 7.0, "cancel": None}

    @pytest.mark.parametrize("failure", [ProviderError("server down"), "   "])
    def test_a_picture_with_no_caption_is_read_by_ocr(self, failure):
        provider = _provider()
        _answers(provider, {b"a": failure})
        figures = _read(provider, [_image(1, (0, 0, 1, 1), b"a")])
        assert figures == [Figure(1, "words of a", b"a")]

    def test_a_provider_failure_skips_that_figure_and_goes_on(self, caplog):
        provider = _provider()
        _answers(provider, {b"a": ProviderError("server down"), b"b": "a map"})
        images = [_image(1, (0, 0, 1, 1), b"a"), _image(2, (0, 0, 2, 2), b"b")]
        with caplog.at_level("WARNING"):
            figures = _read(provider, images, ocr=None)
        assert figures == [Figure(2, "a map", b"b")]
        assert "Vision request failed for a figure on page 1: server down" in caplog.text

    def test_no_ocr_prompt_sends_no_ocr_request(self):
        provider = _provider()
        _answers(provider, {})
        figures = _read(provider, [], [_image(1, (0, 0, 9, 9), b"a")], ocr=None)
        assert figures == []
        provider.vision_ocr.assert_not_called()

    def test_every_other_picture_is_read_and_no_copy_of_a_captioned_one(self):
        provider = _provider()
        _answers(provider, {b"chart": "a chart"})
        chart = _image(1, (0, 0, 9, 9), b"chart")
        copy = _image(2, (0, 0, 9, 9), b"chart")
        same_box = _image(1, (0, 0, 9, 9), b"under", index=1)
        unplaced = _image(None, (0, 0, 9, 9), b"loose")
        figures = _read(provider, [chart], [chart, copy, same_box, unplaced])
        assert figures == [Figure(1, "a chart", b"chart"), Figure(1, "words of under", b"under")]
        assert [data for data, _ in _requests(provider)] == [b"chart", b"under"]

    def test_a_repeated_picture_is_read_once_and_placed_on_each_of_its_pages(self):
        provider = _provider()
        _answers(provider, {})
        logos = [_image(page, (0, 0, 9, 9), b"logo") for page in (3, 1, 3)]
        figures = _read(provider, [], logos)
        assert figures == [
            Figure(1, "words of logo", b"logo"),
            Figure(3, "words of logo", b"logo"),
        ]
        assert provider.vision_ocr.call_count == 1

    @pytest.mark.parametrize(
        ("height", "text_pages", "read"),
        [
            pytest.param(85, (1,), False, id="page-sized-on-a-text-page"),
            pytest.param(84, (1,), True, id="under-the-page-size"),
            pytest.param(85, (), True, id="page-sized-on-a-page-with-no-text"),
        ],
    )
    def test_a_page_sized_picture_on_a_text_page_is_not_read(self, height, text_pages, read):
        provider = _provider()
        _answers(provider, {})
        image = _image(1, (0, 0, 100, height), b"a")
        figures = _read(provider, [], [image], text_pages=text_pages, sizes={1: (100.0, 100.0)})
        assert bool(figures) is read

    def test_a_picture_with_no_box_or_page_size_is_read(self):
        provider = _provider()
        _answers(provider, {})
        boxless = _image(1, None, b"a")
        unsized = _image(9, (0, 0, 999, 999), b"b")
        figures = _read(provider, [], [boxless, unsized], text_pages=(1, 9))
        assert [figure.page for figure in figures] == [1, 9]

    def test_blank_text_gives_no_figure(self):
        provider = _provider()
        provider.vision_ocr.return_value = "   "
        assert _read(provider, [_image(1, None, b"a")]) == []

    def test_a_cancel_stops_the_run(self):
        provider = _provider()
        provider.vision_ocr.side_effect = TaskCancelledError
        with pytest.raises(TaskCancelledError):
            _read(provider, [_image(1, None, b"a")])

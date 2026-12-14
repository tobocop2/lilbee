"""Tests for the document-structure (TOC / cover-page) chunk detector."""

from lilbee.core.structural import is_structural_chunk

# A table of contents: section titles followed by dot leaders and page numbers.
TOC = """Contents
A. Executive Summary ................................................. 1
B. Introduction ..................................................... 3
C. Regional Overview ............................................... 9
D. Budget and Staffing ............................................. 10
E. Program Findings ................................................ 11
F. Recommendations ................................................. 13
"""

# A classification-banner cover/title page.
COVER = """UNCLASSIFIED
NATIONAL PROGRAM REVIEW BOARD
OFFICE OF STRATEGIC ASSESSMENT
Fiscal Year 2024 Consolidated Annual Report on
Program Performance and Oversight
Information Cut Off Date: 1 JUNE 2024
UNCLASSIFIED
"""

# Real prose that must NOT be flagged.
PROSE = (
    "During the reporting period, the office received no reports indicating that the "
    "program had an adverse effect on regional operations. However, many reports from "
    "field staff described transient delays. The office continues to evaluate each case "
    "against a standardized methodology, and it has resolved the majority of reported "
    "incidents as routine administrative issues."
)

# Prose that happens to reference a page and carry a classification header.
PROSE_WITH_HEADER = (
    "UNCLASSIFIED. As detailed on page 12, the assessment concluded that the shortfall was "
    "a routine scheduling gap. The budget records and the staffing figures were "
    "consistent, and the case was closed. No irregularity was observed at any point "
    "during the review, which lasted several weeks."
)


class TestIsStructuralChunk:
    def test_table_of_contents_is_structural(self):
        assert is_structural_chunk(TOC) is True

    def test_cover_page_is_structural(self):
        assert is_structural_chunk(COVER) is True

    def test_real_prose_is_not_structural(self):
        assert is_structural_chunk(PROSE) is False

    def test_prose_with_classification_header_and_page_ref_is_not_structural(self):
        # Many sentences => fails the cover-page gate; one "page 12" => not a TOC.
        assert is_structural_chunk(PROSE_WITH_HEADER) is False

    def test_empty_is_not_structural(self):
        assert is_structural_chunk("") is False
        assert is_structural_chunk("   \n  ") is False

    def test_single_dot_leader_line_is_not_a_toc(self):
        assert is_structural_chunk("See the appendix ......... 42") is False

    def test_short_all_caps_without_classification_is_not_a_cover(self):
        # A shouting heading with no classification banner is left alone.
        assert is_structural_chunk("REGIONAL OVERVIEW AND PROGRAM FINDINGS") is False

    def test_short_classified_body_page_is_not_a_cover(self):
        # A short body page carries a classification banner and caps but real
        # content; its full sentences must keep it out of scope so the answer
        # does not lose the page it needs.
        body = (
            "UNCLASSIFIED. The office assessment concluded the shortfall was a "
            "routine scheduling gap, and the case was resolved. BUDGET and STAFFING "
            "data were CONSISTENT across the entire review."
        )
        assert is_structural_chunk(body) is False

    def test_long_classified_body_is_not_a_cover(self):
        # A real document body that opens with a classification banner but runs
        # long is content, not a cover page: the word-count gate protects it.
        body = "UNCLASSIFIED " + " ".join(f"finding{i} detail" for i in range(80))
        assert is_structural_chunk(body) is False


class TestLeaderVariants:
    def test_ellipsis_leaders_are_a_toc(self):
        toc = "Introduction … 1\nMethods … 4\nFindings … 9\nAppendix … 12"
        assert is_structural_chunk(toc) is True

    def test_spaced_dot_leaders_are_a_toc(self):
        toc = "Introduction . . . . 1\nMethods . . . . 4\nFindings . . . . 9\nAppendix . . . . 12"
        assert is_structural_chunk(toc) is True


class TestPageListings:
    def test_a_price_list_is_content(self):
        prices = (
            "Widget deluxe ....... 1299\nBasic gadget ....... 45\n"
            "Repair kit ....... 310\nShipping ....... 12"
        )
        assert is_structural_chunk(prices) is False

    def test_a_price_list_without_leaders_is_content(self):
        prices = "Widget deluxe 1299\nBasic gadget 45\nRepair kit 310\nShipping 12"
        assert is_structural_chunk(prices) is False

    def test_a_parts_table_in_rising_quantities_without_a_gap_is_content(self):
        parts = "Nut M8 qty 18\nWasher qty 36\nBolt M8 qty 240\nStud qty 500"
        assert is_structural_chunk(parts) is False

    def test_a_data_table_with_tabs_and_no_label_word_is_content(self):
        table = "2019\t4500\n2020\t5200\n2021\t6100\n2022\t7300"
        assert is_structural_chunk(table) is False

    def test_a_data_table_with_decimal_values_is_content(self):
        table = "Mon\t12.5\nTue\t14.0\nWed\t15.5\nThu\t19.25"
        assert is_structural_chunk(table) is False

    def test_a_parts_table_with_one_number_per_line_is_not_an_index(self):
        parts = "Bolt, 240\nWasher, 36\nNut, 18\nStud, 500"
        assert is_structural_chunk(parts) is False

    def test_contents_whose_pages_never_rise_are_not_ordered_contents(self):
        same = "Overview\t7\nDetails\t7\nTables\t7\nIndex\t7"
        assert is_structural_chunk(same) is False

    def test_a_contents_with_fewer_than_three_lines_is_not_ordered_contents(self):
        assert is_structural_chunk("Overview\t7\nDetails\t12") is False

    def test_sorted_page_numbers_still_flag(self):
        toc = "Overview ....... 2\nDetails ....... 7\nTables ....... 7\nIndex ....... 31"
        assert is_structural_chunk(toc) is True

    def test_comma_index_without_leaders_is_structural(self):
        index = "Index\nvalve, 12, 14\ngasket, 9\nflange, 3, 40, 41\npump, 22"
        assert is_structural_chunk(index) is True

    def test_tab_contents_in_another_language_is_structural(self):
        contents = (
            "Inhalt\nKapitel 1\tEinleitung\t7\nKapitel 2\tMethoden\t21\nKapitel 3\tErgebnisse\t35"
        )
        assert is_structural_chunk(contents) is True

    def test_contents_with_chapter_page_numbers_is_structural(self):
        contents = (
            "Basic Fire Principles ....... 7-1\n"
            "Dangers in Rivers ....... 11-8\n"
            "Poisonous Plants ....... 14-10"
        )
        assert is_structural_chunk(contents) is True

    def test_index_with_chapter_page_lists_and_ranges_is_structural(self):
        index = (
            "devices, 8-27\N{EN DASH}8-30\n"
            "hints, 16-20\n"
            "twitch-up, 8-15, 8-16\n"
            "poultice, 9-12\n"
            "turtles, 11-8, 11-9"
        )
        assert is_structural_chunk(index) is True

    def test_contents_whose_chapter_page_numbers_fall_are_not_ordered_contents(self):
        contents = "Poisonous Plants\t14-10\nDangers in Rivers\t11-8\nBasic Fire Principles\t7-1"
        assert is_structural_chunk(contents) is False

    def test_running_header_repeating_the_document_title_is_structural(self):
        header = "Hydraulic Service Manual chapter 4 118"
        assert is_structural_chunk(header, "Hydraulic Service Manual") is True
        assert is_structural_chunk(header, "hydraulic-service-manual") is True

    def test_one_line_ending_in_a_number_is_content_without_the_title(self):
        header = "Hydraulic Service Manual chapter 4 118"
        assert is_structural_chunk(header) is False
        assert is_structural_chunk(header, "Garden Almanac") is False

    def test_a_titled_line_with_a_leader_before_the_number_is_not_a_header(self):
        line = "Hydraulic Service Manual ........ 118"
        assert is_structural_chunk(line, "Hydraulic Service Manual") is False

    def test_one_line_chunks_ending_in_a_digit_are_content(self):
        assert is_structural_chunk("Meeting moved to room 204") is False
        assert is_structural_chunk("return retries + 42") is False
        assert is_structural_chunk("Meeting moved to room 204", "Team notes") is False

    def test_csv_rows_ending_in_integers_are_content(self):
        rows = "wrench,4,12\npliers,7,3\nhammer,2,19\nchisel,8,31"
        assert is_structural_chunk(rows) is False

    def test_csv_rows_with_a_header_line_are_content(self):
        rows = "item,qty,bin\nwrench,4,12\npliers,7,13\nhammer,2,19\nchisel,8,31"
        assert is_structural_chunk(rows) is False

    def test_coordinates_are_content(self):
        assert is_structural_chunk("51,0\n48,2\n40,74\n35,139") is False

    def test_an_aligned_price_list_with_rising_numbers_is_content(self):
        prices = "valve gasket\t12\nflange bolt\t18\npump seal\t45\nhose clamp\t90"
        gaps = "valve gasket    12\nflange bolt    18\npump seal    45\nhose clamp    90"
        assert is_structural_chunk(prices) is False
        assert is_structural_chunk(gaps) is False

    def test_page_lists_that_fall_are_not_an_index(self):
        entries = "alpha, 9, 3\nbeta, 8, 2\ngamma, 7, 1\ndelta, 6, 5"
        assert is_structural_chunk(entries) is False

    def test_numbered_contents_in_a_gap_layout_is_structural(self):
        contents = "1.1  Overview  7\n1.2  Methods  21\n2.1  Results  35"
        assert is_structural_chunk(contents) is True

    def test_prose_that_ends_its_sentences_is_not_a_listing(self):
        text = (
            "The pump ran for 40 hours.\nIt stopped at 2019.\nThen it restarted at 3.5\nand ran on."
        )
        assert is_structural_chunk(text) is False

    def test_a_minority_of_page_reference_lines_is_not_a_listing(self):
        text = (
            "The motor housing is cast aluminium and\n"
            "weighs about the same as the base, see page 12\n"
            "the cover seals against it and\n"
            "needs no gasket"
        )
        assert is_structural_chunk(text) is False

    def test_a_decimal_number_at_the_end_is_not_a_page_reference(self):
        assert is_structural_chunk("Torque value 3.5") is False

    def test_a_chunk_below_the_listing_share_is_content_though_its_listing_lines_are_contents(
        self,
    ):
        contents = "1.1  Overview  5\n1.2  Methods  9\n2.1  Results  14"
        prose = "The housing is cast aluminium.\nIt needs no gasket.\nFit the cover."
        assert is_structural_chunk(contents) is True
        assert is_structural_chunk(f"{contents}\n{prose}") is False

    def test_a_chunk_at_exactly_the_listing_share_is_still_a_listing(self):
        contents = "1.1  Overview  5\n1.2  Methods  9\n2.1  Results  14"
        prose = "The housing is cast aluminium.\nIt needs no gasket."
        assert is_structural_chunk(f"{contents}\n{prose}") is True

    def test_contents_whose_first_page_equals_the_second_are_ordered_contents(self):
        contents = "1.1  Overview  5\n1.2  Methods  5\n2.1  Results  9"
        assert is_structural_chunk(contents) is True

    def test_contents_whose_pages_dip_between_a_lower_first_and_a_higher_last_are_content(self):
        contents = "1.1  Overview  5\n1.2  Methods  3\n2.1  Results  9"
        assert is_structural_chunk(contents) is False

    def test_contents_whose_last_page_equals_the_first_are_content(self):
        contents = "1.1  Overview  5\n1.2  Methods  5\n2.1  Results  5"
        assert is_structural_chunk(contents) is False

    def test_an_index_of_one_entry_in_three_lines_is_an_index(self):
        assert is_structural_chunk("flange, 3, 40\nvalve 12\nseal 14") is True

    def test_an_index_of_one_entry_in_four_lines_is_content(self):
        assert is_structural_chunk("flange, 3, 40\nvalve 12\nseal 14\ngasket 16") is False

    def test_an_entry_whose_page_numbers_repeat_is_not_an_index_entry(self):
        assert is_structural_chunk("flange, 5, 5\nvalve, 7, 7\nseal, 9, 9") is False


class TestAcronymProseIsNotACover:
    def test_acronym_dense_mixed_case_lines_survive(self):
        # Word-level caps counting flagged this; the gate now needs whole
        # banner lines in caps, which prose with acronyms never has.
        text = (
            "UNCLASSIFIED\n"
            "The NATO and USAF systems rely on AWACS, JSTARS and GPS feeds "
            "shared with NORAD units under the FVEY agreement"
        )
        assert is_structural_chunk(text) is False

    def test_banner_line_cover_page_still_flags(self):
        cover = (
            "UNCLASSIFIED\n"
            "ANNUAL THREAT ASSESSMENT\n"
            "OF THE INTELLIGENCE COMMUNITY\n"
            "February 2022\n"
            "UNCLASSIFIED"
        )
        assert is_structural_chunk(cover) is True


class TestBannerOnlyPage:
    def test_pure_banner_page_is_a_cover(self):
        assert is_structural_chunk("UNCLASSIFIED") is True
        assert is_structural_chunk("UNCLASSIFIED\nUNCLASSIFIED//FOUO") is True

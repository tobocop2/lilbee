"""``PciAddress`` is the one identity for a GPU: one parser, one written form."""

from __future__ import annotations

import pytest

from lilbee.providers.fleet.pci import PciAddress

NO_BREAK_SPACE = chr(0xA0)


class TestParse:
    @pytest.mark.parametrize(
        ("text", "written"),
        [
            pytest.param("0000:01:00.0", "0000:01:00.0", id="full"),
            pytest.param("01:00.0", "0000:01:00.0", id="no-domain"),
            pytest.param("0000:0A:1F.7", "0000:0a:1f.7", id="upper-case"),
            pytest.param("00000000:01:00.0", "0000:01:00.0", id="nvidia-smi-eight-digit-domain"),
            pytest.param("10000:e0:06.0", "10000:e0:06.0", id="vmd-domain-wider-than-four"),
            pytest.param("  0000:03:00.0\n", "0000:03:00.0", id="surrounding-space"),
            pytest.param("ffffffff:ff:1f.7", "ffffffff:ff:1f.7", id="every-field-at-its-limit"),
        ],
    )
    def test_accepted_forms_have_one_written_form(self, text: str, written: str) -> None:
        assert str(PciAddress.parse(text)) == written

    def test_a_no_break_space_around_the_text_is_stripped(self) -> None:
        padded = f"{NO_BREAK_SPACE}0000:03:00.0{NO_BREAK_SPACE}"

        assert str(PciAddress.parse(padded)) == "0000:03:00.0"

    @pytest.mark.parametrize(
        "text",
        [
            pytest.param("", id="empty"),
            pytest.param("GPU-aaaaaaaa-0000", id="uuid"),
            pytest.param("0000:01:00", id="no-function"),
            pytest.param("0000:01:00.8", id="function-above-seven"),
            pytest.param("0000:01:20.0", id="device-above-1f"),
            pytest.param("0000:1:00.0", id="one-digit-bus"),
            pytest.param("0:01:00.0", id="one-digit-domain"),
            pytest.param("00:01:00.0", id="two-digit-domain"),
            pytest.param("000:01:00.0", id="three-digit-domain"),
            pytest.param("000000000:01:00.0", id="nine-digit-domain"),
            pytest.param("0000:0g:00.0", id="not-hex"),
            pytest.param("0000:01:00.0-v1", id="virtual-device-suffix"),
            pytest.param("0000-01-00.0", id="dashes"),
        ],
    )
    def test_rejects_text_that_is_not_an_address(self, text: str) -> None:
        with pytest.raises(ValueError, match="PCI"):
            PciAddress.parse(text)

    def test_case_and_domain_forms_name_the_same_address(self) -> None:
        assert PciAddress.parse("00000000:0B:00.0") == PciAddress.parse("0000:0b:00.0")
        assert PciAddress.parse("0b:00.0") == PciAddress.parse("0000:0b:00.0")

    def test_different_functions_are_different_addresses(self) -> None:
        assert PciAddress.parse("0000:01:00.0") != PciAddress.parse("0000:01:00.1")

    def test_is_usable_as_a_dictionary_key(self) -> None:
        by_address = {PciAddress.parse("0000:01:00.0"): "first"}

        assert by_address[PciAddress.parse("00000000:01:00.0")] == "first"


class TestRange:
    def test_a_value_at_every_upper_limit_builds(self) -> None:
        limit = PciAddress(0xFFFF_FFFF, 0xFF, 0x1F, 7)

        assert limit == PciAddress.parse("ffffffff:ff:1f.7")
        assert str(limit) == "ffffffff:ff:1f.7"

    @pytest.mark.parametrize(
        ("field", "args"),
        [
            pytest.param("domain", (0x1_0000_0000, 0, 0, 0), id="domain"),
            pytest.param("bus", (0, 0x100, 0, 0), id="bus"),
            pytest.param("device", (0, 0, 0x20, 0), id="device"),
            pytest.param("function", (0, 0, 0, 8), id="function"),
            pytest.param("domain", (-1, 0, 0, 0), id="negative"),
        ],
    )
    def test_a_value_out_of_range_cannot_be_built(
        self, field: str, args: tuple[int, int, int, int]
    ) -> None:
        with pytest.raises(ValueError, match=f"PCI {field} out of range"):
            PciAddress(*args)

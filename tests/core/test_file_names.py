"""Which names count as one plain file name on every platform."""

from __future__ import annotations

import pytest

from lilbee.core.file_names import is_device_name, is_plain_file_name


@pytest.mark.parametrize(
    "name", ["NUL", "nul.txt", "Com1.tar.gz", "lpt9", "COM¹.md", "conin$", "aux .txt"]
)
def test_a_device_name_is_found_in_any_case_and_with_any_suffix(name):
    assert is_device_name(name)
    assert not is_plain_file_name(name)


@pytest.mark.parametrize("name", ["console.txt", "com.txt", "com10.txt", "a.nul", "nul-1.txt"])
def test_a_name_that_only_resembles_a_device_is_plain(name):
    assert not is_device_name(name)
    assert is_plain_file_name(name)


@pytest.mark.parametrize("name", ["notes.txt", ".hidden", "a b (2).v1.txt", "~", "été.txt", "..a"])
def test_a_plain_name(name):
    assert is_plain_file_name(name)


@pytest.mark.parametrize(
    "name",
    ["", " ", ".", "..", ". .", "a/b", "/a", "a/", "a\\b", "C:a", "a:b", "a\0", "a\n", "a\x7f"],
)
def test_a_name_that_is_not_plain(name):
    assert not is_plain_file_name(name)

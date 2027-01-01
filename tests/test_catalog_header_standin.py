"""Tests for catalog.header_standin: a sparse local copy of a remote GGUF header."""

from __future__ import annotations

import ctypes
import io
import logging
import struct
import sys
import types
from collections.abc import Callable, Iterator
from pathlib import Path
from unittest.mock import Mock

import httpx
import pytest

from lilbee.catalog import header_standin
from lilbee.catalog.header_probe import UnsoundHeaderError
from lilbee.catalog.header_standin import (
    ByteBudget,
    CutShortHeaderError,
    HeaderUnreadError,
    fetch_header,
    sparse_standin,
)

_SIZE = 3 * 1024**3
# A fake system answers for the disk, so the file can take its whole size there.
_SMALL_SIZE = 1024**2
_URL = "https://example.test/model.gguf"


@pytest.fixture(autouse=True)
def _log_each_step(caplog: pytest.LogCaptureFixture) -> None:
    """A failed test shows the step that gave no stand-in."""
    caplog.set_level(logging.DEBUG, logger=header_standin.__name__)


def _text(value: bytes) -> bytes:
    return struct.pack("<Q", len(value)) + value


def _gguf(dim: int = 4, padding: int = 0, tensor_type: int = 0) -> bytes:
    """A header with one tensor of *dim* values and a string of *padding* bytes."""
    head = b"GGUF" + struct.pack("<IQQ", 3, 1, 1)
    head += _text(b"general.name") + struct.pack("<I", 8) + _text(b"x" * padding)
    tensor = _text(b"t") + struct.pack("<IQIQ", 1, dim, tensor_type, 0)
    return head + tensor


def _serve(monkeypatch: pytest.MonkeyPatch, body: bytes, status: int = 206) -> list[dict]:
    """Serve *body* for every request and record the request headers."""
    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(dict(request.headers))
        return httpx.Response(status, content=body)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    monkeypatch.setattr(httpx, "stream", client.stream)
    return seen


def test_fetch_returns_the_header_without_the_weights(monkeypatch: pytest.MonkeyPatch) -> None:
    header = _gguf()
    seen = _serve(monkeypatch, header + b"\x01" * 5000)
    assert fetch_header(_URL, _SIZE) == header
    assert seen[0]["range"].startswith("bytes=0-")


def test_fetch_sends_the_given_token(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = _serve(monkeypatch, _gguf())
    fetch_header(_URL, _SIZE, headers={"Authorization": "Bearer abc"})
    assert seen[0]["authorization"] == "Bearer abc"


def test_fetch_reads_a_header_longer_than_one_step(monkeypatch: pytest.MonkeyPatch) -> None:
    header = _gguf(padding=5 * 1024**2)
    _serve(monkeypatch, header + b"\x01" * 10)
    assert fetch_header(_URL, _SIZE) == header


@pytest.mark.parametrize(
    "body",
    [_gguf()[:40], b"GGUF" + struct.pack("<IQQ", 3, 2**63, 2**63), b"GG"],
    ids=["cut", "huge-counts", "tiny"],
)
def test_fetch_gives_none_for_a_header_that_stops_short(
    monkeypatch: pytest.MonkeyPatch, body: bytes
) -> None:
    _serve(monkeypatch, body)
    assert fetch_header(_URL, _SIZE) is None


@pytest.mark.parametrize(
    "body",
    [
        _gguf(dim=2**62),
        b"GGUF" + struct.pack("<IQQ", 9, 0, 0),
        _gguf(tensor_type=9999),
    ],
    ids=["claims-more-than-the-file", "unknown-version", "unknown-tensor-type"],
)
def test_fetch_stops_at_once_on_an_unsound_header(
    monkeypatch: pytest.MonkeyPatch, body: bytes
) -> None:
    _serve(monkeypatch, body)
    with pytest.raises(UnsoundHeaderError):
        fetch_header(_URL, _SIZE)


@pytest.mark.parametrize("size", [0, -1, 2**50])
def test_fetch_refuses_an_impossible_size_without_a_request(
    monkeypatch: pytest.MonkeyPatch, size: int
) -> None:
    seen = _serve(monkeypatch, _gguf())
    assert fetch_header(_URL, size) is None
    assert not seen


def test_fetch_stops_at_the_byte_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(header_standin, "_MAX_HEADER_BYTES", 64)
    _serve(monkeypatch, _gguf(padding=4096))
    with pytest.raises(UnsoundHeaderError):
        fetch_header(_URL, _SIZE)


def test_fetch_stops_at_the_time_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    ticks: Callable[[], float] = iter([0.0, 1000.0, 2000.0]).__next__
    monkeypatch.setattr(header_standin.time, "monotonic", ticks)
    _serve(monkeypatch, _gguf())
    with pytest.raises(HeaderUnreadError):
        fetch_header(_URL, _SIZE)


@pytest.mark.parametrize("status", [408, 429, 500, 503])
def test_fetch_raises_for_a_status_that_can_pass(
    monkeypatch: pytest.MonkeyPatch, status: int
) -> None:
    _serve(monkeypatch, b"", status=status)
    with pytest.raises(HeaderUnreadError):
        fetch_header(_URL, _SIZE)


def test_fetch_gives_none_for_a_refused_request(monkeypatch: pytest.MonkeyPatch) -> None:
    _serve(monkeypatch, b"<html>The model is private, sign in.</html>", status=401)
    assert fetch_header(_URL, _SIZE) is None


def test_fetch_gives_none_for_a_web_page_in_place_of_the_file(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _serve(monkeypatch, b"<html>Too many requests, try again later.</html>", status=200)
    assert fetch_header(_URL, _SIZE) is None


def test_the_bytes_of_a_header_count_against_the_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    body = _gguf()
    seen = _serve(monkeypatch, body)
    budget = ByteBudget(len(body))

    assert fetch_header(_URL, _SIZE, budget=budget) == body
    assert budget.remaining == 0
    assert fetch_header(_URL, _SIZE, budget=budget) is None
    assert len(seen) == 1


def test_fetch_raises_with_no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def _raise(*args: object, **kwargs: object) -> Iterator[None]:
        raise httpx.ConnectError("offline")

    monkeypatch.setattr(httpx, "stream", _raise)
    with pytest.raises(HeaderUnreadError):
        fetch_header(_URL, _SIZE)


def test_standin_has_the_true_size_and_little_on_disk(tmp_path: Path) -> None:
    header = _gguf()
    with sparse_standin(header, _SIZE, tmp_path / "cache") as path:
        assert path is not None
        assert path.stat().st_size == _SIZE
        assert header_standin._allocated_bytes(path) < 1024**2
        with path.open("rb") as handle:
            assert handle.read(len(header)) == header
    assert not path.exists()


def test_standin_name_is_not_a_model_name(tmp_path: Path) -> None:
    with sparse_standin(_gguf(), _SIZE, tmp_path) as path:
        assert path is not None
        assert path.suffix == ".standin"
        assert not list(tmp_path.rglob("*.gguf"))


def test_two_standins_of_one_model_are_two_files(tmp_path: Path) -> None:
    with sparse_standin(_gguf(), _SIZE, tmp_path) as first:
        with sparse_standin(_gguf(), _SIZE, tmp_path) as second:
            assert first != second
        assert first is not None and first.exists()


def test_no_large_file_where_the_file_system_is_not_sparse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    sizes: list[int] = []

    def _all_allocated(path: Path) -> int:
        sizes.append(path.stat().st_size)
        return path.stat().st_size

    monkeypatch.setattr(header_standin, "_allocated_bytes", _all_allocated)
    with sparse_standin(_gguf(), _SIZE, tmp_path) as path:
        assert path is None
    assert max(sizes) <= header_standin._SPARSE_PROBE_BYTES
    assert f"take {max(sizes)} bytes on disk" in caplog.text
    assert not list(tmp_path.iterdir())


def test_a_standin_that_grew_is_removed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def _large_only_for_the_model(path: Path) -> int:
        return _SIZE if path.stat().st_size == _SIZE else 0

    monkeypatch.setattr(header_standin, "_allocated_bytes", _large_only_for_the_model)
    with sparse_standin(_gguf(), _SIZE, tmp_path) as path:
        assert path is None
    assert not list(tmp_path.iterdir())


def test_an_unwritable_folder_gives_no_standin(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    blocker = tmp_path / "file"
    blocker.write_text("x", encoding="utf-8")
    with sparse_standin(_gguf(), _SIZE, blocker / "cache") as path:
        assert path is None
    assert "takes no file" in caplog.text


def test_a_header_as_long_as_its_file_stays_whole(tmp_path: Path) -> None:
    header = _gguf()
    with sparse_standin(header, len(header), tmp_path) as path:
        assert path is not None
        assert path.read_bytes() == header


def _record_writes(monkeypatch: pytest.MonkeyPatch) -> tuple[list[int], list[int]]:
    """The lengths of all writes, and the sizes of all truncate() calls; the trial file is small."""
    written: list[int] = []
    truncated: list[int] = []
    monkeypatch.setattr(header_standin, "_SPARSE_PROBE_BYTES", _SMALL_SIZE)

    class _Recorder(io.BufferedWriter):
        def write(self, data: bytes) -> int:
            written.append(len(data))
            return super().write(data)

        def truncate(self, size: int | None = None) -> int:
            assert size == _SMALL_SIZE
            truncated.append(size)
            return super().truncate(_SMALL_SIZE)

    monkeypatch.setattr(
        Path, "open", lambda path, mode: _Recorder(io.FileIO(path, mode.strip("b")))
    )
    return written, truncated


def test_no_byte_is_written_past_the_header(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On APFS a byte written past the end can put the whole gap on disk."""
    monkeypatch.setattr(header_standin.sys, "platform", "darwin")
    monkeypatch.setattr(header_standin, "_allocated_bytes", lambda path: 0)
    header = _gguf()
    with monkeypatch.context() as patched:
        written, truncated = _record_writes(patched)
        with sparse_standin(header, _SMALL_SIZE, tmp_path) as path:
            assert path is not None
            assert path.stat().st_size == _SMALL_SIZE
    assert sum(written) == len(header)
    assert truncated[-1] == _SMALL_SIZE


def test_fetch_stops_reading_once_the_header_is_whole(monkeypatch: pytest.MonkeyPatch) -> None:
    header = _gguf(padding=5 * 1024**2)
    step = 1024**2
    served: list[int] = []

    def _chunks() -> Iterator[bytes]:
        blob = header + b"\x01" * (20 * step)
        for start in range(0, len(blob), step):
            served.append(start)
            yield blob[start : start + step]

    client = httpx.Client(
        transport=httpx.MockTransport(lambda request: httpx.Response(206, content=_chunks()))
    )
    monkeypatch.setattr(httpx, "stream", client.stream)
    assert fetch_header(_URL, _SIZE) == header
    assert len(served) < 12


def test_a_write_error_gives_no_standin(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def _full_disk(path: Path) -> int:
        raise OSError("no space")

    monkeypatch.setattr(header_standin, "_allocated_bytes", _full_disk)
    with sparse_standin(_gguf(), _SIZE, tmp_path) as path:
        assert path is None
    assert not list(tmp_path.iterdir())


def _fake_windows(
    monkeypatch: pytest.MonkeyPatch, allocated: tuple[int, int], done: int = 1
) -> list[int]:
    """Put a fake Windows API in place and record each control code sent."""
    codes: list[int] = []

    class _Kernel:
        def DeviceIoControl(self, handle: object, code: int, *rest: object) -> int:
            codes.append(code)
            return done

        def GetCompressedFileSizeW(self, path: str, high: object) -> int:
            high._obj.value = allocated[0]
            return allocated[1]

    fake_msvcrt = types.SimpleNamespace(get_osfhandle=lambda descriptor: descriptor)
    monkeypatch.setattr(header_standin.sys, "platform", "win32")
    monkeypatch.setitem(sys.modules, "msvcrt", fake_msvcrt)
    monkeypatch.setattr(ctypes, "windll", types.SimpleNamespace(kernel32=_Kernel()), raising=False)
    monkeypatch.setattr(ctypes, "WinDLL", lambda *_a, **_k: _Kernel(), raising=False)
    monkeypatch.setattr(ctypes, "get_last_error", lambda: 5, raising=False)
    monkeypatch.setattr(ctypes, "WinError", lambda code: OSError(code, "refused"), raising=False)
    return codes


def test_windows_extends_the_file_without_truncate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On Windows truncate() writes every zero, and a written zero takes disk."""
    _fake_windows(monkeypatch, (0, 4096))
    header = _gguf()
    with monkeypatch.context() as patched:
        written, truncated = _record_writes(patched)
        with sparse_standin(header, _SMALL_SIZE, tmp_path) as path:
            assert path is not None
            assert path.stat().st_size == _SMALL_SIZE
    assert sum(written) == len(header) + 2
    assert truncated == []


def test_windows_sets_the_sparse_attribute(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    codes = _fake_windows(monkeypatch, (0, 4096))
    with sparse_standin(_gguf(), _SMALL_SIZE, tmp_path) as path:
        assert path is not None
    assert codes == [0x900C4, 0x900C4]


def test_windows_makes_no_standin_when_the_sparse_attribute_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    codes = _fake_windows(monkeypatch, (0, 4096), done=0)
    with sparse_standin(_gguf(), _SIZE, tmp_path) as path:
        assert path is None
    assert codes == [0x900C4]
    assert "refused" in caplog.text


def test_windows_reads_the_allocated_size_from_two_words(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake_windows(monkeypatch, (1, 2))
    assert header_standin._allocated_bytes(tmp_path) == (1 << 32) + 2


def test_other_systems_read_the_allocated_size_from_the_block_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    path = Mock(spec=Path)
    path.stat.return_value = types.SimpleNamespace(st_blocks=3)
    assert header_standin._allocated_bytes(path) == 3 * 512


def test_fetch_refuses_a_file_that_ends_inside_its_header(monkeypatch: pytest.MonkeyPatch) -> None:
    short = _gguf()[:40]
    _serve(monkeypatch, short)
    with pytest.raises(CutShortHeaderError, match="ends inside its header"):
        fetch_header(_URL, len(short))

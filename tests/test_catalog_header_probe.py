"""Unit tests for catalog.header_probe: the GGUF header fields a pull reads."""

from __future__ import annotations

import struct
from types import SimpleNamespace

import httpx
import pytest

from lilbee.catalog import header_probe
from lilbee.catalog.header_probe import GGUF_HEADER_PROBE_BYTES, probe_header
from tests._gguf_fixture import make_minimal_gguf


def test_probe_reads_architecture(monkeypatch: pytest.MonkeyPatch) -> None:
    blob = make_minimal_gguf("llama")
    monkeypatch.setattr(httpx, "get", lambda *a, **kw: httpx.Response(200, content=blob))
    assert probe_header("https://example.test/model.gguf").architecture == "llama"


def _gguf_arch_then_truncated_tokenizer(arch: str) -> bytes:
    """A header with general.architecture first, then a tokenizer string-array whose
    declared count is huge but whose bytes are cut off (as a real model's tokenizer
    arrays are by the Range-GET probe window)."""

    def gstr(s: bytes) -> bytes:
        return struct.pack("<Q", len(s)) + s

    blob = b"GGUF" + struct.pack("<I", 3)  # magic + version
    blob += struct.pack("<Q", 0)  # tensor_count
    blob += struct.pack("<Q", 2)  # kv_count
    # KV0: general.architecture = <arch> (value type 8 = STRING)
    blob += gstr(b"general.architecture") + struct.pack("<I", 8) + gstr(arch.encode())
    # KV1: tokenizer.ggml.tokens = ARRAY(STRING) declaring 151936 entries, then cut off.
    blob += gstr(b"tokenizer.ggml.tokens") + struct.pack("<I", 9)
    blob += struct.pack("<I", 8) + struct.pack("<Q", 151936)
    blob += gstr(b"only-one-token-then-truncated")
    return blob


def _kv(key: bytes, vtype: int, value: bytes) -> bytes:
    return struct.pack("<Q", len(key)) + key + struct.pack("<I", vtype) + value


def _gstr(s: bytes) -> bytes:
    return struct.pack("<Q", len(s)) + s


def _hdr(entries: list[bytes], kv_count: int | None = None) -> bytes:
    count = kv_count if kv_count is not None else len(entries)
    head = b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", 0) + struct.pack("<Q", count)
    return head + b"".join(entries)


class TestParseArchWalker:
    """The KV walker behind probe_header, exercised at the byte level."""

    def test_skips_scalar_string_and_array_values_before_arch(self) -> None:
        blob = _hdr(
            [
                _kv(b"general.quantization_version", 4, struct.pack("<I", 2)),  # uint32 scalar
                _kv(b"general.name", 8, _gstr(b"m")),  # string
                _kv(
                    b"x.list",
                    9,
                    struct.pack("<I", 4) + struct.pack("<Q", 2) + struct.pack("<II", 1, 2),
                ),
                _kv(b"general.architecture", 8, _gstr(b"qwen3")),
            ]
        )
        assert header_probe._parse_header(blob).architecture == "qwen3"

    def test_skips_string_array_before_arch(self) -> None:
        arr = struct.pack("<I", 8) + struct.pack("<Q", 2) + _gstr(b"a") + _gstr(b"bb")
        blob = _hdr(
            [
                _kv(b"x.strs", 9, arr),
                _kv(b"general.architecture", 8, _gstr(b"llama")),
            ]
        )
        assert header_probe._parse_header(blob).architecture == "llama"

    def test_truncated_mid_kv_returns_empty(self) -> None:
        blob = _hdr([_kv(b"general.name", 8, _gstr(b"m"))], kv_count=5)  # claims 5, only 1 present
        assert header_probe._parse_header(blob).architecture == ""

    def test_unknown_value_type_returns_empty(self) -> None:
        blob = _hdr([_kv(b"weird", 99, b"")], kv_count=1)  # arch never reached
        assert header_probe._parse_header(blob).architecture == ""

    def test_unknown_array_element_type_returns_empty(self) -> None:
        bad_arr = struct.pack("<I", 99) + struct.pack("<Q", 1)
        blob = _hdr([_kv(b"weird", 9, bad_arr)], kv_count=1)
        assert header_probe._parse_header(blob).architecture == ""

    def test_non_string_arch_returns_empty(self) -> None:
        blob = _hdr([_kv(b"general.architecture", 4, struct.pack("<I", 1))])
        assert header_probe._parse_header(blob).architecture == ""


def test_probe_reads_arch_before_truncated_tokenizer_array(monkeypatch: pytest.MonkeyPatch) -> None:
    """A real GGUF emits general.architecture first, then multi-megabyte tokenizer
    arrays that run past the probe window. The KV walker returns the arch without
    parsing those arrays, where gguf-py's GGUFReader chokes on the truncation and
    the arch-compat guard never fired (bb-ziks.43 end-to-end)."""
    blob = _gguf_arch_then_truncated_tokenizer("qwen3")
    monkeypatch.setattr(httpx, "get", lambda *a, **kw: httpx.Response(200, content=blob))
    assert probe_header("https://example.test/model.gguf").architecture == "qwen3"


def test_probe_handles_truncated_header(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(httpx, "get", lambda *a, **kw: httpx.Response(200, content=b"GGUF\x03"))
    assert probe_header("https://example.test/model.gguf").architecture == ""


def test_probe_handles_http_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(httpx, "get", lambda *a, **kw: httpx.Response(404, content=b""))
    assert probe_header("https://example.test/model.gguf").architecture == ""


def test_probe_handles_request_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def _raise(*a: object, **kw: object) -> httpx.Response:
        raise httpx.ConnectError("offline")

    monkeypatch.setattr(httpx, "get", _raise)
    assert probe_header("https://example.test/model.gguf").architecture == ""


def test_probe_sends_range_header(monkeypatch: pytest.MonkeyPatch) -> None:
    blob = make_minimal_gguf("llama")
    captured: dict[str, object] = {}

    def _capture(
        url: str, headers: dict[str, str], timeout: float, follow_redirects: bool = False
    ) -> httpx.Response:
        captured["headers"] = headers
        captured["follow_redirects"] = follow_redirects
        return httpx.Response(200, content=blob)

    monkeypatch.setattr(header_probe.httpx, "get", _capture)
    probe_header("https://example.test/model.gguf")
    assert captured["headers"]["Range"] == f"bytes=0-{GGUF_HEADER_PROBE_BYTES - 1}"
    # HF /resolve/ URLs 302 to the CDN; the probe must follow the redirect or it
    # reads the redirect notice instead of the GGUF header (bb-ziks.43).
    assert captured["follow_redirects"] is True


def test_probe_returns_empty_on_missing_arch_key(monkeypatch: pytest.MonkeyPatch) -> None:
    blob = b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", 0) + struct.pack("<Q", 0)
    monkeypatch.setattr(httpx, "get", lambda *a, **kw: httpx.Response(200, content=blob))
    assert probe_header("https://example.test/model.gguf").architecture == ""


def test_probe_returns_empty_on_non_string_arch_value(monkeypatch: pytest.MonkeyPatch) -> None:
    """If general.architecture exists but isn't a STRING type, probe returns empty."""
    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<I", 3)
    buf += struct.pack("<Q", 0)
    buf += struct.pack("<Q", 1)
    key = b"general.architecture"
    buf += struct.pack("<Q", len(key)) + key
    buf += struct.pack("<I", 4)
    buf += struct.pack("<I", 99)
    monkeypatch.setattr(httpx, "get", lambda *a, **kw: httpx.Response(200, content=bytes(buf)))
    assert probe_header("https://example.test/model.gguf").architecture == ""


def test_probe_skips_unrelated_kv_entries(monkeypatch: pytest.MonkeyPatch) -> None:
    """A KV pair before architecture is parsed and skipped without error."""
    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<I", 3)
    buf += struct.pack("<Q", 0)
    buf += struct.pack("<Q", 2)
    pre_key = b"general.quantization_version"
    buf += struct.pack("<Q", len(pre_key)) + pre_key
    buf += struct.pack("<I", 4)
    buf += struct.pack("<I", 2)
    arch_key = b"general.architecture"
    buf += struct.pack("<Q", len(arch_key)) + arch_key
    buf += struct.pack("<I", 8)
    val = b"qwen3"
    buf += struct.pack("<Q", len(val)) + val
    monkeypatch.setattr(httpx, "get", lambda *a, **kw: httpx.Response(200, content=bytes(buf)))
    assert probe_header("https://example.test/model.gguf").architecture == "qwen3"


def test_probe_handles_array_value_in_skip(monkeypatch: pytest.MonkeyPatch) -> None:
    """Array-valued KV pairs (e.g. tokenizer lists) are skipped without crashing."""
    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<I", 3)
    buf += struct.pack("<Q", 0)
    buf += struct.pack("<Q", 2)
    list_key = b"tokenizer.ggml.tokens"
    buf += struct.pack("<Q", len(list_key)) + list_key
    buf += struct.pack("<I", 9)
    buf += struct.pack("<I", 8)
    buf += struct.pack("<Q", 2)
    for token in (b"a", b"bb"):
        buf += struct.pack("<Q", len(token)) + token
    arch_key = b"general.architecture"
    buf += struct.pack("<Q", len(arch_key)) + arch_key
    buf += struct.pack("<I", 8)
    val = b"gemma3"
    buf += struct.pack("<Q", len(val)) + val
    monkeypatch.setattr(httpx, "get", lambda *a, **kw: httpx.Response(200, content=bytes(buf)))
    assert probe_header("https://example.test/model.gguf").architecture == "gemma3"


def test_probe_returns_empty_on_unknown_value_type_in_skip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unknown type tag in a skipped KV produces empty (not crash)."""
    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<I", 3)
    buf += struct.pack("<Q", 0)
    buf += struct.pack("<Q", 2)
    unk_key = b"weird"
    buf += struct.pack("<Q", len(unk_key)) + unk_key
    buf += struct.pack("<I", 99)
    arch_key = b"general.architecture"
    buf += struct.pack("<Q", len(arch_key)) + arch_key
    buf += struct.pack("<I", 8)
    val = b"llama"
    buf += struct.pack("<Q", len(val)) + val
    monkeypatch.setattr(httpx, "get", lambda *a, **kw: httpx.Response(200, content=bytes(buf)))
    assert probe_header("https://example.test/model.gguf").architecture == ""


class TestFileTypeGate:
    """``general.type`` is what separates model weights from a projector."""

    def test_reads_file_type_alongside_architecture(self, monkeypatch: pytest.MonkeyPatch) -> None:
        blob = make_minimal_gguf("clip", file_type="mmproj")
        monkeypatch.setattr(httpx, "get", lambda *a, **kw: httpx.Response(200, content=blob))
        header = probe_header("https://example.test/mmproj.gguf")
        assert (header.architecture, header.file_type) == ("clip", "mmproj")

    def test_projector_is_not_a_model(self) -> None:
        assert header_probe.GgufHeader(architecture="clip", file_type="mmproj").is_model is False

    def test_adapter_is_not_a_model(self) -> None:
        assert header_probe.GgufHeader(architecture="llama", file_type="adapter").is_model is False

    def test_declared_model_is_a_model(self) -> None:
        assert header_probe.GgufHeader(architecture="qwen35", file_type="model").is_model is True

    def test_header_without_the_key_stays_a_model(self) -> None:
        """GGUFs written before general.architecture gained a sibling type key omit it."""
        assert header_probe.GgufHeader(architecture="llama").is_model is True

    def test_unreadable_header_stays_a_model(self) -> None:
        """An empty header is not a verdict, so the candidate stays eligible."""
        assert header_probe.GgufHeader().is_model is True

    def test_first_declaration_of_a_key_wins(self) -> None:
        """A later re-declaration of a wanted key does not replace the first."""
        entries = [
            _kv(b"general.architecture", 8, _gstr(b"qwen35")),
            _kv(b"general.type", 8, _gstr(b"model")),
            _kv(b"general.type", 8, _gstr(b"mmproj")),
        ]
        header = header_probe._parse_header(_hdr(entries))
        assert (header.architecture, header.file_type) == ("qwen35", "model")

    def test_keeps_fields_read_before_a_truncated_array(self) -> None:
        """A tokenizer array running past the probe window does not lose the fields."""
        entries = [
            _kv(b"general.architecture", 8, _gstr(b"qwen35")),
            _kv(b"tokenizer.ggml.tokens", 9, struct.pack("<I", 8) + struct.pack("<Q", 151936)),
            _kv(b"general.type", 8, _gstr(b"model")),
        ]
        header = header_probe._parse_header(_hdr(entries))
        assert (header.architecture, header.file_type) == ("qwen35", "")


_GGUF_UINT32 = 4
_GGUF_INT32 = 5
_GGUF_UINT64 = 10
_GGUF_INT64 = 11


def _arch(name: bytes) -> bytes:
    return _kv(b"general.architecture", 8, _gstr(name))


def _experts(arch: bytes, count: int, vtype: int = _GGUF_UINT32) -> bytes:
    fmt = {_GGUF_UINT32: "<I", _GGUF_INT32: "<i", _GGUF_UINT64: "<Q", _GGUF_INT64: "<q"}[vtype]
    return _kv(arch + b".expert_count", vtype, struct.pack(fmt, count))


def _floats(count: int) -> bytes:
    """A float32 array entry of *count* values: ``4 * count`` bytes of padding."""
    return _kv(b"x.floats", 9, struct.pack("<I", 6) + struct.pack("<Q", count) + bytes(4 * count))


class TestExpertCount:
    """The expert count that tells a sparse model from a dense one."""

    def test_header_reads_the_tensor_count_and_the_block_count(self) -> None:
        blocks = _kv(b"qwen3moe.block_count", _GGUF_UINT32, struct.pack("<I", 41))
        entries = [_arch(b"qwen3moe"), blocks, _experts(b"qwen3moe", 128)]
        blob = b"GGUF" + struct.pack("<IQQ", 3, 753, len(entries)) + b"".join(entries)

        header = header_probe._parse_header(blob)

        assert (header.tensor_count, header.block_count, header.expert_count) == (753, 41, 128)

    @pytest.mark.parametrize(
        ("tensors", "reads", "blocks"), [(19, 2, 65), (753, 1, 0)], ids=["head", "model"]
    )
    def test_a_late_layer_count_is_read_only_for_a_file_of_few_tensors(
        self, tmp_path, monkeypatch: pytest.MonkeyPatch, tensors: int, reads: int, blocks: int
    ) -> None:
        entries = [
            _arch(b"qwen35"),
            _floats(header_probe.GGUF_HEADER_PROBE_BYTES),
            _kv(b"qwen35.block_count", _GGUF_UINT32, struct.pack("<I", 65)),
        ]
        blob = b"GGUF" + struct.pack("<IQQ", 3, tensors, len(entries)) + b"".join(entries)
        asked: list[int] = []

        def get(url: str, *, headers: dict[str, str], **_kwargs: object) -> object:
            end = int(headers["Range"].rsplit("-", 1)[1])
            asked.append(end)
            return SimpleNamespace(status_code=206, content=blob[: end + 1])

        monkeypatch.setattr(header_probe.httpx, "get", get)
        path = tmp_path / "head.gguf"
        path.write_bytes(blob)

        assert header_probe.probe_header("https://hub.test/head.gguf").block_count == blocks
        assert len(asked) == reads
        assert header_probe.local_header(path).block_count == blocks

    def test_a_failed_second_read_keeps_the_first(self, monkeypatch: pytest.MonkeyPatch) -> None:
        entries = [_arch(b"qwen35"), _floats(header_probe.GGUF_HEADER_PROBE_BYTES)]
        blob = b"GGUF" + struct.pack("<IQQ", 3, 19, len(entries)) + b"".join(entries)
        answers = [SimpleNamespace(status_code=206, content=blob[:65536])]
        answers.append(SimpleNamespace(status_code=503, content=b""))
        monkeypatch.setattr(header_probe.httpx, "get", lambda *_a, **_k: answers.pop(0))

        header = header_probe.probe_header("https://hub.test/head.gguf")

        assert (header.architecture, header.tensor_count, answers) == ("qwen35", 19, [])

    def test_header_reads_a_block_count_that_follows_the_expert_count(self) -> None:
        blocks = _kv(b"qwen3moe.block_count", _GGUF_UINT32, struct.pack("<I", 12))
        entries = [_arch(b"qwen3moe"), _experts(b"qwen3moe", 8), blocks]

        assert header_probe._parse_header(_hdr(entries)).block_count == 12

    def test_header_reads_expert_count_for_moe_arch(self) -> None:
        blob = _hdr([_arch(b"qwen3moe"), _experts(b"qwen3moe", 128)])
        header = header_probe._parse_header(blob)
        assert (header.architecture, header.expert_count) == ("qwen3moe", 128)
        assert header_probe.header_layout(header) is header_probe.ExpertLayout.SPARSE

    def test_header_without_expert_key_is_dense(self) -> None:
        header = header_probe._parse_header(_hdr([_arch(b"qwen3")]))
        assert header.expert_count == 0
        assert header_probe.header_layout(header) is header_probe.ExpertLayout.DENSE

    def test_a_zero_expert_count_is_dense(self) -> None:
        header = header_probe._parse_header(_hdr([_arch(b"llama"), _experts(b"llama", 0)]))
        assert header_probe.header_layout(header) is header_probe.ExpertLayout.DENSE

    @pytest.mark.parametrize("vtype", [_GGUF_UINT32, _GGUF_INT32, _GGUF_UINT64, _GGUF_INT64])
    def test_expert_count_is_read_from_every_integer_width(self, vtype: int) -> None:
        header = header_probe._parse_header(_hdr([_arch(b"llama"), _experts(b"llama", 8, vtype)]))
        assert header.expert_count == 8

    def test_expert_count_key_of_another_arch_ignored(self) -> None:
        blob = _hdr([_arch(b"qwen3"), _experts(b"mixtral", 8)])
        assert header_probe._parse_header(blob).expert_count == 0

    def test_expert_count_before_the_architecture_is_read(self) -> None:
        blob = _hdr([_experts(b"gpt-oss", 32), _arch(b"gpt-oss")])
        assert header_probe._parse_header(blob).expert_count == 32

    def test_a_text_valued_expert_count_is_skipped(self) -> None:
        blob = _hdr([_arch(b"llama"), _kv(b"llama.expert_count", 8, _gstr(b"8"))])
        assert header_probe._parse_header(blob).expert_count == 0

    def test_header_walk_continues_past_arch_and_type_to_expert_key(self) -> None:
        blob = _hdr(
            [
                _arch(b"qwen3moe"),
                _kv(b"general.type", 8, _gstr(b"model")),
                _kv(b"qwen3moe.block_count", 4, struct.pack("<I", 48)),
                _experts(b"qwen3moe", 128),
            ]
        )
        header = header_probe._parse_header(blob)
        assert (header.file_type, header.expert_count) == ("model", 128)

    def test_moe_header_with_expert_key_late_but_inside_window_reads_sparse(self) -> None:
        blob = _hdr([_arch(b"qwen3moe"), _floats(12000), _experts(b"qwen3moe", 128)])
        assert len(blob) < GGUF_HEADER_PROBE_BYTES
        assert header_probe._parse_header(blob).expert_count == 128

    def test_moe_header_with_expert_key_past_probe_window_reads_dense_when_arch_known(
        self,
    ) -> None:
        """The named gap: a window that ends before the key reads as no experts."""
        full = _hdr([_arch(b"qwen3moe"), _floats(30000), _experts(b"qwen3moe", 128)])
        header = header_probe._parse_header(full[:GGUF_HEADER_PROBE_BYTES])
        assert (header.architecture, header.expert_count) == ("qwen3moe", 0)
        assert header_probe.header_layout(header) is header_probe.ExpertLayout.DENSE

    def test_header_without_arch_in_window_is_unknown(self) -> None:
        blob = _hdr([_kv(b"general.name", 8, _gstr(b"m"))], kv_count=5)
        header = header_probe._parse_header(blob)
        assert header_probe.header_layout(header) is header_probe.ExpertLayout.UNKNOWN

    def test_truncated_header_before_expert_key_is_unknown_not_dense(self) -> None:
        """A header cut before the architecture reads UNKNOWN, never DENSE."""
        assert (
            header_probe.header_layout(header_probe._parse_header(b"GGUF"))
            is header_probe.ExpertLayout.UNKNOWN
        )

    def test_gguf_header_positional_fields_unchanged(self) -> None:
        header = header_probe.GgufHeader("llama", "model")
        assert (header.architecture, header.file_type, header.expert_count) == ("llama", "model", 0)

    def test_probe_header_reads_the_expert_count_from_a_range_get(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        blob = _hdr([_arch(b"gpt-oss"), _experts(b"gpt-oss", 32)])
        monkeypatch.setattr(httpx, "get", lambda *a, **kw: httpx.Response(200, content=blob))
        assert probe_header("https://example.test/m.gguf").expert_count == 32

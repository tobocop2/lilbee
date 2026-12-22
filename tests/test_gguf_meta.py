"""read_gguf_metadata robustness against corrupt/truncated GGUF headers."""

from __future__ import annotations

import hashlib
import json
import os
import struct
import subprocess
import sys
from pathlib import Path

import pytest

from lilbee.providers.gguf_meta import read_gguf_metadata, read_mmproj_projector_type
from tests._gguf_fixture import make_minimal_gguf
from tests._gguf_fixture import needs_gguf_parser as _needs_gguf_parser

# The tests marked _needs_gguf_parser hand real GGUF bytes to the engine's
# parser. With no parser the read yields no metadata, which is the answer a
# corrupt header is meant to produce, so each would pass for the wrong reason
# and skips instead. The mapping and the failure branches are covered against a
# stubbed parser in test_providers.py.


@pytest.mark.real_engine_resolution
@_needs_gguf_parser
def test_returns_metadata_for_valid_gguf(tmp_path: Path) -> None:
    f = tmp_path / "ok.gguf"
    f.write_bytes(make_minimal_gguf("llama"))
    meta = read_gguf_metadata(f)
    assert meta is not None
    assert meta.get("architecture") == "llama"


def _gguf_with_duplicate_key() -> bytes:
    """A parseable GGUF header carrying the same metadata key twice; GGUFReader
    raises KeyError ('Duplicate ... already in list') on the second one."""

    def gstr(s: bytes) -> bytes:
        return struct.pack("<Q", len(s)) + s

    blob = b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", 0) + struct.pack("<Q", 2)
    for _ in range(2):
        blob += gstr(b"general.name") + struct.pack("<I", 8) + gstr(b"x")
    return blob


@pytest.mark.parametrize(
    ("label", "data"),
    [
        # version + counts cut off mid-read -> ValueError from the gguf reader.
        ("truncated", b"GGUF" + b"\x03\x00\x00\x00" + b"\x01\x00"),
        # bad magic -> ValueError.
        ("bad_magic", b"XXXX" + b"\x00" * 40),
        # magic only, no count/field table -> IndexError from the gguf reader.
        ("magic_only", b"GGUF"),
    ],
)
@pytest.mark.real_engine_resolution
@_needs_gguf_parser
def test_returns_none_for_corrupt_header(tmp_path: Path, label: str, data: bytes) -> None:
    """A corrupt-but-parseable GGUF must yield None across the parser's failure
    modes (ValueError, IndexError, and the duplicate-key KeyError are all
    observed), not a raw error that would abort the whole fleet build (bb-7jg1.15)."""
    f = tmp_path / f"{label}.gguf"
    f.write_bytes(data)
    assert read_gguf_metadata(f) is None


class TestMetadataDiskCache:
    """The parse costs ~60s for a multi-GB model, so it must survive the process."""

    def _isolate(self, monkeypatch, tmp_path):
        from lilbee.providers import gguf_meta

        monkeypatch.setattr("lilbee.core.system.default_cache_dir", lambda: tmp_path)
        gguf_meta._METADATA_CACHE.clear()
        return gguf_meta

    def test_second_process_reads_the_disk_cache_instead_of_reparsing(
        self, monkeypatch, tmp_path
    ) -> None:
        gguf_meta = self._isolate(monkeypatch, tmp_path)
        model = tmp_path / "m.gguf"
        model.write_bytes(b"GGUF" + b"x" * 28)
        calls: list[str] = []

        def fake_parse(path):
            calls.append(str(path))
            return {"context_length": "4096"}

        monkeypatch.setattr(gguf_meta, "_read_gguf_metadata_uncached", fake_parse)
        assert gguf_meta.read_gguf_metadata(model) == {"context_length": "4096"}
        assert len(calls) == 1

        # A fresh process: in-memory cache gone, disk entry still there.
        gguf_meta._METADATA_CACHE.clear()
        assert gguf_meta.read_gguf_metadata(model) == {"context_length": "4096"}
        assert len(calls) == 1, "re-parsed despite a usable disk cache"

    def test_a_changed_file_is_re_read(self, monkeypatch, tmp_path) -> None:
        gguf_meta = self._isolate(monkeypatch, tmp_path)
        model = tmp_path / "m.gguf"
        model.write_bytes(b"GGUF" + b"x" * 28)
        calls: list[str] = []
        monkeypatch.setattr(
            gguf_meta,
            "_read_gguf_metadata_uncached",
            lambda p: (calls.append(str(p)), {"context_length": str(len(calls))})[1],
        )
        gguf_meta.read_gguf_metadata(model)
        gguf_meta._METADATA_CACHE.clear()
        model.write_bytes(b"GGUF" + b"y" * 60)  # different size + mtime -> different key
        gguf_meta.read_gguf_metadata(model)
        assert len(calls) == 2

    @pytest.mark.parametrize(
        ("fixed", "keep_mtime"),
        [(b"GGUF" + b"x" * 28, False), (b"GGUF" + b"x" * 60, True)],
        ids=["same-size-new-mtime", "new-size-same-mtime"],
    )
    @pytest.mark.parametrize("fresh_process", [False, True], ids=["memory", "disk"])
    def test_a_file_fixed_in_place_reads_again_after_it_was_cached_as_empty(
        self, monkeypatch, tmp_path, fixed: bytes, keep_mtime: bool, fresh_process: bool
    ) -> None:
        gguf_meta = self._isolate(monkeypatch, tmp_path)
        model = tmp_path / "m.gguf"
        model.write_bytes(b"XXXX" + b"x" * 28)
        broken_mtime = model.stat().st_mtime_ns

        def parse(path):
            ok = path.read_bytes().startswith(b"GGUF")
            return {"context_length": "4096"} if ok else None

        monkeypatch.setattr(gguf_meta, "_read_gguf_metadata_uncached", parse)
        assert gguf_meta.read_gguf_metadata(model) is None
        if fresh_process:
            gguf_meta._METADATA_CACHE.clear()
        model.write_bytes(fixed)
        bumped = broken_mtime if keep_mtime else broken_mtime + 5_000_000_000
        os.utime(model, ns=(bumped, bumped))
        assert gguf_meta.read_gguf_metadata(model) == {"context_length": "4096"}

    def test_a_file_cached_as_empty_stays_empty_while_it_is_unchanged(
        self, monkeypatch, tmp_path
    ) -> None:
        gguf_meta = self._isolate(monkeypatch, tmp_path)
        model = tmp_path / "m.gguf"
        model.write_bytes(b"XXXX" + b"x" * 28)
        calls: list[str] = []
        monkeypatch.setattr(
            gguf_meta, "_read_gguf_metadata_uncached", lambda p: calls.append(str(p))
        )
        assert gguf_meta.read_gguf_metadata(model) is None
        assert gguf_meta.read_gguf_metadata(model) is None
        assert len(calls) == 1

    def test_a_corrupt_cache_entry_falls_back_to_parsing(self, monkeypatch, tmp_path) -> None:
        gguf_meta = self._isolate(monkeypatch, tmp_path)
        model = tmp_path / "m.gguf"
        model.write_bytes(b"GGUF" + b"x" * 28)
        calls: list[str] = []
        monkeypatch.setattr(
            gguf_meta,
            "_read_gguf_metadata_uncached",
            lambda p: (calls.append(str(p)), {"context_length": "4096"})[1],
        )
        gguf_meta.read_gguf_metadata(model)
        gguf_meta._METADATA_CACHE.clear()
        for entry in (tmp_path / "gguf-meta").glob("*.json"):
            entry.write_text("{not json", encoding="utf-8")
        assert gguf_meta.read_gguf_metadata(model) == {"context_length": "4096"}
        assert len(calls) == 2  # corrupt entry ignored, parsed again

    def test_a_file_with_no_metadata_is_cached_too(self, monkeypatch, tmp_path) -> None:
        gguf_meta = self._isolate(monkeypatch, tmp_path)
        model = tmp_path / "m.gguf"
        model.write_bytes(b"GGUF" + b"x" * 28)
        calls: list[str] = []
        monkeypatch.setattr(
            gguf_meta, "_read_gguf_metadata_uncached", lambda p: (calls.append(str(p)), None)[1]
        )
        assert gguf_meta.read_gguf_metadata(model) is None
        gguf_meta._METADATA_CACHE.clear()
        assert gguf_meta.read_gguf_metadata(model) is None
        assert len(calls) == 1, "an unparseable file re-parsed instead of using the cached miss"

    def test_a_wrong_shaped_cache_entry_is_ignored(self, monkeypatch, tmp_path) -> None:
        """Valid JSON of the wrong shape must not be served as metadata."""
        gguf_meta = self._isolate(monkeypatch, tmp_path)
        model = tmp_path / "m.gguf"
        model.write_bytes(b"GGUF" + b"x" * 28)
        calls: list[str] = []
        monkeypatch.setattr(
            gguf_meta,
            "_read_gguf_metadata_uncached",
            lambda p: (calls.append(str(p)), {"context_length": "4096"})[1],
        )
        gguf_meta.read_gguf_metadata(model)
        gguf_meta._METADATA_CACHE.clear()
        for entry in (tmp_path / "gguf-meta").glob("*.json"):
            entry.write_text('{"metadata": {"ctx": 4096}}', encoding="utf-8")  # int, not str
        assert gguf_meta.read_gguf_metadata(model) == {"context_length": "4096"}
        assert len(calls) == 2

    def test_a_payload_without_the_metadata_key_is_ignored(self, monkeypatch, tmp_path) -> None:
        gguf_meta = self._isolate(monkeypatch, tmp_path)
        model = tmp_path / "m.gguf"
        model.write_bytes(b"GGUF" + b"x" * 28)
        calls: list[str] = []
        monkeypatch.setattr(
            gguf_meta,
            "_read_gguf_metadata_uncached",
            lambda p: (calls.append(str(p)), {"context_length": "4096"})[1],
        )
        gguf_meta.read_gguf_metadata(model)
        gguf_meta._METADATA_CACHE.clear()
        for entry in (tmp_path / "gguf-meta").glob("*.json"):
            entry.write_text('{"other": 1}', encoding="utf-8")
        assert gguf_meta.read_gguf_metadata(model) == {"context_length": "4096"}
        assert len(calls) == 2

    def test_no_usable_state_dir_falls_back_to_parsing(self, monkeypatch, tmp_path) -> None:
        """With nowhere to cache, reads still work -- they just re-parse."""
        gguf_meta = self._isolate(monkeypatch, tmp_path)
        monkeypatch.setattr(gguf_meta, "_disk_cache_file", lambda _key: None)
        model = tmp_path / "m.gguf"
        model.write_bytes(b"GGUF" + b"x" * 28)
        calls: list[str] = []
        monkeypatch.setattr(
            gguf_meta,
            "_read_gguf_metadata_uncached",
            lambda p: (calls.append(str(p)), {"context_length": "4096"})[1],
        )
        assert gguf_meta.read_gguf_metadata(model) == {"context_length": "4096"}
        gguf_meta._METADATA_CACHE.clear()
        assert gguf_meta.read_gguf_metadata(model) == {"context_length": "4096"}
        assert len(calls) == 2  # nothing persisted, so the second read re-parses


class TestParserAbsenceIsNotCached:
    """A read the parser never answered must not become "this file has no metadata"."""

    _PAYLOAD = json.dumps(
        {
            "header": {
                "metadataKV": [
                    {"key": "general.architecture", "valueType": 8, "value": "bert"},
                    {"key": "bert.embedding_length", "valueType": 4, "value": 1024},
                ]
            }
        }
    )

    def _model(self, monkeypatch, tmp_path):
        from lilbee.providers import gguf_meta

        monkeypatch.setattr("lilbee.core.system.default_cache_dir", lambda: tmp_path / "cache")
        self._new_process(gguf_meta)
        model = tmp_path / "m.gguf"
        model.write_bytes(b"GGUF" + b"x" * 28)
        return gguf_meta, model

    @staticmethod
    def _new_process(gguf_meta) -> None:
        """Empty every in-memory record, as a fresh process starts with."""
        gguf_meta._METADATA_CACHE.clear()
        gguf_meta._UNANSWERED.clear()

    @staticmethod
    def _no_parser(monkeypatch) -> None:
        def missing():
            raise FileNotFoundError("no gguf-parser")

        monkeypatch.setattr("lilbee.providers.fleet.binary.resolve_gguf_parser", missing)

    def _parser(self, monkeypatch, runner) -> list[object]:
        spawns: list[object] = []

        def run(*args, **kwargs):
            spawns.append(args)
            return runner()

        monkeypatch.setattr(
            "lilbee.providers.fleet.binary.resolve_gguf_parser", lambda: Path("/fake/gguf-parser")
        )
        monkeypatch.setattr("lilbee.providers.fleet.proc.run_bounded", run)
        return spawns

    def test_a_new_process_reads_a_file_the_last_one_found_no_parser_for(
        self, monkeypatch, tmp_path
    ) -> None:
        gguf_meta, model = self._model(monkeypatch, tmp_path)
        self._no_parser(monkeypatch)
        assert gguf_meta.read_gguf_metadata(model) is None
        self._parser(monkeypatch, lambda: (self._PAYLOAD, 0))
        # A new process: nothing may have been written to disk.
        self._new_process(gguf_meta)
        assert gguf_meta.read_gguf_metadata(model) == {
            "architecture": "bert",
            "embedding_length": "1024",
        }

    def test_one_lookup_per_process_until_an_install_and_no_disk_entry(
        self, monkeypatch, tmp_path
    ) -> None:
        gguf_meta, model = self._model(monkeypatch, tmp_path)
        lookups: list[int] = []

        def missing():
            lookups.append(1)
            raise FileNotFoundError("no gguf-parser")

        monkeypatch.setattr("lilbee.providers.fleet.binary.resolve_gguf_parser", missing)
        assert gguf_meta.read_gguf_metadata(model) is None
        assert gguf_meta.read_gguf_metadata(model) is None
        assert len(lookups) == 1
        assert list((tmp_path / "cache").rglob("*.json")) == []

    def test_forgetting_unanswered_reads_keeps_the_parser_answers(
        self, monkeypatch, tmp_path
    ) -> None:
        gguf_meta, model = self._model(monkeypatch, tmp_path)
        other = tmp_path / "other.gguf"
        other.write_bytes(b"GGUF" + b"y" * 28)
        spawns = self._parser(monkeypatch, lambda: ("", 1))
        assert gguf_meta.read_gguf_metadata(model) is None  # the parser's own answer
        self._no_parser(monkeypatch)
        assert gguf_meta.read_gguf_metadata(other) is None  # no parser to ask
        gguf_meta.forget_unanswered_reads()
        self._parser(monkeypatch, lambda: (self._PAYLOAD, 0))
        assert gguf_meta.read_gguf_metadata(other) == {
            "architecture": "bert",
            "embedding_length": "1024",
        }
        assert gguf_meta.read_gguf_metadata(model) is None  # still the cached answer
        assert len(spawns) == 1

    def test_parser_that_times_out_is_asked_again(self, monkeypatch, tmp_path) -> None:
        gguf_meta, model = self._model(monkeypatch, tmp_path)

        def timeout():
            raise subprocess.TimeoutExpired("gguf-parser", 60)

        spawns = self._parser(monkeypatch, timeout)
        assert gguf_meta.read_gguf_metadata(model) is None
        self._new_process(gguf_meta)
        self._parser(monkeypatch, lambda: (self._PAYLOAD, 0))
        assert gguf_meta.read_gguf_metadata(model) == {
            "architecture": "bert",
            "embedding_length": "1024",
        }
        assert len(spawns) == 1

    def test_parser_exit_with_an_error_is_cached(self, monkeypatch, tmp_path) -> None:
        gguf_meta, model = self._model(monkeypatch, tmp_path)
        spawns = self._parser(monkeypatch, lambda: ("", 1))
        assert gguf_meta.read_gguf_metadata(model) is None
        gguf_meta._METADATA_CACHE.clear()
        assert gguf_meta.read_gguf_metadata(model) is None
        assert len(spawns) == 1

    def test_unreadable_parser_output_is_cached(self, monkeypatch, tmp_path) -> None:
        gguf_meta, model = self._model(monkeypatch, tmp_path)
        spawns = self._parser(monkeypatch, lambda: ("not json", 0))
        assert gguf_meta.read_gguf_metadata(model) is None
        assert gguf_meta.read_gguf_metadata(model) is None
        assert len(spawns) == 1

    def test_entries_without_the_tokenizer_fields_are_ignored(self, monkeypatch, tmp_path) -> None:
        gguf_meta, model = self._model(monkeypatch, tmp_path)
        stat = model.stat()
        key = (str(model), stat.st_mtime_ns, stat.st_size)
        stale = gguf_meta._disk_cache_file(key)
        assert stale is not None
        # Version 3 is the last reader that did not record the rerank pair layout.
        digest = hashlib.sha256("\0".join(str(p) for p in (3, *key)).encode()).hexdigest()
        stale.parent.mkdir(parents=True, exist_ok=True)
        old = '{"metadata": {"architecture": "stale"}}'
        (stale.parent / f"{digest}.json").write_text(old, encoding="utf-8")
        self._parser(monkeypatch, lambda: (self._PAYLOAD, 0))
        assert gguf_meta.read_gguf_metadata(model)["architecture"] == "bert"

    def test_a_version_4_entry_without_the_sampling_fields_is_read_again(
        self, monkeypatch, tmp_path
    ) -> None:
        gguf_meta, model = self._model(monkeypatch, tmp_path)
        stat = model.stat()
        key = (str(model), stat.st_mtime_ns, stat.st_size)
        stale = gguf_meta._disk_cache_file(key)
        assert stale is not None
        # Version 4 is the last reader that did not record general.sampling.*.
        digest = hashlib.sha256("\0".join(str(p) for p in (4, *key)).encode()).hexdigest()
        stale.parent.mkdir(parents=True, exist_ok=True)
        old = '{"metadata": {"architecture": "bert"}}'
        (stale.parent / f"{digest}.json").write_text(old, encoding="utf-8")
        payload = json.dumps(
            {
                "header": {
                    "metadataKV": [
                        {"key": "general.architecture", "valueType": 8, "value": "bert"},
                        {"key": "general.sampling.temp", "valueType": 6, "value": 0.05},
                    ]
                }
            }
        )
        spawns = self._parser(monkeypatch, lambda: (payload, 0))
        meta = gguf_meta.read_gguf_metadata(model)
        assert meta is not None
        assert meta["sampling_temperature"] == "0.05"
        assert len(spawns) == 1

    def test_the_parameter_count_is_read_from_the_top_of_the_parser_report(
        self, monkeypatch, tmp_path
    ) -> None:
        gguf_meta, model = self._model(monkeypatch, tmp_path)
        report = {"modelParameters": 1_499_999_232, **json.loads(self._PAYLOAD)}
        self._parser(monkeypatch, lambda: (json.dumps(report), 0))
        meta = gguf_meta.read_gguf_metadata(model)
        assert meta is not None
        assert meta["parameter_count"] == "1499999232"
        assert meta["architecture"] == "bert"

    @pytest.mark.parametrize("count", [None, 0, -5, "many", 1.5e9, True])
    def test_a_missing_or_unusable_parameter_count_is_left_out(
        self, monkeypatch, tmp_path, count
    ) -> None:
        gguf_meta, model = self._model(monkeypatch, tmp_path)
        report = json.loads(self._PAYLOAD)
        if count is not None:
            report["modelParameters"] = count
        self._parser(monkeypatch, lambda: (json.dumps(report), 0))
        meta = gguf_meta.read_gguf_metadata(model)
        assert meta is not None
        assert "parameter_count" not in meta
        assert meta["architecture"] == "bert"

    def test_a_version_5_entry_without_the_parameter_count_is_read_again(
        self, monkeypatch, tmp_path
    ) -> None:
        gguf_meta, model = self._model(monkeypatch, tmp_path)
        stat = model.stat()
        key = (str(model), stat.st_mtime_ns, stat.st_size)
        stale = gguf_meta._disk_cache_file(key)
        assert stale is not None
        # Version 5 is the last reader that did not record the parameter count.
        digest = hashlib.sha256("\0".join(str(p) for p in (5, *key)).encode()).hexdigest()
        stale.parent.mkdir(parents=True, exist_ok=True)
        (stale.parent / f"{digest}.json").write_text(
            '{"metadata": {"architecture": "bert"}}', encoding="utf-8"
        )
        report = {"modelParameters": 2_000_000_000, **json.loads(self._PAYLOAD)}
        spawns = self._parser(monkeypatch, lambda: (json.dumps(report), 0))
        meta = gguf_meta.read_gguf_metadata(model)
        assert meta is not None
        assert meta["parameter_count"] == "2000000000"
        assert len(spawns) == 1

    def test_a_version_6_entry_without_the_mtp_layer_count_is_read_again(
        self, monkeypatch, tmp_path
    ) -> None:
        gguf_meta, model = self._model(monkeypatch, tmp_path)
        stat = model.stat()
        key = (str(model), stat.st_mtime_ns, stat.st_size)
        stale = gguf_meta._disk_cache_file(key)
        assert stale is not None
        # Version 6 is the last reader that did not record the multi-token-prediction layers.
        digest = hashlib.sha256("\0".join(str(p) for p in (6, *key)).encode()).hexdigest()
        stale.parent.mkdir(parents=True, exist_ok=True)
        (stale.parent / f"{digest}.json").write_text(
            '{"metadata": {"architecture": "bert"}}', encoding="utf-8"
        )
        report = json.loads(self._PAYLOAD)
        report["header"]["metadataKV"].append(
            {"key": "bert.nextn_predict_layers", "valueType": 4, "value": 1}
        )
        spawns = self._parser(monkeypatch, lambda: (json.dumps(report), 0))
        meta = gguf_meta.read_gguf_metadata(model)
        assert meta is not None
        assert meta["nextn_predict_layers"] == "1"
        assert len(spawns) == 1

    def test_a_version_7_entry_without_the_rerank_template_is_read_again(
        self, monkeypatch, tmp_path
    ) -> None:
        gguf_meta, model = self._model(monkeypatch, tmp_path)
        stat = model.stat()
        key = (str(model), stat.st_mtime_ns, stat.st_size)
        stale = gguf_meta._disk_cache_file(key)
        assert stale is not None
        # Version 7 is the last reader that did not record the rerank template.
        digest = hashlib.sha256("\0".join(str(p) for p in (7, *key)).encode()).hexdigest()
        stale.parent.mkdir(parents=True, exist_ok=True)
        (stale.parent / f"{digest}.json").write_text(
            '{"metadata": {"architecture": "bert"}}', encoding="utf-8"
        )
        report = json.loads(self._PAYLOAD)
        report["header"]["metadataKV"] += [
            {"key": "tokenizer.chat_template", "valueType": 8, "value": "chat"},
            {"key": "tokenizer.chat_template.rerank", "valueType": 8, "value": "{query}"},
        ]
        spawns = self._parser(monkeypatch, lambda: (json.dumps(report), 0))
        meta = gguf_meta.read_gguf_metadata(model)
        assert meta is not None
        assert (meta["chat_template"], meta["rerank_template"]) == ("chat", "{query}")
        assert len(spawns) == 1

    def test_disk_entries_from_an_older_reader_are_ignored(self, monkeypatch, tmp_path) -> None:
        gguf_meta, model = self._model(monkeypatch, tmp_path)
        stat = model.stat()
        key = (str(model), stat.st_mtime_ns, stat.st_size)
        stale = gguf_meta._disk_cache_file(key)
        assert stale is not None
        # Version 2 is the last reader that cached a no-parser read as "no metadata".
        digest = hashlib.sha256("\0".join(str(p) for p in (2, *key)).encode()).hexdigest()
        stale.parent.mkdir(parents=True, exist_ok=True)
        (stale.parent / f"{digest}.json").write_text('{"metadata": null}', encoding="utf-8")
        self._parser(monkeypatch, lambda: (self._PAYLOAD, 0))
        assert gguf_meta.read_gguf_metadata(model) == {
            "architecture": "bert",
            "embedding_length": "1024",
        }


@pytest.mark.real_engine_resolution
@_needs_gguf_parser
def test_duplicate_metadata_key_is_read_rather_than_refused(tmp_path: Path) -> None:
    """A repeated key parses, because the engine's own reader accepts one.

    gguf-py raised KeyError on the second copy and the whole file read as
    unusable. gguf-parser takes a value and carries on, so a file llama-server
    would load no longer reads as having no metadata at all.
    """
    f = tmp_path / "dup.gguf"
    f.write_bytes(_gguf_with_duplicate_key())
    assert read_gguf_metadata(f) == {"name": "x"}


_PATH_KEYED_PARSER = """#!{python}
import sys

if sys.argv[1:3] != ["--path", {model!r}]:
    sys.exit(1)
print({payload!r})
"""


@pytest.mark.skipif(sys.platform == "win32", reason="the stand-in parser is a shebang script")
def test_projector_type_is_read_from_the_file_asked_about(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The parser is asked about the mmproj file itself, not about nothing."""
    mmproj = tmp_path / "mmproj.gguf"
    mmproj.write_bytes(b"GGUF")
    payload = json.dumps(
        {"header": {"metadataKV": [{"key": "clip.projector_type", "valueType": 8, "value": "ldp"}]}}
    )
    exe = tmp_path / "fake-gguf-parser"
    exe.write_text(
        _PATH_KEYED_PARSER.format(python=sys.executable, model=str(mmproj), payload=payload),
        encoding="utf-8",
    )
    exe.chmod(0o755)
    monkeypatch.setattr("lilbee.providers.fleet.binary.resolve_gguf_parser", lambda: exe)
    assert read_mmproj_projector_type(mmproj) == "ldp"


class TestExpertTensorNames:
    """The tensors that carry the routed-expert dimension are named by the file."""

    @staticmethod
    def _tensor(name: str, *dims: int) -> dict[str, object]:
        return {"name": name, "nDimensions": len(dims), "dimensions": list(dims), "type": 0}

    def _report(self) -> str:
        return json.dumps(
            {
                "header": {"metadataKV": []},
                "tensorInfos": [
                    self._tensor("blk.0.ffn_up_exps.weight", 8, 6, 4),
                    self._tensor("blk.0.moe_custom_experts.weight", 8, 3, 4),
                    self._tensor("blk.0.ffn_up_shexp.weight", 8, 6),
                    self._tensor("blk.0.ffn_gate_inp.weight", 8, 4),
                    self._tensor("blk.0.attn_q.weight", 8, 8, 2),
                    self._tensor("token_embd.weight", 8, 100),
                ],
            }
        )

    def _setup(self, monkeypatch, tmp_path, payload: str, code: int = 0):
        from lilbee.providers import gguf_meta

        model = tmp_path / "m.gguf"
        model.write_bytes(b"GGUF" + b"x" * 28)
        spawns: list[object] = []

        def run(*args, **kwargs):
            spawns.append(args)
            return payload, code

        monkeypatch.setattr(
            "lilbee.providers.fleet.binary.resolve_gguf_parser", lambda: Path("/fake/gguf-parser")
        )
        monkeypatch.setattr("lilbee.providers.fleet.proc.run_bounded", run)
        return gguf_meta, model, spawns

    def test_names_every_tensor_with_the_expert_count_as_its_last_dimension(
        self, monkeypatch, tmp_path
    ) -> None:
        gguf_meta, model, _ = self._setup(monkeypatch, tmp_path, self._report())
        assert gguf_meta.read_expert_tensor_names(model, 4) == (
            "blk.0.ffn_up_exps.weight",
            "blk.0.moe_custom_experts.weight",
        )

    def test_a_three_dimensional_tensor_without_the_expert_count_is_not_an_expert(
        self, monkeypatch, tmp_path
    ) -> None:
        report = json.dumps(
            {
                "header": {"metadataKV": []},
                "tensorInfos": [
                    self._tensor("blk.0.attn_v_exps.weight", 8, 6, 3),
                    self._tensor("blk.0.ffn_up_exps.weight", 8, 6, 4),
                ],
            }
        )
        gguf_meta, model, _ = self._setup(monkeypatch, tmp_path, report)
        assert gguf_meta.read_expert_tensor_names(model, 4) == ("blk.0.ffn_up_exps.weight",)

    def test_any_tensor_stacked_over_the_experts_is_an_expert_whatever_its_name(
        self, monkeypatch, tmp_path
    ) -> None:
        # A tensor with one slice per expert holds per-expert weights: the file says so
        # by shape, so it is charged and moved with the others.
        report = json.dumps(
            {
                "header": {"metadataKV": []},
                "tensorInfos": [self._tensor("blk.0.attn_v_exps.weight", 8, 6, 4)],
            }
        )
        gguf_meta, model, _ = self._setup(monkeypatch, tmp_path, report)
        assert gguf_meta.read_expert_tensor_names(model, 4) == ("blk.0.attn_v_exps.weight",)

    def test_a_different_expert_count_selects_a_different_set(self, monkeypatch, tmp_path) -> None:
        gguf_meta, model, _ = self._setup(monkeypatch, tmp_path, self._report())
        assert gguf_meta.read_expert_tensor_names(model, 2) == ("blk.0.attn_q.weight",)

    def test_one_parse_serves_every_later_read_of_the_file(self, monkeypatch, tmp_path) -> None:
        gguf_meta, model, spawns = self._setup(monkeypatch, tmp_path, self._report())
        first = gguf_meta.read_expert_tensor_names(model, 4)
        assert gguf_meta.read_expert_tensor_names(model, 4) == first
        assert len(spawns) == 1

    def test_a_file_that_cannot_be_statted_is_read_without_the_cache(
        self, monkeypatch, tmp_path
    ) -> None:
        gguf_meta, model, spawns = self._setup(monkeypatch, tmp_path, self._report())
        model.write_bytes(b"GGUF" + b"x" * 28)
        real_stat = Path.stat
        calls = {"n": 0}

        def stat(self, *args, **kwargs):
            if self == model:
                calls["n"] += 1
                if calls["n"] == 1:
                    raise OSError("gone")
            return real_stat(self, *args, **kwargs)

        monkeypatch.setattr(Path, "stat", stat)
        assert gguf_meta.read_expert_tensor_names(model, 4)
        assert len(spawns) == 1

    def test_two_files_of_one_size_and_time_keep_their_own_names(
        self, monkeypatch, tmp_path
    ) -> None:
        # Same size, same mtime, same expert count: only the path tells them apart.
        gguf_meta, first, _ = self._setup(monkeypatch, tmp_path, self._report())
        second = tmp_path / "other.gguf"
        second.write_bytes(first.read_bytes())
        os.utime(second, ns=(first.stat().st_atime_ns, first.stat().st_mtime_ns))
        assert gguf_meta.read_expert_tensor_names(first, 4)
        other = json.dumps(
            {
                "header": {"metadataKV": []},
                "tensorInfos": [self._tensor("blk.7.other_exps.weight", 8, 6, 4)],
            }
        )
        monkeypatch.setattr("lilbee.providers.fleet.proc.run_bounded", lambda *_a, **_k: (other, 0))
        assert gguf_meta.read_expert_tensor_names(second, 4) == ("blk.7.other_exps.weight",)

    def test_a_file_that_cannot_be_statted_is_never_cached(self, monkeypatch, tmp_path) -> None:
        gguf_meta, model, spawns = self._setup(monkeypatch, tmp_path, self._report())
        real_stat = Path.stat

        def stat(self, *args, **kwargs):
            if self == model:
                raise OSError("gone")
            return real_stat(self, *args, **kwargs)

        monkeypatch.setattr(Path, "stat", stat)
        gguf_meta.read_expert_tensor_names(model, 4)
        gguf_meta.read_expert_tensor_names(model, 4)
        assert len(spawns) == 2

    def test_no_parser_means_no_names(self, monkeypatch, tmp_path) -> None:
        gguf_meta, model, _ = self._setup(monkeypatch, tmp_path, self._report())

        def missing():
            raise FileNotFoundError("no gguf-parser")

        monkeypatch.setattr("lilbee.providers.fleet.binary.resolve_gguf_parser", missing)
        assert gguf_meta.read_expert_tensor_names(model, 4) == ()

    def test_a_parser_rejection_means_no_names(self, monkeypatch, tmp_path) -> None:
        gguf_meta, model, _ = self._setup(monkeypatch, tmp_path, "", code=1)
        assert gguf_meta.read_expert_tensor_names(model, 4) == ()

    def test_a_report_without_a_tensor_table_means_no_names(self, monkeypatch, tmp_path) -> None:
        gguf_meta, model, _ = self._setup(monkeypatch, tmp_path, json.dumps({"header": {}}))
        assert gguf_meta.read_expert_tensor_names(model, 4) == ()

    def test_output_that_is_not_json_reads_as_no_names_and_no_metadata(
        self, monkeypatch, tmp_path
    ) -> None:
        gguf_meta, model, _ = self._setup(monkeypatch, tmp_path, "not json")
        assert gguf_meta.read_expert_tensor_names(model, 4) == ()
        assert gguf_meta._kv_via_parser(model) == {}

    def test_a_report_without_a_header_reads_as_no_metadata(self, monkeypatch, tmp_path) -> None:
        gguf_meta, model, _ = self._setup(monkeypatch, tmp_path, json.dumps({"tensorInfos": []}))
        assert gguf_meta._kv_via_parser(model) == {}

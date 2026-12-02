"""Tests for the Intel utilization backend (xpu-smi -> fdinfo -> intel_gpu_top).

The xpu-smi and intel_gpu_top fixtures mirror the real tool output (xpu-smi from
the xpumanager CLI source; intel_gpu_top captured live from a CometLake iGPU).
Live capture confirms the numbers; these tests pin the parsing and source order.
"""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
from pathlib import Path

import pytest

from lilbee.providers.fleet import gpu_backends
from lilbee.providers.fleet.gpu_backends import intel as intel_mod
from lilbee.providers.fleet.gpu_backends.intel import (
    IntelBackend,
    IntelHintKind,
    _parse_xpu_smi,
)

# Real xpu-smi device_level shape.
_XPU_JSON = """\
{
  "device_id": 0,
  "device_level": [
    {"metrics_type": "XPUM_STATS_GPU_UTILIZATION", "value": 88},
    {"metrics_type": "XPUM_STATS_GPU_CORE_TEMPERATURE", "value": 73}
  ]
}
"""

# Real intel_gpu_top -J shape: an unclosed, comma-terminated array of samples,
# each with an "engines" map of {"busy": pct}. Last sample peaks Render/3D at 85.
_IGT_STREAM = (
    "[\n"
    '{"engines":{"Render/3D":{"busy":1.6,"unit":"%"},"Video":{"busy":0.0,"unit":"%"}}},\n'
    '{"engines":{"Render/3D":{"busy":85.0,"unit":"%"},"Video":{"busy":12.0,"unit":"%"}}},\n'
)


def _no_fallbacks(monkeypatch: pytest.MonkeyPatch) -> None:
    """Neutralize the fdinfo + intel_gpu_top sources so xpu-smi tests are hermetic."""
    monkeypatch.setattr(intel_mod.fdinfo, "read_drm_util", lambda *_a, **_k: None)
    monkeypatch.setattr(intel_mod, "_intel_gpu_top_output", lambda: "")


# ---------------------------------------------------------------------------
# xpu-smi parsing
# ---------------------------------------------------------------------------


def test_parse_xpu_smi_happy_path() -> None:
    sample = _parse_xpu_smi(_XPU_JSON, 0)
    assert sample is not None
    assert sample.utilization_pct == 88
    assert sample.temperature_c == 73
    assert sample.free_bytes == 0
    assert sample.total_bytes == 0


def test_parse_xpu_smi_keys_sample_by_requested_index() -> None:
    sample = _parse_xpu_smi(_XPU_JSON, 3)
    assert sample is not None and sample.index == 3


def test_parse_xpu_smi_decimal_string_value() -> None:
    raw = '{"device_level": [{"metrics_type": "XPUM_STATS_GPU_UTILIZATION", "value": "55.0"}]}'
    sample = _parse_xpu_smi(raw, 0)
    assert sample is not None and sample.utilization_pct == 55


def test_parse_xpu_smi_missing_util_metric_leaves_none() -> None:
    raw = '{"device_level": [{"metrics_type": "XPUM_STATS_GPU_CORE_TEMPERATURE", "value": 50}]}'
    sample = _parse_xpu_smi(raw, 0)
    assert sample is not None and sample.utilization_pct is None and sample.temperature_c == 50


def test_parse_xpu_smi_device_list_wrapper() -> None:
    raw = (
        '{"device_list": [{"device_id": 0, "device_level": '
        '[{"metrics_type": "XPUM_STATS_GPU_UTILIZATION", "value": 42}]}]}'
    )
    sample = _parse_xpu_smi(raw, 0)
    assert sample is not None and sample.utilization_pct == 42


def test_parse_xpu_smi_bare_list_wrapper() -> None:
    raw = '[{"device_level": [{"metrics_type": "XPUM_STATS_GPU_UTILIZATION", "value": 17}]}]'
    sample = _parse_xpu_smi(raw, 0)
    assert sample is not None and sample.utilization_pct == 17


def test_parse_xpu_smi_empty_string() -> None:
    assert _parse_xpu_smi("", 0) is None


def test_parse_xpu_smi_malformed_json() -> None:
    assert _parse_xpu_smi("{bad", 0) is None


def test_parse_xpu_smi_no_device_level_returns_none() -> None:
    assert _parse_xpu_smi('{"device_id": 0}', 0) is None


def test_parse_xpu_smi_skips_non_dict_entries() -> None:
    raw = '{"device_level": [1, "x", {"metrics_type": "XPUM_STATS_GPU_UTILIZATION", "value": 22}]}'
    sample = _parse_xpu_smi(raw, 0)
    assert sample is not None and sample.utilization_pct == 22


# ---------------------------------------------------------------------------
# Source order: xpu-smi -> fdinfo -> intel_gpu_top
# ---------------------------------------------------------------------------


def test_sample_prefers_xpu_smi(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(intel_mod, "run_smi", lambda *_a, **_k: _XPU_JSON)
    monkeypatch.setattr(intel_mod.fdinfo, "read_drm_util", lambda *_a, **_k: 99)
    result = IntelBackend().sample(frozenset({0}))
    assert result[0].utilization_pct == 88  # xpu-smi won, not fdinfo


def test_sample_runs_xpu_smi_per_index_with_device_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[list[str]] = []

    def _run_smi(_tool: str, args: list[str], *_a: object, **_k: object) -> str:
        calls.append(args)
        return _XPU_JSON

    monkeypatch.setattr(intel_mod, "run_smi", _run_smi)
    IntelBackend().sample(frozenset({0, 1}))
    assert calls == [["stats", "-d", "0", "-j"], ["stats", "-d", "1", "-j"]]


def test_sample_falls_back_to_fdinfo(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(intel_mod, "run_smi", lambda *_a, **_k: "")
    monkeypatch.setattr(intel_mod.fdinfo, "read_drm_util", lambda *_a, **_k: 42)
    monkeypatch.setattr(intel_mod, "_intel_gpu_top_output", lambda: _IGT_STREAM)
    result = IntelBackend().sample(frozenset({0}))
    assert result[0].utilization_pct == 42  # fdinfo won, not intel_gpu_top


def test_sample_falls_back_to_intel_gpu_top(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(intel_mod, "run_smi", lambda *_a, **_k: "")
    monkeypatch.setattr(intel_mod.fdinfo, "read_drm_util", lambda *_a, **_k: None)
    monkeypatch.setattr(intel_mod, "_intel_gpu_top_output", lambda: _IGT_STREAM)
    result = IntelBackend().sample(frozenset({0}))
    assert result[0].utilization_pct == 85  # busiest engine in the last sample


def test_sample_all_sources_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(intel_mod, "run_smi", lambda *_a, **_k: "")
    _no_fallbacks(monkeypatch)
    assert IntelBackend().sample(frozenset({0})) == {}


def test_fdinfo_sample_empty_indices(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(intel_mod.fdinfo, "read_drm_util", lambda *_a, **_k: 50)
    assert intel_mod._fdinfo_samples(frozenset()) == {}


def test_intel_gpu_top_sample_empty_indices() -> None:
    assert intel_mod._intel_gpu_top_samples(frozenset()) == {}


# ---------------------------------------------------------------------------
# intel_gpu_top parsing
# ---------------------------------------------------------------------------


def test_igt_max_busy_from_stream() -> None:
    assert intel_mod._igt_max_busy(_IGT_STREAM) == 85


def test_igt_max_busy_closed_array() -> None:
    assert intel_mod._igt_max_busy('[{"engines":{"Render/3D":{"busy":30.0}}}]') == 30


def test_igt_max_busy_empty_string() -> None:
    assert intel_mod._igt_max_busy("") is None


def test_igt_max_busy_malformed() -> None:
    assert intel_mod._igt_max_busy("{bad") is None


def test_igt_max_busy_no_engines() -> None:
    assert intel_mod._igt_max_busy('{"frequency": {"actual": 300}}') is None


def test_igt_max_busy_engines_not_dict() -> None:
    assert intel_mod._igt_max_busy('{"engines": []}') is None


def test_igt_max_busy_no_numeric_busy() -> None:
    assert intel_mod._igt_max_busy('{"engines": {"Render/3D": {"busy": "n/a"}}}') is None


def test_last_json_object_empty_list() -> None:
    assert intel_mod._last_json_object("[]") is None


def test_last_json_object_non_dict_last() -> None:
    assert intel_mod._last_json_object("[1, 2]") is None


def test_last_json_object_bare_dict() -> None:
    assert intel_mod._last_json_object('{"engines": {}}') == {"engines": {}}


def test_last_json_object_non_container() -> None:
    assert intel_mod._last_json_object("5") is None


# ---------------------------------------------------------------------------
# intel_gpu_top invocation (subprocess)
# ---------------------------------------------------------------------------


def test_intel_gpu_top_output_tool_absent(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(intel_mod.shutil, "which", lambda _t: None)
    assert intel_mod._intel_gpu_top_output() == ""


def test_intel_gpu_top_output_clean_run(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(intel_mod.shutil, "which", lambda _t: "/usr/bin/intel_gpu_top")

    class _Proc:
        stdout = "err-exit-output"

    monkeypatch.setattr(intel_mod.subprocess, "run", lambda *_a, **_k: _Proc())
    assert intel_mod._intel_gpu_top_output() == "err-exit-output"


def test_intel_gpu_top_output_timeout_str_partial(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(intel_mod.shutil, "which", lambda _t: "/usr/bin/intel_gpu_top")

    def _raise(*_a: object, **_k: object) -> None:
        raise subprocess.TimeoutExpired(cmd="intel_gpu_top", timeout=1.3, output=_IGT_STREAM)

    monkeypatch.setattr(intel_mod.subprocess, "run", _raise)
    assert intel_mod._intel_gpu_top_output() == _IGT_STREAM


def test_intel_gpu_top_output_timeout_bytes_partial(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(intel_mod.shutil, "which", lambda _t: "/usr/bin/intel_gpu_top")

    def _raise(*_a: object, **_k: object) -> None:
        raise subprocess.TimeoutExpired(cmd="x", timeout=1.3, output=b"[\n{}")

    monkeypatch.setattr(intel_mod.subprocess, "run", _raise)
    assert intel_mod._intel_gpu_top_output() == "[\n{}"


def test_intel_gpu_top_output_timeout_no_output(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(intel_mod.shutil, "which", lambda _t: "/usr/bin/intel_gpu_top")

    def _raise(*_a: object, **_k: object) -> None:
        raise subprocess.TimeoutExpired(cmd="x", timeout=1.3)

    monkeypatch.setattr(intel_mod.subprocess, "run", _raise)
    assert intel_mod._intel_gpu_top_output() == ""


def test_intel_gpu_top_output_os_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(intel_mod.shutil, "which", lambda _t: "/usr/bin/intel_gpu_top")

    def _raise(*_a: object, **_k: object) -> None:
        raise OSError("boom")

    monkeypatch.setattr(intel_mod.subprocess, "run", _raise)
    assert intel_mod._intel_gpu_top_output() == ""


# ---------------------------------------------------------------------------
# Registry wiring
# ---------------------------------------------------------------------------


def test_registry_maps_sycl_to_intel_backend() -> None:
    assert isinstance(gpu_backends.resolve_backend("SYCL"), IntelBackend)


# ---------------------------------------------------------------------------
# intel_util_hint (the fix that would unblock a missing util reading)
# ---------------------------------------------------------------------------

_PMU_DENIED = "Failed to initialize PMU! (Permission denied)\nCAP_PERFMON is required\n"


def test_util_hint_tool_absent_is_install(monkeypatch: pytest.MonkeyPatch) -> None:
    intel_mod.intel_util_hint.cache_clear()
    monkeypatch.setattr(intel_mod.shutil, "which", lambda _t: None)
    hint = intel_mod.intel_util_hint()
    assert hint is not None
    assert hint.kind is IntelHintKind.INSTALL
    assert hint.binary is None


def test_util_hint_permission_denied_is_grant(monkeypatch: pytest.MonkeyPatch) -> None:
    intel_mod.intel_util_hint.cache_clear()
    monkeypatch.setattr(intel_mod.shutil, "which", lambda _t: "/usr/bin/intel_gpu_top")

    class _Proc:
        stderr = _PMU_DENIED

    monkeypatch.setattr(intel_mod.subprocess, "run", lambda *_a, **_k: _Proc())
    hint = intel_mod.intel_util_hint()
    assert hint is not None
    assert hint.kind is IntelHintKind.GRANT
    assert hint.binary == "/usr/bin/intel_gpu_top"


def test_util_hint_none_when_streaming(monkeypatch: pytest.MonkeyPatch) -> None:
    """A working PMU streams, so the probe times out and reports usable (no hint)."""
    intel_mod.intel_util_hint.cache_clear()
    monkeypatch.setattr(intel_mod.shutil, "which", lambda _t: "/usr/bin/intel_gpu_top")

    def _raise(*_a: object, **_k: object) -> None:
        raise subprocess.TimeoutExpired(cmd="intel_gpu_top", timeout=1.0)

    monkeypatch.setattr(intel_mod.subprocess, "run", _raise)
    assert intel_mod.intel_util_hint() is None


def test_util_hint_no_permission_marker(monkeypatch: pytest.MonkeyPatch) -> None:
    intel_mod.intel_util_hint.cache_clear()
    monkeypatch.setattr(intel_mod.shutil, "which", lambda _t: "/usr/bin/intel_gpu_top")

    class _Proc:
        stderr = "some unrelated diagnostic"

    monkeypatch.setattr(intel_mod.subprocess, "run", lambda *_a, **_k: _Proc())
    assert intel_mod.intel_util_hint() is None


def test_util_hint_os_error(monkeypatch: pytest.MonkeyPatch) -> None:
    intel_mod.intel_util_hint.cache_clear()
    monkeypatch.setattr(intel_mod.shutil, "which", lambda _t: "/usr/bin/intel_gpu_top")

    def _raise(*_a: object, **_k: object) -> None:
        raise OSError("boom")

    monkeypatch.setattr(intel_mod.subprocess, "run", _raise)
    assert intel_mod.intel_util_hint() is None


# ---------------------------------------------------------------------------
# The permission probe: what it runs, how long it waits, what it reads
# ---------------------------------------------------------------------------


class _RecordedRun:
    """A stand-in for the subprocess boundary that records the call and returns canned stderr."""

    def __init__(self, stderr: str) -> None:
        self.stderr = stderr
        self.calls: list[tuple[list[str], dict[str, object]]] = []

    def __call__(self, argv: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        self.calls.append((argv, kwargs))
        return subprocess.CompletedProcess(argv, 1, stdout="", stderr=self.stderr)


def test_permission_probe_runs_the_resolved_tool_with_json_and_a_short_sample(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The probe asks the installed binary for JSON samples with a 200 ms period."""
    intel_mod.intel_util_hint.cache_clear()
    monkeypatch.setattr(intel_mod.shutil, "which", lambda _t: "/opt/igt/intel_gpu_top")
    fake = _RecordedRun(_PMU_DENIED)
    monkeypatch.setattr(intel_mod.subprocess, "run", fake)
    assert intel_mod.intel_util_hint() is not None
    assert [argv for argv, _ in fake.calls] == [["/opt/igt/intel_gpu_top", "-J", "-s", "200"]]


def test_permission_probe_gives_the_tool_one_second_to_fail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A working PMU streams forever, so the probe must bound the wait at one second."""
    intel_mod.intel_util_hint.cache_clear()
    monkeypatch.setattr(intel_mod.shutil, "which", lambda _t: "/usr/bin/intel_gpu_top")
    fake = _RecordedRun(_PMU_DENIED)
    monkeypatch.setattr(intel_mod.subprocess, "run", fake)
    intel_mod.intel_util_hint()
    assert [kwargs["timeout"] for _, kwargs in fake.calls] == [1.0]


@pytest.mark.parametrize(
    "stderr",
    [
        pytest.param("CAP_PERFMON is required\n", id="cap-perfmon-only"),
        pytest.param(
            "Failed to initialize PMU! (Permission denied)\n", id="permission-denied-only"
        ),
    ],
)
def test_either_permission_message_alone_asks_for_the_grant(
    monkeypatch: pytest.MonkeyPatch, stderr: str
) -> None:
    intel_mod.intel_util_hint.cache_clear()
    monkeypatch.setattr(intel_mod.shutil, "which", lambda _t: "/usr/bin/intel_gpu_top")
    monkeypatch.setattr(intel_mod.subprocess, "run", _RecordedRun(stderr))
    hint = intel_mod.intel_util_hint()
    assert hint is not None
    assert hint.kind is IntelHintKind.GRANT


# ---------------------------------------------------------------------------
# Fallback sources fill util only for devices that have none
# ---------------------------------------------------------------------------

_XPU_NO_UTIL = """\
{"device_id": 0, "device_level": [
  {"metrics_type": "XPUM_STATS_GPU_CORE_TEMPERATURE", "value": 50}
]}
"""


def _xpu_by_device(per_device: dict[str, str]):
    """A run_smi stand-in answering by the ``-d <index>`` argument."""

    def _run_smi(_tool: str, args: list[str], *_a: object, **_k: object) -> str:
        return per_device.get(args[args.index("-d") + 1], "")

    return _run_smi


def test_sample_fills_missing_util_from_fdinfo(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(intel_mod, "run_smi", lambda *_a, **_k: _XPU_NO_UTIL)
    monkeypatch.setattr(intel_mod.fdinfo, "read_drm_util", lambda *_a, **_k: 42)

    def _igt_must_not_run() -> str:
        raise AssertionError("intel_gpu_top ran although fdinfo filled the gap")

    monkeypatch.setattr(intel_mod, "_intel_gpu_top_output", _igt_must_not_run)
    sample = IntelBackend().sample(frozenset({0}))[0]
    assert (sample.utilization_pct, sample.temperature_c) == (42, 50)


def test_sample_fills_missing_util_from_intel_gpu_top(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(intel_mod, "run_smi", lambda *_a, **_k: _XPU_NO_UTIL)
    monkeypatch.setattr(intel_mod.fdinfo, "read_drm_util", lambda *_a, **_k: None)
    monkeypatch.setattr(intel_mod, "_intel_gpu_top_output", lambda: _IGT_STREAM)
    sample = IntelBackend().sample(frozenset({0}))[0]
    assert (sample.utilization_pct, sample.temperature_c) == (85, 50)


def test_sample_keeps_util_less_sample_when_fallbacks_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(intel_mod, "run_smi", lambda *_a, **_k: _XPU_NO_UTIL)
    _no_fallbacks(monkeypatch)
    sample = IntelBackend().sample(frozenset({0}))[0]
    assert (sample.utilization_pct, sample.temperature_c) == (None, 50)


def test_sample_skips_fallbacks_when_xpu_smi_has_util(monkeypatch: pytest.MonkeyPatch) -> None:
    fdinfo_calls: list[object] = []

    def _read(*args: object, **_k: object) -> int:
        fdinfo_calls.append(args)
        return 99

    monkeypatch.setattr(intel_mod, "run_smi", lambda *_a, **_k: _XPU_JSON)
    monkeypatch.setattr(intel_mod.fdinfo, "read_drm_util", _read)
    sample = IntelBackend().sample(frozenset({0}))[0]
    assert (sample.utilization_pct, fdinfo_calls) == (88, [])


def test_sample_fallback_asks_only_for_devices_missing_util(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fdinfo_calls: list[object] = []

    def _read(*args: object, **_k: object) -> int:
        fdinfo_calls.append(args)
        return 42

    monkeypatch.setattr(intel_mod, "run_smi", _xpu_by_device({"0": _XPU_JSON, "1": _XPU_NO_UTIL}))
    monkeypatch.setattr(intel_mod.fdinfo, "read_drm_util", _read)
    monkeypatch.setattr(intel_mod, "_intel_gpu_top_output", lambda: "")
    result = IntelBackend().sample(frozenset({0, 1}))
    assert {i: s.utilization_pct for i, s in result.items()} == {0: 88, 1: 42}
    assert len(fdinfo_calls) == 1


def _count_calls(monkeypatch: pytest.MonkeyPatch, *, fdinfo: int | None, igt: str) -> list[str]:
    """Stand in for both fallback tools and record which of them ran."""
    ran: list[str] = []

    def _read(*_a: object, **_k: object) -> int | None:
        ran.append("fdinfo")
        return fdinfo

    def _capture() -> str:
        ran.append("intel_gpu_top")
        return igt

    monkeypatch.setattr(intel_mod.fdinfo, "read_drm_util", _read)
    monkeypatch.setattr(intel_mod, "_intel_gpu_top_output", _capture)
    return ran


def test_sample_one_fallback_reading_fills_one_device(monkeypatch: pytest.MonkeyPatch) -> None:
    """fdinfo and intel_gpu_top read the same GPU, so one reading never lands on two devices."""
    monkeypatch.setattr(intel_mod, "run_smi", lambda *_a, **_k: "")
    ran = _count_calls(monkeypatch, fdinfo=42, igt=_IGT_STREAM)
    result = IntelBackend().sample(frozenset({0, 1}))
    assert {i: s.utilization_pct for i, s in result.items()} == {0: 42}
    assert ran == ["fdinfo"]


def test_sample_fallback_reading_goes_to_the_lowest_util_less_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(intel_mod, "run_smi", lambda *_a, **_k: _XPU_NO_UTIL)
    ran = _count_calls(monkeypatch, fdinfo=None, igt=_IGT_STREAM)
    result = IntelBackend().sample(frozenset({0, 1}))
    assert {i: s.utilization_pct for i, s in result.items()} == {0: 85, 1: None}
    assert ran == ["fdinfo", "intel_gpu_top"]


def test_sample_fallback_does_not_add_a_device_xpu_smi_never_reported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(intel_mod, "run_smi", _xpu_by_device({"0": _XPU_JSON}))
    ran = _count_calls(monkeypatch, fdinfo=42, igt=_IGT_STREAM)
    result = IntelBackend().sample(frozenset({0, 1}))
    assert {i: s.utilization_pct for i, s in result.items()} == {0: 88}
    assert ran == []


# ---------------------------------------------------------------------------
# intel_gpu_top stream cut at any byte
# ---------------------------------------------------------------------------


def _igt_object(render: int, video: int) -> str:
    engines = {"Render/3D": {"busy": float(render), "unit": "%"}, "Video": {"busy": float(video)}}
    return json.dumps({"engines": engines}, separators=(",", ":"))


def test_igt_max_busy_reads_last_complete_sample_at_every_cut() -> None:
    rng = random.Random(1378)
    busies = [(rng.randint(0, 100), rng.randint(0, 100)) for _ in range(6)]
    stream = "[\n"
    complete_at: list[tuple[int, int]] = []  # (end offset of an object, its expected util)
    for render, video in busies:
        stream += _igt_object(render, video)
        complete_at.append((len(stream), max(render, video)))
        stream += ",\n"
    checked = 0
    for cut in range(len(stream) + 1):
        done = [util for end, util in complete_at if end <= cut]
        assert intel_mod._igt_max_busy(stream[:cut]) == (done[-1] if done else None), cut
        checked += 1
    assert checked == len(stream) + 1 > 100


@pytest.mark.skipif(sys.platform == "win32", reason="the fake tool is a POSIX shell script")
def test_intel_gpu_top_capture_ending_mid_object_reads_previous_sample(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    tool = tmp_path / "intel_gpu_top"
    tool.write_text(
        "#!/bin/sh\n"
        f"printf '%s\\n' '[' '{_igt_object(10, 20)},' '{_igt_object(70, 5)},' "
        '\'{"engines":{"Render/3D":{"bus\'\n'
        "exec sleep 30\n",
        encoding="utf-8",
    )
    tool.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setattr(intel_mod, "run_smi", lambda *_a, **_k: "")
    monkeypatch.setattr(intel_mod.fdinfo, "read_drm_util", lambda *_a, **_k: None)
    assert IntelBackend().sample(frozenset({0}))[0].utilization_pct == 70


# ---------------------------------------------------------------------------
# A localized permission denial is still read as a denial
# ---------------------------------------------------------------------------


@pytest.mark.skipif(sys.platform == "win32", reason="the fake tool is a POSIX shell script")
def test_util_hint_grant_when_tool_localizes_the_denial(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    tool = tmp_path / "intel_gpu_top"
    tool.write_text(
        "#!/bin/sh\n"
        'if [ "$LC_ALL" = "C" ]; then\n'
        "  echo 'Failed to initialize PMU! (Permission denied)' >&2\n"
        "else\n"
        "  echo 'PMU nicht initialisiert (Zugriff verweigert)' >&2\n"
        "fi\n"
        "exit 1\n",
        encoding="utf-8",
    )
    tool.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("LC_ALL", "de_DE.UTF-8")
    intel_mod.intel_util_hint.cache_clear()
    try:
        hint = intel_mod.intel_util_hint()
    finally:
        intel_mod.intel_util_hint.cache_clear()
    assert hint is not None
    assert hint.kind is IntelHintKind.GRANT


@pytest.mark.skipif(sys.platform == "win32", reason="the fake tool is a POSIX shell script")
def test_util_hint_leaves_the_parent_locale_alone(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The C locale applies to the tool call only, never to this process."""
    tool = tmp_path / "intel_gpu_top"
    tool.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
    tool.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("LC_ALL", "de_DE.UTF-8")
    intel_mod.intel_util_hint.cache_clear()
    try:
        intel_mod.intel_util_hint()
    finally:
        intel_mod.intel_util_hint.cache_clear()
    assert os.environ["LC_ALL"] == "de_DE.UTF-8"


# ---------------------------------------------------------------------------
# fdinfo source end to end (fake /proc tree, reader not stubbed)
# ---------------------------------------------------------------------------

_FDINFO_MS = 1_000_000


def _fake_proc(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clients: list[tuple[int, int, int, str]]
) -> None:
    """Point the reader at a fake /proc; counters move 50 ms per client in the window."""

    def _write(busy_ns: int) -> None:
        for pid, fd, client_id, pdev in clients:
            fd_dir = tmp_path / str(pid) / "fdinfo"
            fd_dir.mkdir(parents=True, exist_ok=True)
            (fd_dir / str(fd)).write_text(
                f"drm-driver:\ti915\ndrm-client-id:\t{client_id}\ndrm-pdev:\t{pdev}\n"
                f"drm-engine-render:\t{busy_ns} ns\n",
                encoding="utf-8",
            )

    clock = iter([1_000_000_000, 1_200_000_000])
    monkeypatch.setattr(intel_mod.fdinfo.time, "monotonic_ns", lambda: next(clock))
    monkeypatch.setattr(intel_mod.fdinfo.time, "sleep", lambda _s: _write(50 * _FDINFO_MS))
    real_reader = intel_mod.fdinfo.read_drm_util
    monkeypatch.setattr(
        intel_mod.fdinfo,
        "read_drm_util",
        lambda driver, **kw: real_reader(driver, proc=tmp_path, **kw),
    )
    _write(0)


def test_fdinfo_dup_fds_read_once_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake_proc(tmp_path, monkeypatch, [(100, 3, 7, "0000:00:02.0"), (100, 4, 7, "0000:00:02.0")])
    assert intel_mod._fdinfo_samples(frozenset({0}))[0].utilization_pct == 25


def test_fdinfo_two_devices_falls_through_to_intel_gpu_top(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake_proc(tmp_path, monkeypatch, [(100, 3, 1, "0000:00:02.0"), (200, 3, 2, "0000:03:00.0")])
    monkeypatch.setattr(intel_mod, "run_smi", lambda *_a, **_k: "")
    monkeypatch.setattr(intel_mod, "_intel_gpu_top_output", lambda: _IGT_STREAM)
    assert intel_mod._fdinfo_samples(frozenset({0, 1})) == {}
    assert IntelBackend().sample(frozenset({0, 1}))[0].utilization_pct == 85

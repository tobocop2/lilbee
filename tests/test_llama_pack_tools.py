"""The CUDA notice program of the llama.cpp pack."""

from __future__ import annotations

import importlib.util
import io
from pathlib import Path
from types import ModuleType

import pytest

TOOLS = Path(__file__).resolve().parents[1] / "tools" / "wheel-build"


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, TOOLS / f"{name}.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


notice = _load("llama_cuda_notice")

_LINE = "<p>The terms of the agreement, line by line.</p>"


def _page(monkeypatch: pytest.MonkeyPatch, page: str) -> list[tuple[str, int]]:
    calls: list[tuple[str, int]] = []

    def urlopen(url: str, timeout: int) -> io.BytesIO:
        calls.append((url, timeout))
        return io.BytesIO(page.encode("utf-8"))

    monkeypatch.setattr(notice.urllib.request, "urlopen", urlopen)
    return calls


def test_the_notice_is_the_header_and_the_text_of_the_page(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    page = (
        "<html><style>p {}</style><script>run()</script><h1>  Attachment A </h1>"
        "<ul><li>café<li>two<br>three <b>bold</b></ul>" + _LINE * 600
    )
    calls = _page(monkeypatch, page)
    target = tmp_path / "NOTICE"
    notice.main(target)
    text = target.read_text(encoding="utf-8")  # a text file: Windows writes CRLF line ends
    assert calls == [("https://docs.nvidia.com/cuda/archive/12.4.1/eula/index.html", 60)]
    assert text.startswith("This wheel carries NVIDIA CUDA 12.4 runtime files: the CUDA Runtime")
    head, body = text.split(f"from {calls[0][0]}\n\n")
    assert len(head.splitlines()) == 7
    lines = body.splitlines()
    assert lines[:4] == ["Attachment A", "café", "two", "three bold"]
    assert lines[4:] == ["The terms of the agreement, line by line."] * 600
    assert text.endswith("line.\n")


@pytest.mark.parametrize("page", ["<p>Attachment A</p>", _LINE * 600])
def test_a_page_that_is_short_or_lacks_attachment_a_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, page: str
) -> None:
    _page(monkeypatch, page)
    with pytest.raises(SystemExit, match="the EULA text from https://docs"):
        notice.main(tmp_path / "NOTICE")
    assert not (tmp_path / "NOTICE").exists()

"""Fetch the Tesseract English language file for the tests, through the OCR library.

``version`` prints the library version, which pins the file. ``fetch DIR`` fills DIR.
"""

from __future__ import annotations

import argparse
import io
import os
from collections.abc import Callable
from importlib.metadata import version
from pathlib import Path

from PIL import Image, ImageDraw
from xberg import ExtractionConfig, OcrConfig, OcrError

from lilbee.data.extract.xberg import extract_document

# The folder that CI fills and the test fixture reads.
TEST_CACHE_ENV = "LILBEE_TEST_TESSDATA_DIR"


def language_file(cache_dir: Path) -> Path:
    """Where the library keeps the English language file under *cache_dir*."""
    return cache_dir / "tessdata" / "eng.traineddata"


def ocr_english(extract: Callable[..., object] = extract_document) -> None:
    """Run one English OCR call; the library downloads the language file if it finds none."""
    image = Image.new("RGB", (400, 100), "white")
    ImageDraw.Draw(image).text((10, 40), "tessdata ready", fill="black")
    png = io.BytesIO()
    image.save(png, format="PNG")
    # No stored result, so that each call loads the language file.
    ocr = OcrConfig(backend="tesseract", language=["eng"])
    config = ExtractionConfig(ocr=ocr, force_ocr=True, use_cache=False)
    extract(png.getvalue(), "image/png", filename="ready.png", config=config)


def fetch(cache_dir: Path) -> None:
    """Put the verified language file in *cache_dir*, or exit with the reason.

    The library checks the SHA-256 of a download before it writes the file.
    """
    os.environ["XBERG_CACHE_DIR"] = str(cache_dir)
    # A language file of the machine would satisfy the call and leave cache_dir empty.
    os.environ["XBERG_TESSDATA_SYSTEM_PATHS"] = "0"
    os.environ.pop("TESSDATA_PREFIX", None)
    try:
        ocr_english()
    except OcrError as error:
        raise SystemExit(f"The Tesseract language file 'eng' is not usable: {error}") from error
    if not language_file(cache_dir).is_file():
        raise SystemExit(f"The Tesseract language file 'eng' is missing from {cache_dir}")


def main(argv: list[str] | None = None) -> None:
    """Run the ``version`` or ``fetch`` command."""
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("version")
    commands.add_parser("fetch").add_argument("cache_dir", type=Path)
    args = parser.parse_args(argv)
    if args.command == "version":
        print(f"version={version('xberg')}")
    else:
        fetch(args.cache_dir.resolve())


if __name__ == "__main__":
    main()

"""A table drawn sideways on a portrait page extracts in displayed order (GH#1400)."""

from __future__ import annotations

import io
from unittest import mock

import pytest
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

from lilbee.data.extract import xberg as xberg_extract
from lilbee.data.extract.document import ExtractMode, extraction_config

ROWS = [
    ("Engine oil", "6.0 quarts (5.7L)", "Motorcraft SAE 5W-20"),
    ("Coolant", "12.1 quarts (11.5L)", "Motorcraft Orange"),
    ("Brake fluid", "as needed", "DOT 4 LV"),
]
COLUMN_X = (0, 160, 340)
ROW_GAP = 24
# Page origin for each content-stream rotation, chosen so every cell stays on the sheet.
ORIGIN = {0: (60, 600), 90: (60, 60), 270: (540, 700)}


def _table_pdf(angle: int) -> bytes:
    """Draw ROWS top row first, after a content-stream rotation of ``angle`` degrees."""
    buf = io.BytesIO()
    page = canvas.Canvas(buf, pagesize=letter)
    page.translate(*ORIGIN[angle])
    page.rotate(angle)
    page.setFont("Helvetica", 12)
    for n, row in enumerate(ROWS):
        for x, cell in zip(COLUMN_X, row, strict=True):
            page.drawString(x, -ROW_GAP * n, cell)
    page.save()
    return buf.getvalue()


def _extracted_lines(pdf: bytes) -> list[str]:
    """Run the PDF through lilbee's paginated extraction config and return its non-blank lines."""
    with mock.patch("lilbee.data.extract.document.build_chunking_config", return_value=None):
        config = extraction_config(ExtractMode.PAGINATED)
    doc = xberg_extract.extract_document(pdf, "application/pdf", filename="t.pdf", config=config)
    text = "\n".join(page.content for page in doc.pages)
    return [line for line in text.splitlines() if line.strip()]


DISPLAYED_ROWS = [" ".join(row) for row in ROWS]


@pytest.mark.parametrize("angle", [0, 90, 270])
def test_a_table_extracts_one_row_per_line_in_displayed_order(angle):
    assert _extracted_lines(_table_pdf(angle)) == DISPLAYED_ROWS

"""Adapted from PaperAgent/corpus/pdf_text.py; handle merged column blocks too."""

import unicodedata
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, TypedDict, cast

if TYPE_CHECKING:
    from pymupdf import Page

Box = tuple[float, float, float, float]
TextBlock = tuple[float, float, float, float, str, int, int]


class Span(TypedDict):
    text: str


class Line(TypedDict):
    bbox: Box
    spans: list[Span]


class Block(TypedDict):
    type: int
    number: int
    bbox: Box
    lines: list[Line]


class PageText(TypedDict):
    blocks: list[Block]


def _classify_block(block: Sequence[float], mid_x: float, tolerance: float = 5.0) -> str:
    """Classify a text block as left-column, right-column, or full-width."""
    x0, x1 = block[0], block[2]
    if x1 <= mid_x + tolerance:
        return "left"
    if x0 >= mid_x - tolerance:
        return "right"
    return "full"


def ordered_text_blocks(page: "Page") -> list[TextBlock]:
    """Read each column top-to-bottom, separated by full-width headings."""
    mid_x = page.rect.width / 2
    text_blocks: list[TextBlock] = []
    # PyMuPDF's documented dict schema is untyped; image blocks are filtered before lines access.
    page_data = cast(PageText, page.get_text("dict"))  # pyright: ignore[reportUnknownMemberType]
    for block in page_data["blocks"]:
        if block["type"] != 0:
            continue
        lines = [(line["bbox"], "".join(s["text"] for s in line["spans"]))
                 for line in block["lines"]]
        columns = {_classify_block(box, mid_x) for box, text in lines if text.strip()}
        if columns == {"left", "right"}:
            # MuPDF can merge aligned left/right lines into one full-width block.
            # Split that block before applying PaperAgent's column band ordering.
            for box, text in lines:
                if text.strip():
                    text_blocks.append((*box, text + "\n", block["number"], 0))
        else:
            text = "\n".join(text for _, text in lines) + "\n"
            if text.strip():
                text_blocks.append((*block["bbox"], text, block["number"], 0))
    text_blocks.sort(key=lambda b: b[1])
    bands: list[list[tuple[str, TextBlock]]] = []
    current: list[tuple[str, TextBlock]] = []
    for block in text_blocks:
        column = _classify_block(block[:4], mid_x)
        if column == "full":
            if current:
                bands.append(current)
                current = []
            bands.append([("full", block)])
        else:
            current.append((column, block))
    if current:
        bands.append(current)

    # Reading left then right avoids interleaving sentences from parallel columns.
    blocks: list[TextBlock] = []
    for band in bands:
        for wanted in ("full", "left", "right"):
            blocks.extend(block for column, block in band if column == wanted)
    return blocks


def order_page_text(page: "Page") -> str:
    return "\n".join(block[4] for block in ordered_text_blocks(page))


def extract_text_from_pdf(pdf_path: Path) -> str:
    """Extract page text and normalize typographic ligatures such as ﬁ to fi."""
    import pymupdf

    with pymupdf.open(pdf_path) as document:
        text = "\n".join(order_page_text(page) for page in document)
    return unicodedata.normalize("NFKC", text)

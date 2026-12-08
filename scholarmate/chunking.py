"""PaperAgent PDF/section handling + EchoMind's parent/child retrieval design.

Offsets refer to NFKC-normalized page text in reading order, not raw PDF bytes.
Parents never cross a page or a detected section; children retain exact offsets.
"""
import re
import unicodedata
from pathlib import Path

from nanobot.agent.tools.scholar_config import ScholarConfig
from scholarmate.models import Chunk, digest
from scholarmate.pdf_text import order_page_text

# Adapted from PaperAgent/retrieval/chunking.py.
SECTION = re.compile(
    r"^(?:(?:\d{1,2}|[IVX]{1,5})[.)]?\s*)?"
    r"(Abstract|Introduction|Related\s+Work|Background|Preliminaries|"
    r"Methods?|Methodology|Approach|Experiments?|Results?|Evaluation|"
    r"Discussion|Conclusion|Limitations|References|Appendix|"
    r"摘要|引言|相关工作|背景|方法|实验|结果|讨论|结论|参考文献|附录)\s*$", re.I,
)


def windows(text: str, size: int, overlap: int = 0):
    """Prefer paragraph/line endings; always make progress, preserving offsets."""
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            boundary = text.rfind("\n", start + size // 2, end)
            if boundary >= 0:
                end = boundary + 1
        if text[start:end].strip():
            yield start, end, text[start:end]
        if end == len(text):
            break
        start = max(start + 1, end - overlap)


def page_chunks(text: str, page: int, paper_id: str, generation: str,
                config: ScholarConfig, previous_section: str = "Unknown") -> tuple[list[Chunk], list[Chunk], str]:
    section, begin, cursor = previous_section, 0, 0
    spans: list[tuple[int, int, str]] = []
    for line in text.splitlines(keepends=True):
        match = SECTION.fullmatch(line.strip()) if len(line.strip()) <= 60 else None
        if match:
            if cursor > begin:
                spans.append((begin, cursor, section))
            begin, section = cursor, match.group(1).title()
        cursor += len(line)
    spans.append((begin, len(text), section))
    parents: list[Chunk] = []
    children: list[Chunk] = []
    for begin, end, label in spans:
        if label.casefold() in {"references", "参考文献"}:
            continue
        for offset, stop, body in windows(text[begin:end], config.parent_chars):
            start = begin + offset
            pid = digest(f"{generation}:{page}:{start}:{begin + stop}")
            parents.append(Chunk(pid, pid, paper_id, page, label, start, begin + stop, body))
            for child_start, child_end, child_text in windows(body, config.child_chars, config.child_overlap):
                cid = digest(f"{pid}:{child_start}:{child_end}")
                children.append(Chunk(cid, pid, paper_id, page, label, start + child_start,
                                      start + child_end, child_text))
    return parents, children, section


def parse_pdf(path: Path, paper_id: str, generation: str, config: ScholarConfig) -> tuple[list[Chunk], list[Chunk]]:
    import pymupdf

    parents: list[Chunk] = []
    children: list[Chunk] = []
    section = "Unknown"
    with pymupdf.open(path) as document:
        if document.needs_pass:  # pyright: ignore[reportUnknownMemberType] -- PyMuPDF extension attribute
            raise ValueError("Encrypted PDFs must be unlocked before import")
        if len(document) > config.max_pages:
            raise ValueError(f"PDF exceeds the {config.max_pages}-page limit")
        for page_index in range(len(document)):
            page = document.load_page(page_index)  # pyright: ignore[reportUnknownMemberType] -- PyMuPDF page_id is untyped
            # Some mathematical glyphs extract as NUL, which PostgreSQL JSONB
            # rejects. Replacement preserves character positions in the page.
            text = unicodedata.normalize("NFKC", order_page_text(page)).replace("\x00", "\ufffd")
            p, c, section = page_chunks(text, page_index + 1, paper_id, generation, config, section)
            parents.extend(p)
            children.extend(c)
    if not children:
        raise ValueError("No extractable text; scanned PDFs require OCR (not included in phase 1)")
    return parents, children

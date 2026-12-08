import asyncio
from dataclasses import asdict
from pathlib import Path

import httpx
import pytest

from nanobot.agent.tools.context import ToolContext
from nanobot.agent.tools.loader import ToolLoader
from nanobot.agent.tools.registry import ToolRegistry
from nanobot.agent.tools.scholar import (
    AskLibraryTool,
    CollectPaperTool,
    ImportStatusTool,
    RetrievePassageTool,
    SearchLibraryTool,
    SearchPapersTool,
)
from nanobot.agent.tools.scholar_config import ScholarConfig
from nanobot.config.schema import ToolsConfig
from scholarmate.chunking import page_chunks, parse_pdf
from scholarmate.literature import arxiv_id, check_request, parse_feed


def test_parent_child_offsets_and_determinism():
    config = ScholarConfig(parent_chars=240, child_chars=100, child_overlap=20)
    text = "1 Introduction\n" + "Long context memory retains evidence. " * 30 + "\n2 Methods\n" + "Sparse retrieval. " * 20
    parents, children, _ = page_chunks(text, 3, "paper", "generation", config)
    assert len(parents) > 2 and len(children) > len(parents)
    by_id = {p.id: p for p in parents}
    for child in children:
        parent = by_id[child.parent_id]
        assert parent.start <= child.start < child.end <= parent.end
        assert text[child.start:child.end] == child.text
        assert child.section == parent.section
    assert page_chunks(text, 3, "paper", "generation", config)[1] == children
    assert page_chunks(text, 3, "paper", "other-version", config)[1][0].id != children[0].id


def test_pdf_reading_order_and_empty_scan(tmp_path, monkeypatch):
    import pymupdf

    path = tmp_path / "paper.pdf"
    with pymupdf.open() as doc:
        page = doc.new_page(width=600, height=800)
        page.insert_text((330, 100), "Right column")
        page.insert_text((30, 100), "Left column")
        doc.save(path)
    parents, children = parse_pdf(path, "p", "g", ScholarConfig())
    assert parents[0].text.index("Left") < parents[0].text.index("Right")
    assert children[0].page == 1
    empty = tmp_path / "scan.pdf"
    with pymupdf.open() as doc:
        doc.new_page()
        doc.save(empty)
    with pytest.raises(ValueError, match="OCR"):
        parse_pdf(empty, "p", "g", ScholarConfig())
    # Real math PDFs can contain extracted NUL glyphs, invalid in PostgreSQL JSONB.
    monkeypatch.setattr("scholarmate.chunking.order_page_text", lambda page: "memory\x00evidence")
    parents, children = parse_pdf(path, "p", "g", ScholarConfig())
    assert parents[0].text == "memory\ufffdevidence"
    assert children[0].end == len("memory\x00evidence")


@pytest.mark.parametrize("value,expected", [("https://arxiv.org/pdf/2401.12345v2.pdf", "2401.12345v2"),
                                           ("hep-th/9901001v1", "hep-th/9901001v1")])
def test_arxiv_identity(value, expected):
    assert arxiv_id(value) == expected


@pytest.mark.parametrize("value", ["http://127.0.0.1/private", "https://arxiv.org.evil/abs/2401.12345", "../secret.pdf"])
def test_arxiv_rejects_arbitrary_download_targets(value):
    with pytest.raises(ValueError):
        arxiv_id(value)


def test_feed_retains_version_and_redirect_uses_guard(monkeypatch):
    feed = b'<feed xmlns="http://www.w3.org/2005/Atom"><entry><id>http://arxiv.org/abs/2401.12345v2</id><title> Test paper </title><summary>Evidence</summary><author><name>A</name></author></entry></feed>'
    paper = parse_feed(feed)[0]
    assert asdict(paper)["version"] == "v2"
    assert paper.paper_id == "arxiv:2401.12345"
    with pytest.raises(ValueError, match="unsupported"):
        check_request(httpx.Request("GET", "https://example.com/pdf"))
    monkeypatch.setattr("scholarmate.literature.validate_url_target", lambda url: (False, "blocked address"))
    with pytest.raises(ValueError, match="blocked address"):
        check_request(httpx.Request("GET", "https://arxiv.org/pdf/2401.12345"))


def test_config_and_opt_in_tool_registration(tmp_path):
    classes = [CollectPaperTool, SearchPapersTool, ImportStatusTool, SearchLibraryTool, AskLibraryTool, RetrievePassageTool]
    registry = ToolRegistry()
    loader = ToolLoader(test_classes=classes)
    ctx = ToolContext(ToolsConfig(), str(tmp_path))
    assert not loader.load(ctx, registry)
    ctx.config.scholar.enable = True
    assert set(loader.load(ctx, registry)) == {"collect_paper", "search_papers", "get_import_status", "ask_library"}
    ctx.config.scholar.raw_evidence_tools = True
    raw_registry = ToolRegistry()
    assert set(loader.load(ctx, raw_registry)) == {"collect_paper", "search_papers", "get_import_status", "search_library", "ask_library", "retrieve_passage"}
    with pytest.raises(ValueError):
        ScholarConfig(child_chars=100, child_overlap=100)


def test_tool_rejects_outside_workspace_before_service_creation(tmp_path, monkeypatch):
    tool = CollectPaperTool(tmp_path, ScholarConfig(enable=True))
    called = []
    monkeypatch.setattr("nanobot.agent.tools.scholar.get_service", lambda *args: called.append(args))
    result = asyncio.run(tool.execute(source=str(tmp_path.parent / "outside.pdf"), source_type="local_pdf"))
    assert result.is_error
    assert not called


def test_search_tool_validates_bounds_before_service_creation(tmp_path):
    result = asyncio.run(SearchLibraryTool(Path(tmp_path), ScholarConfig()).execute(query="test", top_k=1000))
    assert result.is_error

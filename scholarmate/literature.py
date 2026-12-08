"""Adapted from PaperAgent/retrieval/literature.py; all requests use nanobot URL guards."""
import re
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import httpx
from defusedxml import ElementTree

from scholarmate.models import Paper
from nanobot.security.network import validate_url_target

ATOM = "{http://www.w3.org/2005/Atom}"
_lock = threading.Lock()
_last_request = 0.0


def arxiv_id(value: str) -> str:
    value = re.sub(r"^https?://(?:export\.)?arxiv\.org/(?:abs|pdf)/", "", value.strip())
    value = re.sub(r"\.pdf$", "", value)
    if not re.fullmatch(r"(?:\d{4}\.\d{4,5}|[a-z-]+(?:\.[A-Z]{2})?/\d{7})(?:v[1-9]\d*)?", value):
        raise ValueError("Expected an arXiv ID or canonical arxiv.org abs/pdf URL")
    return value


def check_request(request: httpx.Request):
    if request.url.scheme != "https" or request.url.host not in {"arxiv.org", "export.arxiv.org"}:
        raise ValueError("arXiv redirected to an unsupported host")
    valid, reason = validate_url_target(str(request.url))
    if not valid:
        raise ValueError(reason)


def parse_feed(content: bytes) -> list[Paper]:
    root = ElementTree.fromstring(content)
    if root.tag != ATOM + "feed":
        raise ValueError("Expected an arXiv Atom feed")
    papers: list[Paper] = []
    for entry in root.findall(ATOM + "entry"):
        identity = arxiv_id(entry.findtext(ATOM + "id", ""))
        title = " ".join(entry.findtext(ATOM + "title", "").split())
        if not title:
            raise ValueError("arXiv entry has no title")
        version = re.search(r"v\d+$", identity)
        papers.append(Paper(
            "arxiv:" + re.sub(r"v\d+$", "", identity), title,
            "https://arxiv.org/abs/" + identity, version.group() if version else "",
            " ".join(entry.findtext(ATOM + "summary", "").split()),
            [a.findtext(ATOM + "name", "") for a in entry.findall(ATOM + "author")],
            entry.findtext(ATOM + "published", ""), entry.findtext(ATOM + "updated", ""),
        ))
    return papers


class ArxivClient:
    @contextmanager
    def connection(self):
        global _last_request
        with _lock:
            time.sleep(max(0, 3 - (time.monotonic() - _last_request)))
            try:
                with httpx.Client(timeout=60, follow_redirects=True,
                                  headers={"User-Agent": "ScholarMate/0.1 (personal paper library)"},
                                  event_hooks={"request": [check_request]}) as client:
                    yield client
            finally:
                _last_request = time.monotonic()

    def query(self, params: dict[str, str | int]) -> list[Paper]:
        with self.connection() as client:
            with client.stream("GET", "https://export.arxiv.org/api/query", params=params) as response:
                response.raise_for_status()
                content = bytearray()
                for block in response.iter_bytes():
                    content.extend(block)
                    if len(content) > 2 * 1024 * 1024:
                        raise ValueError("arXiv feed exceeds size limit")
        return parse_feed(bytes(content))

    def search(self, query: str, limit: int = 10) -> list[Paper]:
        if not query.strip() or not 1 <= limit <= 30:
            raise ValueError("Supply a query and limit between 1 and 30")
        return self.query({"search_query": query, "start": 0, "max_results": limit, "sortBy": "relevance"})

    def resolve(self, value: str) -> Paper:
        identifier = arxiv_id(value)
        papers = self.query({"id_list": identifier})
        if len(papers) != 1 or papers[0].paper_id != "arxiv:" + re.sub(r"v\d+$", "", identifier):
            raise ValueError("arXiv did not return the requested paper")
        if not papers[0].version:
            raise ValueError("arXiv metadata must resolve a concrete version")
        requested_version = re.search(r"v\d+$", identifier)
        if requested_version and papers[0].version != requested_version.group():
            raise ValueError("arXiv returned a different version")
        return papers[0]

    def recent(self, query: str, limit: int = 30) -> list[Paper]:
        if not query.strip() or not 1 <= limit <= 30:
            raise ValueError("Supply a query and limit between 1 and 30")
        return self.query({"search_query": query, "start": 0, "max_results": limit,
                           "sortBy": "submittedDate", "sortOrder": "descending"})

    def download(self, paper: Paper, destination: Path, max_bytes: int):
        url = "https://arxiv.org/pdf/" + arxiv_id(paper.source)
        try:
            with self.connection() as client, client.stream("GET", url) as response:
                response.raise_for_status()
                size = 0
                with destination.open("wb") as output:
                    for block in response.iter_bytes():
                        size += len(block)
                        if size > max_bytes:
                            raise ValueError("PDF exceeds configured size limit")
                        output.write(block)
            with destination.open("rb") as handle:
                if handle.read(4) != b"%PDF":
                    raise ValueError("Downloaded content is not a PDF")
        except Exception:
            destination.unlink(missing_ok=True)
            raise

"""Serializable evidence contracts shared by ingestion and retrieval."""
from dataclasses import dataclass, field
from hashlib import sha256
from typing import NotRequired, Protocol, TypedDict


class PaperData(TypedDict):
    paper_id: str
    title: str
    source: str
    version: str
    abstract: str
    authors: list[str]
    published: NotRequired[str]
    updated: NotRequired[str]


class GenerationSummary(TypedDict):
    metadata: PaperData
    parent_count: int
    child_count: int


class ImportStatus(TypedDict):
    paper_id: str
    status: str
    searchable: bool
    error: NotRequired[str | None]
    active_generation: NotRequired[str | None]
    active: NotRequired[GenerationSummary | None]
    reused: NotRequired[bool]


class Location(TypedDict):
    page: int
    section: str
    start: int
    end: int


class ChildMatch(Location):
    child_id: str
    text: str


class ParentEvidence(Location):
    id: str
    parent_id: str
    paper_id: str
    text: str
    paper: PaperData
    matches: NotRequired[list[ChildMatch]]
    rerank_score: NotRequired[float]


class HitEntity(TypedDict):
    parent_id: str
    text: str
    location: Location


class VectorHit(TypedDict):
    id: str
    entity: HitEntity


class Degradation(TypedDict):
    stage: str
    reason: str
    fallback: str


class SearchResult(TypedDict):
    results: list[ParentEvidence]
    degradations: list[Degradation]
    reason: NotRequired[str]
    mode: NotRequired[str]


def digest(value: str | bytes) -> str:
    return sha256(value.encode() if isinstance(value, str) else value).hexdigest()


@dataclass(frozen=True)
class Paper:
    paper_id: str
    title: str
    source: str
    version: str = ""
    abstract: str = ""
    authors: list[str] = field(default_factory=list)
    published: str = ""
    updated: str = ""


@dataclass(frozen=True)
class Chunk:
    id: str
    parent_id: str
    paper_id: str
    page: int
    section: str
    start: int
    end: int
    text: str


class Embedder(Protocol):
    def encode(self, texts: list[str]) -> list[list[float]]: ...

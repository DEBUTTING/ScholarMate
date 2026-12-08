from typing import Literal

from pydantic import Field, model_validator

from nanobot.config_base import Base


class ScholarConfig(Base):
    enable: bool = False
    raw_evidence_tools: bool = False
    postgres_dsn: str = Field(default="postgresql://scholarmate:scholarmate@127.0.0.1:55432/scholarmate", repr=False)
    qdrant_url: str = "http://127.0.0.1:6333"
    qdrant_api_key: str | None = Field(default=None, repr=False)
    qdrant_timeout_seconds: int = Field(default=15, ge=1, le=60)
    qdrant_write_timeout_seconds: int = Field(default=120, ge=15, le=300)
    bm25_k: float = Field(default=1.2, gt=0)
    bm25_b: float = Field(default=0.75, ge=0, le=1)
    bm25_avg_len: float = Field(default=256, gt=0)
    collection: str = Field(default="scholarmate_chunks", pattern=r"^[A-Za-z][A-Za-z0-9_]{0,100}$")
    embedding_model: str = "BAAI/bge-m3"
    embedding_dimension: int = Field(default=1024, ge=1, le=32768)
    embedding_revision: str | None = None
    model_cache: str | None = None
    device: str = "cpu"
    parent_chars: int = Field(default=2400, ge=200, le=10000)
    child_chars: int = Field(default=600, ge=50, le=4000)
    child_overlap: int = Field(default=100, ge=0)
    candidate_k: int = Field(default=40, ge=5, le=200)
    reranker_model: str | None = None
    reranker_preset: str | None = None
    reranker_config_path: str | None = None
    reranker_timeout_seconds: float = Field(default=10, ge=1, le=60)
    max_pdf_bytes: int = Field(default=50 * 1024 * 1024, ge=1024, le=100 * 1024 * 1024)
    max_pages: int = Field(default=500, ge=1, le=2000)
    qa_max_evidence_calls: int = Field(default=4, ge=2, le=6)
    qa_timeout_seconds: int = Field(default=180, ge=10, le=600)
    qa_stage_timeout_seconds: float = Field(default=45, ge=5, le=120)
    routing_reasoning_effort: Literal["none", "low"] | None = "none"
    generation_reasoning_effort: Literal["none", "low"] | None = "none"
    audit_reasoning_effort: Literal["none", "low"] | None = "none"
    memory_enable: bool = True
    memory_context_chars: int = Field(default=4000, ge=500, le=8000)
    research_context_tokens: int = Field(default=6000, ge=1000, le=16000)
    research_compact_timeout_seconds: float = Field(default=15, ge=1, le=60)
    brief_lookback_days: int = Field(default=7, ge=1, le=30)
    brief_max_papers: int = Field(default=3, ge=1, le=5)
    brief_timeout_seconds: int = Field(default=180, ge=10, le=300)

    @model_validator(mode="after")
    def validate_chunk_sizes(self):
        if self.reranker_preset and not self.reranker_model:
            raise ValueError("reranker_preset requires reranker_model")
        if not self.child_overlap < self.child_chars <= self.parent_chars:
            raise ValueError("Require child_overlap < child_chars <= parent_chars")
        return self

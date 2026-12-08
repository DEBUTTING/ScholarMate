"""Import generations, publish atomically, and return attributable parent evidence."""
import json
import shutil
import tempfile
import threading
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, cast

from nanobot.agent.tools.scholar_config import ScholarConfig
from scholarmate.chunking import parse_pdf
from scholarmate.literature import ArxivClient, arxiv_id
from scholarmate.models import (
    ChildMatch,
    Degradation,
    Embedder,
    ImportStatus,
    Paper,
    PaperData,
    ParentEvidence,
    SearchResult,
    digest,
)
from scholarmate.repository import Repository
from scholarmate.vectors import SentenceEmbedder, VectorIndex

if TYPE_CHECKING:
    from sentence_transformers import CrossEncoder


class ScholarService:
    def __init__(self, workspace: Path, config: ScholarConfig, *, embedder: Embedder | None = None):
        self.config = config
        workspace = workspace.expanduser().resolve()
        self.root = (workspace / ".scholarmate").resolve()
        if not self.root.is_relative_to(workspace):
            raise ValueError("ScholarMate storage must stay inside its workspace")
        self.root.mkdir(parents=True, exist_ok=True)
        self.library = digest(str(workspace))
        # Keep this content identity stable so migration preserves saved citations.
        # Backend/tokenizer readiness is tracked separately by index.signature.
        self.fingerprint = digest(json.dumps({
            "schema": 1, "model": config.embedding_model, "revision": config.embedding_revision,
            "dimension": config.embedding_dimension, "parent": config.parent_chars,
            "child": config.child_chars, "overlap": config.child_overlap,
            "analyzer": "standard", "collection": config.collection,
        }, sort_keys=True))
        self.repository = Repository(config.postgres_dsn, self.library)
        self.index = VectorIndex(config, self.library)
        self.embedder = embedder or SentenceEmbedder(config)
        self.arxiv = ArxivClient()
        self._reranker: CrossEncoder | None = None
        self._rerank_lock = threading.Lock()
        try:
            self.repository.initialize()
            with self.repository.connect() as db, db.transaction():
                db.execute("SELECT pg_advisory_xact_lock(%s)", (int(digest(config.collection)[:15], 16),))
                self.index.initialize()
        except Exception:
            self.index.close()
            raise

    def close(self):
        self.index.close()

    def managed_path(self, name: str) -> Path:
        path = (self.root / name).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError("Managed paper path escapes storage")
        return path

    def collect_arxiv(self, identifier: str) -> ImportStatus:
        paper = self.arxiv.resolve(arxiv_id(identifier))
        return self._collect(paper)

    def collect_pdf(self, path: Path, title: str | None = None) -> ImportStatus:
        path = path.resolve(strict=True)
        if path.suffix.casefold() != ".pdf" or path.stat().st_size > self.config.max_pdf_bytes:
            raise ValueError("Expected a PDF within the configured file size limit")
        file_hash = digest(path.read_bytes())
        paper = Paper("local:" + file_hash, title or path.stem, "local:" + file_hash)
        return self._collect(paper, path)

    def _collect(self, paper: Paper, local_path: Path | None = None) -> ImportStatus:
        with self.repository.paper_lock(paper.paper_id):
            self.repository.begin(paper)
            try:
                with tempfile.TemporaryDirectory(prefix="import-", dir=self.root) as temporary:
                    pdf = Path(temporary) / "paper.pdf"
                    if local_path is None:
                        self.arxiv.download(paper, pdf, self.config.max_pdf_bytes)
                    else:
                        shutil.copyfile(local_path, pdf)
                    if pdf.stat().st_size > self.config.max_pdf_bytes:
                        raise ValueError("PDF exceeds configured size limit")
                    with pdf.open("rb") as handle:
                        if handle.read(4) != b"%PDF":
                            raise ValueError("File is not a PDF")
                    file_hash = digest(pdf.read_bytes())
                    if paper.paper_id.startswith("local:") and paper.paper_id != "local:" + file_hash:
                        raise ValueError("Source PDF changed during import; retry")
                    generation = digest(f"{self.library}:{paper.paper_id}:{paper.version}:{file_hash}:{self.fingerprint}")
                    ready_count = self.repository.ready_child_count(generation, self.index.signature)
                    if ready_count is not None and self.index.count(generation) == ready_count:
                        self.repository.publish(paper.paper_id, generation, self.index.signature)
                        return {**self.repository.status(paper.paper_id), "reused": True}
                    self.repository.set_status(paper.paper_id, "parsing")
                    parents, children = parse_pdf(pdf, paper.paper_id, generation, self.config)
                    self.repository.stage(paper, generation, self.fingerprint, file_hash, parents, len(children))
                    self.repository.set_status(paper.paper_id, "indexing")
                    for start in range(0, len(children), 32):
                        batch = children[start:start + 32]
                        vectors = self.embedder.encode([c.text for c in batch])
                        if any(len(v) != self.config.embedding_dimension for v in vectors):
                            raise ValueError("Embedding dimension mismatch")
                        self.index.upsert(generation, batch, vectors)
                    if self.index.count(generation) != len(children):
                        raise RuntimeError("Index count verification failed; generation was not published")
                    # Preserve the original before publishing its active generation.
                    pdf.replace(self.managed_path(generation + ".pdf"))
                    self.repository.publish(paper.paper_id, generation, self.index.signature)
                    return {**self.repository.status(paper.paper_id), "reused": False}
            except Exception as error:
                # Do not persist transport errors that could include connection credentials.
                message = str(error) if isinstance(error, ValueError) else type(error).__name__
                self.repository.set_status(paper.paper_id, "failed", message[:500])
                raise

    def search(self, query: str, *, sparse_query: str | None = None, top_k: int = 5,
               paper_ids: list[str] | None = None) -> SearchResult:
        if not query.strip() or not 1 <= top_k <= 10:
            raise ValueError("Supply a nonempty query and top_k between 1 and 10")
        if paper_ids is not None and (not paper_ids or len(paper_ids) > 50):
            raise ValueError("paper_ids must contain 1 to 50 paper identities")
        generations = self.repository.active_generations(self.fingerprint, paper_ids, self.index.signature)
        if not generations:
            return {"results": [], "degradations": [], "reason": "No ready papers for this index configuration"}
        vector = self.embedder.encode([query])[0]
        if len(vector) != self.config.embedding_dimension:
            raise ValueError("Embedding dimension mismatch")
        hits, fallback = self.index.search(sparse_query or query, vector, generations, max(top_k, self.config.candidate_k))
        # EchoMind's ordered dedup: SQL ANY does not preserve retrieval order.
        ids = list(dict.fromkeys(h["entity"]["parent_id"] for h in hits))
        parents = self.repository.parents(ids, generations)
        results: list[ParentEvidence] = [{**parents[pid], "matches": [
            ChildMatch(child_id=h["id"], text=h["entity"]["text"], **h["entity"]["location"])
            for h in hits if h["entity"]["parent_id"] == pid
        ]} for pid in ids if pid in parents]
        degradations: list[Degradation] = [fallback] if fallback else []
        if self.config.reranker_model and results:
            try:
                if self.config.reranker_preset:
                    from scholarmate.reranking import remote_scores

                    scores = remote_scores(self.config, query, [r["text"] for r in results])
                else:
                    with self._rerank_lock:
                        if self._reranker is None:
                            from sentence_transformers import CrossEncoder

                            self._reranker = CrossEncoder(self.config.reranker_model, device=self.config.device,
                                                          cache_folder=self.config.model_cache)
                        scores = self._reranker.predict([(query, r["text"]) for r in results])  # pyright: ignore[reportUnknownMemberType] -- third-party overloads
                for result, score in zip(results, scores, strict=True):
                    result["rerank_score"] = float(score)
                results.sort(key=lambda r: r.get("rerank_score", 0.0), reverse=True)
            except Exception as error:
                degradations.append({"stage": "rerank", "reason": type(error).__name__, "fallback": "retrieval_order"})
        return {"results": results[:top_k], "degradations": degradations,
                "mode": "dense" if fallback else "hybrid_rrf"}

    def find_papers(self, query: str, limit: int = 10) -> list[PaperData]:
        return [cast(PaperData, asdict(paper)) for paper in self.arxiv.search(query, limit)]

    def passages(self, evidence_id: str, *, context: int = 0,
                 paper_ids: list[str] | None = None) -> list[ParentEvidence]:
        if context not in (0, 1) or not evidence_id:
            raise ValueError("Supply an evidence ID and context 0 or 1")
        generations = self.repository.active_generations(self.fingerprint, paper_ids, self.index.signature)
        return self.repository.passages(evidence_id, generations, context)

"""Qdrant dense/BM25 retrieval behind the existing parent-evidence contract."""
import json
import math
import threading
import uuid
from importlib.metadata import version
from typing import cast

from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import UnexpectedResponse

from nanobot.agent.tools.scholar_config import ScholarConfig
from scholarmate.models import Chunk, Degradation, VectorHit, digest


def index_signature(config: ScholarConfig) -> str:
    return digest(json.dumps({"backend": "qdrant-v1", "url": config.qdrant_url.rstrip("/"),
        "collection": config.collection, "dimension": config.embedding_dimension,
        "bm25": "Qdrant/bm25", "language": "english", "fastembed": version("fastembed"),
        "k": config.bm25_k, "b": config.bm25_b, "avg_len": config.bm25_avg_len}, sort_keys=True))


class SentenceEmbedder:
    def __init__(self, config: ScholarConfig):
        self.config = config
        self._model = None
        self._lock = threading.Lock()

    def encode(self, texts: list[str]) -> list[list[float]]:
        from sentence_transformers import SentenceTransformer

        with self._lock:
            if self._model is None:
                self._model = SentenceTransformer(self.config.embedding_model, device=self.config.device,
                                                  cache_folder=self.config.model_cache,
                                                  revision=self.config.embedding_revision)
            vectors = self._model.encode(texts, batch_size=16, normalize_embeddings=True, show_progress_bar=False)  # pyright: ignore[reportUnknownMemberType] -- third-party overloads
            if vectors.shape[1] != self.config.embedding_dimension:
                raise ValueError("Embedding dimension does not match scholar.embeddingDimension")
            return [[float(value) for value in row] for row in vectors]


class BM25Encoder:
    """English paper tokenizer. Qdrant applies IDF; queries must use query_embed."""
    def __init__(self, config: ScholarConfig):
        self.config = config
        self._model = None
        self._lock = threading.Lock()

    def encode(self, texts: list[str], *, query: bool = False) -> list[models.SparseVector]:
        from fastembed import SparseTextEmbedding

        with self._lock:
            if self._model is None:
                self._model = SparseTextEmbedding("Qdrant/bm25", cache_dir=self.config.model_cache,
                    language="english", k=self.config.bm25_k, b=self.config.bm25_b,
                    avg_len=self.config.bm25_avg_len)
            rows = self._model.query_embed(texts) if query else self._model.embed(texts)
            return [models.SparseVector(indices=row.indices.tolist(), values=row.values.tolist()) for row in rows]


class VectorIndex:
    def __init__(self, config: ScholarConfig, library: str):
        self.config, self.library = config, library
        self.client = QdrantClient(url=config.qdrant_url, api_key=config.qdrant_api_key,
                                   timeout=config.qdrant_timeout_seconds)
        self.collection = config.collection
        self.sparse = BM25Encoder(config)
        self.signature = index_signature(config)

    def initialize(self):
        if not self.client.collection_exists(self.collection):
            self.client.create_collection(self.collection,
                vectors_config={"dense": models.VectorParams(size=self.config.embedding_dimension,
                                                             distance=models.Distance.COSINE)},
                sparse_vectors_config={"sparse": models.SparseVectorParams(modifier=models.Modifier.IDF)},
                hnsw_config=models.HnswConfigDiff(m=16, ef_construct=200),
                timeout=self.config.qdrant_write_timeout_seconds)
        info = self.client.get_collection(self.collection)
        params = info.config.params
        dense = params.vectors.get("dense") if isinstance(params.vectors, dict) else None
        sparse = (params.sparse_vectors or {}).get("sparse")
        if (dense is None or dense.size != self.config.embedding_dimension or dense.distance != models.Distance.COSINE
                or sparse is None or sparse.modifier != models.Modifier.IDF):
            raise ValueError("Incompatible Qdrant collection schema; use a new collection")
        for field in ("library", "generation", "parent_id"):
            existing = info.payload_schema.get(field)
            if existing is None:
                self.client.create_payload_index(self.collection, field, models.PayloadSchemaType.KEYWORD,
                    wait=True, timeout=self.config.qdrant_write_timeout_seconds)
            elif existing.data_type != models.PayloadSchemaType.KEYWORD:
                raise ValueError("Incompatible Qdrant payload index; use a new collection")

    def close(self):
        self.client.close()

    def scope(self, generations: list[str] | None = None) -> models.Filter:
        conditions: list[models.Condition] = [models.FieldCondition(key="library", match=models.MatchValue(value=self.library))]
        if generations is not None:
            conditions.append(models.FieldCondition(key="generation", match=models.MatchAny(any=generations)))
        return models.Filter(must=conditions)

    def point_id(self, child_id: str) -> str:
        return str(uuid.uuid5(uuid.NAMESPACE_URL, "scholarmate:" + self.library + ":" + child_id))

    def upsert(self, generation: str, chunks: list[Chunk], vectors: list[list[float]]):
        if len(chunks) != len(vectors) or any(len(v) != self.config.embedding_dimension or
                not all(math.isfinite(x) for x in v) for v in vectors):
            raise ValueError("Invalid embedding batch")
        sparse = self.sparse.encode([c.text for c in chunks])
        points = [models.PointStruct(id=self.point_id(c.id), vector={"dense": v, "sparse": s},
            payload={"id": c.id, "library": self.library, "generation": generation, "parent_id": c.parent_id,
                     "text": c.text, "location": {"page": c.page, "start": c.start, "end": c.end, "section": c.section}})
            for c, v, s in zip(chunks, vectors, sparse, strict=True)]
        if points:
            self.client.upsert(self.collection, points, wait=True, timeout=self.config.qdrant_write_timeout_seconds)

    def count(self, generation: str) -> int:
        return self.client.count(self.collection, count_filter=self.scope([generation]), exact=True).count

    def delete_library(self):
        self.client.delete(self.collection, models.FilterSelector(filter=self.scope()), wait=True,
                           timeout=self.config.qdrant_write_timeout_seconds)

    def _hits(self, points: list[models.ScoredPoint], generations: list[str]) -> list[VectorHit]:
        hits: list[VectorHit] = []
        for point in points:
            p = point.payload or {}
            if p.get("library") != self.library or p.get("generation") not in generations:
                raise ValueError("Qdrant returned evidence outside the requested scope")
            hits.append(cast(VectorHit, {"id": p["id"], "entity": {
                "parent_id": p["parent_id"], "text": p["text"], "location": p["location"]}}))
        return hits

    def dense_search(self, vector: list[float], generations: list[str], limit: int) -> list[VectorHit]:
        result = self.client.query_points(self.collection, query=vector, using="dense",
            query_filter=self.scope(generations), search_params=models.SearchParams(hnsw_ef=max(64, limit)),
            limit=limit, with_payload=True, with_vectors=False)
        return self._hits(result.points, generations)

    def search(self, query: str, vector: list[float], generations: list[str], limit: int) -> tuple[list[VectorHit], Degradation | None]:
        if not generations:
            return [], None
        try:
            sparse = self.sparse.encode([query], query=True)[0]
        except Exception as error:
            return self.dense_search(vector, generations, limit), {
                "stage": "hybrid", "reason": type(error).__name__, "fallback": "dense"}
        if not sparse.indices:
            return self.dense_search(vector, generations, limit), {
                "stage": "hybrid", "reason": "empty_sparse_query", "fallback": "dense"}
        scope = self.scope(generations)
        try:
            result = self.client.query_points(self.collection, prefetch=[
                models.Prefetch(query=vector, using="dense", filter=scope, limit=limit,
                                params=models.SearchParams(hnsw_ef=max(64, limit))),
                models.Prefetch(query=sparse, using="sparse", filter=scope, limit=limit)],
                query=models.RrfQuery(rrf=models.Rrf(k=60)), query_filter=scope,
                limit=limit, with_payload=True, with_vectors=False)
        except UnexpectedResponse as error:
            if error.status_code is None or error.status_code < 500:
                raise
            return self.dense_search(vector, generations, limit), {
                "stage": "hybrid", "reason": type(error).__name__, "fallback": "dense"}
        return self._hits(result.points, generations), None

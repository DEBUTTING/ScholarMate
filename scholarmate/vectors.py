# pymilvus exposes untyped/decorated API methods; normalize results at this adapter boundary.
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false
"""EchoMind's HNSW + built-in BM25 + RRF, isolated from LangChain/LangGraph."""
import json
import threading
from collections.abc import Callable
from typing import Any, cast

from pymilvus import AnnSearchRequest, DataType, Function, FunctionType, RRFRanker
from pymilvus.exceptions import MilvusException
from pymilvus.milvus_client.milvus_client import MilvusClient

from nanobot.agent.tools.scholar_config import ScholarConfig
from scholarmate.models import Chunk, Degradation, VectorHit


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
            vectors = self._model.encode(texts, batch_size=16, normalize_embeddings=True, show_progress_bar=False)
            if vectors.shape[1] != self.config.embedding_dimension:
                raise ValueError("Embedding dimension does not match scholar.embeddingDimension")
            return [[float(value) for value in row] for row in vectors]


class VectorIndex:
    def __init__(self, config: ScholarConfig, library: str):
        self.config, self.library = config, library
        self.client = MilvusClient(uri=config.milvus_uri, token=config.milvus_token, timeout=30)
        self.collection = config.collection

    def initialize(self):
        # pymilvus 2.6's decorators incorrectly infer coroutine returns on these
        # synchronous MilvusClient methods; narrow the boundary to the sync API.
        exists = cast(Callable[[str], bool], self.client.has_collection)
        describe = cast(Callable[[str], dict[str, Any]], self.client.describe_collection)
        if exists(self.collection):
            fields: list[dict[str, Any]] = describe(self.collection)["fields"]
            dimensions = {f["name"]: f.get("params", {}).get("dim") for f in fields}
            if int(dimensions.get("dense", 0)) != self.config.embedding_dimension:
                raise ValueError("Milvus collection dimension differs; use a new collection")
            required = {"id", "library", "generation", "parent_id", "text", "dense", "sparse"}
            if not required.issubset(dimensions):
                raise ValueError("Incompatible Milvus collection schema; use a new collection")
        else:
            schema = self.client.create_schema(auto_id=False, enable_dynamic_field=False)
            for name, length in (("id", 64), ("library", 64), ("generation", 64), ("parent_id", 64)):
                schema.add_field(name, DataType.VARCHAR, max_length=length, is_primary=name == "id")
            schema.add_field("text", DataType.VARCHAR, max_length=65535, enable_analyzer=True,
                             analyzer_params={"type": "standard"})
            schema.add_field("dense", DataType.FLOAT_VECTOR, dim=self.config.embedding_dimension)
            schema.add_field("sparse", DataType.SPARSE_FLOAT_VECTOR)
            schema.add_field("location", DataType.JSON)
            schema.add_function(Function(name="bm25", function_type=FunctionType.BM25,
                                         input_field_names=["text"], output_field_names=["sparse"]))
            indexes = self.client.prepare_index_params()
            indexes.add_index(field_name="dense", index_type="HNSW", metric_type="COSINE",
                              params={"M": 16, "efConstruction": 200})
            indexes.add_index(field_name="sparse", index_type="SPARSE_INVERTED_INDEX", metric_type="BM25")
            self.client.create_collection(self.collection, schema=schema, index_params=indexes,
                                          consistency_level="Strong")
        self.client.load_collection(self.collection)

    def close(self):
        self.client.close()

    def upsert(self, generation: str, chunks: list[Chunk], vectors: list[list[float]]):
        rows = [{"id": c.id, "library": self.library, "generation": generation, "parent_id": c.parent_id,
                 "text": c.text, "dense": vector,
                 "location": {"page": c.page, "start": c.start, "end": c.end, "section": c.section}}
                for c, vector in zip(chunks, vectors, strict=True)]
        self.client.upsert(self.collection, rows)

    def count(self, generation: str) -> int:
        rows = cast(list[dict[str, Any]], self.client.query(self.collection,
                                 filter=f'library == {json.dumps(self.library)} and generation == {json.dumps(generation)}',
                                 output_fields=["count(*)"], consistency_level="Strong"))
        return rows[0]["count(*)"]

    def search(self, query: str, vector: list[float], generations: list[str], limit: int) -> tuple[list[VectorHit], Degradation | None]:
        expr = f"library == {json.dumps(self.library)} and generation in {json.dumps(generations)}"
        dense = AnnSearchRequest([vector], "dense", {"metric_type": "COSINE", "params": {"ef": max(64, limit)}},
                                 limit=limit, expr=expr)
        sparse = AnnSearchRequest([query], "sparse", {"metric_type": "BM25"}, limit=limit, expr=expr)
        degradation: Degradation | None = None
        try:
            result = cast(list[list[VectorHit]], self.client.hybrid_search(self.collection, [dense, sparse], RRFRanker(), limit=limit,
                                               output_fields=["parent_id", "text", "location"], consistency_level="Strong"))
        except MilvusException as error:
            degradation = {"stage": "hybrid", "reason": type(error).__name__, "fallback": "dense"}
            result = cast(list[list[VectorHit]], self.client.search(self.collection, [vector], anns_field="dense", filter=expr,
                                       search_params={"metric_type": "COSINE", "params": {"ef": max(64, limit)}},
                                       limit=limit, output_fields=["parent_id", "text", "location"],
                                       consistency_level="Strong"))
        # Explicit output_fields and the collection schema define the hit contract.
        return result[0], degradation

"""Read-only Milvus baseline for migration evaluation; never used by the agent."""
import json
from typing import cast

from pymilvus import AnnSearchRequest, MilvusClient, RRFRanker
from pymilvus.exceptions import MilvusException

from nanobot.agent.tools.scholar_config import ScholarConfig
from scholarmate.models import Degradation, VectorHit


class VectorIndex:
    def __init__(self, config: ScholarConfig, library: str, uri="http://127.0.0.1:19530", token=""):
        self.client = MilvusClient(uri=uri, token=token, timeout=30)
        self.library, self.collection = library, config.collection

    def close(self):
        self.client.close()

    def dense_search(self, vector, generations, limit):
        expr = f"library == {json.dumps(self.library)} and generation in {json.dumps(generations)}"
        return self.client.search(self.collection, [vector], anns_field="dense", filter=expr,
            search_params={"metric_type": "COSINE", "params": {"ef": max(64, limit)}}, limit=limit,
            output_fields=["parent_id", "text", "location"], consistency_level="Strong")[0]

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

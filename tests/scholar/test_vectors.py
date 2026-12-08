from types import SimpleNamespace

import httpx
import pytest
from qdrant_client import models
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from nanobot.agent.tools.scholar_config import ScholarConfig
from scholarmate.vectors import VectorIndex


@pytest.fixture
def index():
    value = VectorIndex(ScholarConfig(embedding_dimension=2), "library-a")
    value.sparse = SimpleNamespace(encode=lambda *args, **kwargs: [models.SparseVector(indices=[1], values=[1.])])
    yield value
    value.close()


def test_both_prefetches_and_fusion_enforce_scope_and_rrf_constant(index, monkeypatch):
    def query(*args, **kwargs):
        expected = index.scope(["generation"])
        assert kwargs["query_filter"] == expected
        assert all(p.filter == expected for p in kwargs["prefetch"])
        assert kwargs["query"].rrf.k == 60
        return SimpleNamespace(points=[])
    monkeypatch.setattr(index.client, "query_points", query)
    assert index.search("memory", [1., 0.], ["generation"], 5) == ([], None)


def test_database_outage_is_not_reported_as_successful_dense_fallback(index, monkeypatch):
    calls = []
    def query(*args, **kwargs):
        calls.append(kwargs)
        raise ResponseHandlingException(httpx.ConnectError("offline"))
    monkeypatch.setattr(index.client, "query_points", query)
    with pytest.raises(ResponseHandlingException):
        index.search("memory", [1., 0.], ["generation"], 5)
    assert len(calls) == 1


def test_hybrid_server_error_falls_back_once_with_same_scope(index, monkeypatch):
    calls = []
    def query(*args, **kwargs):
        calls.append(kwargs)
        if "prefetch" in kwargs:
            raise UnexpectedResponse(500, "error", b"{}", httpx.Headers())
        assert kwargs["query_filter"] == index.scope(["generation"])
        assert kwargs["using"] == "dense"
        return SimpleNamespace(points=[])
    monkeypatch.setattr(index.client, "query_points", query)
    hits, fallback = index.search("memory", [1., 0.], ["generation"], 5)
    assert hits == [] and fallback["fallback"] == "dense" and len(calls) == 2

import json
from types import SimpleNamespace

import httpx
import pytest

from nanobot.agent.tools.scholar_config import ScholarConfig
from nanobot.config.schema import Config
from scholarmate import reranking
from scholarmate.service import ScholarService


@pytest.fixture
def remote(monkeypatch):
    source = Config.model_validate({"modelPresets": {"ranking": {"model": "DeepSeek", "provider": "deepseek"}},
        "providers": {"deepseek": {"apiBase": "https://models.example/v1", "apiKey": "test-key"}}})
    monkeypatch.setattr(reranking, "load_config", lambda path: source)
    monkeypatch.setattr(reranking, "validate_url_target", lambda url: (True, ""))
    original_client = httpx.Client
    requests = []

    def install(response):
        def handle(request):
            requests.append(request)
            assert request.headers["Authorization"] == "Bearer test-key"
            assert json.loads(request.content)["model"] == "Reranker"
            if isinstance(response, Exception):
                raise response
            return response
        monkeypatch.setattr(reranking.httpx, "Client", lambda **kwargs:
                            original_client(transport=httpx.MockTransport(handle), **kwargs))

    config = ScholarConfig(reranker_model="Reranker", reranker_preset="ranking", embedding_dimension=1)
    return config, install, requests


def service(config):
    instance = object.__new__(ScholarService)
    instance.config, instance.fingerprint = config, "index-v1"
    parents = {f"p{i}": {"id": f"p{i}", "parent_id": f"p{i}", "paper_id": "paper", "text": f"Document {i}",
        "page": 1, "section": "Method", "start": 0, "end": 10,
        "paper": {"title": "Paper", "source": "local:paper"}} for i in range(3)}
    hits = [{"id": f"c{i}", "entity": {"parent_id": f"p{i}", "text": f"child {i}",
        "location": {"page": 1, "section": "Method", "start": 0, "end": 7}}} for i in range(3)]
    instance.repository = SimpleNamespace(active_generations=lambda *args: ["g1"], parents=lambda *args: parents)
    instance.index = SimpleNamespace(signature="qdrant-test", search=lambda *args: (hits, None))
    instance.embedder = SimpleNamespace(encode=lambda texts: [[1.]])
    return instance


def test_remote_ranking_maps_response_indexes_before_sorting(remote):
    config, install, requests = remote
    install(httpx.Response(200, json={"results": [{"index": 2, "relevance_score": 0.9},
        {"index": 0, "relevance_score": 0.3}, {"index": 1, "relevance_score": 0.6}]}))
    result = service(config).search("query", top_k=2)
    assert [r["id"] for r in result["results"]] == ["p2", "p1"]
    assert [r["rerank_score"] for r in result["results"]] == [0.9, 0.6]
    assert not result["degradations"]
    assert requests[0].url.path == "/v1/rerank"
    assert json.loads(requests[0].content)["top_n"] == 3


@pytest.mark.parametrize("response", [httpx.Response(503), httpx.ReadTimeout("timeout"),
    httpx.Response(302, headers={"Location": "https://other.example/rerank"}),
    httpx.Response(200, json={"results": [{"index": 0, "relevance_score": 0.5}]}),
    httpx.Response(200, json={"results": [{"index": 0, "relevance_score": 0.5}] * 3}),
    httpx.Response(200, content=b'{"results":[{"index":0,"relevance_score":NaN}]}')])
def test_remote_failure_preserves_rrf_order_without_partial_scores(remote, response):
    config, install, requests = remote
    install(response)
    result = service(config).search("query", top_k=3)
    assert [r["id"] for r in result["results"]] == ["p0", "p1", "p2"]
    assert all("rerank_score" not in r for r in result["results"])
    assert result["degradations"][0]["fallback"] == "retrieval_order"
    assert len(requests) == 1


def test_remote_url_guard_runs_before_credentials_leave_process(remote, monkeypatch):
    config, install, requests = remote
    install(httpx.Response(200))
    monkeypatch.setattr(reranking, "validate_url_target", lambda url: (False, "blocked"))
    result = service(config).search("query", top_k=2)
    assert result["degradations"][0]["reason"] == "ValueError" and requests == []

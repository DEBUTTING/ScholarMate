"""Real PostgreSQL/Qdrant tests. Run with SCHOLAR_INTEGRATION=1 and compose up.

The deterministic vectors isolate storage/recovery correctness; they are NOT
semantic-retrieval evaluation. Real BGE smoke testing is documented separately.
"""
import json
import math
import os

import pytest

from nanobot.agent.tools.scholar_config import ScholarConfig
from scholarmate.models import Paper
from scholarmate.service import ScholarService

pytestmark = pytest.mark.skipif(os.environ.get("SCHOLAR_INTEGRATION") != "1", reason="Requires ScholarMate compose services")


class TestEmbedder:
    __test__ = False

    def encode(self, texts):
        words = ["memory", "retrieval", "agent", "learning", "protein", "sequence", "biology", "mutation"]
        result = []
        for text in texts:
            vector = [1.0 + text.lower().count(w) for w in words]
            norm = math.sqrt(sum(v * v for v in vector))
            result.append([v / norm for v in vector])
        return result


@pytest.fixture
def service(tmp_path):
    config = ScholarConfig(collection="scholarmate_test_d8", embedding_model="test-vectors-v1",
                           embedding_dimension=8, parent_chars=500, child_chars=160, child_overlap=30)
    service = ScholarService(tmp_path, config, embedder=TestEmbedder())
    yield service
    service.index.delete_library()
    with service.repository.connect() as db, db.transaction():
        for table in ("scholar_research_sessions", "scholar_parents", "scholar_generations", "scholar_papers"):
            # Fixed internal identifiers, never user input.
            db.execute(f"DELETE FROM {table} WHERE library=%s", (service.library,))
    service.close()


def write_pdf(path, text):
    import pymupdf

    with pymupdf.open() as doc:
        page = doc.new_page()
        for i in range(18):
            page.insert_text((50, 60 + i * 24), text)
        doc.save(path)


def test_passage_read_neighbors_scope_and_version(service, tmp_path):
    old, new = tmp_path / "old.pdf", tmp_path / "new.pdf"
    write_pdf(old, "Memory retrieval evidence in the original version.")
    write_pdf(new, "Memory retrieval evidence in a newly published version.")
    paper = Paper("arxiv:2401.54321", "Read test", "https://arxiv.org/abs/2401.54321v1", "v1")
    service._collect(paper, old)
    rows = service.search("memory")["results"]
    first = rows[0]
    assert service.passages(first["id"])[0]["text"] == first["text"]
    expanded = service.passages(first["id"], context=1)
    assert 2 <= len(expanded) <= 3 and all(r["paper_id"] == paper.paper_id for r in expanded)
    assert service.passages(first["id"], paper_ids=["another-paper"]) == []
    assert service.passages("invented") == []
    service._collect(Paper(paper.paper_id, paper.title, "https://arxiv.org/abs/2401.54321v2", "v2"), new)
    assert service.passages(first["id"]) == []


def test_research_state_compare_and_swap_reset_and_workspace_isolation(service):
    from scholarmate.qa_models import ResearchState, ResearchTurn
    from scholarmate.qa_store import ResearchStore, session_identity
    from scholarmate.repository import Repository

    store = ResearchStore(service.repository)
    identity = session_identity("wechat:one", "generation1")
    assert store.load(identity) == (0, ResearchState())
    state = ResearchState(turns=[ResearchTurn(question="it?", standalone_query="paper p1?", answer="verified")])
    assert store.save(identity, 0, state)
    assert not store.save(identity, 0, ResearchState())
    revision, loaded = ResearchStore(service.repository).load(identity)
    assert revision == 1 and loaded == state
    assert store.save(identity, revision, state)
    assert not store.save(identity, revision, ResearchState())
    assert store.load(session_identity("wechat:one", "generation2"))[0] == 0
    assert store.load(session_identity("wechat:two", "generation1"))[0] == 0
    other = ResearchStore(Repository(service.repository.dsn, "other-library"))
    assert other.load(identity)[0] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("merged", [False, True])
async def test_nanobot_five_turns_with_preferences_and_native_compaction(service, tmp_path, monkeypatch, merged):
    from types import SimpleNamespace

    from nanobot.agent.memory import MemoryStore
    from nanobot.agent.tools.context import RequestContext, ToolContext, request_context
    from nanobot.agent.tools.scholar import AskLibraryTool
    from nanobot.agent.tools.scholar_memory import ResearchMemoryTool
    from nanobot.config.schema import ToolsConfig
    from nanobot.providers.base import GenerationSettings, LLMResponse
    from nanobot.utils.llm_runtime import LLMRuntime
    from scholarmate.qa_models import Answer
    from scholarmate.qa_store import ResearchStore, session_identity

    pdf = tmp_path / "paper.pdf"
    write_pdf(pdf, "Agent memory retrieval retains evidence in long conversations.")
    imported = service.collect_pdf(pdf)
    model_calls = []
    summary_calls = []

    async def chat(**kwargs):
        # Deterministic model boundary, real runtime adapter + tool + PG + Qdrant.
        policy = kwargs["messages"][0]["content"]
        data = json.loads(kwargs["messages"][1]["content"])
        model_calls.append(data)
        if policy.startswith("Resolve"):
            assert data["research_memory"]["items"][0]["value"] == "回答尽量简洁"
            history = data["history"]["turns"]
            value = {"intent": "follow_up" if history else "new_search", "standalone_query": "Agent memory retrieval",
                     "sparse_query_en": "agent memory retrieval", "paper_ids": [imported["paper_id"]]}
            if history:
                value["prior_evidence_ids"] = [history[-1]["references"][0]["evidence_id"]]
        elif policy.startswith("Inspect"):
            assert data["user_preferences"]["items"][0]["value"] == "回答尽量简洁"
            row = data["passages"][0]
            value = {"action": "answer", "evidence_ids": [row["id"]],
                                  "claims": [{"text": "Agent memory retrieval retains evidence in long conversations.",
                                  "citations": [{"paper_id": row["paper_id"], "evidence_id": row["id"],
                                                 "quote": "Agent memory retrieval retains evidence in long conversations."}]}]}
        else:
            assert policy.startswith("Independently")
            value = {"claims": [{"index": 0, "supported": True, "reason": "verbatim"}]}
        return SimpleNamespace(content=json.dumps(value), finish_reason="stop", tool_calls=[])

    async def summarize(**kwargs):
        if len(kwargs["messages"]) == 2 and kwargs["messages"][0]["content"].startswith(("Resolve", "Inspect", "Independently")):
            return await chat(**kwargs)
        summary_calls.append(kwargs)
        return LLMResponse(content="- [ephemeral] Continue examining agent memory retrieval; re-read cited evidence.")

    runtime = LLMRuntime(provider=SimpleNamespace(chat_with_retry=chat, chat_stream_with_retry=summarize), model="test-scripted",
                         generation=GenerationSettings(max_tokens=2048), context_window_tokens=32000)
    monkeypatch.setattr("nanobot.agent.tools.scholar.get_service", lambda *args: service)
    native_store = MemoryStore(tmp_path)
    tools_context = ToolContext(ToolsConfig(scholar=service.config), str(tmp_path), memory_store=native_store)
    request = RequestContext("cli", "research", session_key="cli:research", session_generation="one", runtime=runtime,
                             original_user_text="记住：回答尽量简洁")
    with request_context(request):
        memory_tool = ResearchMemoryTool.create(tools_context)
        assert not (await memory_tool.execute(action="preference", key="style", value="回答尽量简洁",
            source_quote="回答尽量简洁", expected_revision=0)).is_error
        first_tool = AskLibraryTool.create(tools_context)
        first = await first_tool.execute(question="论文是什么方法？", paper_ids=[imported["paper_id"]],
            **({"route": {"intent": "new_search", "standalone_query": "Agent memory retrieval",
                          "sparse_query_en": "agent memory retrieval"}} if merged else {}))
        assert not first.is_error
        first_answer = Answer.model_validate_json(str(first))
        assert first_answer.status == "answer"
        for revision in range(1, 5):
            # New tool object each time; the fifth turn crosses the compaction boundary.
            second = await AskLibraryTool.create(tools_context).execute(question="它如何保留证据？",
                **({"route": {"intent": "follow_up", "context_revision": revision,
                              "standalone_query": "Agent memory retrieval retains evidence"}} if merged else {}))
            second_answer = Answer.model_validate_json(str(second))
            assert second_answer.status == "answer"
            retrieval = [t for t in second_answer.trace if t.stage == "Retrieve"]
            assert retrieval[0].detail.startswith("read:")
    revision, state = ResearchStore(service.repository).load(session_identity("cli:research", "one"))
    assert revision == 5 and len(state.turns) == 2 and state.summary and state.summary_references
    assert len(model_calls) == (10 if merged else 15) and not summary_calls
    assert any(t.stage == "MemoryCompact" and t.status == "bounded_checkpoint" for t in second_answer.trace)
    assert not native_store.history_file.exists()


@pytest.mark.asyncio
async def test_transient_nanobot_question_does_not_read_or_write_session_state(service, tmp_path, monkeypatch):
    from types import SimpleNamespace

    from nanobot.agent.tools.context import RequestContext, request_context
    from nanobot.agent.tools.scholar import AskLibraryTool
    from scholarmate.qa_models import Answer
    from scholarmate.qa_store import ResearchStore

    def forbidden(*args):
        pytest.fail("Transient requests must not access research session state")

    async def chat(**kwargs):
        return SimpleNamespace(content=json.dumps({"intent": "clarify", "standalone_query": "which paper?",
                                                   "clarification": "Which paper?"}), finish_reason="stop", tool_calls=[])

    runtime = SimpleNamespace(provider=SimpleNamespace(chat_with_retry=chat, chat_stream_with_retry=chat), model="test-scripted",
                              generation=SimpleNamespace(max_tokens=2048, reasoning_effort=None), context_window_tokens=32000)
    monkeypatch.setattr("nanobot.agent.tools.scholar.get_service", lambda *args: service)
    monkeypatch.setattr(ResearchStore, "load", forbidden)
    monkeypatch.setattr(ResearchStore, "save", forbidden)
    request = RequestContext("cli", "research", session_key="cli:research", session_generation="one",
                             runtime=runtime, persist_session=False)
    with request_context(request):
        result = await AskLibraryTool(tmp_path, service.config).execute(question="it?")
    assert Answer.model_validate_json(str(result)).status == "clarify"


def test_collect_retry_query_and_scope(service, tmp_path):
    pdf = tmp_path / "memory.pdf"
    write_pdf(pdf, "Agent memory retrieval retains evidence in long conversations.")
    imported = service.collect_pdf(pdf)
    assert imported["status"] == "ready" and imported["active"]["child_count"] > 1
    again = service.collect_pdf(pdf)
    assert again["reused"] and again["active_generation"] == imported["active_generation"]
    results = service.search("memory retrieval", top_k=3)
    assert results["mode"] == "hybrid_rrf" and not results["degradations"]
    assert results["results"][0]["paper_id"] == imported["paper_id"]
    assert results["results"][0]["matches"][0]["page"] == 1
    assert service.search("memory", paper_ids=["arxiv:9999.99999"])["results"] == []
    other = ScholarService(tmp_path / "other-workspace", service.config, embedder=TestEmbedder())
    try:
        assert other.search("memory")["results"] == []
    finally:
        other.close()


def test_partial_write_is_hidden_and_retry_is_idempotent(service, tmp_path, monkeypatch):
    pdf = tmp_path / "paper.pdf"
    write_pdf(pdf, "Memory retrieval and agent learning with references.")
    original = service.index.upsert

    def fail_after_write(*args):
        original(*args)
        raise RuntimeError("interrupted after vector write")

    monkeypatch.setattr(service.index, "upsert", fail_after_write)
    with pytest.raises(RuntimeError):
        service.collect_pdf(pdf)
    assert service.search("memory")["results"] == []
    monkeypatch.setattr(service.index, "upsert", original)
    imported = service.collect_pdf(pdf)
    assert imported["searchable"]
    assert service.index.count(imported["active_generation"]) == imported["active"]["child_count"]


def test_failed_new_version_keeps_old_evidence(service, tmp_path, monkeypatch):
    old, new = tmp_path / "v1.pdf", tmp_path / "v2.pdf"
    write_pdf(old, "Memory retrieval evidence version one.")
    write_pdf(new, "Protein sequence biology version two.")
    paper = Paper("arxiv:2401.12345", "Versioned paper", "https://arxiv.org/abs/2401.12345v1", "v1")
    imported = service._collect(paper, old)
    original_encode = service.embedder.encode
    monkeypatch.setattr(service.embedder, "encode", lambda texts: (_ for _ in ()).throw(RuntimeError("unavailable")))
    with pytest.raises(RuntimeError):
        service._collect(Paper(paper.paper_id, paper.title, "https://arxiv.org/abs/2401.12345v2", "v2"), new)
    status = service.repository.status(paper.paper_id)
    assert status["status"] == "failed" and status["searchable"]
    assert status["active_generation"] == imported["active_generation"]
    assert status["active"]["metadata"]["version"] == "v1"
    monkeypatch.setattr(service.embedder, "encode", original_encode)
    assert service.search("memory evidence")["results"][0]["paper"]["version"] == "v1"
    # Publishing v2 must hide retained v1 vectors from every subsequent query.
    service._collect(Paper(paper.paper_id, paper.title, "https://arxiv.org/abs/2401.12345v2", "v2"), new)
    result = service.search("memory evidence")
    assert result["results"]
    assert all(r["paper"]["version"] == "v2" for r in result["results"])


def test_fallback_retains_evidence_and_records_reason(service, tmp_path, monkeypatch):

    pdf = tmp_path / "paper.pdf"
    write_pdf(pdf, "Memory retrieval agent benchmark.")
    service.collect_pdf(pdf)

    def fail(*args, **kwargs):
        raise RuntimeError("sparse unavailable")

    monkeypatch.setattr(service.index.sparse, "encode", fail)
    result = service.search("memory retrieval")
    assert result["results"]
    assert result["degradations"][0]["fallback"] == "dense"


def test_concurrent_import_lock(service):
    with service.repository.paper_lock("same-paper"):
        with pytest.raises(ValueError, match="already being imported"):
            with service.repository.paper_lock("same-paper"):
                pass


def test_missing_target_index_rebuilds_without_changing_citations(service, tmp_path):
    pdf = tmp_path / "repair.pdf"
    write_pdf(pdf, "Agent memory retrieval with persistent citation identities.")
    first = service.collect_pdf(pdf)
    evidence = service.search("persistent citation")["results"][0]
    service.index.delete_library()
    repaired = service.collect_pdf(pdf)
    assert not repaired["reused"]
    assert repaired["active_generation"] == first["active_generation"]
    assert service.passages(evidence["id"])[0]["text"] == evidence["text"]


def test_migration_interruption_and_retry_preserve_citations(service, tmp_path, monkeypatch):
    from types import SimpleNamespace

    from scripts.scholar_migrate_qdrant import migrate_generation

    pdf = tmp_path / "migration.pdf"
    write_pdf(pdf, "Retrieval memory evidence remains attributable after index migration.")
    imported = service.collect_pdf(pdf)
    identity = imported["active_generation"]
    evidence = service.search("retrieval memory")["results"][0]
    points, _ = service.index.client.scroll(service.index.collection, scroll_filter=service.index.scope([identity]),
                                            limit=1000, with_vectors=True)
    rows = [{**p.payload, "dense": p.vector["dense"]} for p in points]
    with service.repository.connect() as db:
        generation = db.execute("SELECT * FROM scholar_generations WHERE library=%s AND generation=%s",
                                (service.library, identity)).fetchone()
    def iterator(**kwargs):
        batches = iter([rows, []])
        return SimpleNamespace(next=lambda: next(batches), close=lambda: None)
    source = SimpleNamespace(query_iterator=iterator)
    service.index.delete_library()
    original = service.index.upsert
    def interrupted(*args):
        original(*args)
        raise RuntimeError("interrupted")
    monkeypatch.setattr(service.index, "upsert", interrupted)
    with pytest.raises(RuntimeError, match="interrupted"):
        migrate_generation(source, service.index, service.repository, generation)
    assert service.search("retrieval")["results"] == []
    assert not service.repository.status(imported["paper_id"], service.index.signature)["searchable"]
    monkeypatch.setattr(service.index, "upsert", original)
    migrate_generation(source, service.index, service.repository, generation)
    migrate_generation(source, service.index, service.repository, generation)
    assert service.index.count(identity) == len(rows)
    assert service.passages(evidence["id"])[0]["text"] == evidence["text"]


def test_hybrid_and_dense_fallback_keep_library_and_generation_scope(service, tmp_path, monkeypatch):
    from dataclasses import replace

    from scholarmate.models import Chunk
    from scholarmate.vectors import VectorIndex

    vector = service.embedder.encode(["memory retrieval"])[0]
    chunk = Chunk("child", "parent", "paper", 1, "Method", 0, 16, "memory retrieval")
    service.index.upsert("active", [chunk], [vector])
    service.index.upsert("stale", [replace(chunk, id="stale-child")], [vector])
    other = VectorIndex(service.config, service.library + "-other")
    try:
        other.upsert("active", [replace(chunk, id="other-child")], [vector])
        hits, fallback = service.index.search("memory retrieval", vector, ["active"], 10)
        assert [h["id"] for h in hits] == ["child"] and fallback is None
        def unavailable(*args, **kwargs):
            raise RuntimeError("sparse unavailable")
        monkeypatch.setattr(service.index.sparse, "encode", unavailable)
        hits, fallback = service.index.search("memory retrieval", vector, ["active"], 10)
        assert [h["id"] for h in hits] == ["child"] and fallback["fallback"] == "dense"
    finally:
        other.delete_library()
        other.close()


def test_rerank_failure_preserves_rrf_order(service, tmp_path):
    pdf = tmp_path / "paper.pdf"
    write_pdf(pdf, "Memory retrieval agent benchmark.")
    service.collect_pdf(pdf)
    original = service.search("memory retrieval")

    class UnavailableReranker:
        def predict(self, pairs):
            raise RuntimeError("unavailable")

    service.config.reranker_model = "test-only"
    service._reranker = UnavailableReranker()
    result = service.search("memory retrieval")
    assert [r["id"] for r in result["results"]] == [r["id"] for r in original["results"]]
    assert result["degradations"] == [{"stage": "rerank", "reason": "RuntimeError", "fallback": "retrieval_order"}]
